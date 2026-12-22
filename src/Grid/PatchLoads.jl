export PatchLoad, patch_load, prepare_patch_loads!

"""
    PatchLoad(tag, facets; center, fit_degree = 1, reference_pressure = 0)
    PatchLoad(mesh::Union{PolylineShape, TriangleSurface}, tag; flip_normal = false, kwargs...)

Surface quadrature for the force and torque on a stationary boundary patch. Each entry of
`facets` is `(centroid, unit_normal_out_of_fluid, length_or_area)`. The mesh constructor uses
the segments or triangles of the given `tag` in mesh order and their outward normals. Set
`flip_normal = true` for a closed obstacle mesh subtracted from the fluid domain. For a retagged
mesh, pass the quadrature explicitly with the final boundary tag.

Torque is about `center` (the origin by default). `fit_degree` is 0 or 1, as in
[`body_load`](@ref). `reference_pressure` subtracts a uniform normal traction before integration.
"""
struct PatchLoad{D, T}
    tag::Int
    points::Vector{Space{D, T}}
    normals::Vector{Space{D, T}}
    weights::Vector{T}
    center::Space{D, T}
    degree::Int
    reference_pressure::T
end

function PatchLoad(tag::Integer, facets; center = nothing, fit_degree::Integer = 1, reference_pressure::Real = 0)
    tag > 0 || throw(ArgumentError("PatchLoad needs a positive boundary tag"))
    fit_degree in (0, 1) || throw(ArgumentError("PatchLoad fit_degree must be 0 or 1"))
    rows = collect(facets)
    isempty(rows) && throw(ArgumentError("PatchLoad: no facets for tag $tag"))
    x, n, w = first(rows)
    D = length(x)
    D in (1, 2, 3) || throw(ArgumentError("PatchLoad needs coordinates of dimension 1, 2 or 3"))
    T = float(promote_type(eltype(x), eltype(n), typeof(w)))
    points = Space{D, T}[Space{D, T}(x) for (x, _, _) in rows]
    normals = Space{D, T}[Space{D, T}(n) for (_, n, _) in rows]
    weights = T[w for (_, _, w) in rows]
    all(x -> all(isfinite, x), points) && all(n -> isapprox(sum(abs2, n), one(T)), normals) &&
        all(w -> isfinite(w) && w > zero(T), weights) ||
        throw(ArgumentError("PatchLoad needs finite centroids, unit normals and positive finite weights"))
    c = center === nothing ? zero(Space{D, T}) : Space{D, T}(center)
    p = T(reference_pressure)
    all(isfinite, c) && isfinite(p) || throw(ArgumentError("PatchLoad needs a finite center and reference pressure"))
    return PatchLoad(Int(tag), points, normals, weights, c, Int(fit_degree), p)
end

function PatchLoad(mesh::PolylineShape{T}, tag::Integer; flip_normal::Bool = false, kwargs...) where {T}
    sign = flip_normal ? -one(T) : one(T)
    function facet(k)
        i, j = mesh.segments[k]
        a, b = mesh.vertices[i], mesh.vertices[j]
        return (a + b) / 2, sign * mesh.snormal[k], norm(b - a)
    end
    return PatchLoad(tag, (facet(k) for k in eachindex(mesh.segments) if mesh.tags[k] == tag); kwargs...)
end
function PatchLoad(mesh::TriangleSurface{T}, tag::Integer; flip_normal::Bool = false, kwargs...) where {T}
    sign = flip_normal ? -one(T) : one(T)
    function facet(k)
        i, j, l = mesh.triangles[k]
        a, b, c = mesh.vertices[i], mesh.vertices[j], mesh.vertices[l]
        return (a + b + c) / 3, sign * mesh.fnormal[k], norm(cross(b - a, c - a)) / 2
    end
    return PatchLoad(tag, (facet(k) for k in eachindex(mesh.triangles) if mesh.tags[k] == tag); kwargs...)
end

function _patch_quadrature(pg::ParticleGrid{D, M, T}, patch::PatchLoad{D}) where {D, M, T}
    tag = patch.tag
    haskey(pg.geometry.bc_map, tag) || throw(ArgumentError("patch_load: tag $tag has no boundary condition"))
    pot = pg.geometry.piece_of_tag
    tag < length(pot) && !iszero(pot[tag + 1]) &&
        throw(ArgumentError("patch_load: tag $tag belongs to a moving piece"))
    return (; points = convert(Vector{Space{D, T}}, patch.points), normals = convert(Vector{Space{D, T}}, patch.normals),
            weights = convert(Vector{T}, patch.weights), center = Space{D, T}(patch.center), patch.degree,
            reference_pressure = T(patch.reference_pressure), motion = nothing, tag,
            velocity_field = wall_velocity_field(pg.geometry.bc_map[tag]))
end
_patch_quadrature(pg::ParticleGrid, patch::PatchLoad) = throw(ArgumentError("patch_load: patch and grid dimensions differ"))

# The particle buffers hold the compact records and moments. The fixed arrays carry the quadrature for the query,
# the current body's tags and the atomic counter. One scratch serves the bodies and patches of a grid.
struct _LoadScratch{R, S, F, I, C}
    rows::R
    moments::S
    facets::F
    tags::I
    count::C
end
const _LoadRow{D, T} = Tuple{Int, Space{D, T}, Space{D, T}, Bool}
function _load_scratch(pg::ParticleGrid{D, M, T}, ::Type{S}) where {D, M, T, S}
    raw = parent(pg.core.positions)
    function buffer(P)
        g = Growable(similar(raw, P, 0))
        g.exact = _exact_run(pg)
        return g
    end
    return _LoadScratch(buffer(_LoadRow{D, T}), buffer(S), buffer(Tuple{Space{D, T}, Space{D, T}}),
                        buffer(Int), similar(raw, Int, 1))
end
function _body_scratch!(eq, pg::ParticleGrid)
    S = stress_moments_type(eq)
    (S === nothing || !has_free_bodies(pg.geometry)) && return nothing
    return _grid_load_scratch!(pg, S)
end

function _grid_load_scratch!(pg, ::Type{S}) where {S}
    scratch = pg.shared.load[]
    if scratch isa _LoadScratch && eltype(scratch.moments) === S
        return scratch
    end
    pg.rhos.fixed && throw(CapacityError(S, 0, max(1, pg.meta.N)))
    scratch = _load_scratch(pg, S)
    pg.shared.load[] = scratch
    return scratch
end

# Search the facets sorted along the longest non-periodic axis. With every axis periodic, scan after the periodic
# box test. The reach and normal test use the same arithmetic as the host fit. One record per eligible particle
# suffices even where many facet stencils overlap.
@inline _load_axis(x, ::Val{A}) where {A} = x[A]
@inline function _first_load_facet(facets, n, x, r, axis::Val)
    lo, hi = 1, n + 1
    @inbounds while lo < hi
        m = (lo + hi) >>> 1
        # Compare differences, using the same subtraction and sign as the fit at the radius.
        if _load_axis(x, axis) - _load_axis(facets[m][1], axis) > r
            lo = m + 1
        else
            hi = m
        end
    end
    return lo
end
@inline _first_load_facet(facets, n, x, r, ::Val{0}) = 1
@inline _past_load_facet(x, y, r, axis::Val) = _load_axis(x, axis) - _load_axis(y, axis) < -r
@inline _past_load_facet(x, y, r, ::Val{0}) = false

@inline _is_load_tag(tag, target::Int) = tag == target
@inline function _is_load_tag(tag, target)
    tags, n = target
    @inbounds for k in 1:n
        tags[k] == tag && return true
    end
    return false
end

@inline function _collect_load_donor!(i, rows, counter, core, target, facets, nfacets, box, wrap, r, axis)
    @inbounds begin
        ghost = core.is_boundary[i]
        ghost && !_is_load_tag(core.tags[i], target) && return nothing
        x = core.positions[i]
        lo, hi = box
        L, invL = wrap
        inside = all(ntuple(@inline(d -> _in_box(x[d], lo[d], hi[d], iszero(L[d]) ? 0 : 1, L[d], invL[d])), Val(length(x))))
        inside || return nothing
        normal = ghost ? core.normals[i] : zero(x)
        for k in _first_load_facet(facets, nfacets, x, r, axis):nfacets
            y, n = facets[k]
            _past_load_facet(x, y, r, axis) && break
            if sum(abs2, _wrapped_diff(x, y, L, invL)) < r * r &&
               (!ghost || _align_weight(sum(normal .* n)) > zero(r))
                j = KA.@atomic counter[1] += 1
                j <= length(rows) && (rows[j] = (i, x, normal, ghost))
                break
            end
        end
    end
    return nothing
end

_load_target!(scratch, tag::Int) = tag
function _load_target!(scratch, tags::Vector{Int})
    ensure_capacity!(scratch.tags, length(tags))
    isempty(tags) || copyto!(scratch.tags, 1, tags, 1, length(tags))
    return (scratch.tags, length(tags))
end

function _load_donors!(scratch::_LoadScratch, pg::ParticleGrid{D, M, T}, load, tags) where {D, M, T}
    rows = scratch.rows
    (isempty(load.points) || pg.meta.N == 0) && return Vector{eltype(rows)}(), 0
    r = T(pg.meta.R)
    lo, hi = _load_box(load.points, r)
    L, invL = pg.domain.L_wrap, pg.domain.invL_wrap
    widest = argmax(ifelse.(iszero.(L), hi - lo, -one(T)))
    axis = iszero(L[widest]) ? widest : 0
    facets = collect(zip(load.points, load.normals))
    iszero(axis) || sort!(facets; by = f -> f[1][axis])
    nfacets = length(facets)
    ensure_capacity!(scratch.facets, nfacets)
    copyto!(scratch.facets, 1, facets, 1, nfacets)
    target = _load_target!(scratch, tags)
    backend = _launch_backend(pg)
    bytes = 0
    ensure_capacity!(rows, min(pg.meta.N, 256))
    while true
        fill!(scratch.count, 0)
        foreach_particle(_collect_load_donor!, backend, pg.meta.N,
                         (rows, scratch.count, pg.core, target, scratch.facets, nfacets, (lo, hi), (L, invL), r, Val(axis)))
        count = only(Array(scratch.count))
        bytes += sizeof(Int)
        if count <= length(rows)
            out = Vector{eltype(rows)}(undef, count)
            count == 0 || copyto!(out, 1, rows, 1, count)
            return out, bytes + sizeof(out)
        end
        ensure_capacity!(rows, count)
    end
end

@inline _load_particle(i::Int) = i
@inline _load_particle(row) = row[1]
@inline function _load_stress!(j, out, ids, U, eq)
    @inbounds out[j] = stress_moments(eq, U[_load_particle(ids[j])])
    return nothing
end
@inline function _load_block_stress!(j, out, ids, Y, eq, N, nb, off)
    @inbounds out[j] = _sum_blocks(block_stress_moments, (eq,), Y, N, nb, off, _load_particle(ids[j]))
    return nothing
end

function _finish_compact_load(eq, pg, load, rows, values, host_bytes)
    # The atomics need no ordering on the device. Restore particle order within each host fit bin.
    order = sortperm(rows; by = first)
    pos = [rows[j][2] for j in order]
    normals = [rows[j][3] for j in order]
    ghosts = [rows[j][4] for j in order]
    ng = count(ghosts)
    force, torque = _integrate_load(eq, pg, load, pos, normals, values[order], ghosts, ghosts, length(rows))
    return (; force, torque, ghost_donors = ng, interior_donors = length(rows) - ng, host_bytes)
end

function _compact_load(launch!, eq, pg, load, tags, scratch)
    rows, bytes = _load_donors!(scratch, pg, load, tags)
    n = length(rows)
    ensure_capacity!(scratch.moments, n)
    values = Vector{eltype(scratch.moments)}(undef, n)
    if n > 0
        launch!(scratch.moments, scratch.rows, n)
        copyto!(values, 1, scratch.moments, 1, n)
    end
    return _finish_compact_load(eq, pg, load, rows, values, bytes + sizeof(values))
end

function _compact_body_load(launch!, eq, pg, piece, t)
    load = _body_quadrature(pg, piece, t)
    tags = findall(==(load.piece), pg.geometry.piece_of_tag) .- 1
    return _compact_load(launch!, eq, pg, load, tags, _body_scratch!(eq, pg))
end

function _patch_scratch(eq, pg)
    S = stress_moments_type(eq)
    S === nothing && throw(ArgumentError("patch_load: the equation does not provide stress moments"))
    return _grid_load_scratch!(pg, S)
end

"""
    patch_load(eq, pg, patch::PatchLoad)
    patch_load(eq, pg, patch::PatchLoad, bs::BlockState; timestepper = nothing)
    patch_load(devs::BlockDevices, patch::PatchLoad)

Integrate the force and torque on a static patch from the current state, including its
stored ghosts. Apply the boundary conditions first if the state needs its ghosts refreshed.
The equation must supply stress moments. The same host fit as [`body_load`](@ref) uses nearby
ghosts of the patch tag and interior donors. Every facet must have at least one positively
weighted ghost of that tag, or the diagnostic throws an `ArgumentError` identifying the facet.
Call [`prepare_patch_loads!`](@ref) before reserving a grid. For the block state, pass its
`timestepper` to reuse its kernel equation and tables, as required on a reserved grid.
The split form checks that the live states match the ordered cloud before using shared donor
indices. For device states the fit copies back compact donor records and their stress moments.
Returns `(; force, torque, ghost_donors, interior_donors, host_bytes)`. The donor counts describe
the gathered stencils before blending. `host_bytes` gives the payload copied to the host by
this diagnostic, including the donor count and any split cloud checksum reads, on both host
and device backends.
"""
function patch_load(eq, pg::ParticleGrid, patch::PatchLoad)
    load = _patch_quadrature(pg, patch)
    return _compact_load(eq, pg, load, patch.tag, _patch_scratch(eq, pg)) do out, ids, n
        foreach_particle(_load_stress!, _launch_backend(pg), n, (out, ids, pg.rhos, eq))
    end
end
