export GeometryOptions, GeometryReport, GeometryCheckError, check_geometry

"""
    GeometryOptions(; width_ratio=2, opposing_cosine=0.9, patch_ratio=1,
                      radius_ratio=3, sag_ratio=0.1, fit_degree=nothing)

Thresholds for [`check_geometry`](@ref). Cast to `width_ratio * R` (at least `R`), and
require a normal dot product at most `-opposing_cosine` (in `(0, 1]` for the
positive cosine parameter). The other limits are `patch_ratio * h^(D-1)`,
`radius_ratio * h`, and `sag_ratio * h`, with `h = maximum(dx)`. On a grid, `fit_degree` overrides the degree used to
inspect suspect `MirrorBC` stencils (an integer from 0 to 5). The default uses
the boundary condition’s degree. The solver’s 3-D cap of three applies.
"""
struct GeometryOptions
    width_ratio::Float64
    opposing_cosine::Float64
    patch_ratio::Float64
    radius_ratio::Float64
    sag_ratio::Float64
    fit_degree::Union{Nothing, Int}

    function GeometryOptions(; width_ratio = 2, opposing_cosine = 0.9, patch_ratio = 1,
                             radius_ratio = 3, sag_ratio = 0.1, fit_degree = nothing)
        w, c, p, r, s = Float64.((width_ratio, opposing_cosine, patch_ratio, radius_ratio, sag_ratio))
        isfinite(w) && w >= 1 || throw(ArgumentError("width_ratio must be finite and at least 1"))
        0 < c <= 1 || throw(ArgumentError("opposing_cosine must be in (0, 1]"))
        all(v -> isfinite(v) && v > 0, (p, r, s)) ||
            throw(ArgumentError("patch_ratio, radius_ratio and sag_ratio must be positive and finite"))
        (fit_degree === nothing || (fit_degree isa Int && 0 <= fit_degree <= 5)) ||
            throw(ArgumentError("fit_degree must be nothing or an integer from 0 to 5"))
        return new(w, c, p, r, s, fit_degree)
    end
end

struct _GeometryLocation{D, T}
    point::Space{D, T}
    facet::Int
    opposite_leaf::Int
    opposite_facet::Int
    opposite_leaf_tag::Int
    opposite_final_tag::Int
    particle::Int
    other_particle::Int
end
_GeometryLocation(x, facet, ol, of, ot, ft) = _GeometryLocation(x, facet, ol, of, ot, ft, 0, 0)
_GeometryLocation(x, facet) = _GeometryLocation(x, facet, 0, 0, 0, 0)

struct _GeometryFinding{D, T}
    severity::Symbol
    code::Symbol
    leaf::Int
    leaf_tag::Int
    final_tag::Int
    count::Int
    worst::Union{Nothing, T}
    limit::Union{Nothing, T}
    units::Symbol
    locations::Vector{_GeometryLocation{D, T}}
    detail::String
end

struct _GeometryCoverage
    status::Symbol
    width_pass::Symbol
    grid_pass::Symbol
    leaves::Int
    screened_leaves::Int
    facets::Int
    exposed_facets::Int
    samples::Int
    exposed_samples::Int
    exposed_tags::Vector{Int}
end

"""
    GeometryReport{D,T}

Result of [`check_geometry`](@ref). `spacing` stores all axis spacings and `radius`
is the support radius. `coverage` records screened leaves, exposed facets
and samples, sorted exposed final tags, and the status of the width and grid passes.
On a grid, `ghost_counts[tag]` gives the carried and active ghost counts. `findings`
are ordered by severity (error, warning, info), code, leaf ID, leaf tag and
final tag. Each finding holds a count, worst value, limit and units when
applicable, and up to five world-space locations with one-based facet or particle IDs.
A location for a width also identifies the opposite leaf and facet. Zero IDs denote
unavailable data. Use `show(io, MIME"text/plain"(), report)` for the detailed
plain-text summary.
"""
struct GeometryReport{D, T}
    spacing::NTuple{D, T}
    radius::T
    coverage::_GeometryCoverage
    findings::Vector{_GeometryFinding{D, T}}
    ghost_counts::Dict{Int, @NamedTuple{carried::Int, active::Int}}
    labels::Dict{Int, String}
end
GeometryReport(spacing, radius, coverage, findings) =
    GeometryReport(spacing, radius, coverage, findings, Dict{Int, @NamedTuple{carried::Int, active::Int}}(), Dict{Int, String}())

"""
    GeometryCheckError

The exception thrown by `ParticleGrid` in `:strict` mode when geometry checks
produce warnings or errors. The `report` field holds the full [`GeometryReport`](@ref).
"""
struct GeometryCheckError{R <: GeometryReport} <: Exception
    report::R
end

_geometry_label(report, tag) = haskey(report.labels, tag) ? "$tag ($(report.labels[tag]))" : string(tag)
_geometry_warning(f) = f.severity !== :info

function _print_geometry_finding(io, report, f)
    print(io, f.severity, " ", f.code, " (")
    f.leaf > 0 && print(io, "leaf ", f.leaf, ", ")
    if f.final_tag > 0
        print(io, "tag ")
        f.leaf_tag > 0 && f.leaf_tag != f.final_tag && print(io, f.leaf_tag, " → ")
        print(io, _geometry_label(report, f.final_tag), ", ")
    end
    print(io, "count ", f.count, ")")
    if f.worst !== nothing
        print(io, "  worst ", f.worst)
        f.limit !== nothing && print(io, " / limit ", f.limit)
        print(io, " [", f.units, "]")
    end
    isempty(f.detail) || print(io, "  ", f.detail)
end

function _geometry_warning_summary(report)
    return sprint() do io
        print(io, "Geometry check (dx = ", report.spacing, ", R = ", report.radius, ")")
        for finding in report.findings
            _geometry_warning(finding) || continue
            print(io, "\n  ")
            _print_geometry_finding(io, report, finding)
            if !isempty(finding.locations)
                loc = first(finding.locations)
                print(io, " near ", Tuple(loc.point))
                loc.particle > 0 && print(io, " (particle ", loc.particle, ")")
            end
        end
        print(io, "\nInspect the reported tags and locations. Refine dx or adjust R to resolve thin features, " *
                  "and check boundary tags against the BC map.")
    end
end
Base.showerror(io::IO, err::GeometryCheckError) = print(io, _geometry_warning_summary(err.report))

_severity_order(s) = s === :error ? 1 : s === :warning ? 2 : 3
_finding_key(f) = (_severity_order(f.severity), f.code, f.leaf, f.leaf_tag, f.final_tag)
_coverage_label(s) = replace(string(s), '_' => ' ')

function Base.show(io::IO, report::GeometryReport{D, T}) where {D, T}
    c = report.coverage
    f = report.findings
    print(io, "GeometryReport{", D, ", ", T, "} (surface ", _coverage_label(c.status),
          ", widths ", _coverage_label(c.width_pass), ", grid pass ", c.grid_pass, ")")
    warnings = filter(_geometry_warning, f)
    if !isempty(warnings)
        print(io, ", ", length(warnings), " warning/error groups (", join(unique(x.code for x in warnings), ", "), ")")
    end
end

function Base.show(io::IO, ::MIME"text/plain", report::GeometryReport)
    show(io, report)
    c = report.coverage
    print(io, "\n  dx = ", report.spacing, ", R = ", report.radius,
          "\n  ", c.screened_leaves, '/', c.leaves, " leaves screened, ",
          c.exposed_facets, '/', c.facets, " facets exposed, ",
          c.exposed_samples, '/', c.samples, " samples exposed")
    isempty(c.exposed_tags) || print(io, "\n  Exposed tags ", join(c.exposed_tags, ", "))
    for tag in sort!(collect(keys(report.ghost_counts)))
        counts = report.ghost_counts[tag]
        print(io, "\n  tag ", _geometry_label(report, tag), " has ", counts.carried, " carried and ", counts.active, " active ghosts")
    end
    for f in report.findings
        print(io, "\n  ")
        _print_geometry_finding(io, report, f)
        for loc in f.locations
            print(io, "\n    ", Tuple(loc.point))
            loc.particle > 0 && print(io, " particle ", loc.particle)
            loc.other_particle > 0 && print(io, " → particle ", loc.other_particle)
            loc.facet > 0 && print(io, " facet ", loc.facet)
            if loc.opposite_facet != 0
                print(io, " → leaf ", loc.opposite_leaf,
                      " facet ", loc.opposite_facet, " tag ", loc.opposite_leaf_tag, " → ", _geometry_label(report, loc.opposite_final_tag))
            end
        end
    end
end

struct _GeometryLeaf{D, T, L}
    id::Int
    shape::AbstractShape{D, T}
    frame::RigidMotion{D, T, L}
end

# Traverse the tree in input order. Membership and final tags are queried on the
# full posed CSG, so complement and tag wrappers do not have to be reproduced.
function _geometry_leaves!(leaves, shape, frame)
    push!(leaves, _GeometryLeaf(length(leaves) + 1, shape, frame))
    return nothing
end
function _geometry_leaves!(leaves, shape::Union{UnionShape, IntersectionShape}, frame)
    for child in shape.shapes
        _geometry_leaves!(leaves, child, frame)
    end
end
_geometry_leaves!(leaves, s::Union{ComplementShape, Tagged}, frame) = _geometry_leaves!(leaves, s.shape, frame)
_geometry_leaves!(leaves, s::Translated, frame) = _geometry_leaves!(leaves, s.shape, _geometry_frame(frame, s.offset, frame.R))
_geometry_leaves!(leaves, s::Rotated, frame) =
    _geometry_leaves!(leaves, s.shape, _geometry_frame(frame, s.center - s.R * s.center, frame.R * s.R))
_geometry_leaves!(leaves, s::Posed, frame) =
    _geometry_leaves!(leaves, s.shape, _geometry_frame(frame, s.motion.c, frame.R * s.motion.R))
_geometry_leaves!(leaves, s::Moving{D, T}, frame) where {D, T} = _geometry_leaves!(leaves, Posed(s, zero(T)), frame)
_geometry_frame(frame, offset, rotation) = RigidMotion(body_to_world(frame, offset), rotation, frame.v, frame.Ω)

_has_geometry_mesh(s) = false
_has_geometry_mesh(::_SurfaceMesh) = true
_has_geometry_mesh(s::Union{UnionShape, IntersectionShape}) = any(_has_geometry_mesh, s.shapes)
_has_geometry_mesh(s::Union{ComplementShape, Tagged, Translated, Rotated, Posed, Moving, Extruded}) =
    _has_geometry_mesh(s.shape)
_default_geometry_check(geom) = _has_geometry_mesh(geom.shape) ? :warn : :off

_geometry_supported(s) = s isa Union{_SurfaceMesh, Cuboid}
_geometry_tag(s::_SurfaceMesh, f) = Int(s.tags[f])
_geometry_tag(::Cuboid, f) = f
_geometry_normal(s::_SurfaceMesh, f) = _face_normal(s, f)
_incident_facets(m::_SurfaceMesh, a, b) = any(in(_surface_elements(m)[a]), _surface_elements(m)[b])
_incident_facets(::Cuboid, a, b) = cld(a, 2) != cld(b, 2)
function _geometry_normal(::Cuboid{D, T}, f) where {D, T}
    axis = cld(f, 2)
    return Space{D, T}(ntuple(d -> d == axis ? (isodd(f) ? -one(T) : one(T)) : zero(T), Val(D)))
end

function _first_surface_hit(s::Cuboid{D, T}, origin::Space{D, T}, direction::Space{D, T}, limit::T;
                            after, skip, tol, stack, include_origin = false) where {D, T}
    include_origin || (after = max(after, zero(T)))
    best, facet = limit + tol, 0
    for d in 1:D
        (s.open[d] || abs(direction[d]) <= 8eps(T)) && continue
        for f in (2d - 1, 2d)
            f == skip && continue
            plane = isodd(f) ? s.mins[d] : s.maxs[d]
            isfinite(plane) || continue
            distance = (plane - origin[d]) / direction[d]
            after < distance <= best || continue
            point = origin + distance * direction
            all(k -> k == d || s.open[k] || s.mins[k] - tol <= point[k] <= s.maxs[k] + tol, 1:D) || continue
            if facet == 0 || distance < best
                best, facet = distance, f
            end
        end
    end
    facet == 0 && return nothing
    return (; distance = best, facet, normal_sign = dot(_geometry_normal(s, facet), direction) < 0 ? -1 : 1)
end

function _geometry_ray_hit(leaves, origin, direction, limit, after, tol, source, facet, stack; include_origin = false)
    best = nothing
    for leaf in leaves
        frame = leaf.frame
        skip = leaf.id == source ? facet : 0
        local_origin = world_to_body(frame, origin)
        hit = _first_surface_hit(leaf.shape, local_origin, frame.R' * direction, limit;
                                 after, skip, tol, stack, include_origin)
        hit === nothing && continue
        if best === nothing || hit.distance < best.distance
            local_normal = _geometry_normal(leaf.shape, hit.facet)
            normal = frame.R * local_normal
            best = (; hit..., leaf = leaf.id, normal, local_normal, leaf_tag = _geometry_tag(leaf.shape, hit.facet))
            limit = hit.distance
        end
    end
    return best
end

# Bound coordinate and pose roundoff projected onto the facet normal.
# Translation in a tangential coordinate does not enter an axis-aligned probe.
function _geometry_plane_tol(frame, x::Space{D, T}, local_point, local_normal, scale) where {D, T}
    world_scale = abs.(x) + abs.(frame.c)
    body_scale = abs.(local_point) + abs.(frame.R') * world_scale
    return 8eps(T) * max(dot(abs.(local_normal), body_scale), scale)
end

# Sign of the normal relative to the fluid. Zero for hidden faces and grazing
# contacts. A probe that cannot stay local is represented separately.
function _exposure(shape, x, direction, δ, maxprobe, wrap = identity)
    0 < δ <= maxprobe || return nothing
    displacement = δ * direction
    a, b = x - displacement, x + displacement
    dot(x - a, direction) >= δ / 2 && dot(b - x, direction) >= δ / 2 || return nothing
    return Int(_inside(shape, wrap(a))) - Int(_inside(shape, wrap(b)))
end

# Equal membership can also mean the normal probe crossed a second wall.
# When a parallel face lies inside the probe, retry between the faces if
# the shorter step clears the source plane's roundoff bound.
function _surface_exposure(shape, leaves, x, direction, tol, maxprobe, source, facet, stack)
    δ = 4tol
    side = _exposure(shape, x, direction, δ, maxprobe)
    side == 0 || return side, δ
    isempty(leaves) && return side, δ
    clearance = δ
    T = eltype(x)
    for sign in (-1, 1)
        hit = _geometry_ray_hit(leaves, x, sign * direction, δ, zero(T), zero(T), source, facet, stack;
                                include_origin = true)
        hit === nothing && continue
        abs(dot(direction, hit.normal)) >= T(0.9) || continue
        clearance = min(clearance, hit.distance)
    end
    clearance == δ && return side, δ
    tol < clearance / 2 || return nothing, δ
    side = _exposure(shape, x, direction, tol, maxprobe)
    return (side == 0 ? nothing : side), tol
end

_geometry_width_tol(scale) = 8eps(typeof(scale)) * scale

function _seam_limit(geom, origin, direction, limit)
    for d in eachindex(origin)
        geom.is_periodic[d] && !iszero(direction[d]) || continue
        seam = direction[d] > 0 ? geom.maxs[d] : geom.mins[d]
        limit = min(limit, (seam - origin[d]) / direction[d])
    end
    return limit
end

function _opposing_surface(geom, shape, leaves, x, n, solid, source, f, limits, tol, stack)
    direction = solid ? n : -n
    limit = _seam_limit(geom, x, direction, limits.width)
    after = zero(eltype(x))
    range_tol = _geometry_width_tol(limit)
    while after < limit + range_tol
        hit = _geometry_ray_hit(leaves, x, direction, limit, after, range_tol, source.id, f, stack)
        hit === nothing && return nothing
        # Probe along the ray at the target, so hitting the edge of a facet
        # without actually crossing the composed domain does not end the ray.
        p = x + hit.distance * direction
        frame = leaves[hit.leaf].frame
        target_tol = _geometry_plane_tol(frame, p, world_to_body(frame, p), hit.local_normal, hit.distance)
        # Plane error is a length in the target normal direction. Convert it
        # to a distance along this ray for the material test and width comparison.
        ray_tol = target_tol / abs(dot(direction, hit.normal))
        probe_tol = max(tol, ray_tol)
        maxprobe = min(limits.maxprobe, hit.distance / 2)
        side, δ = _surface_exposure(shape, leaves, p, direction, probe_tol, maxprobe, hit.leaf, hit.facet, stack)
        if side === nothing && probe_tol <= maxprobe && maxprobe < 4probe_tol
            # The roundoff bound fits between the walls even when the usual
            # fourfold step does not.
            δ = probe_tol
            side = _exposure(shape, p, direction, δ, maxprobe)
        end
        side === nothing && return δ
        if side != 0
            # An incident or oblique exposed hit ends the ray without a width.
            hit.leaf == source.id && _incident_facets(source.shape, f, hit.facet) && return nothing
            side == (solid ? -1 : 1) || return nothing
            dot(n, side * hit.normal_sign * hit.normal) <= -limits.cosine + 8eps(eltype(x)) || return nothing
            tag = _checked_tag(boundary_tag(shape, p + side * δ * direction), p)
            return (; hit.distance, hit.leaf, hit.facet, hit.leaf_tag, final_tag = tag)
        end
        after = hit.distance
    end
    return nothing
end

# The sample cells partition each facet. Pass previously visited cells that
# share a side, so a hidden cell or a different tag breaks a patch.
function _facet_samples(visit, s::PolylineShape{T}, f, pitch, cells, edges) where {T}
    a, b = _surface_vertices(s, f)
    edge = b - a
    len = norm(edge)
    n = ceil(Int, len / pitch) | 1
    first_cell = previous = 0
    for i in 1:n
        previous = visit(a + (T(i) - T(0.5)) / T(n) * edge, len / T(n), (previous,))
        i == 1 && (first_cell = previous)
    end
    append!(edges, (first_cell, previous))
    return nothing
end

const _TRIANGLE_SAMPLE_SUBDIVISIONS = 32

function _facet_samples(visit, s::TriangleSurface{T}, f, pitch, cells, edges) where {T}
    a, b, c = _surface_vertices(s, f)
    u, v = b - a, c - a
    subdivisions = max(norm(u), norm(v), norm(c - b)) / pitch
    n = max(1, ceil(Int, min(subdivisions, T(_TRIANGLE_SAMPLE_SUBDIVISIONS))))
    sn = T(n)
    weight = norm(cross(u, v)) / (2sn^2)
    resize!(cells, n^2)
    start = length(edges)
    resize!(edges, start + 3n)
    for i in 0:(n - 1), j in 0:(n - 1 - i)
        k = i * n + j + 1
        left = i == 0 ? 0 : cells[k - n]
        below = j == 0 ? 0 : cells[k - 1]
        point = a + (i + inv(T(3))) / sn * u + (j + inv(T(3))) / sn * v
        cell = visit(point, weight, (left, below))
        # Cells along ab, bc, ca, in the directed order of the triangle.
        j == 0 && (edges[start + i + 1] = cell)
        i + j == n - 1 && (edges[start + n + j + 1] = cell)
        i == 0 && (edges[start + 3n - j] = cell)
        if i + j + 1 < n
            point = a + (i + T(2) / 3) / sn * u + (j + T(2) / 3) / sn * v
            cells[k] = visit(point, weight, (cell,))
        end
    end
    # The parent centroid also gets a probe when off the lattice, with
    # zero quadrature weight and no role in patch connectivity.
    n % 3 == 0 && visit(a + (u + v) / 3, zero(T), ())
    return subdivisions > _TRIANGLE_SAMPLE_SUBDIVISIONS ? subdivisions : nothing
end

function _box_screen_bounds(s::Cuboid{D, T}, geom, frame) where {D, T}
    # Clip the tangential sampling ranges to the domain window in body
    # coordinates. The transformed AABB also bounds rotated boxes.
    half_extent = (geom.maxs - geom.mins) / 2
    center = world_to_body(frame, geom.mins + half_extent)
    extent = abs.(frame.R') * half_extent
    lo = ifelse.(s.open, center - extent, max.(s.mins, center - extent))
    hi = ifelse.(s.open, center + extent, min.(s.maxs, center + extent))
    return lo, hi
end

function _box_facet_samples(visit, s::Cuboid{D, T}, f, lo, hi, pitch, cells) where {D, T}
    axis = cld(f, 2)
    plane = isodd(f) ? s.mins[axis] : s.maxs[axis]
    # The box still lies on its original plane, which can miss the window.
    lengths = hi - lo
    tol = 8eps(T) * max(abs(plane), abs(lo[axis]), abs(hi[axis]), pitch)
    lo[axis] - tol <= plane <= hi[axis] + tol || return
    any(d -> d != axis && lengths[d] <= 0, 1:D) && return
    ns = ntuple(d -> d == axis ? 1 : ceil(Int, lengths[d] / pitch) | 1, Val(D))
    weight = prod(ntuple(d -> d == axis ? one(T) : lengths[d] / T(ns[d]), Val(D)))
    resize!(cells, prod(ns))
    strides = ntuple(d -> prod(ns[1:(d - 1)]), Val(D))
    for (cell, i) in enumerate(CartesianIndices(ns))
        x = Space{D, T}(ntuple(d -> d == axis ? plane :
                                   lo[d] + (T(i[d]) - T(0.5)) / T(ns[d]) * lengths[d], Val(D)))
        prior = ntuple(d -> i[d] == 1 ? 0 : cells[cell - strides[d]], Val(D))
        cells[cell] = visit(x, weight, prior)
    end
end

_geometry_neighbors(s::PolylineShape, f) = (s.vin[s.segments[f][1]], s.vout[s.segments[f][2]])
_geometry_neighbors(s::TriangleSurface, f) = s.eadj[f]
_geometry_neighbors(::Cuboid, f) = ()

# The stored corner data and normal fits stay within their smooth fan.
# For triangles use the principal curvatures in the facet tangent plane.
function _curvature_metrics(s::PolylineShape{T}, f) where {T}
    a, b = _surface_vertices(s, f)
    len = norm(b - a)
    κ = maximum(abs, s.ccurv[f])
    return len, κ, κ * len^2 / 8, zero(T)
end

function _curvature_metrics(s::TriangleSurface{T}, f) where {T}
    v = _surface_vertices(s, f)
    n = s.fnormal[f]
    tangent, bitangent = _tangents3(n)
    H = ntuple(i -> _surface_hessian(s, f, ntuple(j -> T(i == j), Val(3))), Val(3))
    κ = maximum(H) do k
        a, b, c = dot(tangent, k * tangent), dot(tangent, k * bitangent), dot(bitangent, k * bitangent)
        abs((a + c) / 2) + hypot((a - c) / 2, b)
    end
    len, sag = zero(T), zero(T)
    for (i, j) in ((1, 2), (2, 3), (3, 1))
        e = v[j] - v[i]
        len = max(len, norm(e))
        sag = max(sag, abs(dot(e, H[i] * e)) / 8, abs(dot(e, H[j] * e)) / 8)
    end
    area2 = norm(cross(v[2] - v[1], v[3] - v[1]))
    return len, κ, sag, len^2 / area2
end

struct _ScreenLimits{T}
    pitch::T
    h::T
    radius::T
    width::T
    cosine::T
    patch::T
    curvature_radius::T
    sag::T
    maxprobe::T
end

# Keep representative locations for the worst measurements and retain their
# traversal order for ties. Counts reflect all samples/facets/patches.
mutable struct _GeometryMeasurements{D, T}
    limit::Union{Nothing, T}
    units::Symbol
    count::Int
    examples::Vector{Tuple{T, _GeometryLocation{D, T}}}
end

function _record_geometry!(groups::Dict{K, _GeometryMeasurements{D, T}}, severity, code, leaf, leaf_tag,
                           final_tag, value::T, limit::Union{Nothing, T}, units, loc; high = false) where {K, D, T}
    group = get!(groups, (severity, code, leaf, leaf_tag, final_tag)) do
        _GeometryMeasurements{D, T}(limit, units, 0, Tuple{T, _GeometryLocation{D, T}}[])
    end
    group.count += 1
    examples = group.examples
    key(v) = high ? -v : v
    pos = findfirst(e -> key(value) < key(e[1]), examples)
    if pos !== nothing
        insert!(examples, pos, (value, loc))
        length(examples) > 5 && pop!(examples)
    elseif length(examples) < 5
        push!(examples, (value, loc))
    end
    return nothing
end

function _record_widths!(groups, geom, shape, leaves, x, n, leaf, tag, final_tag, f, limits, tol, stack, width_visit)
    # n points out of the fluid. Along +n the intervening material is solid.
    unresolved = nothing
    for solid in (false, true)
        hit = _opposing_surface(geom, shape, leaves, x, n, solid, leaf, f, limits, tol, stack)
        hit === nothing && continue
        if hit isa eltype(x)
            unresolved = unresolved === nothing ? hit : max(unresolved, hit)
            continue
        end
        loc = _GeometryLocation(x, f, hit.leaf, hit.facet, hit.leaf_tag, hit.final_tag)
        direct = hit.distance <= limits.radius + _geometry_width_tol(limits.radius)
        width_visit === nothing || width_visit(x, final_tag, solid, direct)
        if solid
            _record_geometry!(groups, :info, :thin_solid, leaf.id, tag, final_tag, hit.distance, limits.width, :length, loc)
            direct && _record_geometry!(groups, :warning, :thin_solid_direct, leaf.id, tag, final_tag,
                                        hit.distance, limits.radius, :length, loc)
        else
            _record_geometry!(groups, direct ? :warning : :info, :fluid_gap, leaf.id, tag, final_tag,
                              hit.distance, direct ? limits.radius : limits.width, :length, loc)
        end
    end
    return unresolved
end

function _record_facet_metrics!(groups, s::_SurfaceMesh, leaf, tag, f, exposed, limits)
    len, κ, sag, aspect = _curvature_metrics(s, f)
    T = typeof(len)
    radius = iszero(κ) ? T(Inf) : inv(κ)
    for (final_tag, loc) in exposed
        _record_geometry!(groups, :info, :longest_edge, leaf, tag, final_tag,
                          len / limits.h, nothing, :edge_over_h, loc; high = true)
        if radius < limits.curvature_radius && !_distance_tie(radius, limits.curvature_radius, limits.h)
            _record_geometry!(groups, :info, :small_radius, leaf, tag, final_tag,
                              radius, limits.curvature_radius, :length, loc)
        end
        if sag > limits.sag
            _record_geometry!(groups, :info, :chord_sag, leaf, tag, final_tag, sag, limits.sag, :length, loc; high = true)
        end
        if T === Float32 && s isa TriangleSurface
            _record_geometry!(groups, :info, :float32_conditioning, leaf, tag, final_tag,
                              aspect, inv(sqrt(32eps(T))), :edge_over_altitude, loc; high = true)
        end
    end
end
_record_facet_metrics!(groups, ::Cuboid, leaf, tag, f, exposed, limits) = nothing

mutable struct _GeometryPatch{D, T}
    parent::Int
    size::Int
    final_tag::Int
    area::T
    correction::T
    loc::_GeometryLocation{D, T}
end

function _patch_root!(patches, i)
    while patches[i].parent != i
        patches[i].parent = patches[patches[i].parent].parent
        i = patches[i].parent
    end
    return i
end

# Neumaier summation also preserves a small subpatch joined to a larger one.
function _add_patch_area!(patch, area)
    total = patch.area + area
    patch.correction += abs(patch.area) >= abs(area) ? (patch.area - total) + area : (area - total) + patch.area
    patch.area = total
    return nothing
end

function _join_patches!(patches, a, b)
    (a == 0 || b == 0 || patches[a].final_tag != patches[b].final_tag) && return
    a, b = _patch_root!(patches, a), _patch_root!(patches, b)
    a == b && return
    if patches[a].size < patches[b].size
        a, b = b, a
    end
    patches[b].parent = a
    patches[a].size += patches[b].size
    _add_patch_area!(patches[a], patches[b].area)
    _add_patch_area!(patches[a], patches[b].correction)
    return nothing
end

# Check the shared boundary itself for composed or periodic domains. The
# bisector probes both incident facets even at a crease.
function _shared_patch(geom, shape, leaf, s, f, other, point, final_tag, limits)
    shape === s && !any(geom.is_periodic) && return true
    x = body_to_world(leaf.frame, point)
    all(d -> !geom.is_periodic[d] || geom.mins[d] <= x[d] <= geom.maxs[d], eachindex(x)) || return false
    n = _geometry_normal(s, f) + _geometry_normal(s, other)
    len = norm(n)
    len > 8eps(eltype(x)) || return false
    local_normal = n / len
    normal = leaf.frame.R * local_normal
    δ = 4 * _geometry_plane_tol(leaf.frame, x, point, local_normal, min(limits.pitch, limits.radius))
    side = _exposure(shape, x, normal, δ, limits.maxprobe)
    return side !== nothing && side != 0 && boundary_tag(shape, x + (side * δ) * normal) == final_tag
end

function _join_mesh_edges!(patches, edges, offsets, geom, shape, leaf, s::PolylineShape, f, limits)
    for (edge, other) in enumerate(_geometry_neighbors(s, f))
        other < f && _geometry_tag(s, other) == _geometry_tag(s, f) || continue
        a = edges[offsets[f] + edge]
        b = edges[offsets[other] + 3 - edge]
        a != 0 && b != 0 && patches[a].final_tag == patches[b].final_tag || continue
        point = _surface_vertices(s, f)[edge]
        _shared_patch(geom, shape, leaf, s, f, other, point, patches[a].final_tag, limits) &&
            _join_patches!(patches, a, b)
    end
end

function _join_mesh_edges!(patches, edges, offsets, geom, shape, leaf, s::TriangleSurface{T}, f, limits) where {T}
    n = (length(edges) - offsets[f]) ÷ 3
    for (edge, other) in enumerate(_geometry_neighbors(s, f))
        other < f && _geometry_tag(s, other) == _geometry_tag(s, f) || continue
        other_edge = findfirst(==(f), _geometry_neighbors(s, other))
        m = (offsets[other + 1] - offsets[other]) ÷ 3
        first_current = offsets[f] + (edge - 1) * n
        first_other = offsets[other] + (other_edge - 1) * m
        u, v = _surface_vertices(s, f)[edge], _surface_vertices(s, f)[mod1(edge + 1, 3)]
        i = j = 1
        while i <= n && j <= m
            # Adjacent facets traverse the shared edge in opposite directions.
            a, b = edges[first_current + i], edges[first_other + m + 1 - j]
            left, right = max((i - 1) * m, (j - 1) * n), min(i * m, j * n)
            if a != 0 && b != 0 && patches[a].final_tag == patches[b].final_tag
                point = u + (T(left + right) / T(2n * m)) * (v - u)
                _shared_patch(geom, shape, leaf, s, f, other, point, patches[a].final_tag, limits) &&
                    _join_patches!(patches, a, b)
            end
            i, j = i + (i * m <= j * n), j + (j * n <= i * m)
        end
    end
end

function _record_small_patches!(groups, s, leaf, patches, limit::T, units, patch_visit) where {T}
    for (i, patch) in enumerate(patches)
        patch.parent == i || continue
        tag = _geometry_tag(s, patch.loc.facet)
        patch_visit === nothing || patch_visit(leaf, tag, patch.final_tag, patch.loc, true)
        area = patch.area + patch.correction
        area < limit && !_distance_tie(area, limit, limit) || continue
        _record_geometry!(groups, :info, :small_patch, leaf, tag,
                          patch.final_tag, area, limit, units, patch.loc)
    end
end

function _sample_leaf!(groups, exposed_tags, geom, shape, leaf, s, ray_leaves, limits::_ScreenLimits{T}, stack, width_visit, patch_visit) where {T}
    D = length(geom.mins)
    nfacets = s isa Cuboid ? 2D : length(_surface_elements(s))
    patches = _GeometryPatch{D, T}[]
    cells, edges, offsets = Int[], Int[], Int[]
    exposed = Dict{Int, _GeometryLocation{D, T}}()
    samples, exposed_samples = Ref(0), Ref(0)
    unresolved, unresolved_width = Ref(false), Ref(false)
    facets, exposed_facets = 0, 0
    sampling_limited = false
    bounds = s isa Cuboid ? _box_screen_bounds(s, geom, leaf.frame) : nothing
    for f in 1:nfacets
        if s isa Cuboid
            d = cld(f, 2)
            (s.open[d] || !isfinite(isodd(f) ? s.mins[d] : s.maxs[d])) && continue
        end
        facets += 1
        tag = _geometry_tag(s, f)
        local_normal = _geometry_normal(s, f)
        normal = leaf.frame.R * local_normal
        empty!(exposed)
        function visit(local_point, measure, prior)
            x = body_to_world(leaf.frame, local_point)
            # Ignore open-wall samples outside the original periodic window.
            all(d -> !geom.is_periodic[d] || geom.mins[d] <= x[d] <= geom.maxs[d], 1:D) || return 0
            samples[] += 1
            tol = _geometry_plane_tol(leaf.frame, x, local_point, local_normal, min(limits.pitch, limits.radius))
            side, δ = _surface_exposure(shape, ray_leaves, x, normal, tol, limits.maxprobe, leaf.id, f, stack)
            loc = _GeometryLocation(x, f)
            if side === nothing
                unresolved[] = true
                _record_geometry!(groups, :warning, :unresolved_probe, leaf.id, tag, 0, δ, limits.maxprobe, :length, loc; high = true)
                return 0
            end
            side == 0 && return 0
            exposed_samples[] += 1
            n = side * normal
            final_tag = _checked_tag(boundary_tag(shape, x + δ * n), x)
            get!(exposed, final_tag, loc)
            if !isempty(ray_leaves)
                missed_probe = _record_widths!(groups, geom, shape, ray_leaves, x, n, leaf, tag, final_tag, f,
                                               limits, tol, stack, width_visit)
                if missed_probe !== nothing
                    unresolved_width[] = true
                    _record_geometry!(groups, :warning, :unresolved_probe, leaf.id, tag, final_tag,
                                      missed_probe, limits.maxprobe, :length, loc; high = true)
                end
            end
            if iszero(measure)
                patch_visit === nothing || patch_visit(leaf.id, tag, final_tag, loc, false)
                return 0
            end
            cell = length(patches) + 1
            push!(patches, _GeometryPatch(cell, 1, final_tag, measure, zero(T), loc))
            for neighbor in prior
                _join_patches!(patches, cell, neighbor)
            end
            return cell
        end
        if s isa Cuboid
            _box_facet_samples(visit, s, f, bounds..., limits.pitch, cells)
        else
            push!(offsets, length(edges))
            subdivisions = _facet_samples(visit, s, f, limits.pitch, cells, edges)
            if subdivisions !== nothing
                sampling_limited = true
                a, b, c = _surface_vertices(s, f)
                loc = _GeometryLocation(body_to_world(leaf.frame, a + ((b - a) + (c - a)) / 3), f)
                _record_geometry!(groups, :info, :sampling_limit, leaf.id, tag, 0, subdivisions,
                                  T(_TRIANGLE_SAMPLE_SUBDIVISIONS), :subdivisions, loc; high = true)
            end
            _join_mesh_edges!(patches, edges, offsets, geom, shape, leaf, s, f, limits)
        end
        exposed_facets += !isempty(exposed)
        union!(exposed_tags, keys(exposed))
        _record_facet_metrics!(groups, s, leaf.id, tag, f, exposed, limits)
    end
    units = D == 1 ? :count : D == 2 ? :length : :area
    _record_small_patches!(groups, s, leaf.id, patches, limits.patch, units, patch_visit)
    return (facets, exposed_facets, samples[], exposed_samples[]), unresolved[], unresolved_width[], sampling_limited
end

function _positive_geometry_input(::Type{T}, x, name) where {T}
    x isa Real || throw(ArgumentError("$name must be real"))
    value = T(x)
    isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive in $T"))
    return value
end

"""
    check_geometry(geom::GeometricDomain, dx, R; options=GeometryOptions()) -> GeometryReport

Screen the exposed geometry at time zero with scalar or per-axis tuple spacing
`dx` and support radius `R`. Both must be positive and finite. This host-only
query targets the finest spacing when sampling mesh and box facets and compares measured
widths, patch measures, curvature and tessellation to the coarsest spacing
or support radius. It returns a report silently and leaves the domain untouched.

Other leaf types are listed as unscreened and disable width measurements.
Coverage identifies unresolved probes and triangle sampling limits.
Rays stop at periodic seams. Surface findings identify candidate hazards.
Use `check_geometry(pg)` to check the actual cloud as well.
"""
function check_geometry(geom::GeometricDomain{GEO, D, T}, dx, R; options::GeometryOptions = GeometryOptions()) where {GEO, D, T}
    report, _, _ = _screen_geometry(geom, dx, R, options, zero(T), nothing, nothing)
    return report
end

function _screen_geometry(geom::GeometricDomain{GEO, D, T}, dx, R, options, time, width_visit, patch_visit) where {GEO, D, T}
    raw = dx isa Real ? ntuple(_ -> dx, Val(D)) : dx
    raw isa Tuple && length(raw) == D || throw(ArgumentError("dx must be a scalar or a tuple of $D spacings"))
    spacing = ntuple(d -> _positive_geometry_input(T, raw[d], "dx"), Val(D))
    radius = _positive_geometry_input(T, R, "R")
    h = maximum(spacing)
    scaled(v, x, name) = _positive_geometry_input(T, T(v) * x, name)
    limits = _ScreenLimits(minimum(spacing), h, radius, scaled(options.width_ratio, radius, "ray limit"),
                           T(options.opposing_cosine), scaled(options.patch_ratio, h^(D - 1), "patch limit"),
                           scaled(options.radius_ratio, h, "curvature radius limit"), scaled(options.sag_ratio, h, "sag limit"),
                           min(minimum(spacing), radius) / 8)

    shape = geom.shape === nothing ? nothing : at_time(geom.shape, time)
    frame = RigidMotion(Val(D), T)
    leaves = _GeometryLeaf{D, T, D * D}[]
    shape === nothing || _geometry_leaves!(leaves, shape, frame)
    supported = filter(leaf -> _geometry_supported(leaf.shape), leaves)
    complete = !isempty(leaves) && length(leaves) == length(supported)
    ray_leaves = complete ? supported : empty(supported)
    groups = Dict{Tuple{Symbol, Symbol, Int, Int, Int}, _GeometryMeasurements{D, T}}()
    findings = _GeometryFinding{D, T}[]
    for leaf in leaves
        _geometry_supported(leaf.shape) && continue
        push!(findings, _GeometryFinding{D, T}(:info, :unsupported_shape, leaf.id, 0, 0, 1, nothing, nothing, :none,
                                              [], string(nameof(typeof(leaf.shape)), " not screened")))
    end
    if shape === nothing
        push!(findings, _GeometryFinding{D, T}(:info, :unsupported_shape, 0, 0, 0, 1, nothing, nothing, :none,
                                              [], "callback domain not screened"))
    end

    totals = (0, 0, 0, 0)
    unresolved, unresolved_width, sampling_limited = false, false, false
    stack = Int[]
    exposed_tags = Set{Int}()
    for leaf in supported
        counts, leaf_unresolved, width_unresolved, leaf_limited =
            _sample_leaf!(groups, exposed_tags, geom, shape, leaf, leaf.shape, ray_leaves, limits, stack, width_visit, patch_visit)
        totals = totals .+ counts
        unresolved |= leaf_unresolved
        unresolved_width |= width_unresolved
        sampling_limited |= leaf_limited
    end
    for ((severity, code, leaf, tag, final_tag), g) in groups
        detail = if code === :float32_conditioning
            "Float32 constructor limit for triangle conditioning"
        elseif code === :sampling_limit
            "triangle sample pitch exceeds the requested spacing"
        elseif code === :unresolved_probe
            "local material probe could not be resolved"
        else
            ""
        end
        push!(findings, _GeometryFinding{D, T}(severity, code, leaf, tag, final_tag, g.count, first(g.examples)[1],
                                              g.limit, g.units, last.(g.examples), detail))
    end
    sort!(findings; by = _finding_key)
    surface_status = !complete ? :not_screened : unresolved ? :unresolved : sampling_limited ? :sampling_limited : :screened
    width_status = surface_status
    if complete && unresolved_width
        width_status = :unresolved
    elseif width_status === :screened && any(geom.is_periodic)
        width_status = :within_periodic_window
    end
    coverage = _GeometryCoverage(surface_status, width_status, :pending,
                                 length(leaves), length(supported), totals..., sort!(collect(exposed_tags)))
    return GeometryReport(spacing, radius, coverage, findings), shape, ray_leaves
end
