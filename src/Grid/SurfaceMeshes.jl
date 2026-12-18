export PolylineShape, TriangleSurface, MeshDefectError

# =========================================================================
# SURFACE MESHES AS SHAPES: closed polylines (2-D) and closed triangle surfaces (3-D)
# =========================================================================
#
# A region bounded by a tagged surface mesh (from a CAD converter). The bounding-volume tree finds
# the closest feature, whose angle-weighted pseudonormal gives the sign (Bærentzen & Aanæs 2005).
# This assumes closed, oriented, non-intersecting boundaries. Every element carries a tag (a CAD face
# or physical group). Behind a feature edge (between patches, or sharper than the
# crease angle) the face the point is farthest outside of names the tag and the face normal, as for `Cuboid`. On smooth
# patches the face normal is the interpolated corner normal (from the CAD, or angle-weighted), and the curvature comes
# from the corner normals or from curvatures the CAD supplies: the facets alone would give first-order normals and no
# curvature. Host only, like every shape.

# -------------------------------------------------------------------------
# Load checks
# -------------------------------------------------------------------------
"""
    MeshDefectError(kind, report)

Thrown by [`TriangleSurface`](@ref) and [`PolylineShape`](@ref) when input validation fails.
`report` lists defects by kind with counts and up to five locations for each count.
"""
struct MeshDefectError <: Exception
    kind::String
    report::Vector{String}
end
Base.showerror(io::IO, e::MeshDefectError) =
    print(io, "MeshDefectError: invalid ", e.kind, "\n  ", join(e.report, "\n  "))

# Defect counts with up to five locations each
mutable struct _Defects
    lines::Vector{String}
end
_Defects() = _Defects(String[])
function _defect!(d::_Defects, what::String, locations)
    isempty(locations) && return d
    shown = join(("(" * join((string(round(Float64(c); sigdigits = 6)) for c in p), ", ") * ")" for p in first(locations, 5)), ", ")
    push!(d.lines, "$(length(locations)) $(what)" * (shown == "" ? "" : ": at $(shown)$(length(locations) > 5 ? ", …" : "")"))
    return d
end

# -------------------------------------------------------------------------
# Bounding-volume tree: axis-aligned boxes, median split along the longest axis of the centroids, leaves of up to
# four elements. The build is deterministic (a stable sort; equal centroids keep the element order).
# -------------------------------------------------------------------------
struct _BVH{D, T}
    lo::Vector{SVector{D, T}}
    hi::Vector{SVector{D, T}}
    left::Vector{Int32}       # > 0: the left child (the right one is left + 1); <= 0: a leaf of order[-left .+ (0:count-1)]
    count::Vector{Int32}
    order::Vector{Int32}
end
function _BVH(plo::Vector{SVector{D, T}}, phi::Vector{SVector{D, T}}; leaf::Int = 4) where {D, T}
    n = length(plo)
    cen = [(plo[i] + phi[i]) / 2 for i in 1:n]
    order = Int32.(1:n)
    lo, hi, left, count = [zero(SVector{D, T})], [zero(SVector{D, T})], Int32[0], Int32[0]
    stack = [(1, 1, n)]
    while !isempty(stack)
        node, a, b = pop!(stack)
        l, h = plo[order[a]], phi[order[a]]
        cl, ch = cen[order[a]], cen[order[a]]
        for k in (a + 1):b
            l, h = min.(l, plo[order[k]]), max.(h, phi[order[k]])
            cl, ch = min.(cl, cen[order[k]]), max.(ch, cen[order[k]])
        end
        lo[node], hi[node] = l, h
        if b - a + 1 <= leaf
            left[node], count[node] = -Int32(a), Int32(b - a + 1)
            continue
        end
        ax = argmax(ch - cl)
        sort!(view(order, a:b); by = i -> cen[i][ax], alg = MergeSort)
        m = (a + b) >> 1
        c = length(lo) + 1
        append!(lo, (zero(SVector{D, T}), zero(SVector{D, T}))); append!(hi, (zero(SVector{D, T}), zero(SVector{D, T})))
        append!(left, (Int32(0), Int32(0))); append!(count, (Int32(0), Int32(0)))
        left[node] = Int32(c)
        push!(stack, (c, a, m), (c + 1, m + 1, b))
    end
    return _BVH{D, T}(lo, hi, left, count, order)
end
@inline _aabb_dist2(lo, hi, x::SVector{D, T}) where {D, T} = sum(abs2, max.(lo - x, x - hi, zero(T)))
@inline _box_dist2(b::_BVH, node, x) = _aabb_dist2(b.lo[node], b.hi[node], x)

# The closest point on the mesh: (d², element, point, feature, barycentric coordinates). Elements at the same distance
# (within round-off, see `_distance_tie`) go to the lowest tag, then the lowest element index, so that a tie is
# decided by the mesh and not by the order of the tree. Candidates must agree on the side of the nearest one.
# `closest(element, x) -> (p, feature, bary)`.
@inline function _closest_query(m, x::SVector{D, T}, closest::F) where {D, T, F}
    result, best, inside, retry = _closest_candidates(m, x, closest, T(Inf), false)
    return retry ? first(_closest_candidates(m, x, closest, best, inside)) : result
end

@inline function _closest_candidates(m, x::SVector{D, T}, closest::F, exact_min::T, best_inside::Bool) where {D, T, F}
    locked = isfinite(exact_min)
    best = exact_min
    exact_element = Int32(0)
    retry = false
    b = m.bvh
    chosen, be, bp, bfeat = T(Inf), Int32(0), x, 0
    bbary = zero(SVector{D, T})
    chose_inside = false
    scale = maximum(abs, x)
    bound = _tie_bound(best, scale)
    stack = MVector{96, Int32}(undef)
    sp = 1
    stack[1] = Int32(1)
    @inbounds while sp > 0
        node = stack[sp]
        sp -= 1
        _box_dist2(b, node, x) > bound && continue
        l = b.left[node]
        if l <= 0
            for k in (-l):(-l + b.count[node] - 1)
                e = b.order[k]
                p, feat, bary = closest(m, e, x)
                dx = x - p
                d2 = sum(abs2, dx)
                d2 > bound && continue
                nearest = !locked && (d2 < best || (d2 == best &&
                          (iszero(exact_element) || (m.tags[e], e) < (m.tags[exact_element], exact_element))))
                nearest || _sq_tie(d2, best, scale) || continue
                inside = _negative_side(m, e, feat, dx)
                if nearest
                    # If the tie interval moves past the chosen face but still includes the
                    # old minimum, there may be an earlier candidate to reconsider.
                    retry |= _sq_tie(best, d2, scale) && (!_sq_tie(chosen, d2, scale) || chose_inside != inside)
                    best, best_inside, exact_element = d2, inside, e
                    bound = _tie_bound(best, scale)
                end
                # Near-parallel faces of a thin section can be almost equidistant
                # while reporting opposite sides. The closest side determines membership.
                inside == best_inside || continue
                if be == 0 || chose_inside != inside || !_sq_tie(chosen, best, scale) || (m.tags[e], e) < (m.tags[be], be)
                    chosen, be, bp, bfeat, bbary = d2, e, p, feat, bary
                    chose_inside = inside
                end
            end
        else
            sp + 2 <= length(stack) || error("closest point query: the tree is deeper than its stack")
            dl, dr = _box_dist2(b, l, x), _box_dist2(b, l + 1, x)
            # the nearer child last, so it is searched first
            if dl <= dr
                sp += 1; stack[sp] = l + Int32(1); sp += 1; stack[sp] = l
            else
                sp += 1; stack[sp] = l; sp += 1; stack[sp] = l + Int32(1)
            end
        end
    end
    return (chosen, be, bp, bfeat, bbary), best, best_inside, retry
end

@inline function _sq_tie(a::T, b::T, scale::T) where {T}
    a == b && return true
    (a > 0 && b > 0 && isfinite(a) && isfinite(b)) || return false
    return _distance_tie(sqrt(a), sqrt(b), scale)
end
@inline function _tie_bound(best::T, scale::T) where {T}
    (iszero(best) || !isfinite(best)) && return best
    d = sqrt(best)
    return (d + 16eps(T) * max(d, scale))^2
end

# -------------------------------------------------------------------------
# Closest point on a triangle (Ericson, Real-Time Collision Detection, 5.1.5) with the feature it lies on:
# 0 the face, 1..3 the vertex a/b/c, 4 the edge ab, 5 bc, 6 ca; and the barycentric coordinates
# -------------------------------------------------------------------------
@inline function _closest_on_triangle(p::SVector{3, T}, a::SVector{3, T}, b::SVector{3, T}, c::SVector{3, T}) where {T}
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    (d1 <= 0 && d2 <= 0) && return a, 1, SVector{3, T}(1, 0, 0)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    (d3 >= 0 && d4 <= d3) && return b, 2, SVector{3, T}(0, 1, 0)
    # Express the edge predicates as oriented areas. Differences of Gram products can
    # cancel when two edges are nearly parallel, even though their cross product is resolved.
    plane = cross(ab, ac)
    vc = dot(cross(ab, ap), plane)
    if vc <= 0 && d1 >= 0 && d3 <= 0
        v = d1 / (d1 - d3)
        return a + v * ab, 4, SVector{3, T}(1 - v, v, 0)
    end
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    (d6 >= 0 && d5 <= d6) && return c, 3, SVector{3, T}(0, 0, 1)
    vb = dot(cross(ap, ac), plane)
    if vb <= 0 && d2 >= 0 && d6 <= 0
        w = d2 / (d2 - d6)
        return a + w * ac, 6, SVector{3, T}(1 - w, 0, w)
    end
    va = dot(cross(c - b, bp), plane)
    if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), 5, SVector{3, T}(0, 1 - w, w)
    end
    den = inv(sum(abs2, plane))
    v, w = vb * den, vc * den
    return a + ab * v + ac * w, 0, SVector{3, T}(1 - v - w, v, w)
end

# Decode each record independently so a malformed row can be reported together with other defects.
_records(e::AbstractVector, width) = e
_records(e::AbstractMatrix, width) = size(e, 1) == width ? eachcol(e) : nothing
_records(e, width) = nothing

function _mesh_points(::Type{T}, ::Val{D}, input, defects, name) where {T, D}
    records = _records(input, D)
    if records === nothing
        push!(defects.lines, "$name: a $D × n matrix or a vector of points is required")
        return SVector{D, T}[]
    end
    points = map(records) do p
        if p isa Union{Tuple, AbstractVector} && length(p) == D && all(c -> c isa Real, p)
            return SVector{D, T}(p)
        end
        return SVector{D, T}(ntuple(_ -> T(NaN), Val(D)))
    end
    _defect!(defects, "invalid or non-finite $name", [(i,) for (i, p) in enumerate(points) if !all(isfinite, p)])
    return points
end

@inline _mesh_index(i, lo, hi) = i isa Integer && lo <= i <= hi ? Int32(i) : Int32(0)
function _mesh_elements(::Val{K}, input, nv, defects, name) where {K}
    records = _records(input, K)
    if records === nothing
        push!(defects.lines, "$name: a $K × n integer matrix or a vector of index tuples is required")
        return NTuple{K, Int32}[]
    end
    elements = map(records) do e
        if e isa Union{Tuple, AbstractVector} && length(e) == K
            return ntuple(k -> _mesh_index(e[k], 1, min(nv, typemax(Int32))), Val(K))
        end
        return ntuple(_ -> Int32(0), Val(K))
    end
    _defect!(defects, "$name with invalid vertex indices (expected integers in 1:$nv)",
             [(i,) for (i, e) in enumerate(elements) if any(iszero, e)])
    return elements
end

function _mesh_tags(tags, n, defects, name)
    tags === nothing && return ones(Int32, n)
    if !(tags isa AbstractVector || tags isa Tuple) || length(tags) != n
        push!(defects.lines, "tags: one per element required ($n)")
        return ones(Int32, n)
    end
    result = Int32[_mesh_index(t, 1, typemax(Int32)) for t in tags]
    _defect!(defects, "$name with an invalid tag (non-integer, overflowing or tag below 1)",
             [(i,) for i in eachindex(result) if iszero(result[i])])
    return result
end

function _mesh_normals(::Type{T}, dim, input, nv, defects) where {T}
    input === nothing && return nothing
    normals = _mesh_points(T, dim, input, defects, "CAD normals")
    length(normals) == nv || push!(defects.lines, "normals: one per vertex required ($nv)")
    _defect!(defects, "zero CAD normal(s)", [(i,) for (i, n) in enumerate(normals) if iszero(n)])
    return map(normals) do n
        all(isfinite, n) && !iszero(n) ? _unit(n / maximum(abs, n)) : n
    end
end

_cad_curvature(::Type{T}, k, ::Val{2}) where {T} = k isa Real ? T(k) : T(NaN)
function _cad_curvature(::Type{T}, k, ::Val{3}) where {T}
    k isa AbstractMatrix && size(k) == (3, 3) && all(x -> x isa Real, k) && return SMatrix{3, 3, T, 9}(k)
    return SMatrix{3, 3, T, 9}(ntuple(_ -> T(NaN), Val(9)))
end
_finite_curvature(k::Number) = isfinite(k)
_finite_curvature(k::AbstractMatrix) = all(isfinite, k)
_symmetric_curvature(k::Number) = true
_symmetric_curvature(k::AbstractMatrix) = issymmetric(k)
function _mesh_curvatures(::Type{T}, dim, input, nv, defects) where {T}
    input === nothing && return nothing
    if !(input isa AbstractVector || input isa Tuple)
        push!(defects.lines, "curvatures: one per vertex required ($nv)")
        return nothing
    end
    length(input) == nv || push!(defects.lines, "curvatures: one per vertex required ($nv)")
    curv = [_cad_curvature(T, k, dim) for k in input]
    _defect!(defects, "invalid or non-finite CAD curvature(s)", [(i,) for (i, k) in enumerate(curv) if !_finite_curvature(k)])
    _defect!(defects, "non-symmetric CAD curvature matrix/matrices",
             [(i,) for (i, k) in enumerate(curv) if _finite_curvature(k) && !_symmetric_curvature(k)])
    return curv
end

# Find the connected components using edge adjacency (3-D) or consecutive segments (2-D).
function _mesh_components(adjacent, n)
    components = Vector{Int}[]
    seen = falses(n)
    for i in 1:n
        seen[i] && continue
        component = [i]
        seen[i] = true
        k = 1
        while k <= length(component)
            for j in adjacent(component[k])
                seen[j] && continue
                push!(component, j)
                seen[j] = true
            end
            k += 1
        end
        push!(components, component)
    end
    return components
end

function _check_mesh_moments(::Type{T}, measure, center, second, name) where {T}
    isfinite(T(measure)) && T(measure) > 0 && all(x -> isfinite(T(x)), center) && all(x -> isfinite(T(x)), second) && return
    throw(MeshDefectError(name, ["enclosed measure or moments are outside the representable range"]))
end

@inline function _root!(parent, i)
    while parent[i] != i
        parent[i] = parent[parent[i]]
        i = parent[i]
    end
    return i
end

@inline _mesh_delta(p, x) = Float64.(p) - Float64.(x)
@inline _enclosed_measure(a, b) = (a[1] * b[2] - a[2] * b[1]) / 2
@inline _enclosed_measure(a, b, c) = dot(a, cross(b, c)) / 6
@inline _winding_angle(a, b) = atan(a[1] * b[2] - a[2] * b[1], dot(a, b))
@inline function _winding_angle(a, b, c)
    a, b, c = normalize(a), normalize(b), normalize(c)
    return 2atan(dot(a, cross(b, c)), 1 + dot(a, b) + dot(b, c) + dot(c, a))
end

# For disjoint, non-touching boundaries, a vertex of one component is a witness for its
# entire component relative to another. Unsigned winding counts containing shells even if
# one has reversed orientation. Only bounding boxes containing the witness need a winding sum.
function _component_orientation!(defects, V::Vector{SVector{D, T}}, elements, components) where {D, T}
    starts = [V[first(elements[first(comp)])] for comp in components]
    bounds = map(components) do comp
        lo = hi = V[first(elements[first(comp)])]
        for i in comp, v in elements[i]
            lo, hi = min.(lo, V[v]), max.(hi, V[v])
        end
        return lo, hi
    end
    reversed = SVector{D, T}[]
    zero_measure = SVector{D, T}[]
    for (i, comp) in enumerate(components)
        x = starts[i]
        measure = sum(k -> _enclosed_measure(map(v -> _mesh_delta(V[v], x), elements[k])...), comp)
        depth = 0
        for (j, other) in enumerate(components)
            lo, hi = bounds[j]
            i != j && all(lo .<= x .<= hi) || continue
            winding = sum(k -> _winding_angle(map(v -> _mesh_delta(V[v], x), elements[k])...), other)
            depth += abs(winding) > (D - 1) * π
        end
        if !isfinite(measure) || iszero(measure)
            push!(zero_measure, x)
        elseif (measure < 0) != isodd(depth)
            push!(reversed, x)
        end
    end
    _defect!(defects, "component(s) with zero or non-finite enclosed measure", zero_measure)
    _defect!(defects, "component(s) oriented inwards at even nesting depth or outwards at odd nesting depth", reversed)
    return defects
end

# =========================================================================
# 3-D: TriangleSurface
# =========================================================================
"""
    TriangleSurface(vertices, triangles; tags = nothing, normals = nothing, curvatures = nothing,
                    crease_angle = 30, smooth_normals = true)

The solid bounded by a closed triangle mesh (3-D): `vertices` as a `3 × nv` matrix or a vector of points, `triangles`
as a `3 × nt` integer matrix or a vector of index triples (counter-clockwise seen from outside: the normal
`(b - a) × (c - a)` points out of the solid), `tags` one positive integer per triangle (the CAD face or patch; default
all `1`). Float32 or Float64, from the element type of `vertices` (or `TriangleSurface{T}(…)`).

Each edge must have two incident triangles, one in each direction, and each used vertex must have a connected
link. Disconnected solids point outward and cavity shells point into the cavity. Vertex coordinates and optional
CAD data must be finite, tags positive, CAD normals nonzero and CAD curvature matrices symmetric. Duplicate and
poorly conditioned triangles are rejected. The length of the edge cross product must exceed
`sqrt(32eps(T))` times the squared length of the longest edge. Its squared norm must be finite and at least
`floatmin(T)`. [`MeshDefectError`](@ref) reports defects.
Supply boundaries without self-intersections or component contact. The constructor checks connectivity and
nesting orientation and assumes the surfaces do not intersect.

- **Distance.** Closest-point distance to the mesh up to floating-point rounding, with sign from the
  angle-weighted pseudonormal of the closest feature. Distances within round-off of zero can be sensitive to
  the query coordinates.
- **Normals.** [`boundary_normal`](@ref) is the gradient of the distance (towards the closest point; the facet normal in
  front of a face). [`boundary_face_normal`](@ref), the normal a ghost is reflected in, is on a smooth patch the
  interpolated corner normal (`smooth_normals = true`). The angle-weighted corner normal is shared by the connected
  fan at each vertex across smooth edges. A supplied CAD normal replaces it if it is within the crease angle of
  every facet in the fan. With `smooth_normals = false` the face normal is the selected facet normal.
- **Feature edges** are the edges between triangles of different tags or whose normals differ by more than
  `crease_angle` degrees. Behind a feature edge or vertex (and on the plane bisecting it) the triangle the point is
  farthest outside of among those meeting there (the largest `(x - p) ⋅ n` with `p` the closest point) names the tag
  and the face normal; ties go to the lowest tag, as for [`Cuboid`](@ref). Triangles at the same distance tie to the
  lowest tag as well.
- **Curvature** ([`boundary_hessian`](@ref)): `curvatures`, one symmetric `3 × 3` matrix per vertex (the Hessian of the
  signed distance, `(I - n n') / r` on a sphere of radius `r` around a solid ball; from CAD principal curvatures
  `κ₁ d₁ d₁' + κ₂ d₂ d₂'`), interpolated over the triangle; else one shape operator per triangle fitted to its corner
  normals (Rusinkiewicz 2004), also with `smooth_normals = false` (which only turns the interpolated normals off: a
  slip wall without the curvature term is wrong at first order however fine the facets).
- **Volume, centroid, inertia** are exact for the polyhedron: [`shape_volume`](@ref) and [`free_body`](@ref) use them.

Converted input is available in the fields `vertices`, `triangles`, `tags`, `normals`, `curvatures`,
`crease_angle` and `smooth_normals`. Treat the arrays as read-only after construction.
"""
struct TriangleSurface{T} <: AbstractShape{3, T}
    vertices::Vector{SVector{3, T}}
    triangles::Vector{NTuple{3, Int32}}
    tags::Vector{Int32}
    normals::Union{Nothing, Vector{SVector{3, T}}}
    curvatures::Union{Nothing, Vector{SMatrix{3, 3, T, 9}}}
    crease_angle::Float64
    smooth_normals::Bool
    # derived
    fnormal::Vector{SVector{3, T}}               # unit facet normals
    vpseudo::Vector{SVector{3, T}}               # angle-weighted vertex pseudonormals
    eadj::Vector{NTuple{3, Int32}}               # the triangle across the edges ab, bc, ca
    esharp::Vector{NTuple{3, Bool}}              # feature edges
    vsharp::Vector{Bool}                         # vertices on a feature edge
    vstart::Vector{Int32}                        # triangles around vertex v: vlist[vstart[v]:vstart[v+1]-1]
    vlist::Vector{Int32}
    cnormal::Vector{NTuple{3, SVector{3, T}}}    # corner normals within the patch
    fcurv::Vector{SMatrix{3, 3, T, 9}}           # shape operator per triangle (from the corner normals)
    bvh::_BVH{3, T}
    interior_radius2::T                         # squared clearance of a conservative ball about the centroid
    volume::T
    centroid::SVector{3, T}
    second::SMatrix{3, 3, T, 9}                  # ∫ (x - c)(x - c)' dV
end

_mesh_float(::Type{T}) where {T} = isconcretetype(T) && T <: Real ? float(T) : Float64
_mesh_float(v::AbstractMatrix) = _mesh_float(eltype(v))
_mesh_float(v::AbstractVector) = _mesh_float(eltype(eltype(v)))
TriangleSurface(vertices::Union{AbstractMatrix, AbstractVector}, triangles; kwargs...) =
    TriangleSurface{_mesh_float(vertices)}(vertices, triangles; kwargs...)

function TriangleSurface{T}(vertices, triangles; tags = nothing, normals = nothing, curvatures = nothing,
                            crease_angle::Real = 30, smooth_normals::Bool = true) where {T}
    defects = _Defects()
    V = _mesh_points(T, Val(3), vertices, defects, "vertices")
    F = _mesh_elements(Val(3), triangles, length(V), defects, "triangle(s)")
    nv, nf = length(V), length(F)
    nv >= 4 && nf >= 4 || push!(defects.lines, "a closed surface needs at least four vertices and four triangles")
    tg = _mesh_tags(tags, nf, defects, "triangle(s)")
    Nc = _mesh_normals(T, Val(3), normals, nv, defects)
    Hc = _mesh_curvatures(T, Val(3), curvatures, nv, defects)
    isfinite(crease_angle) && 0 <= crease_angle <= 180 || push!(defects.lines, "crease_angle must be between 0 and 180 degrees")

    directed = Dict{Tuple{Int32, Int32}, Tuple{Int32, Int}}()
    # The first use of an undirected edge, its incidence count, and vertex links.
    undirected = Dict{Tuple{Int32, Int32}, Tuple{Int, Int}}()
    faces = Set{NTuple{3, Int32}}()
    links = collect(1:3nf)
    degenerate, duplicates = SVector{3, T}[], SVector{3, T}[]
    for (f, t) in enumerate(F)
        any(iszero, t) && continue
        i, j, k = t
        a, b, c = V[i], V[j], V[k]
        center = a / 3 + b / 3 + c / 3
        ab, ac, bc = b - a, c - a, c - b
        scale2 = max(sum(abs2, ab), sum(abs2, ac), sum(abs2, bc))
        area_squared = sum(abs2, cross(ab, ac))
        conditioned = isfinite(area_squared) && area_squared >= floatmin(T) && sqrt(area_squared) > sqrt(32eps(T)) * scale2
        if (i == j || j == k || k == i) || (all(isfinite, center) && !conditioned)
            push!(degenerate, center)
        end
        key = Tuple(sort(SVector(t)))
        key in faces && push!(duplicates, center)
        push!(faces, key)
        for e in 1:3
            u, v = t[e], t[mod1(e + 1, 3)]
            u == v && continue
            first_face, count = get(directed, (u, v), (Int32(f), 0))
            directed[(u, v)] = (first_face, count + 1)
            edge = minmax(u, v)
            g, incidence = get(undirected, edge, (f, 0))
            undirected[edge] = (g, incidence + 1)
            if g != f
                for vertex in (u, v)
                    aroot = _root!(links, 3(f - 1) + findfirst(==(vertex), t))
                    broot = _root!(links, 3(g - 1) + findfirst(==(vertex), F[g]))
                    links[aroot] = broot
                end
            end
        end
    end
    first_link, disconnected = zeros(Int, nv), falses(nv)
    for (f, t) in enumerate(F)
        (any(iszero, t) || t[1] == t[2] || t[2] == t[3] || t[1] == t[3]) && continue
        for c in 1:3
            v = t[c]
            root = _root!(links, 3(f - 1) + c)
            if iszero(first_link[v])
                first_link[v] = root
            elseif root != first_link[v]
                disconnected[v] = true
            end
        end
    end
    mid(e) = V[e[1]] / 2 + V[e[2]] / 2
    open_edges = sort!([mid(e) for (e, (_, count)) in undirected if count == 1])
    nonmanifold = sort!([mid(e) for (e, (_, count)) in undirected if count > 2])
    wrong_direction = sort!([mid(e) for (e, (_, count)) in undirected if count >= 2 &&
                             max(get(directed, e, (0, 0))[2], get(directed, reverse(e), (0, 0))[2]) > 1])
    _defect!(defects, "degenerate or ill-conditioned triangle(s)", degenerate)
    _defect!(defects, "duplicate triangle(s)", duplicates)
    _defect!(defects, "open edge(s) (a hole: one triangle)", open_edges)
    _defect!(defects, "non-manifold edge(s) (more than two triangles)", nonmanifold)
    _defect!(defects, "edge(s) used twice in the same direction (inconsistent orientation)", wrong_direction)
    _defect!(defects, "non-manifold vertex/vertices (disconnected vertex link)", V[disconnected])
    # Winding and signed measure need valid closed components, independent of optional CAD data.
    closed = isempty(open_edges) && isempty(nonmanifold) && isempty(wrong_direction) && !any(disconnected) &&
             isempty(degenerate) && isempty(duplicates) && all(t -> all(!iszero, t), F) && all(v -> all(isfinite, v), V)
    if closed
        eadj = [ntuple(e -> (t = F[f]; directed[(t[mod1(e + 1, 3)], t[e])][1]), Val(3)) for f in 1:nf]
        components = _mesh_components(f -> eadj[f], nf)
        _component_orientation!(defects, V, F, components)
    end
    isempty(defects.lines) || throw(MeshDefectError("triangle surface", defects.lines))
    # (volume, centroid and second moments about the centre of the box: exact for the polyhedron)
    x0 = reduce((a, b) -> min.(a, b), V) / 2 + reduce((a, b) -> max.(a, b), V) / 2
    vol, first_m, second = 0.0, zeros(3), zeros(3, 3)
    for (i, j, k) in F
        a, b, c = _mesh_delta(V[i], x0), _mesh_delta(V[j], x0), _mesh_delta(V[k], x0)
        det6 = dot(a, cross(b, c))
        vol += det6 / 6
        s = a + b + c
        first_m .+= det6 / 24 .* s
        second .+= det6 / 120 .* (a * a' + b * b' + c * c' + s * s')
    end
    cm = first_m / vol
    S  = second - vol * cm * cm'
    _check_mesh_moments(T, vol, cm, S, "triangle surface")

    # --- normals, pseudonormals, adjacency, feature edges
    fn = [_unit(cross(V[j] - V[i], V[k] - V[i])) for (i, j, k) in F]
    corner_angle(f, c) = (t = F[f]; p = V[t[c]]; u = V[t[mod1(c + 1, 3)]] - p; w = V[t[mod1(c + 2, 3)]] - p;
                          atan(norm(cross(u, w)), dot(u, w)))
    vps = zeros(SVector{3, T}, nv)
    for f in 1:nf, c in 1:3
        vps[F[f][c]] += corner_angle(f, c) * fn[f]
    end
    cosc = cosd(crease_angle)
    esharp = [ntuple(e -> (g = eadj[f][e]; tg[g] != tg[f] || dot(fn[g], fn[f]) < cosc), Val(3)) for f in 1:nf]
    vsharp = falses(nv)
    for f in 1:nf, e in 1:3
        esharp[f][e] && (vsharp[F[f][e]] = true; vsharp[F[f][mod1(e + 1, 3)]] = true)
    end
    deg = zeros(Int32, nv)
    for t in F, v in t
        deg[v] += 1
    end
    vstart = Int32[1; 1 .+ cumsum(deg)]
    vlist, fill_at = zeros(Int32, nf * 3), copy(vstart[1:nv])
    for (f, t) in enumerate(F), v in t
        vlist[fill_at[v]] = f
        fill_at[v] += 1
    end
    # Corner normals are shared by all triangles connected through the smooth edges at a vertex.
    # A CAD normal is used for the entire fan only when it agrees with every facet in it.
    cn = _triangle_fan_normals(F, fn, eadj, esharp, Nc, cosc, corner_angle)
    # shape operator per triangle fitted to the corner normals: dn = S dx along the three edges (least squares in a
    # tangent basis; Rusinkiewicz 2004)
    fc = map(1:nf) do f
        i, j, k = F[f]
        u = _unit(V[j] - V[i]); w = cross(fn[f], u)
        es = (V[j] - V[i], V[k] - V[j], V[i] - V[k])
        dn = (cn[f][2] - cn[f][1], cn[f][3] - cn[f][2], cn[f][1] - cn[f][3])
        A = zeros(MMatrix{6, 3, T, 18})
        r = zeros(MVector{6, T})
        for e in 1:3
            eu, ew = dot(es[e], u), dot(es[e], w)
            A[2e - 1, 1] = eu; A[2e - 1, 2] = ew; r[2e - 1] = dot(dn[e], u)
            A[2e, 2] = eu;     A[2e, 3] = ew;     r[2e] = dot(dn[e], w)
        end
        Q, R = qr(SMatrix(A))
        s = UpperTriangular(R) \ (Q' * SVector(r))
        SMatrix{3, 3, T, 9}(s[1] * (u * u') + s[2] * (u * w' + w * u') + s[3] * (w * w'))
    end
    all(H -> all(isfinite, H), fc) ||
        throw(MeshDefectError("triangle surface", ["fitted curvature is outside the representable range"]))
    face_lo = [min.(V[i], V[j], V[k]) for (i, j, k) in F]
    face_hi = [max.(V[i], V[j], V[k]) for (i, j, k) in F]
    bvh = _BVH(face_lo, face_hi)
    centroid = x0 + SVector{3, T}(cm)
    moments = (T(vol), centroid, SMatrix{3, 3, T, 9}(S))
    args = (V, F, tg, Nc, Hc, Float64(crease_angle), smooth_normals, fn, vps, eadj, esharp, vsharp, vstart, vlist, cn, fc, bvh)
    mesh = TriangleSurface{T}(args..., zero(T), moments...)
    # Each facet lies in its box, giving a lower bound on the clearance. Allow for
    # round-off in the box distance and confirm that the centroid lies in the solid.
    scale = max(maximum(abs, bvh.lo[1]), maximum(abs, bvh.hi[1]))
    clearance = sqrt(minimum(i -> _aabb_dist2(face_lo[i], face_hi[i], centroid), 1:nf))
    radius = max(zero(T), clearance - 32eps(T) * scale)
    radius2 = radius > 0 && signed_distance(mesh, centroid) < 0 ? radius^2 : zero(T)
    return TriangleSurface{T}(args..., radius2, moments...)
end

function _triangle_fan_normals(F, fn::Vector{SVector{3, T}}, eadj, esharp, Nc, cosc, corner_angle) where {T}
    cn = Matrix{SVector{3, T}}(undef, 3, length(F))
    seen = falses(size(cn))
    fan = Tuple{Int, Int}[]
    for f in eachindex(F), c in 1:3
        seen[c, f] && continue
        v = F[f][c]
        empty!(fan)
        push!(fan, (f, c))
        seen[c, f] = true
        avg = zero(SVector{3, T})
        use_cad = Nc !== nothing
        k = 1
        while k <= length(fan)
            g, cg = fan[k]
            avg += corner_angle(g, cg) * fn[g]
            use_cad = use_cad && dot(Nc[v], fn[g]) >= cosc
            for edge in (cg, mod1(cg - 1, 3))
                esharp[g][edge] && continue
                h = eadj[g][edge]
                ch = findfirst(==(v), F[h])
                seen[ch, h] && continue
                seen[ch, h] = true
                push!(fan, (h, ch))
            end
            k += 1
        end
        n = use_cad ? Nc[v] : iszero(avg) ? fn[f] : _unit(avg)
        for (g, cg) in fan
            cn[cg, g] = n
        end
    end
    return [ntuple(c -> cn[c, f], Val(3)) for f in eachindex(F)]
end

@inline function _tri_closest(m::TriangleSurface{T}, f, x::SVector{3, T}) where {T}
    i, j, k = m.triangles[f]
    a = m.vertices[i]
    p, feat, bary = _closest_on_triangle(x, a, m.vertices[j], m.vertices[k])
    # in front of the face the point is x minus its distance to the plane along the facet normal (exactly x on an
    # axis-aligned face: a lattice point on a wall has distance 0, as on a `Cuboid`, and is interior)
    if feat == 0
        n = m.fnormal[f]
        dx = x - a
        offset = dot(dx, n)
        if abs(offset) <= 8eps(T) * maximum(abs, dx)
            # Near the plane, keep its original coefficients through the dot product.
            plane = cross(m.vertices[j] - a, m.vertices[k] - a)
            offset = dot(dx, plane) / norm(plane)
        end
        return x - offset * n, feat, bary
    end
    return p, feat, bary
end
@inline function _pseudonormal(m::TriangleSurface, f, feat)
    feat == 0 && return m.fnormal[f]
    feat <= 3 && return m.vpseudo[m.triangles[f][feat]]
    return m.fnormal[f] + m.fnormal[m.eadj[f][feat - 3]]
end

@inline _negative_side(m, e, feat, dx) = dot(dx, _pseudonormal(m, e, feat)) < 0

# (φ, n, tag, n_face, triangle, bary): the probe, and the triangle and barycentric coordinates the face normal and the
# curvature are taken from
function _surface_probe(m::TriangleSurface{T}, x::SVector{3, T}) where {T}
    d2, f, p, feat, bary = _closest_query(m, x, _tri_closest)
    d  = sqrt(d2)
    dx = x - p
    s  = _negative_side(m, f, feat, dx) ? -one(T) : one(T)
    tol = 64 * eps(T) * max(one(T), maximum(abs, x))
    n  = d > tol ? s * dx / d : _unit(_pseudonormal(m, f, feat))
    # at a feature edge or vertex the triangle that x is farthest outside of (or, inside, nearest to), lowest tag on ties
    sharp = feat >= 4 ? m.esharp[f][feat - 3] : feat >= 1 ? m.vsharp[m.triangles[f][feat]] : false
    if sharp
        source = m.triangles[f]
        scale = max(d, maximum(abs, x))
        if feat >= 4
            g = m.eadj[f][feat - 3]
            v, w = dot(dx, m.fnormal[g]), dot(dx, m.fnormal[f])
            if _distance_tie(v, w, scale) ? (m.tags[g], g) < (m.tags[f], f) : v > w
                f = g
            end
        else
            vtx = m.triangles[f][feat]
            faces = @view m.vlist[m.vstart[vtx]:(m.vstart[vtx + 1] - 1)]
            best = maximum(g -> dot(dx, m.fnormal[g]), faces)
            f = minimum(g -> _distance_tie(dot(dx, m.fnormal[g]), best, scale) ? (m.tags[g], g) :
                             (typemax(Int32), typemax(Int32)), faces)[2]
        end
        # Reindex the original feature weights when another incident triangle wins.
        # Its vertex or edge is the same geometric feature; the opposite vertex has weight zero.
        selected = m.triangles[f]
        weights = bary
        bary = SVector{3, T}(ntuple(Val(3)) do i
            j = findfirst(==(selected[i]), source)
            return j === nothing ? zero(T) : weights[j]
        end)
        nf = m.fnormal[f]
    else
        nf = m.smooth_normals ? _interp_normal(m, f, bary) : m.fnormal[f]
    end
    return s * d, n, Int(m.tags[f]), nf, f, bary
end
@inline function _interp_normal(m::TriangleSurface{T}, f, bary) where {T}
    c = m.cnormal[f]
    return _unit(bary[1] * c[1] + bary[2] * c[2] + bary[3] * c[3])
end

signed_distance(m::TriangleSurface{T}, x::SVector{3, T}) where {T} = (r = _surface_probe(m, x); r[1])
function boundary_probe(m::TriangleSurface{T}, x::SVector{3, T}) where {T}
    φ, n, tag, nf, _, _ = _surface_probe(m, x)
    return (φ, n, tag, nothing, nf)
end
boundary_normal(m::TriangleSurface{T}, x::SVector{3, T}) where {T} = _surface_probe(m, x)[2]
boundary_tag(m::TriangleSurface{T}, x::SVector{3, T}) where {T} = _surface_probe(m, x)[3]
boundary_face_normal(m::TriangleSurface{T}, x::SVector{3, T}) where {T} = _surface_probe(m, x)[4]
function boundary_hessian(m::TriangleSurface{T}, x::SVector{3, T}) where {T}
    _, _, _, _, f, bary = _surface_probe(m, x)
    return _surface_hessian(m, f, bary)
end
_face_hessian(m::TriangleSurface, x, p) = boundary_hessian(m, x)
function _surface_hessian(m::TriangleSurface, f, bary)
    m.curvatures === nothing && return m.fcurv[f]
    i, j, k = m.triangles[f]
    return bary[1] * m.curvatures[i] + bary[2] * m.curvatures[j] + bary[3] * m.curvatures[k]
end
bounding_box(m::TriangleSurface) = (m.bvh.lo[1], m.bvh.hi[1])
function _inside(m::TriangleSurface{T}, x::SVector{3, T}) where {T}
    lo, hi = bounding_box(m)
    all(lo .<= x .<= hi) || return false
    sum(abs2, x - m.centroid) < m.interior_radius2 && return true
    return signed_distance(m, x) <= zero(T)
end
shape_volume(m::TriangleSurface; kwargs...) = m.volume
_mass_moments(m::TriangleSurface, samples::Int) = (m.volume, m.centroid, m.second)

Base.show(io::IO, m::TriangleSurface{T}) where {T} =
    print(io, "TriangleSurface{$T}($(length(m.vertices)) vertices, $(length(m.triangles)) triangles, tags ",
          join(sort!(unique(m.tags)), ", "), ")")

# =========================================================================
# 2-D: PolylineShape
# =========================================================================
"""
    PolylineShape(vertices, segments; tags = nothing, normals = nothing, curvatures = nothing,
                  crease_angle = 30, smooth_normals = true)

The region bounded by closed polylines (2-D): `vertices` as a `2 × nv` matrix or a vector of points, `segments` as a
`2 × ns` integer matrix or a vector of index pairs `(a, b)`, oriented so that the outward normal is on the right of
`a → b` (outer loops counter-clockwise, holes clockwise), `tags` one positive integer per segment. Float32 or Float64.
The 2-D counterpart of [`TriangleSurface`](@ref), with the same checks (every vertex starts one segment and ends one,
nesting orientation, finite coordinates, distinct segments with squared lengths that are finite and at least
`floatmin(T)`, positive tags and finite CAD data) and the same rules. Distance is computed to floating-point precision and signed by the pseudonormal of the closest
feature. Feature vertices separate segments of different tags
or turning by more than `crease_angle` degrees, behind which the segment the point is farthest outside of names the tag
and the face normal (lowest tag on ties); on smooth stretches the face normal interpolates the vertex normals
(`normals`, one per vertex from the CAD, or the average of the two segment normals) and the curvature
([`boundary_hessian`](@ref), `κ t t'` with `κ > 0` where the region is convex: `1/r` on a polygonal disc) interpolates
per-vertex curvatures (`curvatures`, one number per vertex, or the turning angle of the polyline over the mean length of
the two segments; across a feature vertex the other end's). With `smooth_normals = false` the face normal is the
selected segment's normal and curvature is evaluated in its tangent basis. The area, centroid and second
moments are analytic for the polygon. Treat the stored input arrays as read-only.
"""
struct PolylineShape{T} <: AbstractShape{2, T}
    vertices::Vector{SVector{2, T}}
    segments::Vector{NTuple{2, Int32}}
    tags::Vector{Int32}
    normals::Union{Nothing, Vector{SVector{2, T}}}
    curvatures::Union{Nothing, Vector{T}}
    crease_angle::Float64
    smooth_normals::Bool
    # derived
    snormal::Vector{SVector{2, T}}               # unit segment normals
    vpseudo::Vector{SVector{2, T}}               # vertex pseudonormals (sum of the two segment normals)
    vin::Vector{Int32}                           # the segment ending at the vertex
    vout::Vector{Int32}                          # the segment starting at it
    vsharp::Vector{Bool}
    cnormal::Vector{NTuple{2, SVector{2, T}}}    # per segment: the normals at its ends within its smooth stretch
    ccurv::Vector{NTuple{2, T}}                  # per segment: the curvature at its ends
    bvh::_BVH{2, T}
    volume::T
    centroid::SVector{2, T}
    second::SMatrix{2, 2, T, 4}
end

PolylineShape(vertices::Union{AbstractMatrix, AbstractVector}, segments; kwargs...) =
    PolylineShape{_mesh_float(vertices)}(vertices, segments; kwargs...)

function PolylineShape{T}(vertices, segments; tags = nothing, normals = nothing, curvatures = nothing,
                          crease_angle::Real = 30, smooth_normals::Bool = true) where {T}
    defects = _Defects()
    V = _mesh_points(T, Val(2), vertices, defects, "vertices")
    S = _mesh_elements(Val(2), segments, length(V), defects, "segment(s)")
    nv, ns = length(V), length(S)
    ns >= 3 || push!(defects.lines, "a closed polyline needs at least three segments")
    tg = _mesh_tags(tags, ns, defects, "segment(s)")
    Nc = _mesh_normals(T, Val(2), normals, nv, defects)
    Kc = _mesh_curvatures(T, Val(2), curvatures, nv, defects)
    isfinite(crease_angle) && 0 <= crease_angle <= 180 || push!(defects.lines, "crease_angle must be between 0 and 180 degrees")

    nin, nout = zeros(Int, nv), zeros(Int, nv)
    vin, vout = zeros(Int32, nv), zeros(Int32, nv)
    degenerate, duplicates = SVector{2, T}[], SVector{2, T}[]
    edges = Set{Tuple{Int32, Int32}}()
    for (k, (a, b)) in enumerate(S)
        (iszero(a) || iszero(b)) && continue
        mid = V[a] / 2 + V[b] / 2
        d2 = sum(abs2, V[b] - V[a])
        (a == b || (all(isfinite, mid) && !(isfinite(d2) && d2 >= floatmin(T)))) && push!(degenerate, mid)
        e = minmax(a, b)
        e in edges && push!(duplicates, mid)
        push!(edges, e)
        nout[a] += 1; vout[a] = k
        nin[b] += 1; vin[b] = k
    end
    used = [nin[v] + nout[v] > 0 for v in 1:nv]
    open_ends = [V[v] for v in 1:nv if used[v] && (nin[v] == 0 || nout[v] == 0)]
    branching = [V[v] for v in 1:nv if nin[v] > 1 || nout[v] > 1]
    _defect!(defects, "degenerate segment(s) (repeated vertices or squared length outside the usable range)", degenerate)
    _defect!(defects, "duplicate segment(s)", duplicates)
    _defect!(defects, "open end(s) (a vertex that ends no segment or starts none)", open_ends)
    _defect!(defects, "branching vertex/vertices (more than one segment in or out)", branching)
    closed = isempty(open_ends) && isempty(branching) && isempty(degenerate) && isempty(duplicates) &&
             all(t -> all(!iszero, t), S) && all(v -> all(isfinite, v), V)
    if closed
        components = _mesh_components(s -> (vout[S[s][2]],), ns)
        _component_orientation!(defects, V, S, components)
    end
    isempty(defects.lines) || throw(MeshDefectError("polyline", defects.lines))
    x0 = reduce((a, b) -> min.(a, b), V) / 2 + reduce((a, b) -> max.(a, b), V) / 2
    area, first_m, second = 0.0, zeros(2), zeros(2, 2)
    for (i, j) in S
        a, b = _mesh_delta(V[i], x0), _mesh_delta(V[j], x0)
        cr = a[1] * b[2] - b[1] * a[2]
        area += cr / 2
        first_m .+= cr / 6 .* (a + b)
        second[1, 1] += cr / 12 * (a[1]^2 + a[1] * b[1] + b[1]^2)
        second[2, 2] += cr / 12 * (a[2]^2 + a[2] * b[2] + b[2]^2)
        xy = cr / 24 * (a[1] * b[2] + 2 * a[1] * a[2] + 2 * b[1] * b[2] + b[1] * a[2])
        second[1, 2] += xy; second[2, 1] += xy
    end
    cm = first_m / area
    S2 = second - area * cm * cm'
    _check_mesh_moments(T, area, cm, S2, "polyline")

    sn = [(d = V[j] - V[i]; _unit(SVector{2, T}(d[2], -d[1]))) for (i, j) in S]
    cosc = cosd(crease_angle)
    vps = [used[v] ? sn[vin[v]] + sn[vout[v]] : zero(SVector{2, T}) for v in 1:nv]
    vsharp = [used[v] && (tg[vin[v]] != tg[vout[v]] || dot(sn[vin[v]], sn[vout[v]]) < cosc) for v in 1:nv]
    # corner normals: the CAD's within the crease angle of the segment, else the vertex's on a smooth vertex, else the
    # segment's own; curvatures: the vertex's, or across a feature vertex the other end's
    cnormal = map(1:ns) do s
        ntuple(Val(2)) do c
            v = S[s][c]
            if vsharp[v]
                return Nc !== nothing && dot(Nc[v], sn[s]) >= cosc ? Nc[v] : sn[s]
            end
            return Nc !== nothing && min(dot(Nc[v], sn[vin[v]]), dot(Nc[v], sn[vout[v]])) >= cosc ? Nc[v] : _unit(vps[v])
        end
    end
    vcurv = map(1:nv) do v
        (used[v] && !vsharp[v]) || return zero(T)
        Kc !== nothing && return Kc[v]
        si, so = vin[v], vout[v]
        l = (norm(V[S[si][2]] - V[S[si][1]]) + norm(V[S[so][2]] - V[S[so][1]])) / 2
        t = _unit(V[S[so][2]] - V[S[si][1]])
        return dot(sn[so] - sn[si], t) / l
    end
    ccurv = map(1:ns) do s
        i, j = S[s]
        (vsharp[i] ? vcurv[j] : vcurv[i], vsharp[j] ? vcurv[i] : vcurv[j])
    end
    bvh = _BVH([min.(V[i], V[j]) for (i, j) in S], [max.(V[i], V[j]) for (i, j) in S])
    return PolylineShape{T}(V, S, tg, Nc, Kc, Float64(crease_angle), smooth_normals, sn, vps, vin, vout, vsharp,
                            cnormal, ccurv, bvh, T(area), x0 + SVector{2, T}(cm), SMatrix{2, 2, T, 4}(S2))
end

# Closest point on a segment: feature 0 the interior, 1 / 2 the end points; bary = (1 - t, t)
@inline function _seg_closest(m::PolylineShape{T}, s, x::SVector{2, T}) where {T}
    i, j = m.segments[s]
    a, b = m.vertices[i], m.vertices[j]
    d = b - a
    t = clamp(dot(x - a, d) / dot(d, d), zero(T), one(T))
    feat = t <= zero(T) ? 1 : t >= one(T) ? 2 : 0
    # (in front of the segment: x minus its distance to the line, exact on axis-aligned walls)
    p = feat == 1 ? a : feat == 2 ? b : x - dot(x - a, m.snormal[s]) * m.snormal[s]
    return p, feat, SVector{2, T}(1 - t, t)
end

@inline _pseudonormal(m::PolylineShape, s, feat) = feat == 0 ? m.snormal[s] : m.vpseudo[m.segments[s][feat]]

function _surface_probe(m::PolylineShape{T}, x::SVector{2, T}) where {T}
    d2, s, p, feat, bary = _closest_query(m, x, _seg_closest)
    d  = sqrt(d2)
    dx = x - p
    pn = _pseudonormal(m, s, feat)
    sg = _negative_side(m, s, feat, dx) ? -one(T) : one(T)
    tol = 64 * eps(T) * max(one(T), maximum(abs, x))
    n  = d > tol ? sg * dx / d : _unit(pn)
    v  = feat == 0 ? Int32(0) : m.segments[s][feat]
    if v != 0 && m.vsharp[v]
        # the segment x is farthest outside of (inside: nearest to) among the two at the vertex, lowest tag on ties
        a, b = m.vin[v], m.vout[v]
        va, vb = dot(dx, m.snormal[a]), dot(dx, m.snormal[b])
        s = _distance_tie(va, vb, max(d, maximum(abs, x))) ? (m.tags[a] <= m.tags[b] ? a : b) : (va > vb ? a : b)
        bary = m.segments[s][1] == v ? SVector{2, T}(1, 0) : SVector{2, T}(0, 1)
        nf = m.snormal[s]
    else
        c = m.cnormal[s]
        nf = m.smooth_normals ? _unit(bary[1] * c[1] + bary[2] * c[2]) : m.snormal[s]
    end
    return sg * d, n, Int(m.tags[s]), nf, s, bary
end

signed_distance(m::PolylineShape{T}, x::SVector{2, T}) where {T} = _surface_probe(m, x)[1]
function boundary_probe(m::PolylineShape{T}, x::SVector{2, T}) where {T}
    φ, n, tag, nf, _, _ = _surface_probe(m, x)
    return (φ, n, tag, nothing, nf)
end
boundary_normal(m::PolylineShape{T}, x::SVector{2, T}) where {T} = _surface_probe(m, x)[2]
boundary_tag(m::PolylineShape{T}, x::SVector{2, T}) where {T} = _surface_probe(m, x)[3]
boundary_face_normal(m::PolylineShape{T}, x::SVector{2, T}) where {T} = _surface_probe(m, x)[4]
function boundary_hessian(m::PolylineShape{T}, x::SVector{2, T}) where {T}
    _, _, _, nf, s, bary = _surface_probe(m, x)
    κ = bary[1] * m.ccurv[s][1] + bary[2] * m.ccurv[s][2]
    t = _tangent2(nf)
    return κ * (t * t')
end
_face_hessian(m::PolylineShape, x, p) = boundary_hessian(m, x)
bounding_box(m::PolylineShape) = (m.bvh.lo[1], m.bvh.hi[1])
shape_volume(m::PolylineShape; kwargs...) = m.volume
_mass_moments(m::PolylineShape, samples::Int) = (m.volume, m.centroid, m.second)

Base.show(io::IO, m::PolylineShape{T}) where {T} =
    print(io, "PolylineShape{$T}($(length(m.vertices)) vertices, $(length(m.segments)) segments, tags ",
          join(sort!(unique(m.tags)), ", "), ")")

# (a renumbered mesh keeps its moments)
_mass_moments(t::Tagged{D, T, <:Union{TriangleSurface, PolylineShape}}, samples::Int) where {D, T} = _mass_moments(t.shape, samples)
