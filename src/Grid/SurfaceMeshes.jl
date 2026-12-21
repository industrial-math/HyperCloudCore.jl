export PolylineShape, TriangleSurface, MeshDefectError

# =========================================================================
# SURFACE MESHES AS SHAPES: closed polylines (2-D) and closed triangle surfaces (3-D)
# =========================================================================
#
# A region bounded by a tagged surface mesh (from a CAD converter). The bounding-volume tree finds
# the closest feature. Its angle-weighted pseudonormal (Bærentzen & Aanæs 2005) gives the sign,
# with ray parity resolving disagreements between round-off-equal candidates.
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

# The local squared-distance tie is deliberately narrow for the sign test.
@inline _sq_tie(a::T, b::T) where {T} = a == b || (isfinite(a) && isfinite(b) && abs(a - b) <= 16eps(T) * min(a, b))

# Compare coordinates along the face normals, as Cuboid does on its local
# axes. Sum the signed products before taking the magnitude so a tangential
# coordinate cannot widen the tie, including on an oblique plane.
@inline _projection_scale(x, n) = abs(dot(x, n))

@inline function _tie_bound(best::T, scale::T) where {T}
    d = sqrt(best)
    return (d + 16eps(T) * max(d, scale))^2
end

# Geometry finds the minimum displacement and its sign without consulting tags.
# Exact ties across disconnected boundaries follow component input order, as in a CSG union.
# Within that component, round-off ties are tested in the participating face-plane coordinates.
# At a common projection, the most violated incident planes qualify, then the lowest tag wins.
# Separate near-equal wall projections on that component can also tie (as inside a Cuboid).
# A selected projection carries its own displacement, face and interpolation weights.
# Probes, grid projection, reflection and extrusion use this record for the selected wall.
@inline _same_projection(a, b, d::T) where {T} = sum(abs2, a - b) <= (16eps(T) * d)^2

@inline function _closest_query(m, x::SVector{D, T}, closest::F) where {D, T, F}
    # The L1 norm bounds any normal coordinate for BVH pruning.
    scale = sum(abs, x)
    exact, opposite, reselect, _, _ = _closest_candidates(m, x, closest, scale, nothing)
    best, e, dx, feat, bary = exact
    inside = _negative_side(m, e, feat, dx)
    if _sq_tie(best, opposite)
        inside = _ray_inside(m, x)
        reselect = true
    end
    d = sqrt(best)
    f, weights, sharp, offset, plane_scale = _feature_face(m, x, e, dx, feat, bary)
    selected = (f, weights, sharp, dx)
    separate = false
    if reselect
        priority = (offset, plane_scale)
        reference = (exact, m.component[e], inside, priority, selected)
        candidate, _, _, complete, separate = _closest_candidates(m, x, closest, scale, reference)
        if complete != priority
            # A coplanar seam can hide an incident plane. Lock the complete
            # priority before comparing faces when another element supplied it.
            reference = (exact, m.component[e], inside, complete, selected)
            candidate, _, _, _, separate = _closest_candidates(m, x, closest, scale, reference)
        end
        if candidate[1] != f || !_same_projection(dx, candidate[4], d)
            selected = candidate
        end
    end
    s = inside ? -one(T) : one(T)
    n = iszero(d) ? _unit(_pseudonormal(m, e, feat)) : s * dx / d
    f, weights, sharp, selected_dx = selected
    return s * d, n, f, weights, sharp, selected_dx, separate
end

function _closest_candidates(m, x::SVector{D, T}, closest::F, scale::T, reference::R) where {D, T, F, R}
    locked = reference !== nothing
    best = locked ? reference[1][1] : T(Inf)
    negative, positive = T(Inf), T(Inf)
    reselect = false
    separate = false
    b = m.bvh
    exact = (best, Int32(0), zero(x), 0, zero(x))
    geometry_key = (best, typemax(Int32), true, typemax(Int32))
    face_key = (typemax(Int32), T(Inf), true, typemax(Int32), typemax(Int32))
    priority = locked ? reference[4] : (zero(T), zero(T))
    selected = locked ? reference[5] : (Int32(0), zero(x), false, zero(x))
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
                same_element = locked && e == reference[1][2]
                # Reuse the first projection including its interpolation weights.
                dx, feat, bary = if same_element
                    _, _, displacement, feature, weights = reference[1]
                    displacement, feature, weights
                else
                    closest(m, e, x)
                end
                d2 = same_element ? best : sum(abs2, dx)
                d2 > bound && continue
                inside = _negative_side(m, e, feat, dx)
                if locked
                    anchor, component, side, (ref_offset, ref_scale), ref_face = reference
                    m.component[e] == component && inside == side || continue
                    if side && d2 == best
                        n = _face_normal(m, e)
                        priority = (ref_offset, max(priority[2], _projection_scale(x, n)))
                    elseif !side && _same_projection(dx, anchor[3], sqrt(best))
                        n = _face_normal(m, e)
                        priority = max(priority, (dot(dx, n), _projection_scale(x, n)))
                    end
                    f, weights, sharp = if same_element
                        ref_face
                    else
                        _feature_face(m, x, e, dx, feat, bary)
                    end
                    nf = _face_normal(m, f)
                    coord = max(_projection_scale(x, nf), ref_scale)
                    _distance_tie(sqrt(d2), sqrt(best), coord) || continue
                    if !side && ref_offset > zero(T)
                        _distance_tie(dot(dx, nf), ref_offset, coord) || continue
                    end
                    # A clamped point at a planar subdivision is redundant.
                    if !separate && !_same_projection(dx, anchor[3], sqrt(best))
                        na = _face_normal(m, ref_face[1])
                        plane_tol = 8eps(T) * max(coord, sqrt(best))
                        separate = !(_same_projection(nf, na, one(T)) && abs(dot(dx - anchor[3], na)) <= plane_tol)
                    end
                    key = (m.tags[f], d2, feat != 0, f, e)
                    if key < face_key
                        face_key = key
                        selected = (f, weights, sharp, dx)
                    end
                else
                    if inside
                        negative = min(negative, d2)
                    else
                        positive = min(positive, d2)
                    end
                    # Prefer a perpendicular projection over a clamped one
                    # inside the same component at an equal rounded distance.
                    key = (d2, m.component[e], feat != 0, e)
                    if key < geometry_key
                        bound = _tie_bound(d2, scale)
                        reselect |= best <= bound
                        best, geometry_key = d2, key
                        exact = (best, e, dx, feat, bary)
                    else
                        reselect = true
                    end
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
    return locked ? selected : exact, max(negative, positive), reselect, priority, separate
end

# -------------------------------------------------------------------------
# Displacement from the closest point on a triangle (Ericson, Real-Time Collision Detection, 5.1.5), with its feature:
# 0 the face, 1..3 the vertex a/b/c, 4 the edge ab, 5 bc, 6 ca; and the barycentric coordinates
# -------------------------------------------------------------------------
@inline function _closest_on_triangle(p::SVector{3, T}, a::SVector{3, T}, b::SVector{3, T}, c::SVector{3, T}) where {T}
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    (d1 <= 0 && d2 <= 0) && return ap, 1, SVector{3, T}(1, 0, 0)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    (d3 >= 0 && d4 <= d3) && return bp, 2, SVector{3, T}(0, 1, 0)
    # Express the edge predicates as oriented areas. Differences of Gram products can
    # cancel when two edges are nearly parallel, even though their cross product is resolved.
    plane = cross(ab, ac)
    vc = dot(cross(ab, ap), plane)
    if vc <= 0 && d1 >= 0 && d3 <= 0
        v = d1 / (d1 - d3)
        return ap - v * ab, 4, SVector{3, T}(1 - v, v, 0)
    end
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    (d6 >= 0 && d5 <= d6) && return cp, 3, SVector{3, T}(0, 0, 1)
    vb = dot(cross(ap, ac), plane)
    if vb <= 0 && d2 >= 0 && d6 <= 0
        w = d2 / (d2 - d6)
        return ap - w * ac, 6, SVector{3, T}(1 - w, 0, w)
    end
    va = dot(cross(c - b, bp), plane)
    if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return bp - w * (c - b), 5, SVector{3, T}(0, 1 - w, w)
    end
    den = inv(sum(abs2, plane))
    v, w = vb * den, vc * den
    return ap - ab * v - ac * w, 0, SVector{3, T}(1 - v - w, v, w)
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
    return convert(Vector{SVector{D, T}}, points)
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
    return convert(Vector{NTuple{K, Int32}}, elements)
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

# Curvature per element corner (`per` corners per element): a flat vector, corner `c` of element `e` at `per (e - 1) + c`,
# or a `per × n` matrix of the same values. Every corner must be given (finite, symmetric in 3-D).
function _mesh_corner_curvatures(::Type{T}, dim, input, per, n, vertex_input, defects) where {T}
    input === nothing && return nothing
    vertex_input === nothing ||
        push!(defects.lines, "curvatures (per vertex) and corner_curvatures (per element corner): give one of them, not both")
    required = "corner_curvatures: one per element corner required ($per × $n = $(per * n))"
    records = input isa AbstractMatrix && size(input) == (per, n) ? vec(input) : input
    if !(records isa AbstractVector || records isa Tuple) || records isa AbstractMatrix
        push!(defects.lines, required)
        return nothing
    end
    length(records) == per * n || push!(defects.lines, required)
    curv = [_cad_curvature(T, k, dim) for k in records]
    corner(i) = (fld(i - 1, per) + 1, mod1(i, per))
    _defect!(defects, "invalid or non-finite CAD corner curvature(s) (element, corner)",
             [corner(i) for (i, k) in enumerate(curv) if !_finite_curvature(k)])
    _defect!(defects, "non-symmetric CAD corner curvature matrix/matrices (element, corner)",
             [corner(i) for (i, k) in enumerate(curv) if _finite_curvature(k) && !_symmetric_curvature(k)])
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

function _component_ids(components, n)
    ids = Vector{Int32}(undef, n)
    for (i, elements) in enumerate(components), e in elements
        ids[e] = i
    end
    return ids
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
# Integrate the signed simplices (0, a, b[, c]) of each closed component in
# its own coordinates. Combine their central moments with the parallel-axis
# formula, keeping centre offsets relative to the first component's origin.
function _component_moments(V::Vector{SVector{D, T}}, elements, components) where {D, T}
    parts = map(components) do comp
        origin = Float64.(V[first(elements[first(comp)])])
        volume = 0.0
        first_m = zero(SVector{D, Float64})
        raw_second = first_m * first_m'
        for i in comp
            points = map(v -> _mesh_delta(V[v], origin), elements[i])
            weight = _enclosed_measure(points...)
            s = sum(points)
            volume += weight
            first_m += (weight / (D + 1)) * s
            raw_second += (weight / ((D + 1) * (D + 2))) * (sum(p -> p * p', points) + s * s')
        end
        local_center = first_m / volume
        return (volume, origin, local_center, raw_second - volume * local_center * local_center')
    end
    ref = parts[1][2]
    measure = sum(first, parts)
    center = sum(parts) do (vol, origin, c, _)
        vol * ((origin - ref) + c)
    end / measure
    second = sum(parts) do (vol, origin, c, S)
        d = (origin - ref) + c - center
        return S + vol * d * d'
    end
    return measure, ref + center, second
end

@inline _winding_angle(a, b) = atan(a[1] * b[2] - a[2] * b[1], dot(a, b))
@inline function _winding_angle(a, b, c)
    a, b, c = normalize(a), normalize(b), normalize(c)
    return 2atan(dot(a, cross(b, c)), 1 + dot(a, b) + dot(b, c) + dot(c, a))
end

# A +last-coordinate ray, accelerated by the same tree. Half-open projected
# elements count a crossing on a shared edge or vertex consistently. This
# predicate does not use closest points, pseudonormals, or the interior cache.
function _ray_inside(m, x::SVector{D, T}) where {D, T}
    b = m.bvh
    inside = false
    stack = MVector{96, Int32}(undef)
    sp = 1
    stack[1] = Int32(1)
    @inbounds while sp > 0
        node = stack[sp]
        sp -= 1
        lo, hi = b.lo[node], b.hi[node]
        x[D] <= hi[D] && all(i -> lo[i] <= x[i] <= hi[i], 1:(D - 1)) || continue
        l = b.left[node]
        if l <= 0
            for k in (-l):(-l + b.count[node] - 1)
                inside ⊻= _ray_crosses(m, b.order[k], x)
            end
        else
            sp + 2 <= length(stack) || error("ray query: the tree is deeper than its stack")
            sp += 1; stack[sp] = l
            sp += 1; stack[sp] = l + Int32(1)
        end
    end
    return inside
end

# Filter the determinants in Float64. In the uncertain case, compute the sign
# from the exact binary coordinates (before subtraction), including exact zeros.
@inline _det2(u, v) = u[1] * v[2] - u[2] * v[1]
@inline function _orient2(a, b, x)
    u, v = _mesh_delta(b, a), _mesh_delta(x, a)
    p, q = u[1] * v[2], u[2] * v[1]
    d = p - q
    abs(d) > 16eps(Float64) * (abs(p) + abs(q)) + floatmin(Float64) && return Int(sign(d))
    return Int(sign(_det2(_exact.(b) - _exact.(a), _exact.(x) - _exact.(a))))
end

@inline function _orient3(a, b, c, x)
    u, v, w = _mesh_delta(b, a), _mesh_delta(c, a), _mesh_delta(x, a)
    d = dot(cross(u, v), w)
    p = sum(ntuple(Val(3)) do i
        j, k = mod1(i + 1, 3), mod1(i + 2, 3)
        (abs(u[j] * v[k]) + abs(u[k] * v[j])) * abs(w[i])
    end)
    abs(d) > 64eps(Float64) * p + floatmin(Float64) * (1 + sum(abs, w)) && return Int(sign(d))
    A = _exact.(a)
    return Int(sign(dot(cross(_exact.(b) - A, _exact.(c) - A), _exact.(x) - A)))
end

@inline function _ray_edge(a, b, x)
    s = _orient2(a, b, x)
    return s > 0 || (s == 0 && (a[2] < b[2] || (a[2] == b[2] && a[1] > b[1])))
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
                    corner_curvatures = nothing, crease_angle = 30, smooth_normals = true)

The solid bounded by a closed triangle mesh (3-D): `vertices` as a `3 × nv` matrix or a vector of points, `triangles`
as a `3 × nt` integer matrix or a vector of index triples (counter-clockwise seen from outside: the normal
`(b - a) × (c - a)` points out of the solid), `tags` one positive integer per triangle (the CAD face or patch; default
all `1`). Float32 or Float64, from the element type of `vertices` (or `TriangleSurface{T}(…)`).

Each edge must have two incident triangles, one in each direction, and each used vertex must have a connected
link. Disconnected solids point outward and cavity shells point into the cavity. Vertex coordinates and optional
CAD data must be finite, tags positive, CAD normals nonzero and CAD curvature matrices symmetric. Duplicate and
poorly conditioned triangles are rejected. The length of the edge cross product must exceed
`sqrt(32eps(T))` times the squared length of the longest edge. Its squared norm must be finite and at least
`floatmin(T)`. The cutoff uses local edge lengths. In Float32 it limits the longest edge to less than
512 times the altitude to that edge. [`MeshDefectError`](@ref) reports defects.
Supply boundaries without self-intersections or component contact. The constructor checks connectivity and
nesting orientation and assumes the surfaces do not intersect.

- **Distance.** Closest-point distance to the mesh up to floating-point rounding, with sign from the
  angle-weighted pseudonormal of the closest feature. A ray parity test resolves sign disagreements between
  round-off-equal candidates. Distances near zero remain sensitive to rounding of the coordinates.
- **Normals.** [`boundary_normal`](@ref) follows the outward gradient of the signed distance where defined.
  [`boundary_face_normal`](@ref) supplies the selected patch's normal for ghost reflection. On a smooth patch it is the
  interpolated corner normal (`smooth_normals = true`). The angle-weighted corner normal is shared by the connected
  fan at each vertex across smooth edges. A supplied CAD normal replaces it if it is within the crease angle of
  every facet in the fan. With `smooth_normals = false` the face normal is the selected facet normal.
- **Feature edges** are the edges between triangles of different tags or whose normals differ by more than
  `crease_angle` degrees. Behind a feature edge or vertex (and on the plane bisecting it) the triangle the point is
  farthest outside of among those meeting there (the largest `(x - p) ⋅ n` with `p` the closest point) names the tag
  and the face normal. Eligible faces on the same connected boundary use the lowest tag at round-off ties.
  Disconnected components with equal squared distances follow the order of their first input elements.
  The tie tolerance includes the query coordinate scale along the directions being compared.
- **Curvature** ([`boundary_hessian`](@ref)): `curvatures`, one symmetric `3 × 3` matrix per vertex (the Hessian of the
  signed distance, `(I - n n') / r` on a sphere of radius `r` around a solid ball; from CAD principal curvatures
  `κ₁ d₁ d₁' + κ₂ d₂ d₂'`), interpolated over the triangle. Smooth vertices, including smooth tag seams,
  can use a CAD sample. If a normal is supplied, it must agree with the fan's facets within the crease
  angle. At a geometric crease, a single vertex sample has no unambiguous patch assignment. Use the
  triangle's shape operator fitted to its corner normals there and wherever CAD curvature is unavailable
  (Rusinkiewicz 2004). This rule also applies with `smooth_normals = false`.
- **Curvature per triangle corner** (`corner_curvatures`, instead of `curvatures`): one symmetric `3 × 3` matrix for
  every corner of every triangle, evaluated on that triangle's own CAD face (same convention as `curvatures`), as a
  vector of `3 nt` matrices with corner `c` of triangle `f` (the vertex `triangles[f][c]`) at index `3(f - 1) + c`, or
  as a `3 × nt` matrix of matrices. The triangle interpolates its own three corners, so the vertices on a tangent seam
  between two CAD faces (a flat face and a fillet) carry one value per side. It is used at every corner, regardless of
  the crease angle, the CAD normals and `smooth_normals`; the fitted shape operator is not used. All corners must be
  given (finite and symmetric); `curvatures` and `corner_curvatures` together are an error.
- **Volume, centroid, inertia** are analytic integrals of the polyhedron, evaluated in floating point.
  [`shape_volume`](@ref) and [`free_body`](@ref) use them.

Converted input is available in the fields `vertices`, `triangles`, `tags`, `normals`, `curvatures`,
`corner_curvatures` (a flat vector, as above), `crease_angle` and `smooth_normals`. Treat the arrays as read-only after construction.
"""
struct TriangleSurface{T} <: AbstractShape{3, T}
    vertices::Vector{SVector{3, T}}
    triangles::Vector{NTuple{3, Int32}}
    tags::Vector{Int32}
    normals::Union{Nothing, Vector{SVector{3, T}}}
    curvatures::Union{Nothing, Vector{SMatrix{3, 3, T, 9}}}
    corner_curvatures::Union{Nothing, Vector{SMatrix{3, 3, T, 9}}}   # 3 per triangle: corner c of f at 3(f - 1) + c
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
    cad_corners::Union{Nothing, Vector{NTuple{3, Bool}}}   # use the supplied curvature at these corners
    component::Vector{Int32}                    # connected components in input order
    bvh::_BVH{3, T}
    interior_radius2::T                         # squared clearance of a conservative ball about the centroid
    volume::T
    centroid::SVector{3, T}
    second::SMatrix{3, 3, T, 9}                  # ∫ (x - c)(x - c)' dV
end

@inline function _ray_crosses(m::TriangleSurface, f, x)
    i, j, k = m.triangles[f]
    a, b, c = m.vertices[i], m.vertices[j], m.vertices[k]
    s = _orient2(a, b, c)
    iszero(s) && return false
    s < 0 && ((b, c) = (c, b))
    return _ray_edge(a, b, x) && _ray_edge(b, c, x) && _ray_edge(c, a, x) && _orient3(a, b, c, x) < 0
end

_mesh_float(::Type{T}) where {T} = isconcretetype(T) && T <: Real ? float(T) : Float64
_mesh_float(v::AbstractMatrix) = _mesh_float(eltype(v))
_mesh_float(v::AbstractVector) = _mesh_float(eltype(eltype(v)))
TriangleSurface(vertices::Union{AbstractMatrix, AbstractVector}, triangles; kwargs...) =
    TriangleSurface{_mesh_float(vertices)}(vertices, triangles; kwargs...)

function TriangleSurface{T}(vertices, triangles; tags = nothing, normals = nothing, curvatures = nothing,
                            corner_curvatures = nothing, crease_angle::Real = 30, smooth_normals::Bool = true) where {T}
    defects = _Defects()
    V = _mesh_points(T, Val(3), vertices, defects, "vertices")
    F = _mesh_elements(Val(3), triangles, length(V), defects, "triangle(s)")
    nv, nf = length(V), length(F)
    nv >= 4 && nf >= 4 || push!(defects.lines, "a closed surface needs at least four vertices and four triangles")
    tg = _mesh_tags(tags, nf, defects, "triangle(s)")
    Nc = _mesh_normals(T, Val(3), normals, nv, defects)
    Hc = _mesh_curvatures(T, Val(3), curvatures, nv, defects)
    Kc = _mesh_corner_curvatures(T, Val(3), corner_curvatures, 3, nf, curvatures, defects)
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
    vol, centroid64, S = _component_moments(V, F, components)
    _check_mesh_moments(T, vol, centroid64, S, "triangle surface")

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
    # A single curvature sample at a geometric crease is ambiguous.
    # A tag change along a smooth surface does not introduce a geometric crease.
    vcrease = Hc === nothing ? nothing : falses(nv)
    if vcrease !== nothing
        for f in 1:nf, e in 1:3
            if dot(fn[eadj[f][e]], fn[f]) < cosc
                vcrease[F[f][e]] = vcrease[F[f][mod1(e + 1, 3)]] = true
            end
        end
    end
    cn, cad_corners = _triangle_fan_normals(F, fn, eadj, esharp, Nc, cosc, corner_angle, vcrease)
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
    centroid = SVector{3, T}(centroid64)
    moments = (T(vol), centroid, SMatrix{3, 3, T, 9}(S))
    args = (V, F, tg, Nc, Hc, Kc, Float64(crease_angle), smooth_normals, fn, vps, eadj, esharp, vsharp, vstart, vlist, cn, fc, cad_corners, _component_ids(components, nf), bvh)
    mesh = TriangleSurface{T}(args..., zero(T), moments...)
    # Each facet lies in its box, giving a lower bound on the clearance. Allow for
    # round-off in the box distance and confirm that the centroid lies in the solid.
    scale = max(maximum(abs, bvh.lo[1]), maximum(abs, bvh.hi[1]))
    clearance = sqrt(minimum(i -> _aabb_dist2(face_lo[i], face_hi[i], centroid), 1:nf))
    radius = max(zero(T), clearance - 32eps(T) * scale)
    radius2 = radius > 0 && _ray_inside(mesh, centroid) ? radius^2 : zero(T)
    return TriangleSurface{T}(args..., radius2, moments...)
end

function _triangle_fan_normals(F, fn::Vector{SVector{3, T}}, eadj, esharp, Nc, cosc, corner_angle,
                               vcrease) where {T}
    cn = Matrix{SVector{3, T}}(undef, 3, length(F))
    cad = vcrease === nothing ? nothing : falses(size(cn))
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
            if cad !== nothing
                cad[cg, g] = !vcrease[v] && (Nc === nothing || use_cad)
            end
        end
    end
    corners = [ntuple(c -> cn[c, f], Val(3)) for f in eachindex(F)]
    cad_corners = cad === nothing ? nothing : [ntuple(c -> cad[c, f], Val(3)) for f in eachindex(F)]
    return corners, cad_corners
end

@inline function _tri_closest(m::TriangleSurface{T}, f, x::SVector{3, T}) where {T}
    i, j, k = m.triangles[f]
    a = m.vertices[i]
    displacement, feat, bary = _closest_on_triangle(x, a, m.vertices[j], m.vertices[k])
    # Use the normal displacement directly. Forming a point in world coordinates
    # and subtracting it from x again would lose precision under translation.
    if feat == 0
        n = m.fnormal[f]
        dx = x - a
        offset = dot(dx, n)
        if abs(offset) <= 8eps(T) * maximum(abs, dx)
            # Near the plane, keep its original coefficients through the dot product.
            plane = cross(m.vertices[j] - a, m.vertices[k] - a)
            offset = dot(dx, plane) / norm(plane)
        end
        return offset * n, feat, bary
    end
    return displacement, feat, bary
end
@inline function _pseudonormal(m::TriangleSurface, f, feat)
    feat == 0 && return m.fnormal[f]
    feat <= 3 && return m.vpseudo[m.triangles[f][feat]]
    return m.fnormal[f] + m.fnormal[m.eadj[f][feat - 3]]
end

@inline _negative_side(m, e, feat, dx) = dot(dx, _pseudonormal(m, e, feat)) < 0

@inline _face_normal(m::TriangleSurface, f) = m.fnormal[f]

@inline function _plain_face(m, x, f, dx, bary)
    n = _face_normal(m, f)
    return f, bary, false, dot(dx, n), _projection_scale(x, n)
end

function _feature_face(m::TriangleSurface{T}, x, f, dx, feat, bary) where {T}
    sharp = feat >= 4 ? m.esharp[f][feat - 3] : feat >= 1 ? m.vsharp[m.triangles[f][feat]] : false
    sharp || return _plain_face(m, x, f, dx, bary)

    source = m.triangles[f]
    if feat >= 4
        g = m.eadj[f][feat - 3]
        ng, nf = m.fnormal[g], m.fnormal[f]
        v, w = dot(dx, ng), dot(dx, nf)
        sg, sf = _projection_scale(x, ng), _projection_scale(x, nf)
        best, scale = max(v, w), v == w ? max(sg, sf) : v > w ? sg : sf
        if _distance_tie(v, w, max(sg, sf)) ? (m.tags[g], g) < (m.tags[f], f) : v > w
            f = g
        end
    else
        vtx = source[feat]
        faces = @view m.vlist[m.vstart[vtx]:(m.vstart[vtx + 1] - 1)]
        best, scale = T(-Inf), zero(T)
        @inbounds for g in faces
            ng = m.fnormal[g]
            offset = dot(dx, ng)
            if offset >= best
                coord = _projection_scale(x, ng)
                scale = offset == best ? max(scale, coord) : coord
                best = offset
            end
        end
        priority = (typemax(Int32), typemax(Int32))
        @inbounds for g in faces
            ng = m.fnormal[g]
            if _distance_tie(dot(dx, ng), best, max(scale, _projection_scale(x, ng)))
                priority = min(priority, (m.tags[g], g))
            end
        end
        f = priority[2]
    end
    # Reindex the original feature weights on the incident triangle.
    selected = m.triangles[f]
    weights = SVector{3, T}(ntuple(Val(3)) do i
        j = findfirst(==(selected[i]), source)
        return j === nothing ? zero(T) : bary[j]
    end)
    return f, weights, true, best, scale
end

# The triangle and barycentric coordinates also identify the patch for curvature.
function _surface_probe(m::TriangleSurface{T}, x::SVector{3, T}) where {T}
    d, n, f, bary, sharp, dx, separate = _closest_query(m, x, _tri_closest)
    nf = !sharp && m.smooth_normals ? _interp_normal(m, f, bary) : m.fnormal[f]
    tag = Int(m.tags[f])
    wall = _FaceGeometry(d, n, tag, nf, dot(dx, nf), dx, separate)
    return d, n, tag, nf, f, bary, wall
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
    K = m.corner_curvatures
    if K !== nothing
        c = 3(Int(f) - 1)
        return bary[1] * K[c + 1] + bary[2] * K[c + 2] + bary[3] * K[c + 3]
    end
    fit = m.fcurv[f]
    m.cad_corners === nothing && return fit
    usable = m.cad_corners[f]
    i, j, k = m.triangles[f]
    return bary[1] * (usable[1] ? m.curvatures[i] : fit) +
           bary[2] * (usable[2] ? m.curvatures[j] : fit) +
           bary[3] * (usable[3] ? m.curvatures[k] : fit)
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
                  corner_curvatures = nothing, crease_angle = 30, smooth_normals = true)

The region bounded by closed polylines (2-D): `vertices` as a `2 × nv` matrix or a vector of points, `segments` as a
`2 × ns` integer matrix or a vector of index pairs `(a, b)`, oriented so that the outward normal is on the right of
`a → b` (outer loops counter-clockwise, holes clockwise), `tags` one positive integer per segment. Float32 or Float64.
The 2-D counterpart of [`TriangleSurface`](@ref), with the same checks (every vertex starts one segment and ends one,
nesting orientation, finite coordinates, distinct segments with squared lengths that are finite and at least
`floatmin(T)`, positive tags and finite CAD data) and the same rules for distance and membership.
Feature vertices separate segments of different tags
or turning by more than `crease_angle` degrees, behind which the segment the point is farthest outside of names the tag
and the face normal (lowest tag on round-off ties, scaled by the projected query coordinates);
on smooth stretches the face normal interpolates the vertex normals
(`normals`, one per vertex from the CAD, or the average of the two segment normals) and the curvature
([`boundary_hessian`](@ref), `κ t t'` with `κ > 0` where the region is convex: `1/r` on a polygonal disc) interpolates
per-vertex curvatures. A CAD curvature sample (`curvatures`, one number per vertex) uses the same normal
agreement rule as for triangles. Without usable CAD curvature at an end, use the sampled change of normal
per unit length at a smooth vertex. A feature vertex without a usable sample borrows the segment's other
end's curvature when available and uses zero otherwise. With `smooth_normals = false` the face normal is the
selected segment's normal and curvature is evaluated in its tangent basis. Instead of `curvatures`,
`corner_curvatures` gives one number per segment end, evaluated on that segment's own CAD curve (same sign
convention): a vector of `2 ns` numbers with the start `a` of segment `s` at `2s - 1` and its end `b` at `2s`, or a
`2 × ns` matrix. The segment interpolates its own two values, at every end regardless of the crease angle, the CAD
normals and `smooth_normals`, so a vertex on a tangent seam (a straight line meeting an arc) carries one value per
side. All ends must be given (finite); `curvatures` and `corner_curvatures` together are an error. Area, centroid and
second moments are floating-point evaluations of analytic integrals. Treat the stored input arrays (`vertices`,
`segments`, `tags`, `normals`, `curvatures`, `corner_curvatures`) as read-only.
"""
struct PolylineShape{T} <: AbstractShape{2, T}
    vertices::Vector{SVector{2, T}}
    segments::Vector{NTuple{2, Int32}}
    tags::Vector{Int32}
    normals::Union{Nothing, Vector{SVector{2, T}}}
    curvatures::Union{Nothing, Vector{T}}
    corner_curvatures::Union{Nothing, Vector{T}}  # 2 per segment: the start of s at 2s - 1, its end at 2s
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
    component::Vector{Int32}                    # connected components in input order
    bvh::_BVH{2, T}
    volume::T
    centroid::SVector{2, T}
    second::SMatrix{2, 2, T, 4}
end

@inline function _ray_crosses(m::PolylineShape, s, x)
    i, j = m.segments[s]
    a, b = m.vertices[i], m.vertices[j]
    b[1] < a[1] && ((a, b) = (b, a))
    return a[1] <= x[1] < b[1] && _orient2(a, b, x) < 0
end

PolylineShape(vertices::Union{AbstractMatrix, AbstractVector}, segments; kwargs...) =
    PolylineShape{_mesh_float(vertices)}(vertices, segments; kwargs...)

function PolylineShape{T}(vertices, segments; tags = nothing, normals = nothing, curvatures = nothing,
                          corner_curvatures = nothing, crease_angle::Real = 30, smooth_normals::Bool = true) where {T}
    defects = _Defects()
    V = _mesh_points(T, Val(2), vertices, defects, "vertices")
    S = _mesh_elements(Val(2), segments, length(V), defects, "segment(s)")
    nv, ns = length(V), length(S)
    ns >= 3 || push!(defects.lines, "a closed polyline needs at least three segments")
    tg = _mesh_tags(tags, ns, defects, "segment(s)")
    Nc = _mesh_normals(T, Val(2), normals, nv, defects)
    Kc = _mesh_curvatures(T, Val(2), curvatures, nv, defects)
    Ke = _mesh_corner_curvatures(T, Val(2), corner_curvatures, 2, ns, curvatures, defects)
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
    area, centroid, S2 = _component_moments(V, S, components)
    _check_mesh_moments(T, area, centroid, S2, "polyline")

    sn = [(d = V[j] - V[i]; _unit(SVector{2, T}(d[2], -d[1]))) for (i, j) in S]
    cosc = cosd(crease_angle)
    vps = [used[v] ? sn[vin[v]] + sn[vout[v]] : zero(SVector{2, T}) for v in 1:nv]
    vsharp = [used[v] && (tg[vin[v]] != tg[vout[v]] || dot(sn[vin[v]], sn[vout[v]]) < cosc) for v in 1:nv]
    cad_normal(s, v) = Nc !== nothing && (vsharp[v] ? dot(Nc[v], sn[s]) :
                           min(dot(Nc[v], sn[vin[v]]), dot(Nc[v], sn[vout[v]]))) >= cosc
    cnormal = map(1:ns) do s
        map(v -> cad_normal(s, v) ? Nc[v] : vsharp[v] ? sn[s] : _unit(vps[v]), S[s])
    end
    vcurv = map(1:nv) do v
        (used[v] && !vsharp[v]) || return zero(T)
        si, so = vin[v], vout[v]
        l = (norm(V[S[si][2]] - V[S[si][1]]) + norm(V[S[so][2]] - V[S[so][1]])) / 2
        t = _unit(V[S[so][2]] - V[S[si][1]])
        return dot(sn[so] - sn[si], t) / l
    end
    function corner_curvature(s, v)
        if Kc !== nothing && dot(sn[vin[v]], sn[vout[v]]) >= cosc && (Nc === nothing || cad_normal(s, v))
            return Kc[v]
        end
        return vsharp[v] ? nothing : vcurv[v]
    end
    ccurv = Ke !== nothing ? [(Ke[2s - 1], Ke[2s]) for s in 1:ns] : map(1:ns) do s
        i, j = S[s]
        a, b = corner_curvature(s, i), corner_curvature(s, j)
        return (something(a, b, zero(T)), something(b, a, zero(T)))
    end
    bvh = _BVH([min.(V[i], V[j]) for (i, j) in S], [max.(V[i], V[j]) for (i, j) in S])
    return PolylineShape{T}(V, S, tg, Nc, Kc, Ke, Float64(crease_angle), smooth_normals, sn, vps, vin, vout, vsharp,
                            cnormal, ccurv, _component_ids(components, ns), bvh, T(area), SVector{2, T}(centroid), SMatrix{2, 2, T, 4}(S2))
end

# Closest point on a segment: feature 0 the interior, 1 / 2 the end points; bary = (1 - t, t)
@inline function _seg_closest(m::PolylineShape{T}, s, x::SVector{2, T}) where {T}
    i, j = m.segments[s]
    a, b = m.vertices[i], m.vertices[j]
    d = b - a
    t = clamp(dot(x - a, d) / dot(d, d), zero(T), one(T))
    feat = t <= zero(T) ? 1 : t >= one(T) ? 2 : 0
    # Keep the displacement in segment-local coordinates.
    n = m.snormal[s]
    dx = feat == 1 ? x - a : feat == 2 ? x - b : dot(x - a, n) * n
    return dx, feat, SVector{2, T}(1 - t, t)
end

@inline _pseudonormal(m::PolylineShape, s, feat) = feat == 0 ? m.snormal[s] : m.vpseudo[m.segments[s][feat]]

@inline _face_normal(m::PolylineShape, s) = m.snormal[s]

@inline function _feature_face(m::PolylineShape{T}, x, s, dx, feat, bary) where {T}
    feat == 0 && return _plain_face(m, x, s, dx, bary)
    v = m.segments[s][feat]
    m.vsharp[v] || return _plain_face(m, x, s, dx, bary)

    a, b = m.vin[v], m.vout[v]
    na, nb = m.snormal[a], m.snormal[b]
    va, vb = dot(dx, na), dot(dx, nb)
    sa, sb = _projection_scale(x, na), _projection_scale(x, nb)
    scale = va == vb ? max(sa, sb) : va > vb ? sa : sb
    s = _distance_tie(va, vb, max(sa, sb)) ? (m.tags[a] <= m.tags[b] ? a : b) : (va > vb ? a : b)
    weights = m.segments[s][1] == v ? SVector{2, T}(1, 0) : SVector{2, T}(0, 1)
    return s, weights, true, max(va, vb), scale
end

function _surface_probe(m::PolylineShape{T}, x::SVector{2, T}) where {T}
    d, n, s, bary, sharp, dx, separate = _closest_query(m, x, _seg_closest)
    c = m.cnormal[s]
    nf = !sharp && m.smooth_normals ? _unit(bary[1] * c[1] + bary[2] * c[2]) : m.snormal[s]
    tag = Int(m.tags[s])
    wall = _FaceGeometry(d, n, tag, nf, dot(dx, nf), dx, separate)
    return d, n, tag, nf, s, bary, wall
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

_local_face_tolerance(::Union{TriangleSurface, PolylineShape}) = true

@inline _face_geometry(m::Union{TriangleSurface, PolylineShape}, x) = _surface_probe(m, x)[7]
# A renumbered mesh keeps its moments.
_mass_moments(t::Tagged{D, T, <:Union{TriangleSurface, PolylineShape}}, samples::Int) where {D, T} = _mass_moments(t.shape, samples)

# Finite ray segment against a mesh. This host query is independent of the
# parity ray and closest-face rules used to classify particles.
function _ray_box_entry(lo, hi, origin, direction, near, far, tol)
    for d in eachindex(origin)
        a, b = lo[d] - origin[d] - tol, hi[d] - origin[d] + tol
        if iszero(direction[d])
            a <= 0 <= b || return oftype(near, Inf)
        else
            t1, t2 = minmax(a / direction[d], b / direction[d])
            near, far = max(near, t1), min(far, t2)
            near <= far || return oftype(near, Inf)
        end
    end
    return near
end

const _SurfaceMesh = Union{PolylineShape, TriangleSurface}
_surface_elements(m::PolylineShape) = m.segments
_surface_elements(m::TriangleSurface) = m.triangles
_surface_vertices(m::_SurfaceMesh, f) = map(v -> m.vertices[v], _surface_elements(m)[f])

function _on_ray_facet(m::PolylineShape, f, origin, direction, distance, tol)
    a, b = _surface_vertices(m, f)
    edge = b - a
    projection = dot((origin - a) + distance * direction, edge)
    slack = tol * norm(edge)
    return -slack <= projection <= sum(abs2, edge) + slack
end

function _on_ray_facet(m::TriangleSurface, f, origin, direction, distance, tol)
    a, b, c = _surface_vertices(m, f)
    n = m.fnormal[f]
    for (p, edge) in ((a, b - a), (b, c - b), (c, a - c))
        rel = (origin - p) + distance * direction
        dot(cross(edge, rel), n) >= -tol * norm(edge) || return false
    end
    return true
end

# Direction is unit length. Skip the optional facet and intersections
# indistinguishable from the origin or parallel to the facet plane.
# Segment checks can explicitly include the origin as an endpoint.
# Equal hits use input facet order. The sign is sign(dot(normal, direction))
# for the selected facet, including at a grazing edge or vertex.
function _first_surface_hit(m::_SurfaceMesh, origin::Space{D, T}, direction::Space{D, T}, limit::T;
                            after = zero(T), skip = 0, tol = 8eps(T) * max(dot(abs.(origin), abs.(direction)), limit),
                            stack = Int[], include_origin = false) where {D, T}
    tree = m.bvh
    empty!(stack)
    push!(stack, 1)
    best, facet, normal_sign = limit + tol, 0, 0
    while !isempty(stack)
        node = pop!(stack)
        _ray_box_entry(tree.lo[node], tree.hi[node], origin, direction, after, best, tol) <= best || continue
        child = tree.left[node]
        if child > 0
            left = _ray_box_entry(tree.lo[child], tree.hi[child], origin, direction, after, best, tol)
            right = _ray_box_entry(tree.lo[child + 1], tree.hi[child + 1], origin, direction, after, best, tol)
            if left <= right
                right <= best && push!(stack, child + 1)
                left <= best && push!(stack, child)
            else
                left <= best && push!(stack, child)
                push!(stack, child + 1)
            end
            continue
        end
        for k in -child:(-child + tree.count[node] - 1)
            f = Int(tree.order[k])
            f == skip && continue
            n = _face_normal(m, f)
            normal_dot = dot(n, direction)
            abs(normal_dot) > 8eps(T) || continue
            a = m.vertices[first(_surface_elements(m)[f])]
            offset = a - origin
            distance = dot(n, offset) / normal_dot
            origin_error = 8eps(T) * dot(abs.(n), abs.(offset)) / abs(normal_dot)
            start = include_origin ? after : max(after, origin_error)
            start < distance <= best || continue
            distance == best && 0 < facet < f && continue
            _on_ray_facet(m, f, origin, direction, distance, tol) || continue
            best, facet, normal_sign = distance, f, normal_dot < 0 ? -1 : 1
        end
    end
    return facet == 0 ? nothing : (; distance = best, facet, normal_sign)
end
