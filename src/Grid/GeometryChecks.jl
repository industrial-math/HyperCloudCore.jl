export GeometryOptions, GeometryReport, check_geometry

"""
    GeometryOptions(; width_ratio=2, opposing_cosine=0.9, patch_ratio=1,
                      radius_ratio=3, sag_ratio=0.1)

Thresholds for [`check_geometry`](@ref). Cast to `width_ratio * R` (at least `R`), and
require a normal dot product at most `-opposing_cosine` (in `(0, 1]` for the
positive cosine parameter). The other limits are `patch_ratio * h^(D-1)`,
`radius_ratio * h`, and `sag_ratio * h`, with `h = maximum(dx)`.
"""
struct GeometryOptions
    width_ratio::Float64
    opposing_cosine::Float64
    patch_ratio::Float64
    radius_ratio::Float64
    sag_ratio::Float64

    function GeometryOptions(; width_ratio = 2, opposing_cosine = 0.9, patch_ratio = 1,
                             radius_ratio = 3, sag_ratio = 0.1)
        w, c, p, r, s = Float64.((width_ratio, opposing_cosine, patch_ratio, radius_ratio, sag_ratio))
        isfinite(w) && w >= 1 || throw(ArgumentError("width_ratio must be finite and at least 1"))
        0 < c <= 1 || throw(ArgumentError("opposing_cosine must be in (0, 1]"))
        all(v -> isfinite(v) && v > 0, (p, r, s)) ||
            throw(ArgumentError("patch_ratio, radius_ratio and sag_ratio must be positive and finite"))
        return new(w, c, p, r, s)
    end
end

struct _GeometryLocation{D, T}
    point::Space{D, T}
    facet::Int
    opposite_leaf::Int
    opposite_facet::Int
    opposite_leaf_tag::Int
    opposite_final_tag::Int
end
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
and samples, sorted exposed final tags, width screening status and the pending grid pass. `findings`
are ordered by severity (error, warning, info), code, leaf ID, leaf tag and
final tag. Each finding holds a count, worst value, limit and units when
applicable, and up to five world-space locations with one-based facet IDs.
A location for a width also identifies the opposite leaf and facet. Zero IDs denote
unavailable data. Use `show(io, MIME"text/plain"(), report)` for the detailed
plain-text summary.
"""
struct GeometryReport{D, T}
    spacing::NTuple{D, T}
    radius::T
    coverage::_GeometryCoverage
    findings::Vector{_GeometryFinding{D, T}}
end

_severity_order(s) = s === :error ? 1 : s === :warning ? 2 : 3
_finding_key(f) = (_severity_order(f.severity), f.code, f.leaf, f.leaf_tag, f.final_tag)
_coverage_label(s) = replace(string(s), '_' => ' ')

function Base.show(io::IO, report::GeometryReport{D, T}) where {D, T}
    c = report.coverage
    f = report.findings
    print(io, "GeometryReport{", D, ", ", T, "} (surface ", _coverage_label(c.status),
          ", widths ", _coverage_label(c.width_pass), ", grid pass ", c.grid_pass, ")")
    warnings = filter(x -> x.severity !== :info, f)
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
    for f in report.findings
        print(io, "\n  ", f.severity, " ", f.code, " (leaf ", f.leaf)
        f.leaf_tag > 0 && print(io, ", tag ", f.leaf_tag, " → ", f.final_tag)
        print(io, ", count ", f.count, ")")
        if f.worst !== nothing
            print(io, "  worst ", f.worst)
            f.limit !== nothing && print(io, " / limit ", f.limit)
            print(io, " [", f.units, "]")
        end
        isempty(f.detail) || print(io, "  ", f.detail)
        for loc in f.locations
            print(io, "\n    ", Tuple(loc.point), " facet ", loc.facet)
            if loc.opposite_facet != 0
                print(io, " → leaf ", loc.opposite_leaf,
                      " facet ", loc.opposite_facet, " tag ", loc.opposite_leaf_tag, " → ", loc.opposite_final_tag)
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
                            after, skip, tol, stack) where {D, T}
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

function _geometry_ray_hit(leaves, origin, direction, limit, after, tol, source, facet, stack)
    best = nothing
    for leaf in leaves
        frame = leaf.frame
        skip = leaf.id == source ? facet : 0
        hit = _first_surface_hit(leaf.shape, world_to_body(frame, origin), frame.R' * direction, limit;
                                 after, skip, tol, stack)
        hit === nothing && continue
        if best === nothing || hit.distance < best.distance
            normal = frame.R * _geometry_normal(leaf.shape, hit.facet)
            best = (; hit..., leaf = leaf.id, normal, leaf_tag = _geometry_tag(leaf.shape, hit.facet))
            limit = hit.distance
        end
    end
    return best
end

# Sign of the surface normal relative to the fluid. Zero for hidden faces
# and tangencies, where neither side probe changes material.
function _exposure(shape, x, direction, δ)
    minus = _inside(shape, x - δ * direction)
    plus = _inside(shape, x + δ * direction)
    return Int(minus) - Int(plus)
end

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
    after = tol
    while after < limit + tol
        hit = _geometry_ray_hit(leaves, x, direction, limit, after, tol, source.id, f, stack)
        hit === nothing && return nothing
        # Probe along the ray at the target, so hitting the edge of a facet
        # without actually crossing the composed domain does not end the ray.
        p = x + hit.distance * direction
        δ = 4tol
        side = _exposure(shape, p, direction, δ)
        if side != 0
            # An incident or oblique exposed hit ends the ray without a width.
            hit.leaf == source.id && _incident_facets(source.shape, f, hit.facet) && return nothing
            side == (solid ? -1 : 1) || return nothing
            dot(n, side * hit.normal_sign * hit.normal) <= -limits.cosine + 8eps(eltype(x)) || return nothing
            tag = _checked_tag(boundary_tag(shape, p + side * δ * direction), p)
            return (; hit.distance, hit.leaf, hit.facet, hit.leaf_tag, final_tag = tag)
        end
        after = hit.distance + tol
    end
    return nothing
end

# Equal-measure subsegment and subtriangle centroids. The parent centroid also
# gets a probe when it is off this lattice, with zero quadrature weight.
function _facet_samples(visit, s::PolylineShape{T}, f, pitch) where {T}
    a, b = _surface_vertices(s, f)
    edge = b - a
    len = norm(edge)
    n = ceil(Int, len / pitch) | 1
    for i in 1:n
        visit(a + (T(i) - T(0.5)) / T(n) * edge, len / T(n))
    end
end

function _facet_samples(visit, s::TriangleSurface{T}, f, pitch) where {T}
    a, b, c = _surface_vertices(s, f)
    u, v = b - a, c - a
    n = max(1, ceil(Int, max(norm(u), norm(v), norm(c - b)) / pitch))
    sn = T(n)
    weight = norm(cross(u, v)) / (2sn^2)
    for i in 0:(n - 1), j in 0:(n - 1 - i)
        visit(a + (i + inv(T(3))) / sn * u + (j + inv(T(3))) / sn * v, weight)
        i + j + 1 < n && visit(a + (i + T(2) / 3) / sn * u + (j + T(2) / 3) / sn * v, weight)
    end
    n % 3 == 0 && visit(a + (u + v) / 3, zero(T))
    return nothing
end

function _box_screen_bounds(s::Cuboid{D, T}, geom, frame) where {D, T}
    # The window matters only along open axes. Transform its conservative
    # axis-aligned bounds once, keeping the closed axis limits of the cuboid.
    half_extent = (geom.maxs - geom.mins) / 2
    center = world_to_body(frame, geom.mins + half_extent)
    extent = abs.(frame.R') * half_extent
    lo = ifelse.(s.open .| .!isfinite.(s.mins), center - extent, s.mins)
    hi = ifelse.(s.open .| .!isfinite.(s.maxs), center + extent, s.maxs)
    return lo, hi
end

function _box_facet_samples(visit, f, lo::Space{D, T}, hi::Space{D, T}, pitch) where {D, T}
    axis = cld(f, 2)
    lengths = hi - lo
    ns = ntuple(d -> d == axis ? 1 : ceil(Int, lengths[d] / pitch) | 1, Val(D))
    weight = prod(ntuple(d -> d == axis ? one(T) : lengths[d] / T(ns[d]), Val(D)))
    for i in CartesianIndices(ns)
        x = Space{D, T}(ntuple(d -> d == axis ? (isodd(f) ? lo[d] : hi[d]) :
                                   lo[d] + (T(i[d]) - T(0.5)) / T(ns[d]) * lengths[d], Val(D)))
        visit(x, weight)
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

function _record_widths!(groups, geom, shape, leaves, x, n, leaf, tag, final_tag, f, limits, tol, stack)
    # n points out of the fluid. Along +n the intervening material is solid.
    for solid in (false, true)
        hit = _opposing_surface(geom, shape, leaves, x, n, solid, leaf, f, limits, tol, stack)
        hit === nothing && continue
        loc = _GeometryLocation(x, f, hit.leaf, hit.facet, hit.leaf_tag, hit.final_tag)
        direct = hit.distance <= limits.radius + tol
        if solid
            _record_geometry!(groups, :info, :thin_solid, leaf.id, tag, final_tag, hit.distance, limits.width, :length, loc)
            direct && _record_geometry!(groups, :warning, :thin_solid_direct, leaf.id, tag, final_tag,
                                        hit.distance, limits.radius, :length, loc)
        else
            _record_geometry!(groups, direct ? :warning : :info, :fluid_gap, leaf.id, tag, final_tag,
                              hit.distance, direct ? limits.radius : limits.width, :length, loc)
        end
    end
end

function _record_facet_metrics!(groups, s::_SurfaceMesh, leaf, tag, f, exposed, limits)
    len, κ, sag, aspect = _curvature_metrics(s, f)
    T = typeof(len)
    radius = iszero(κ) ? T(Inf) : inv(κ)
    for (final_tag, (_, loc)) in exposed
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

function _record_small_patches!(groups, s, leaf, parts, limit::T, units) where {T}
    visited = Set{Tuple{Int, Int}}()
    for f in eachindex(parts)
        for (final_tag, (_, loc)) in parts[f]
            (f, final_tag) in visited && continue
            tag = _geometry_tag(s, f)
            area = zero(T)
            queue = [f]
            push!(visited, (f, final_tag))
            while !isempty(queue)
                current = pop!(queue)
                area += parts[current][final_tag][1]
                for neighbor in _geometry_neighbors(s, current)
                    key = (Int(neighbor), final_tag)
                    if _geometry_tag(s, neighbor) == tag && haskey(parts[neighbor], final_tag) && key ∉ visited
                        push!(visited, key)
                        push!(queue, neighbor)
                    end
                end
            end
            area < limit && !_distance_tie(area, limit, limit) &&
                _record_geometry!(groups, :info, :small_patch, leaf, tag, final_tag, area, limit, units, loc)
        end
    end
end

function _sample_leaf!(groups, exposed_tags, geom, shape, leaf, s, ray_leaves, limits::_ScreenLimits{T}, stack) where {T}
    D = length(geom.mins)
    nfacets = s isa Cuboid ? 2D : length(_surface_elements(s))
    parts = [Dict{Int, Tuple{T, _GeometryLocation{D, T}}}() for _ in 1:nfacets]
    samples, exposed_samples, facets = 0, 0, 0
    bounds = s isa Cuboid ? _box_screen_bounds(s, geom, leaf.frame) : nothing
    for f in 1:nfacets
        if s isa Cuboid
            d = cld(f, 2)
            (s.open[d] || !isfinite(isodd(f) ? s.mins[d] : s.maxs[d])) && continue
        end
        facets += 1
        tag = _geometry_tag(s, f)
        normal = leaf.frame.R * _geometry_normal(s, f)
        exposed = parts[f]
        function visit(local_point, measure)
            x = body_to_world(leaf.frame, local_point)
            # Ignore open-wall samples outside the original periodic window.
            all(d -> !geom.is_periodic[d] || geom.mins[d] <= x[d] <= geom.maxs[d], 1:D) || return
            samples += 1
            tol = 8eps(T) * max(maximum(abs, x), maximum(abs, local_point), limits.width, limits.h)
            δ = 4tol
            side = _exposure(shape, x, normal, δ)
            side == 0 && return
            exposed_samples += 1
            n = side * normal
            final_tag = _checked_tag(boundary_tag(shape, x + δ * n), x)
            area, loc = get(exposed, final_tag, (zero(T), _GeometryLocation(x, f)))
            exposed[final_tag] = (area + measure, loc)
            isempty(ray_leaves) || _record_widths!(groups, geom, shape, ray_leaves, x, n, leaf, tag, final_tag, f,
                                                    limits, tol, stack)
            return nothing
        end
        if s isa Cuboid
            _box_facet_samples(visit, f, bounds..., limits.pitch)
        else
            _facet_samples(visit, s, f, limits.pitch)
        end
        union!(exposed_tags, keys(exposed))
        _record_facet_metrics!(groups, s, leaf.id, tag, f, exposed, limits)
    end
    units = D == 1 ? :count : D == 2 ? :length : :area
    _record_small_patches!(groups, s, leaf.id, parts, limits.patch, units)
    return facets, count(!isempty, parts), samples, exposed_samples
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
query samples mesh and box facets at the finest spacing and compares measured
widths, patch measures, curvature and tessellation to the coarsest spacing
or support radius. It returns a report silently and leaves the domain untouched.

Other leaf types are listed as unscreened and disable width measurements.
Rays stop at periodic seams. Surface findings identify candidate hazards.
Grid checks for carried tags, crossing links and boundary fit rank are pending.
"""
function check_geometry(geom::GeometricDomain{GEO, D, T}, dx, R; options::GeometryOptions = GeometryOptions()) where {GEO, D, T}
    raw = dx isa Real ? ntuple(_ -> dx, Val(D)) : dx
    raw isa Tuple && length(raw) == D || throw(ArgumentError("dx must be a scalar or a tuple of $D spacings"))
    spacing = ntuple(d -> _positive_geometry_input(T, raw[d], "dx"), Val(D))
    radius = _positive_geometry_input(T, R, "R")
    h = maximum(spacing)
    scaled(v, x, name) = _positive_geometry_input(T, T(v) * x, name)
    limits = _ScreenLimits(minimum(spacing), h, radius, scaled(options.width_ratio, radius, "ray limit"),
                           T(options.opposing_cosine), scaled(options.patch_ratio, h^(D - 1), "patch limit"),
                           scaled(options.radius_ratio, h, "curvature radius limit"), scaled(options.sag_ratio, h, "sag limit"))

    shape = geom.shape === nothing ? nothing : at_time(geom.shape, zero(T))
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
    stack = Int[]
    exposed_tags = Set{Int}()
    for leaf in supported
        counts = _sample_leaf!(groups, exposed_tags, geom, shape, leaf, leaf.shape, ray_leaves, limits, stack)
        totals = totals .+ counts
    end
    for ((severity, code, leaf, tag, final_tag), g) in groups
        detail = code === :float32_conditioning ? "Float32 constructor limit for triangle conditioning" : ""
        push!(findings, _GeometryFinding{D, T}(severity, code, leaf, tag, final_tag, g.count, first(g.examples)[1],
                                              g.limit, g.units, last.(g.examples), detail))
    end
    sort!(findings; by = _finding_key)
    width_status = !complete ? :not_screened : any(geom.is_periodic) ? :within_periodic_window : :screened
    coverage = _GeometryCoverage(complete ? :screened : :not_screened, width_status, :pending,
                                 length(leaves), length(supported), totals..., sort!(collect(exposed_tags)))
    return GeometryReport(spacing, radius, coverage, findings)
end
