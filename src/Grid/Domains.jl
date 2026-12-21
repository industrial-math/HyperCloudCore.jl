export GeometricDomain, get_rectangular_domain, get_spherical_domain, wall_geometry, has_moving_pieces

include("Shapes.jl")
include("Prisms.jl")
include("SurfaceMeshes.jl")

# =========================================================================
# 1. THE PURE GEOMETRY LAYER
# =========================================================================
"""
    GeometricDomain{GEO, D, T, F_Interior, F_Tag, S, P}
    GeometricDomain(shape::AbstractShape; bc_map, is_periodic = false, mins = nothing, maxs = nothing, label = Val(:shape))
    GeometricDomain(label, mins, maxs, is_periodic, is_interior, get_tag, bc_map)

The physical region of a problem and its boundary pieces: the bounding box, which points are inside, how
boundary points are tagged, which axes are periodic, and which boundary condition belongs to which tag.

The first constructor describes the region by a signed-distance [`AbstractShape`](@ref) (built-in boxes, balls
and half spaces, their unions, intersections and differences, translated and rotated copies). Points with
`signed_distance(shape, x) <= 0` are interior; the others get `boundary_tag(shape, x)`. Every particle of a grid
built on such a domain stores its outward wall normal and signed wall distance (`pg.core.normals`,
`pg.core.wall_distances`), which the higher-order conditions [`ExtrapolationBC`](@ref) and [`MirrorBC`](@ref)
use. The bounding box is that of the shape; along an axis where it is unbounded (open box axes, i.e. periodic
axes, or shapes cut from half spaces) `mins`/`maxs` must be given; on bounded axes they may enlarge the box (the
lattice is anchored at it), but a box that would crop the shape is an error (intersect the shape with a
[`Cuboid`](@ref) instead; the bounding boxes of rotated and combined shapes are conservative). A shape used on a
periodic axis must be open along it (its ends are no boundary; `Cuboid(...; open = ...)`): a shape whose bounding box
is finite along a periodic axis is refused. Keep static obstacles inside the periodic period. The particle grid
checks that the interior agrees at matching samples on the two seam faces. On a non-periodic axis the region must
end inside the box (a
box open along the axis, or a half space the box cuts, would continue into the ghost band): refused here where points
just outside the box faces are interior, and when the particles are generated. The volume of the
region (the shape within the box; [`domain_volume`](@ref)) is computed once here, analytically where the shape
allows it and by [`shape_volume`](@ref) otherwise; pass `volume` if it is known.

The second constructor takes the interior test `is_interior(x)` and tag function `get_tag(x)` directly (no
shape; `shape === nothing`). `get_tag` must return `0` exactly where `is_interior` holds (checked for every particle
when the particles are generated). Such a domain has no wall normals (`NaN`), so conditions that need them refuse it
at grid construction.

# Fields
- `label::GEO`: The geometric identifier (e.g., `Val(:rectangular)`, `Val(:spherical)`, `Val(:shape)`), used
  to dispatch [`domain_volume`](@ref).
- `mins::Space{D, T}`: The minimal bounding box coordinates.
- `maxs::Space{D, T}`: The maximal bounding box coordinates.
- `is_periodic::SVector{D, Bool}`: Periodic boundary flags for each spatial dimension.
- `is_interior::F_Interior`: A function evaluating whether a given coordinate resides within the geometry.
- `get_tag::F_Tag`: A function generating integer boundary tags based on spatial location (`0` inside).
- `bc_map::Dict{Int, AbstractBoundaryCondition}`: A mapping of integer tags to specific boundary condition evaluators.
- `shape::S`: The [`AbstractShape`](@ref) of the region, or `nothing`.
- `volume::T`: The volume of the region within the box at `t = 0` (`NaN` without a shape).
- `pieces::P`: The [`Moving`](@ref) pieces of the shape (a tuple, empty for a static region).
- `piece_of_tag::Vector{Int}`: For every boundary tag (index `tag + 1`) the index of the moving piece it
  belongs to in `pieces`, `0` for a static piece; filled when the particles are generated.

With moving pieces `is_interior(x, t)`, `get_tag(x, t)` and [`wall_geometry`](@ref)`(geom, x, t)` evaluate the
shape at time `t` ([`at_time`](@ref)); the one-argument forms are `t = 0`.
"""
struct GeometricDomain{GEO, D, T, F_Interior, F_Tag, S, P}
    label::GEO
    mins::Space{D, T}
    maxs::Space{D, T}
    is_periodic::SVector{D, Bool}
    is_interior::F_Interior
    get_tag::F_Tag
    bc_map::Dict{Int, AbstractBoundaryCondition}
    shape::S
    volume::T
    pieces::P
    piece_of_tag::Vector{Int}
end

GeometricDomain(label, mins::Space{D, T}, maxs::Space{D, T}, is_periodic::SVector{D, Bool}, is_interior, get_tag,
                bc_map::Dict{Int, AbstractBoundaryCondition}) where {D, T} =
    GeometricDomain(label, mins, maxs, is_periodic, is_interior, get_tag, bc_map, nothing, T(NaN), (), Int[])

# The interior test and tag function of a shape-based domain, callable with and without a time
struct _ShapeInside{S} <: Function
    shape::S
end
(f::_ShapeInside)(pos) = _inside(f.shape, pos)
(f::_ShapeInside)(pos, t) = _inside(at_time(f.shape, t), pos)
struct _ShapeTag{S} <: Function
    shape::S
end
(f::_ShapeTag)(pos) = f(pos, 0)
function (f::_ShapeTag)(pos, t)
    s = at_time(f.shape, t)
    return _inside(s, pos) ? 0 : _checked_tag(boundary_tag(s, pos), pos)
end

"`true` if the domain's shape has [`Moving`](@ref) pieces."
has_moving_pieces(geom::GeometricDomain) = !isempty(geom.pieces)

# The interior test at time `t` (a domain without a shape has no time dependence)
_is_interior(geom::GeometricDomain, pos, t) = geom.shape === nothing ? geom.is_interior(pos) : geom.is_interior(pos, t)

_periodic_flags(is_periodic::Bool, ::Val{D}) where {D} = SVector{D, Bool}(ntuple(_ -> is_periodic, Val(D)))
_periodic_flags(is_periodic::NTuple{D, Bool}, ::Val{D}) where {D} = SVector{D, Bool}(is_periodic)

function GeometricDomain(shape::AbstractShape{D, T};
                         bc_map::Dict{Int, AbstractBoundaryCondition} = Dict{Int, AbstractBoundaryCondition}(),
                         is_periodic::Union{Bool, NTuple{D, Bool}} = false,
                         mins = nothing, maxs = nothing, label = Val(:shape), volume = nothing) where {D, T}
    is_per_svec = _periodic_flags(is_periodic, Val(D))
    bb_lo, bb_hi = bounding_box(shape)
    all(bb_lo .<= bb_hi) ||
        throw(ArgumentError("GeometricDomain: the shape is empty (its bounding box $bb_lo .. $bb_hi is empty, e.g. an " *
                            "intersection of disjoint pieces)"))
    # A periodic axis wraps the region onto itself: the shape must be open along it (unbounded, its ends no boundary).
    # A bounded one (a ball, a closed box) had its far sides coupled through the minimum image.
    for d in 1:D
        (is_per_svec[d] && isfinite(bb_lo[d]) && isfinite(bb_hi[d])) &&
            throw(ArgumentError("GeometricDomain: axis $d is periodic, but the shape is bounded along it (bounding box " *
                                "$(bb_lo[d]) .. $(bb_hi[d])): a shape on a periodic axis must be open along it, e.g. " *
                                "Cuboid(mins, maxs; open = ...) or a combination with such a box"))
    end
    # mins/maxs close the unbounded axes; on bounded ones they may enlarge the box (the lattice is anchored at it),
    # but a box that would crop the shape is refused (the cut would carry no boundary condition)
    for d in 1:D, (lim, bb, below) in ((mins, bb_lo[d], true), (maxs, bb_hi[d], false))
        (lim === nothing || !isfinite(bb)) && continue
        (below ? T(lim[d]) > bb : T(lim[d]) < bb) &&
            throw(ArgumentError("GeometricDomain: mins/maxs ($(lim[d]) on axis $d) crop the shape (bounding box " *
                                "$(bb_lo[d]) .. $(bb_hi[d]); the boxes of rotated and combined shapes are conservative, " *
                                "give one containing it); intersect the shape with a Cuboid to cut it"))
    end
    lo = Space{D, T}(ntuple(d -> mins === nothing ? bb_lo[d] : T(mins[d]), Val(D)))
    hi = Space{D, T}(ntuple(d -> maxs === nothing ? bb_hi[d] : T(maxs[d]), Val(D)))
    (all(isfinite, lo) && all(isfinite, hi)) ||
        throw(ArgumentError("GeometricDomain: the shape is unbounded along some axis (bounding box $bb_lo .. $bb_hi); " *
                            "give mins/maxs, or intersect the shape with a Cuboid"))
    all(lo .<= hi) || throw(ArgumentError("GeometricDomain: mins must not exceed maxs"))
    _check_closed_box(shape, lo, hi, is_per_svec, bb_lo, bb_hi)
    vol = volume === nothing ? _clipped_volume(shape, lo, hi) : T(volume)
    pieces = moving_pieces(shape)
    _check_moving_frames(shape)
    return GeometricDomain(label, lo, hi, is_per_svec, _ShapeInside(shape), _ShapeTag(shape), bc_map, shape, vol, pieces, Int[])
end

# On a non-periodic axis the region must end inside the box: the canvas adds the ghost band beyond it, and a region
# that continues there (a box open along the axis, a half space the box cuts) filled the band with interior particles
# without a boundary condition. Checked where the shape is unbounded, at points just outside the box faces (a grid of
# 3^(D-1) points per face; `get_points` checks the particles themselves). A region inside the box never contains them.
function _check_closed_box(shape::AbstractShape{D, T}, lo, hi, is_per, bb_lo, bb_hi) where {D, T}
    (all(isfinite, bb_lo) && all(isfinite, bb_hi)) && return nothing
    δ = sqrt(eps(T)) * max(one(T), maximum(abs, hi - lo))
    for d in 1:D, upper in (false, true)
        is_per[d] && continue
        for I in CartesianIndices(ntuple(k -> k == d ? (1:1) : (1:3), Val(D)))
            x = Space{D, T}(ntuple(k -> k == d ? (upper ? hi[k] + δ : lo[k] - δ) : lo[k] + I[k] * (hi[k] - lo[k]) / 4, Val(D)))
            _inside(shape, x) && _throw_open_axis(d, x)
        end
    end
    return nothing
end
_throw_open_axis(d, x) =
    throw(ArgumentError("GeometricDomain: the region continues beyond the box along the non-periodic axis $d (e.g. at $x): " *
                        "the ghost band there would hold interior particles without a boundary condition; make the axis " *
                        "periodic, or close the region (intersect the shape with a Cuboid closed along the axis)"))

# The ghosts of a moving piece and its wall velocity use the piece's pose in world coordinates: under `Translated` or
# `Rotated` the pose is in the wrapper's frame (the ghosts rotated about the world origin, 6 spacings off the body).
_check_moving_frames(::AbstractShape) = nothing
_check_moving_frames(u::Union{UnionShape, IntersectionShape}) = foreach(_check_moving_frames, u.shapes)
_check_moving_frames(g::Union{ComplementShape, Tagged}) = _check_moving_frames(g.shape)
function _check_moving_frames(g::Union{Translated, Rotated})
    isempty(moving_pieces(g.shape)) ||
        throw(ArgumentError("GeometricDomain: a Moving piece inside $(nameof(typeof(g))) is not supported (its motion would be " *
                            "applied in the wrapper's frame); put the transformation inside Moving, e.g. " *
                            "Moving(Translated(shape, offset), motion)"))
    return nothing
end

# Boundary tags are positive: `0` marks interior particles (the scheme would update such a ghost without a condition)
function _checked_tag(tag::Integer, pos)
    tag >= 1 || throw(ArgumentError("boundary_tag returned $tag at $pos: boundary tags must be ≥ 1 (0 marks interior points)"))
    return Int(tag)
end

"""
    get_rectangular_domain(::Type{T}, mins, maxs; bc_map, is_periodic = false)

Generates a rectangular `GeometricDomain` instance (the [`Cuboid`](@ref) `mins ≤ x ≤ maxs`, open along the periodic
axes).
- Tags every boundary point with the face it lies outside of: `2d - 1` for the lower and `2d` for the upper face
  of axis `d`, i.e. 1-D: 1 left, 2 right; 2-D: 1 left, 2 right, 3 bottom, 4 top; 3-D: 1/2 at `x = min/max`, 3/4 at
  `y`, 5/6 at `z`. Outside several faces (edges and corners of the ghost band) the one it is farthest outside of
  wins, with the lowest tag among distances tied to round-off (see [`Cuboid`](@ref)). The faces of a periodic
  axis are ignored, so a 2-D channel periodic in x has only the tags 3 and 4. (Up to 0.7.9 the 2-D tag was that
  of the nearest face plane, also measured from inside, so ghosts
  outside one wall but near another plane got the other wall's tag.)
- Up to 0.7.9, 1-D and 3-D boxes tagged every boundary point 1 (both walls of an interval, all faces of a box);
  a map `Dict(1 => bc)` now covers only the lower wall (x-min face): give both, e.g. `Dict(1 => bc, 2 => bc)`.
- The `ParticleGrid` constructor warns when `bc_map` names a tag no boundary particle carries, or when boundary
  particles carry a tag `bc_map` does not cover (they then keep their state, like a Dirichlet condition).
"""
function get_rectangular_domain(
    ::Type{T}, 
    mins::NTuple{D, Real}, 
    maxs::NTuple{D, Real};
    bc_map::Dict{Int, AbstractBoundaryCondition} = Dict{Int, AbstractBoundaryCondition}(),
    is_periodic::Union{Bool, NTuple{D, Bool}} = false
) where {D, T}
    
    is_per = _periodic_flags(is_periodic, Val(D))
    # The box is open along the periodic axes: their ends are no boundary (the former tag function ignored them).
    # The tag rule of `Cuboid` is the former one: the face the point is farthest outside of, the lower tag on ties.
    box = Cuboid{D, T}(mins, maxs; open = Tuple(is_per))
    return GeometricDomain(box; bc_map = bc_map, is_periodic = Tuple(is_per), mins = mins, maxs = maxs,
                           label = Val(:rectangular))
end

"""
    get_spherical_domain(::Type{T}, center, radius; bc_map, is_periodic = false)

Generates a spherical (or circular) `GeometricDomain` instance (the [`Ball`](@ref) of `center` and `radius`).
- Assigns a uniform boundary tag of 1 to all exterior points.
- `is_periodic` must stay `false` on every axis: a ball is bounded, and a shape on a periodic axis must be open along
  it, so a periodic axis is refused (it used to couple opposite sides of the ball through the minimum image).
"""
function get_spherical_domain(
    ::Type{T}, 
    center::NTuple{D, Real}, 
    radius::Real;
    bc_map::Dict{Int, AbstractBoundaryCondition} = Dict{Int, AbstractBoundaryCondition}(),
    is_periodic::Union{Bool, NTuple{D, Bool}} = false
) where {D, T}

    return GeometricDomain(Ball{D, T}(center, radius); bc_map = bc_map, is_periodic = is_periodic, label = Val(:spherical))
end

"""
    ComputationalDomain{D, T}
    ComputationalDomain(geom::GeometricDomain, nominal_dx, interp_range_factor)

A numerical wrapper surrounding the `GeometricDomain` that manages computational padding, canvas expansion, and periodic limits.

# Constructors

    ComputationalDomain(geom, nominal_dx, interp_range_factor)

Constructs the domain by extending the baseline mathematical boundaries out by a specified ghost layer width (dictated by `interp_range_factor`), unless periodicity is explicitly activated. It calculates and stores inverse lengths to assist with rapid periodic distance computations downstream.

# Fields
- `canvas_mins::Space{D, T}`: Expanded minimal coordinates including ghost layers.
- `canvas_maxs::Space{D, T}`: Expanded maximal coordinates including ghost layers.
- `is_periodic::SVector{D, Bool}`: Dimensional periodicity flags.
- `L::Space{D, T}`: The physical lengths of the domain.
- `L_inv::Space{D, T}`: Pre-computed inverse lengths.
- `L_wrap::Space{D, T}`: Pre-computed wrap lengths for periodic distance evaluation.
- `invL_wrap::Space{D, T}`: Pre-computed inverse wrap lengths.
"""
struct ComputationalDomain{D, T}
    canvas_mins::Space{D, T}
    canvas_maxs::Space{D, T}
    is_periodic::SVector{D, Bool}
    L::Space{D, T}
    L_inv::Space{D, T}
    L_wrap::Space{D, T}
    invL_wrap::Space{D, T}
end

function ComputationalDomain(
    geom::GeometricDomain{GEO, D, T},
    nominal_dx::NTuple{D, Real},
    interp_range_factor::Real
) where {D, T, GEO}
    
    is_per_svec = geom.is_periodic
    dxs_f = Space{D, T}(nominal_dx...)
    # Ghost layers are decided per axis: a periodic axis needs none, every other axis needs a band
    # of `interp_range_factor` spacings (mixed periodicity used to drop all ghost layers).
    # `interp_range_factor` is R / max(dx): an axis with a smaller spacing needs more layers to be R thick
    # (it used to get the same number, i.e. a band thinner than R on the finer axis of an anisotropic grid).
    # The product is formed in `T` and pulled down by a few ulps of `T`, so an exact ratio (e.g. 2.5 · 2 = 5)
    # does not get an extra layer from round-off. The coarsest axis as well: `R = 3 · 0.1` gives
    # `R / dx = 3.0000000000000004` and got four layers, the outermost beyond the reach of every interior particle.
    max_dx  = maximum(dxs_f)
    range_f = T(interp_range_factor)
    N_ghost = ntuple(d -> ceil(Int, range_f * (max_dx / dxs_f[d]) * (1 - 4 * eps(T))), Val(D))

    canvas_mins = Space{D, T}(ntuple(d -> is_per_svec[d] ? geom.mins[d] : geom.mins[d] - N_ghost[d] * dxs_f[d], Val(D)))
    canvas_maxs = Space{D, T}(ntuple(d -> is_per_svec[d] ? geom.maxs[d] : geom.maxs[d] + N_ghost[d] * dxs_f[d], Val(D)))
    
    L_physical = geom.maxs - geom.mins
    L_wrap = Space{D, T}(ntuple(d -> is_per_svec[d] ? L_physical[d] : zero(T), Val(D)))
    invL_wrap = Space{D, T}(ntuple(d -> is_per_svec[d] ? one(T) / L_physical[d] : zero(T), Val(D)))
    L_inv = one(T) ./ max.(L_physical, T(1e-12))

    return ComputationalDomain{D, T}(
        canvas_mins, canvas_maxs, is_per_svec, L_physical, L_inv, L_wrap, invL_wrap
    )
end

# =========================================================================
# 3. UNIVERSAL NARROW-BAND POINT GENERATOR
# =========================================================================
# Lattice index `j` (point `canvas_min + j dx`) of the wall at `w`, or -1 if the wall falls between two lattice
# points (the extent is not a multiple of `dx`). The tolerance is the round-off of the ratio only: the rounding of
# `w` and of `canvas_min` (half an ulp each, in units of `dx`; `canvas_min` may lie in the next binade, e.g. below
# a wall at -1 in Float32), of their difference and of the division. An extent that is not a multiple of `dx`
# by more than that is not snapped, however close (as before 0.7.9). A quarter spacing caps the tolerance, so a
# wall is never assigned to a point that is not its own.
function _wall_index(w::T, canvas_min::T, dx::T) where {T}
    r   = (w - canvas_min) / dx
    k   = round(Int, r)
    tol = (2 * (eps(abs(w)) + eps(abs(canvas_min))) + eps(T) * abs(w - canvas_min)) / dx + 4 * eps(T) * abs(r)
    return abs(r - k) <= min(T(0.25), tol) ? k : -1
end

# Cells wrap, shapes do not. At grid construction sample both faces at half the particle spacing,
# including their edges. Moving pieces have a separate check when the boundary is swept.
function _check_static_periodic_seams(geom::GeometricDomain{GEO, D, T}, dx) where {GEO, D, T}
    shape = geom.shape
    shape isa Union{Nothing, Cuboid} && return nothing
    lo, hi = geom.mins, geom.maxs
    for d in 1:D
        geom.is_periodic[d] || continue
        tol = T(1e-6) * dx[d]
        intervals = ntuple(k -> k == d ? 0 : ceil(Int, 2 * (hi[k] - lo[k]) / dx[k]), Val(D))
        for I in CartesianIndices(map(n -> 0:n, intervals))
            x = Space{D, T}(ntuple(Val(D)) do k
                intervals[k] == 0 && return lo[k]
                I[k] == intervals[k] && return hi[k]
                return lo[k] + (hi[k] - lo[k]) * (I[k] / T(intervals[k]))
            end)
            y = Base.setindex(x, hi[d], d)
            phi_x = signed_distance(shape, x)
            phi_y = signed_distance(shape, y)
            (phi_x < -tol && phi_y > tol || phi_y < -tol && phi_x > tol) || continue
            outside = phi_x > tol ? x : y
            has_moving_pieces(geom) && boundary_probe(shape, outside)[4] !== nothing && continue
            throw(ArgumentError("ParticleGrid: the shape disagrees across periodic axis $d at $x and $y. " *
                                "Static obstacles must stay inside the periodic period, with matching interior on its two faces."))
        end
    end
    return nothing
end

# Only known read-only shapes go through the threaded host loops. A tag map can be a
# user callback even in an otherwise built-in tree, and a Moving can call a user pose.
_threadsafe_grid_shape(::Any) = false
_threadsafe_grid_shape(::Union{Cuboid, Ball, HalfSpace, Cylinder, PolylineShape, TriangleSurface}) = true
_threadsafe_grid_shape(s::Union{ComplementShape, Translated, Rotated, Extruded}) = _threadsafe_grid_shape(s.shape)
_threadsafe_grid_shape(s::Tagged) = s.tag isa Int && _threadsafe_grid_shape(s.shape)
_threadsafe_grid_shape(s::Union{UnionShape, IntersectionShape}) = all(_threadsafe_grid_shape, s.shapes)

function _threaded_grid_queries(geom::GeometricDomain{GEO, D, T}, n) where {GEO, D, T}
    return Threads.nthreads() > 1 && n >= 4096 && T <: Union{Float32, Float64} && !has_moving_pieces(geom) &&
           geom.is_interior isa _ShapeInside && geom.is_interior.shape === geom.shape &&
           geom.get_tag isa _ShapeTag && geom.get_tag.shape === geom.shape &&
           _threadsafe_grid_shape(geom.shape)
end

function _foreach_grid_query(body, n, args)
    # Creating Julia tasks advances the caller's RNG state used to seed child
    # tasks, even though it leaves the caller's own random stream alone.
    rng = Random.default_rng()
    state = copy(rng)
    try
        foreach_particle(body, ThreadsBackend(), n, args)
    finally
        copy!(rng, state)
    end
    return nothing
end

@inline function _tag_and_wall!(i, positions, tags, is_boundary, normals, distances, curvatures, geom, n_inner)
    pos = positions[i]
    tag = geom.get_tag(pos)
    tags[i] = tag
    is_boundary[i] = tag != 0
    # Without a shape the independently supplied tag and interior callbacks must agree.
    (geom.shape === nothing && (tag == 0) != (i <= n_inner)) &&
        throw(ArgumentError("GeometricDomain: get_tag($pos) = $tag, but is_interior($pos) = $(i <= n_inner): the tag " *
                            "function must return 0 exactly at interior points and a boundary tag ≥ 1 everywhere else"))
    normals[i], distances[i], curvatures[i] = _ghost_geometry_curv(geom, pos)
    return nothing
end

@enum _LatticeClass::UInt8 _LATTICE_INTERIOR _LATTICE_NEAR_WALL _LATTICE_GHOST

@inline function _classify_lattice(geom, wrap, lattice, jitter, h_snap)
    pos = wrap(lattice + jitter)
    geom.is_interior(pos) && return pos, _LATTICE_INTERIOR
    if !iszero(jitter) && geom.is_interior(lattice)
        # The jitter carried an interior lattice point (e.g. one on a wall) across the wall: it is reflected
        # back inside instead of becoming a ghost that sits almost on the wall. Such ghosts (about half of a
        # jittered wall row, down to 1e-3 dx outside) are slaved to the interior next to them every stage;
        # with them MirrorBC did not converge (channel along a wall, N = 20/40/80: max error 0.32/0.62/0.35)
        # and OutflowBC lost accuracy (0.23 at N = 80), without them both converge (0.28/0.062/0.023 and
        # 0.032, exact ghosts 0.026).
        return _reflect_inside(geom, pos, lattice, wrap), _LATTICE_INTERIOR
    end
    # The signed distance can be a lower bound outside a combined shape.
    geom.shape !== nothing && signed_distance(geom.shape, pos) < h_snap && return pos, _LATTICE_NEAR_WALL
    return pos, _LATTICE_GHOST
end

@inline _lattice_jitter(rng, rand_f::Space{D, T}) where {D, T} =
    Space{D, T}(ntuple(@inline(d -> rand_f[d] * (rand(rng, T) * 2 - 1)), Val(D)))

@inline function _classify_lattice!(i, positions, classes, jitters, indices, offset, lattice_at, geom, wrap, h_snap)
    positions[i], classes[i] = _classify_lattice(geom, wrap, lattice_at(indices[offset + i]), jitters[i], h_snap)
    return nothing
end

function _classify_lattice_chunks!(inner, near_wall, ghosts, indices, lattice_at, geom, wrap, h_snap, rng, rand_f)
    # Bound scratch independently of the canvas size. Draw even zero-amplitude jitters
    # on the caller's task and compact in the original Cartesian order after each launch.
    chunk_size = min(length(indices), 16_384)
    positions = similar(inner, chunk_size)
    classes = Vector{_LatticeClass}(undef, chunk_size)
    jitters = similar(positions)
    for offset in 0:chunk_size:(length(indices) - 1)
        n = min(chunk_size, length(indices) - offset)
        for i in 1:n
            jitters[i] = _lattice_jitter(rng, rand_f)
        end
        args = (positions, classes, jitters, indices, offset, lattice_at, geom, wrap, h_snap)
        _foreach_grid_query(_classify_lattice!, n, args)
        for i in 1:n
            class = classes[i]
            target = class === _LATTICE_INTERIOR ? inner : class === _LATTICE_NEAR_WALL ? near_wall : ghosts
            push!(target, positions[i])
        end
    end
    return nothing
end

"""
    get_points(cd::ComputationalDomain, geom::GeometricDomain; nominal_dx, interp_range_factor, randomness, rng)

Generates a universal narrow-band particle grid utilizing the spatial canvas defined by the computational domain.

# Details
- Generates a baseline Cartesian point cloud separated by `nominal_dx`, applying optional random positional offsets.
- Sorts generated points into interior candidates and ghost candidates using the underlying geometry's `is_interior` functor.
- Filters exterior ghosts aggressively using a cutoff distance dictated by the `interp_range_factor`, yielding an optimized narrow-band boundary layer rather than filling the entire canvas.
- Outputs the filtered particle positions alongside their respective boundary booleans, tags, volumes, effective
  spacing, outward wall normals and signed wall distances (the last two `NaN` for a domain without a shape).
"""
function get_points(
    cd::ComputationalDomain{D, T},
    geom::GeometricDomain{GEO, D, T};
    nominal_dx::NTuple{D, Real},
    interp_range_factor::Real,
    randomness::Tuple = ntuple(i -> zero(T), D),
    rng = Random.default_rng(),
    kwargs...
) where {D, T, GEO}
    
    dxs_f = Space{D, T}(nominal_dx...)
    rand_f = Space{D, T}(randomness...)
    _check_static_periodic_seams(geom, dxs_f)
    
    # Points per axis. On a periodic axis the end point coincides with the start point after
    # wrapping, so it is not generated (otherwise the seam particle would exist twice).
    Ns_total = ntuple(Val(D)) do d
        n = max(1, round(Int, (cd.canvas_maxs[d] - cd.canvas_mins[d]) / dxs_f[d]))
        cd.is_periodic[d] ? n : n + 1
    end
    _check_period_spacing(cd, dxs_f, Ns_total)
    
    inner_points = Space{D, T}[]
    ghost_candidates = Space{D, T}[]
    
    # The lattice points of a non-periodic wall are put exactly on the wall: `canvas_mins + (I - 1) dx` misses
    # `maxs` by a few ulps for many spacings (e.g. [-1, 1] with dx = 2/30), and the closed-interval classification
    # then made that wall point a ghost while the one on `mins` stayed interior. The wall point is chosen by its
    # index (`_wall_index`), so exactly one lattice point per wall moves and no neighbour of it can land on the
    # wall as well (a tolerance on the distance did that at very fine Float32 resolutions).
    wall_lo = ntuple(d -> cd.is_periodic[d] ? -1 : _wall_index(geom.mins[d], cd.canvas_mins[d], dxs_f[d]), Val(D))
    wall_hi = ntuple(d -> cd.is_periodic[d] ? -1 : _wall_index(geom.maxs[d], cd.canvas_mins[d], dxs_f[d]), Val(D))
    # A jittered point that left a periodic axis belongs to the other end: classifying it before wrapping made it
    # a (frozen) boundary particle at the seam.
    @inline wrap(p) = Space{D, T}(ntuple(@inline(d ->
        cd.is_periodic[d] ? _wrap_periodic(p[d], geom.mins[d], cd.L_wrap[d]) : p[d]), Val(D)))
    @inline lattice_at(I) = Space{D, T}(ntuple(Val(D)) do d
        @inline
        j = I[d] - 1
        j == wall_lo[d] ? geom.mins[d] : j == wall_hi[d] ? geom.maxs[d] : cd.canvas_mins[d] + j * dxs_f[d]
    end)
    # Points less than h/2 outside a wall (shape-based domains) are snapped onto it, see `_snap_near_wall!`
    h_snap = minimum(dxs_f) / 2
    near_wall = Space{D, T}[]
    # An interior point within h/2 of a moving piece (on its face, say, or jittered or reflected next to it) would be
    # covered as soon as the piece moves: it becomes one of the piece's ghosts half a spacing outside instead
    moving = geom.shape !== nothing && has_moving_pieces(geom)
    posed0 = moving ? map(pc -> at_time(pc, zero(T)), geom.pieces) : ()
    function add_interior!(p)
        if moving
            φ, _, _, pc = boundary_probe(geom.shape, p)
            if pc !== nothing && φ > -h_snap
                push!(ghost_candidates, _push_out(geom, p, h_snap, wrap))
                return nothing
            end
            g = φ > -h_snap ? _corner_ghost(geom, posed0, p, h_snap, wrap) : nothing
            g === nothing || (push!(ghost_candidates, g); return nothing)
        end
        push!(inner_points, p)
        return nothing
    end
    indices = CartesianIndices(Ns_total)
    if _threaded_grid_queries(geom, length(indices))
        _classify_lattice_chunks!(inner_points, near_wall, ghost_candidates, indices, lattice_at, geom, wrap,
                                  h_snap, rng, rand_f)
    else
        for I in indices
            lattice = lattice_at(I)
            jitter = _lattice_jitter(rng, rand_f)
            pos, class = _classify_lattice(geom, wrap, lattice, jitter, h_snap)
            if class === _LATTICE_INTERIOR
                add_interior!(pos)
            elseif class === _LATTICE_NEAR_WALL
                push!(near_wall, pos)
            else
                push!(ghost_candidates, pos)
            end
        end
    end

    _snap_near_wall!(inner_points, ghost_candidates, near_wall, geom, h_snap, wrap)
    # (the region must end inside the box on the non-periodic axes, see `_check_closed_box`)
    for p in inner_points, d in 1:D
        cd.is_periodic[d] && continue
        (p[d] < geom.mins[d] - dxs_f[d] / 2 || p[d] > geom.maxs[d] + dxs_f[d] / 2) && _throw_open_axis(d, p)
    end

    max_dx = maximum(dxs_f)
    cutoff_dist_sq = (T(interp_range_factor) * max_dx + max_dx)^2
    surviving_ghosts = _narrow_band(inner_points, ghost_candidates, cutoff_dist_sq)

    positions = vcat(inner_points, surviving_ghosts)
    N = length(positions)
    
    is_boundary = zeros(Bool, N)  # one byte per particle for independent threaded writes
    tags = zeros(Int, N)
    volumes = fill(prod(dxs_f), N)
    normals = Vector{Space{D, T}}(undef, N)
    wall_distances = Vector{T}(undef, N)
    wall_curvatures = Vector{Space{D, T}}(undef, N)

    args = (positions, tags, is_boundary, normals, wall_distances, wall_curvatures, geom, length(inner_points))
    if _threaded_grid_queries(geom, N)
        _foreach_grid_query(_tag_and_wall!, N, args)
    else
        for i in 1:N
            _tag_and_wall!(i, args...)
        end
    end
    return positions, is_boundary, tags, volumes, Tuple(dxs_f), normals, wall_distances, wall_curvatures
end

# Fills `geom.piece_of_tag` from the ghost particles: the moving piece each tag belongs to. A tag shared by a
# moving piece and a static one (or two moving ones) is refused: the piece's motion is looked up by tag.
function _assign_pieces!(geom::GeometricDomain, positions, tags, is_boundary)
    empty!(geom.piece_of_tag)
    has_moving_pieces(geom) || return nothing
    max_tag = maximum(tags; init = 0)
    resize!(geom.piece_of_tag, max_tag + 1)
    fill!(geom.piece_of_tag, 0)
    seen = falses(max_tag + 1)
    for i in eachindex(positions)
        is_boundary[i] || continue
        _, _, _, pc = boundary_probe(geom.shape, positions[i])
        k = pc === nothing ? 0 : something(findfirst(p -> p === pc, geom.pieces))
        tag = tags[i]
        if seen[tag + 1]
            geom.piece_of_tag[tag + 1] == k ||
                throw(ArgumentError("boundary tag $tag belongs to a moving piece and to another piece: give each moving piece its own tags (Tagged)"))
        else
            seen[tag + 1] = true
            geom.piece_of_tag[tag + 1] = k
        end
    end
    # A moving piece without a single ghost particle would never move anything: its faces coincide with static
    # ones (a piston face on the end of the canvas: the tie goes to the first piece) or it lies outside the band
    for (k, piece) in enumerate(geom.pieces)
        k in geom.piece_of_tag ||
            throw(ArgumentError("moving piece $k ($(typeof(piece.shape).name.name)) has no boundary particles: its faces coincide " *
                                "with those of a static piece (e.g. a piston face on the end of the canvas; extend the canvas beyond " *
                                "the face) or it lies outside the particle band"))
    end
    return nothing
end


"""
    GhostMotion{D, T, L}

The rigid displacement of a boundary piece between two instants, as the kernels see it: a point `x` at the
first instant is at `move(gm, x) = c_to + R (x - c_from)` at the second, a normal `n` at `rotate(gm, n) = R n`,
and the piece's velocity at the world point `x` at the second instant is `velocity(gm, x) = v + Ω (x - c_to)`,
its acceleration `acceleration(gm, x) = a + (Ω̇ + Ω²) (x - c_to)` (`a`, `Ω̇`: the time derivatives of the pose's
`v` and `Ω` at the second instant). `GhostMotion(D, T)` is the identity at rest.
"""
struct GhostMotion{D, T, L}
    R::SMatrix{D, D, T, L}
    c_from::Space{D, T}
    c_to::Space{D, T}
    v::Space{D, T}
    Ω::SMatrix{D, D, T, L}
    a::Space{D, T}
    Ωdot::SMatrix{D, D, T, L}
end
GhostMotion(::Val{D}, ::Type{T}) where {D, T} =
    GhostMotion(SMatrix{D, D, T, D * D}(I), zero(Space{D, T}), zero(Space{D, T}), zero(Space{D, T}), zero(SMatrix{D, D, T, D * D}),
                zero(Space{D, T}), zero(SMatrix{D, D, T, D * D}))
GhostMotion(from::RigidMotion{D, T, L}, to::RigidMotion{D, T, L},
            a::Space{D, T} = zero(Space{D, T}), Ωdot::SMatrix{D, D, T, L} = zero(SMatrix{D, D, T, L})) where {D, T, L} =
    GhostMotion{D, T, L}(to.R * from.R', from.c, to.c, to.v, to.Ω, a, Ωdot)
@inline move(gm::GhostMotion, x) = gm.c_to + gm.R * (x - gm.c_from)
@inline rotate(gm::GhostMotion, n) = gm.R * n
@inline velocity(gm::GhostMotion, x) = gm.v + gm.Ω * (x - gm.c_to)
@inline acceleration(gm::GhostMotion, x) = gm.a + (gm.Ωdot + gm.Ω * gm.Ω) * (x - gm.c_to)

"The displacement of the piece of `tag` from time `t_from` to `t_to` (the identity for static tags)."
function tag_motion(geom::GeometricDomain{GEO, D, T}, tag::Int, t_from, t_to) where {GEO, D, T}
    k = tag + 1 <= length(geom.piece_of_tag) ? geom.piece_of_tag[tag + 1] : 0
    k == 0 && return GhostMotion(Val(D), T)
    m = geom.pieces[k]
    a, Ωdot = _pose_derivatives(m, T(t_to))
    return GhostMotion(pose(m, t_from), pose(m, t_to), a, Ωdot)::GhostMotion{D, T, D * D}
end

# Points within `h_snap` = h/2 outside a wall (curved walls, obstacles and box extents off the lattice, jittered rows
# that the reflection below does not cover) would be ghosts sitting almost on the wall, with a gap of up to h between
# the wall and the first interior particle: the mirror points of the ghosts then fall into that gap, the fit of
# `MirrorBC` extrapolates, and the condition did not converge (a channel wall 0.1h off the lattice row, N = 20/40/80,
# t = 1: max error 0.41/0.67/0.63 against 0.09/0.04/0.016 with exact ghosts). Such a point is snapped onto the wall
# (its nearest wall point) and becomes interior, as the lattice row on a box face does: every ghost is then at least
# h/2 outside and the interior reaches the wall. On an unjittered lattice a snapped point stays at least h/2 from every
# other lattice point; a snapped point that would come within h/4 of an interior particle (jittered or reflected
# ones next to the wall, other snapped points behind corners) is pushed out to h/2 as a ghost instead, also if it
# does not test interior after rounding. Distances are minimum images across periodic seams.
function _snap_near_wall!(inner, ghosts, near, geom::GeometricDomain{GEO, D, T}, h_snap::T, wrap) where {GEO, D, T}
    isempty(near) && return nothing
    cell = h_snap / 2                                  # closer than h/4 is a clash
    # Cells of width >= `cell`; on a periodic axis a whole number of them spans the period and the index wraps
    L  = geom.maxs - geom.mins
    nc = ntuple(d -> geom.is_periodic[d] ? max(1, floor(Int, L[d] / cell)) : 0, Val(D))
    w  = ntuple(d -> geom.is_periodic[d] ? L[d] / nc[d] : cell, Val(D))
    key(p) = ntuple(d -> floor(Int, (p[d] - geom.mins[d]) / w[d]), Val(D))
    wrapkey(k) = ntuple(d -> geom.is_periodic[d] ? mod(k[d], nc[d]) : k[d], Val(D))
    mindist2(a, b) = sum(ntuple(Val(D)) do d
        δ = a[d] - b[d]
        geom.is_periodic[d] && (δ -= L[d] * round(δ / L[d]))
        δ^2
    end)
    taken = Dict{NTuple{D, Int}, Vector{Space{D, T}}}()
    for p in inner                                     # the interior particles next to the wall
        signed_distance(geom.shape, p) > -h_snap && push!(get!(taken, wrapkey(key(p)), Space{D, T}[]), p)
    end
    for pos in near
        n, φ, displacement, plane = _grid_wall_geometry(geom.shape, pos)
        if !(isfinite(φ) && φ < h_snap)
            push!(ghosts, pos)                         # farther than the lower bound suggested
            continue
        end
        s = wrap(pos - (displacement === nothing ? φ * n : displacement))
        if !geom.is_interior(s)                          # rounding
            δ = 64 * eps(T) * max(one(T), maximum(abs, pos))
            s = wrap(pos - (displacement === nothing ? (φ + δ) * n : displacement + δ * n))
        end
        k = key(s)
        clash = any(Iterators.product(ntuple(_ -> -1:1, Val(D))...)) do off
            any(q -> mindist2(q, s) < cell^2, get(taken, wrapkey(ntuple(d -> k[d] + off[d], Val(D))), ()))
        end
        g = has_moving_pieces(geom) ? _corner_ghost(geom, map(pc -> at_time(pc, zero(T)), geom.pieces), s, h_snap, wrap) : nothing
        if boundary_probe(geom.shape, pos)[4] !== nothing
            # A point on a moving piece would be covered as soon as it moves: it becomes a ghost at h/2 instead
            push!(ghosts, _push_out(geom, pos, h_snap, wrap))
        elseif g !== nothing
            push!(ghosts, g)                           # snapped onto a static wall next to a moving face
        elseif !clash && geom.is_interior(s)
            push!(inner, s)
            push!(get!(taken, wrapkey(k), Space{D, T}[]), s)
        else
            push!(ghosts, wrap(pos + (h_snap - plane) * n))
        end
    end
    return nothing
end

# Where a moving face meets a static wall, the wall wins the tie of the nearest surface (distance 0 on the wall row),
# and a point next to the face stayed interior, to be covered at the first step (the sweep warned at a legal step).
# By the pieces' own distances: a point within `h_snap` of a moving piece becomes one of its ghosts, pushed into the
# piece along the piece's normal to `h_snap` outside the region; `nothing` if no piece is that close.
function _corner_ghost(geom::GeometricDomain{GEO, D, T}, posed, p, h_snap::T, wrap) where {GEO, D, T}
    for q in posed
        sq = signed_distance(q, p)
        abs(sq) < h_snap || continue
        w = _face_geometry(q, p)
        n = w === nothing ? boundary_normal(q, p) : w.separate ? w.face_normal : w.normal
        s = _is_interior(geom, wrap(p + h_snap * n), zero(T)) ? -one(T) : one(T)   # the direction out of the region
        return wrap(p + s * (abs(sq) + h_snap) * n)
    end
    return nothing
end

# `pos` moved out of the region along the wall normal until it is `h_snap` outside: one push for a point on a
# face, a second one for a point at a corner (the first push, along one face's normal, slides along the other face)
function _push_out(geom::GeometricDomain{GEO, D, T}, pos, h_snap::T, wrap) where {GEO, D, T}
    p = pos
    for _ in 1:4
        n, φ, _, plane = _grid_wall_geometry(geom.shape, p; project = false)
        φ >= h_snap * (1 - T(1e-6)) && break
        p = wrap(p + (h_snap - plane) * n)
    end
    return p
end

# The mirror image of `pos` behind the wall (a shape-based domain), or the lattice position it was jittered from
# if there is no shape or the mirror image is not interior (a corner)
function _reflect_inside(geom::GeometricDomain, pos, lattice, wrap)
    geom.shape === nothing && return lattice
    n, φ, _, plane = _grid_wall_geometry(geom.shape, pos)
    isfinite(φ) || return lattice
    p = wrap(pos - 2plane * n)
    return geom.is_interior(p) ? p : lattice
end

@inline function _grid_wall_geometry(shape, x; project = true)
    w = _face_geometry(shape, x)
    if w !== nothing && w.separate
        return w.face_normal, w.distance, w.displacement, w.face_distance
    end
    n, φ = project ? _wall_geometry(shape, x, w) : _probe_geometry(shape, x, w)
    return n, φ, nothing, φ
end

@inline _probe_geometry(shape, x, ::Nothing) = (p = boundary_probe(shape, x); (p[2], p[1]))
@inline _probe_geometry(shape, x, w::_FaceGeometry) = (w.normal, w.distance)

"""
    wall_geometry(geom::GeometricDomain, x) -> (normal, distance)

Outward unit wall normal and signed wall distance (negative inside the region) of the point `x`, from the
domain's shape; `NaN`s for a domain without a shape. Stored per particle in `pg.core.normals` and
`pg.core.wall_distances` when a grid is built or particles are inserted, except behind a convex edge or corner
(outside two faces), where a ghost stores the face its tag names instead: that face's normal and the distance to
its plane (see [`MirrorBC`](@ref)).

The signed distance of a combined shape (`max`/`min` of its pieces) is only a bound where several pieces are
active at once: behind a corner formed by two pieces (outside the floor *and* inside the step of a channel, or
outside both faces of a wedge) the nearest piece is not the nearest point of the region. The wall point is
therefore found in two stages: projecting onto the active piece and repeating from there until the projection
lies on the boundary (alternating projections, which reach *a* boundary point but slowly at acute corners and
not necessarily the nearest one at obtuse corners), then moving along the boundary towards `x` (the tangential
part of `x - p`, projected back onto the boundary, with step halving) while that gets closer, which ends at the
nearest point of a face or at the corner. The normal is the direction from that point to `x` and the distance its
length. For a point whose first projection already lies on the boundary (every point of a primitive shape, most
points of a combination) the shape's own normal and distance are returned unchanged. Inside a combination the
distance is the combined signed distance (a bound for unions; no condition reads interior wall data).
"""
wall_geometry(geom::GeometricDomain{GEO, D, T}, x::Space{D, T}) where {GEO, D, T} =
    geom.shape === nothing ? (Space{D, T}(ntuple(_ -> T(NaN), Val(D))), T(NaN)) : _wall_geometry(geom.shape, x)
wall_geometry(geom::GeometricDomain{GEO, D, T}, x::Space{D, T}, t) where {GEO, D, T} =
    geom.shape === nothing ? (Space{D, T}(ntuple(_ -> T(NaN), Val(D))), T(NaN)) : _wall_geometry(at_time(geom.shape, t), x)
function _wall_geometry(shape::AbstractShape{D, T}, x::Space{D, T}, w = nothing) where {D, T}
    n0, φ0 = _probe_geometry(shape, x, w)
    tol = 64 * eps(T) * max(one(T), maximum(abs, x))
    (abs(φ0) <= tol || !isfinite(φ0)) && return (n0, φ0)     # on the boundary, or no boundary at all (all axes open)
    p = x - φ0 * n0
    φp, np, _ = boundary_probe(shape, p)
    abs(φp) <= tol && return (n0, φ0)            # the projection is on the boundary: the piece's values are exact
    p = _onto_boundary(shape, p, tol)
    # Descend along the boundary: at a point of a face the nearest point is where `x - p` is normal to it
    for _ in 1:64
        _, np, _ = boundary_probe(shape, p)
        d  = x - p
        t  = d - sum(d .* np) * np               # tangential part of x - p
        dist2 = sum(abs2, d)
        sum(abs2, t) <= (tol * tol) * max(one(T), dist2) && break
        step, moved = one(T), false
        for _ in 1:30
            q = _onto_boundary(shape, p + step * t, tol)
            if sum(abs2, x - q) < dist2 * (1 - 16 * eps(T))
                p, moved = q, true
                break
            end
            step /= 2
        end
        moved || break                           # a corner (x - p in its normal cone): nothing closer nearby
    end
    d = x - p
    dist = sqrt(sum(abs2, d))
    dist <= tol && return (n0, φ0)
    sgn = φ0 < zero(T) ? -one(T) : one(T)
    return (sgn * d / dist, sgn * dist)
end

# The geometry a particle stores (`pg.core.normals`, `pg.core.wall_distances`): the nearest wall point's
# (`wall_geometry`), except for a point behind a convex corner or edge (outside two faces), which gets the face its
# tag names (the one it is farther outside of): that face's normal, and the distance along it to the face's plane
# through the nearest wall point. A ghost is then reflected in its own face, and the operator of a `MirrorBC` sees
# that face's normal. The point reflection through the corner, with the diagonal normal to it, gave the operator a
# normal that is right for neither face: a slip wall turned the velocity along the wall into the wall at the corner
# with an inflow, and a uniform flow did not survive it. The mirror point now lies behind the other face, outside
# the region, where the fit extrapolates the interior (exactly for linear data).
function _ghost_geometry(geom::GeometricDomain{GEO, D, T}, x::Space{D, T}, t = zero(T)) where {GEO, D, T}
    geom.shape === nothing && return (Space{D, T}(ntuple(_ -> T(NaN), Val(D))), T(NaN))
    shape = at_time(geom.shape, t)
    w = _face_geometry(shape, x)
    n, φ = _wall_geometry(shape, x, w)
    selected_plane = w !== nothing && w.separate
    scale = (_local_face_tolerance(shape) || selected_plane) ? abs(φ) : max(one(T), maximum(abs, x))
    tol = 64 * eps(T) * scale
    (isfinite(φ) && φ > tol) || return (n, φ)
    if selected_plane && w.face_distance > tol
        return (w.face_normal, w.face_distance)
    end
    nf = w === nothing ? boundary_probe(shape, x)[5] : w.face_normal
    c  = sum(n .* nf)
    c >= 1 - T(1e-10) && return (n, φ)         # outside one face: the nearest point lies on it
    φf = φ * c                                 # (x - p) ⋅ n_face: the distance to the face's plane through p
    φf > tol || return (n, φ)                  # (the face's plane does not separate x from p: keep the nearest point)
    return (nf, φf)
end

# `_ghost_geometry` and the selected face curvature, encoded for storage
# (`_encode_curvature`; zero without a shape or a finite distance)
function _ghost_geometry_curv(geom::GeometricDomain{GEO, D, T}, x::Space{D, T}, t = zero(T)) where {GEO, D, T}
    n, φ = _ghost_geometry(geom, x, t)
    (geom.shape === nothing || !isfinite(φ) || D == 1) && return (n, φ, zero(Space{D, T}))
    H = _ghost_hessian(at_time(geom.shape, t), x, x - φ * n)
    return (n, φ, _encode_curvature(H, n))
end

# A boundary point near `p` by alternating projections onto the active piece (converges like cos² of the corner
# angle: up to 512 steps for acute corners; the last iterate is used if it has not converged)
function _onto_boundary(shape::AbstractShape{D, T}, p::Space{D, T}, tol::T) where {D, T}
    for _ in 1:512
        φ, n, _ = boundary_probe(shape, p)
        abs(φ) <= tol && return p
        p = p - φ * n
    end
    return p
end

# Boundary particles whose tag has no condition keep their state (the stage predictor copies `pg.rhos`), and a
# condition whose tag no particle carries does nothing: both are silent, so warn (host side, at grid set-up)
# when a non-empty `bc_map` and the tags of the boundary particles do not match. An empty map (no conditions,
# every boundary particle frozen) is taken as intended. Each mismatch is reported once per session.
const _WARNED_BC_TAGS = Set{Tuple{Vector{Int}, Vector{Int}}}()
const _WARNED_BC_TAGS_LOCK = ReentrantLock()          # grids may be built from several tasks
function _check_bc_tags(geom::GeometricDomain, tags::AbstractVector{Int}, is_boundary::AbstractVector{Bool})
    isempty(geom.bc_map) && return nothing
    carried = sort!(unique(tags[i] for i in eachindex(tags) if is_boundary[i]))
    mapped  = sort!(collect(keys(geom.bc_map)))
    unused, uncovered = setdiff(mapped, carried), setdiff(carried, mapped)
    (isempty(unused) && isempty(uncovered)) && return nothing
    key = (mapped, carried)
    first_time = lock(_WARNED_BC_TAGS_LOCK) do
        key in _WARNED_BC_TAGS ? false : (push!(_WARNED_BC_TAGS, key); true)
    end
    first_time || return nothing
    @warn "bc_map and boundary tags do not match: " *
          (isempty(unused) ? "" : "no boundary particle carries tag(s) $(unused), so their condition is never applied; ") *
          (isempty(uncovered) ? "" : "boundary particles with tag(s) $(uncovered) have no condition and keep their state; ") *
          "the boundary particles carry tag(s) $(carried) (boxes tag the face `2d - 1` / `2d` of axis `d`; up to 0.7.9 1-D and " *
          "3-D boxes tagged every boundary particle 1, see get_rectangular_domain)."
    return nothing
end

# Warnings that are given once per session and key (host side; grids may be built from several tasks)
const _WARNED_ONCE = Set{Any}()
const _WARNED_ONCE_LOCK = ReentrantLock()
_first_warning(key) = lock(() -> key in _WARNED_ONCE ? false : (push!(_WARNED_ONCE, key); true), _WARNED_ONCE_LOCK)

# A periodic axis whose length is not a multiple of the spacing gets `round(L / dx)` points at `dx`: the gap across
# the seam is then `L - (n - 1) dx`, not `dx` (L = 1, dx = 0.3: 0.4). Warned once per length and spacing.
function _check_period_spacing(cd::ComputationalDomain{D, T}, dxs::Space{D, T}, Ns) where {D, T}
    for d in 1:D
        cd.is_periodic[d] || continue
        L, n = cd.L[d], Ns[d]
        abs(L - n * dxs[d]) <= T(1e-3) * dxs[d] && continue
        _first_warning((:period_spacing, d, L, dxs[d])) || continue
        @warn "The periodic length $L of axis $d is not a multiple of the spacing $(dxs[d]): the $n points leave a gap of " *
              "$(L - (n - 1) * dxs[d]) across the seam instead of $(dxs[d]). A commensurate spacing is $(L / n) " *
              "($n points)$(n > 1 ? " or $(L / (n + 1)) ($(n + 1) points)" : ""). Reported once."
    end
    return nothing
end

@inline _wrap_periodic(x::T, lo, L) where {T} = (y = T(lo) + mod(x - T(lo), T(L)); y >= T(lo) + T(L) ? T(lo) : y)

# The ghost candidates within `sqrt(cutoff_sq)` of an interior point, in their original order. Interior
# points are hashed into cells of that width, so only the 3^D surrounding cells are searched and the
# cost is linear in the number of points (the pairwise check was quadratic and dominated 3-D set-ups).
function _narrow_band(inner::Vector{Space{D, T}}, candidates::Vector{Space{D, T}}, cutoff_sq::T) where {D, T}
    survivors = Space{D, T}[]
    (isempty(inner) || isempty(candidates)) && return survivors
    h = sqrt(cutoff_sq)
    origin = reduce((a, b) -> min.(a, b), inner)
    cell_of(p) = ntuple(d -> floor(Int, (p[d] - origin[d]) / h), Val(D))
    cells = Dict{NTuple{D, Int}, Vector{Int}}()
    for (i, p) in enumerate(inner)
        push!(get!(() -> Int[], cells, cell_of(p)), i)
    end
    window = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    for g in candidates
        c = cell_of(g)
        found = false
        for off in window
            lst = get(cells, ntuple(d -> c[d] + off[d], Val(D)), nothing)
            lst === nothing && continue
            for i in lst
                if sum(abs2, g - inner[i]) <= cutoff_sq
                    found = true
                    break
                end
            end
            found && break
        end
        found && push!(survivors, g)
    end
    return survivors
end
