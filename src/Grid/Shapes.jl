export AbstractShape, Cuboid, Ball, HalfSpace, Tagged, Translated, Rotated, complement
export signed_distance, boundary_normal, boundary_tag, bounding_box, shape_volume, boundary_probe, boundary_face_normal, boundary_hessian
export RigidMotion, Moving, translating, rotating, at_time, wall_velocity, wall_acceleration, moving_pieces

# =========================================================================
# SHAPES: signed-distance descriptions of the physical region
# =========================================================================
#
# A shape is a region of space described by its signed distance φ(x): negative inside, zero on the
# boundary, positive outside, |φ| the distance to the nearest boundary point. Everything the boundary
# treatment needs follows from φ: the unit outward normal n = ∇φ, the nearest boundary point x − φ n and
# the mirror image x − 2φ n. Shapes compose by `min`/`max` (union/intersection/difference), move by rigid
# transforms, and carry integer tags for their boundary pieces. The solver never sees anything but the
# functions below, so a region sampled from a CAD model (a level set on a grid) only needs a subtype that
# implements them.

"""
    AbstractShape{D, T}

A region of `D`-dimensional space with element type `T`, described by its signed distance (negative
inside, positive outside). The physical region of a [`GeometricDomain`](@ref) is a shape; ghost particles
lie outside it.

# API
- `signed_distance(shape, x) -> T` (required).
- `bounding_box(shape) -> (mins, maxs)` (required for the region of a domain; may be infinite for pieces
  that are intersected with a bounded one).
- `boundary_normal(shape, x) -> Space{D, T}`: unit gradient of the signed distance, i.e. the outward normal
  of the nearest boundary point. Defaults to central differences of `signed_distance`.
- `boundary_tag(shape, x) -> Int`: the tag of the boundary piece nearest to `x` (a positive integer, used
  for points outside the shape). Defaults to `1`.
- `shape_volume(shape) -> T`: the volume of the region. Defaults to a lattice integration over the bounding
  box.
- `boundary_face_normal(shape, x) -> Space{D, T}`: the normal of the face the tag names (differs from
  `boundary_normal` only behind convex edges). Defaults to `boundary_normal`.
- `boundary_hessian(shape, x) -> SMatrix{D, D, T}`: the curvature of the wall at a wall point (the Hessian of the
  signed distance), handed to boundary operators as `WallPoint.hessian`. Defaults to finite differences of
  `signed_distance` (zero across kinks and on faceted surfaces).
- `boundary_probe(shape, x) -> (φ, n, tag, piece, n_face)`: distance, distance normal, tag, moving piece and face normal in one call. Defaults to calling the functions one by one; define it when they share work.

All of them are evaluated on the host only (when a grid is built, particles are inserted or moving pieces are swept);
kernels read the per-particle normals, distances, curvatures and tags the grid stores.

Built-in shapes: [`Cuboid`](@ref), [`Ball`](@ref), [`HalfSpace`](@ref), [`Cylinder`](@ref), [`Extruded`](@ref), surface meshes ([`TriangleSurface`](@ref), [`PolylineShape`](@ref)); combinations with `union`,
`intersect`, `setdiff` (or `-`) and [`complement`](@ref); [`Translated`](@ref) and [`Rotated`](@ref) copies;
[`Tagged`](@ref) renumbers the boundary tags of a piece.
"""
abstract type AbstractShape{D, T} end

Base.ndims(::AbstractShape{D}) where {D} = D
Base.eltype(::AbstractShape{D, T}) where {D, T} = T

"""
    signed_distance(shape, x) -> T

Signed distance of `x` to the boundary of `shape`: negative inside, zero on the boundary, positive outside.
"""
function signed_distance end

"""
    boundary_normal(shape, x) -> Space{D, T}

Unit outward normal of the boundary piece nearest to `x` (the gradient of the signed distance). For the
built-in shapes it is analytic; the fallback takes central differences of [`signed_distance`](@ref) with a
step of `∛eps(T)` relative to the size of `x`, which is accurate to a few `∛eps(T)²` away from edges.
"""
function boundary_normal(s::AbstractShape{D, T}, x::Space{D, T}) where {D, T}
    h = cbrt(eps(T)) * max(one(T), maximum(abs, x))
    g = Space{D, T}(ntuple(Val(D)) do d
        e = Space{D, T}(ntuple(k -> k == d ? h : zero(T), Val(D)))
        (signed_distance(s, x + e) - signed_distance(s, x - e)) / (2h)
    end)
    return _unit(g)
end

"""
    boundary_tag(shape, x) -> Int

Tag (a positive integer) of the boundary piece of `shape` nearest to `x`. Boxes tag their faces
(`2d - 1` lower, `2d` upper face of axis `d`). Shapes with several faces can define their own tags,
and [`Tagged`](@ref) renumbers them. For points outside a union/intersection the nearest piece is the one whose signed distance is
active (the smallest one in a union, the largest one in an intersection: the piece the point is farthest
outside of). Distances of the same sign within round-off of the extremum tie. The lowest box face tag or
the first shape in a union/intersection wins the tie.
"""
boundary_tag(::AbstractShape, x) = 1

"""
    bounding_box(shape) -> (mins::Space{D, T}, maxs::Space{D, T})

A box containing the shape (infinite entries for unbounded pieces).
"""
function bounding_box end

"""
    shape_volume(shape; samples = 2_000_000) -> T

Volume of the region. Primitives such as [`Cuboid`](@ref), [`Ball`](@ref), [`Cylinder`](@ref) and
[`Extruded`](@ref) have specialized methods, which their translated, rotated and tagged copies reuse.
The fallback integrates the shape on a lattice of about `samples` cubic cells over its bounding box, each
cell counted with the volume fraction `clamp(1/2 - φ/h, 0, 1)` of its centre's signed distance (exact for a
wall parallel to a cell face, second order otherwise: relative errors below 1e-5 in 2-D and 1e-3 in 3-D at
the default for piecewise smooth boundaries). A shape whose bounding box is empty or flat (an intersection of
disjoint or touching pieces) has volume 0. Define a method for shapes whose volume is known.
"""
function shape_volume(s::AbstractShape{D, T}; samples::Int = 2_000_000) where {D, T}
    mins, maxs = bounding_box(s)
    all(isfinite, mins) && all(isfinite, maxs) || throw(ArgumentError("shape_volume: the shape is unbounded"))
    L  = maxs .- mins
    all(>(zero(T)), L) || return zero(T)                   # an empty or flat box (disjoint or touching intersections)
    h0 = (prod(L) / samples)^(1 / D)                      # cubic cells: the fraction below assumes one width
    ns = ntuple(d -> max(2, ceil(Int, L[d] / h0)), Val(D))
    h  = Space{D, T}(ntuple(d -> L[d] / ns[d], Val(D)))
    hm = maximum(h)
    vol_cell = prod(h)
    acc = zero(T)
    for I in CartesianIndices(ns)
        x = Space{D, T}(ntuple(d -> mins[d] + (I[d] - T(0.5)) * h[d], Val(D)))
        acc += clamp(T(0.5) - signed_distance(s, x) / hm, zero(T), one(T))
    end
    return acc * vol_cell
end

# Whether `x` belongs to the region (domains use it for the interior test and the tags). Defaults to
# `signed_distance <= 0`; a ball compares squared distances (see `_inside(::Ball, x)`).
_inside(s::AbstractShape{D, T}, x::Space{D, T}) where {D, T} = signed_distance(s, x) <= zero(T)

# Volume of the shape within the box `lo..hi` (the domain box): the shape's own volume when the box is its
# bounding box (analytic where the shape defines it), the analytic box overlap for a box, else a lattice
# integration of the shape cut by the box. Called once, by the `GeometricDomain` constructor.
function _clipped_volume(s::AbstractShape{D, T}, lo::Space{D, T}, hi::Space{D, T}) where {D, T}
    bb_lo, bb_hi = bounding_box(s)
    # the box contains the (bounded) shape: its own volume, analytic where the shape defines it
    (all(isfinite, bb_lo) && all(isfinite, bb_hi) && all(lo .<= bb_lo) && all(hi .>= bb_hi)) && return T(shape_volume(s))
    return T(shape_volume(intersect(s, Cuboid{D, T}(Tuple(lo), Tuple(hi)))))
end

"""
    boundary_probe(shape, x) -> (φ, n, tag, piece, n_face)

Boundary geometry and ownership near `x`, in one call: the signed distance `φ`, the unit normal `n`
([`boundary_normal`](@ref)), the `tag` ([`boundary_tag`](@ref)), the [`Moving`](@ref) piece the active boundary
belongs to (`nothing` for a static one) and the normal `n_face` of the *face* the tag names
([`boundary_face_normal`](@ref)). The grid build, the wall geometry of the particles and the sweeps of moving pieces
call this function; the default evaluates the four functions one after the other, so a shape needs no method of its
own. Define one when the four share work (a closest-point query on a surface mesh): the values must be those of the
four functions, and `piece` must be `nothing` for a shape of your own (only `Moving` sets it). Composites take the
tuple of their active piece (the one whose distance is in force), so a tag or normal is never taken from another
piece; transformations rotate `n` and `n_face`, a complement negates `φ`, `n` and `n_face`. Host only (`piece` is not
a bits value); kernels read the per-particle arrays the grid fills from it. Curvature is evaluated separately
with [`boundary_hessian`](@ref).
"""
@inline boundary_probe(s::AbstractShape, x) = (signed_distance(s, x), boundary_normal(s, x), boundary_tag(s, x), nothing, boundary_face_normal(s, x))

"""
    boundary_face_normal(shape, x) -> Space{D, T}

The outward unit normal of the boundary *face* that [`boundary_tag`](@ref) names at `x`. The same as
[`boundary_normal`](@ref) (the default) except behind a convex edge or corner of a shape with faces, where `x` lies
outside two faces: there `boundary_normal` points from the edge to `x`, and this is the normal of the face the point is
farther outside of (the one its tag names). A ghost particle there stores this face's normal and the distance to its
plane and is reflected in it (see [`wall_geometry`](@ref)). [`Cuboid`](@ref), [`Cylinder`](@ref) and
[`Extruded`](@ref) define it; a shape of your own with edges should, with the same rule as its tag.
"""
@inline boundary_face_normal(s::AbstractShape, x) = boundary_normal(s, x)

# Distances can lose relative precision when formed by subtracting nearby coordinates. Eight eps cover
# the rounding of the coordinates and the few operations in a distance comparison. Keep the two sides
# of a surface distinct even when the point is within this tolerance of it.
@inline function _distance_tie(a::T, b::T, coord_scale::T) where {T}
    a == b && return true
    gap = abs(a - b)
    return isfinite(gap) && sign(a) == sign(b) && gap <= 8 * eps(T) * max(abs(a), abs(b), coord_scale)
end

# A function evaluated from a string at run time (`build_domain(:shape)`), called through `invokelatest`: a tag or
# motion function defined by `Core.eval` is newer than the running world of the build, and a direct call failed
# with "method too new to be called from this world context"
struct _Latest{F}
    f::F
end
@inline (l::_Latest)(args...) = Base.invokelatest(l.f, args...)

@inline function _unit(g::Space{D, T}) where {D, T}
    n2 = sum(abs2, g)
    n2 > zero(T) || return Space{D, T}(ntuple(k -> k == 1 ? one(T) : zero(T), Val(D)))
    return g / sqrt(n2)
end

_space(::Type{T}, ::Val{D}, x) where {T, D} = Space{D, T}(ntuple(d -> T(x[d]), Val(D)))

# -------------------------------------------------------------------------
# Primitives
# -------------------------------------------------------------------------
"""
    Cuboid(mins, maxs; open = false)

The axis-aligned box `mins ≤ x ≤ maxs`. Its signed distance is exact (Euclidean outside the edges and
corners). The faces are tagged `2d - 1` (lower) and `2d` (upper) for axis `d`; outside several faces the one
the point is farthest outside of decides. Among the faces tied with that distance, the lowest tag wins.
Distances of the same sign tie within `8eps(T)` times the largest magnitude among the distances and
the point's coordinates along the two faces' axes.

`open` (one `Bool` or one per axis) drops the faces of an axis: the box is unbounded along it, which is how
a domain represents a periodic axis (its ends are no boundary).
"""
struct Cuboid{D, T} <: AbstractShape{D, T}
    mins::Space{D, T}
    maxs::Space{D, T}
    open::SVector{D, Bool}
    function Cuboid{D, T}(mins, maxs; open::Union{Bool, NTuple{D, Bool}, SVector{D, Bool}} = false) where {D, T}
        op = open isa Bool ? SVector{D, Bool}(ntuple(_ -> open, Val(D))) : SVector{D, Bool}(open)
        m, M = _space(T, Val(D), mins), _space(T, Val(D), maxs)
        all(m .<= M) || throw(ArgumentError("Cuboid: mins must not exceed maxs"))
        return new{D, T}(m, M, op)
    end
end
function Cuboid(mins::NTuple{D, Real}, maxs::NTuple{D, Real}; open::Union{Bool, NTuple{D, Bool}} = false) where {D}
    T = float(promote_type(typeof.(mins)..., typeof.(maxs)...))
    return Cuboid{D, T}(mins, maxs; open = open)
end
Cuboid(mins::Space{D, T}, maxs::Space{D, T}; open = false) where {D, T} = Cuboid{D, T}(Tuple(mins), Tuple(maxs); open = open)

# Per-axis outside distance (negative inside): max(mins - x, x - maxs); -Inf on open axes.
@inline _box_q(b::Cuboid{D, T}, x::Space{D, T}) where {D, T} =
    Space{D, T}(ntuple(@inline(d -> b.open[d] ? T(-Inf) : max(b.mins[d] - x[d], x[d] - b.maxs[d])), Val(D)))

function signed_distance(b::Cuboid{D, T}, x::Space{D, T}) where {D, T}
    q = _box_q(b, x)
    outside = sqrt(sum(abs2, max.(q, zero(T))))
    return outside + min(maximum(q), zero(T))
end

# Compare each face to the actual maximum so near ties cannot chain across axes. Returns (tag, axis, sign).
@inline function _box_face(b::Cuboid{D, T}, x::Space{D, T}) where {D, T}
    q = _box_q(b, x)
    best = maximum(q)
    best == T(-Inf) && return (0, 1, one(T))
    best_scale = maximum(ntuple(@inline(d -> q[d] == best ? abs(x[d]) : zero(T)), Val(D)))
    tag = minimum(ntuple(Val(D)) do d
        @inline
        b.open[d] && return 2D + 1
        scale = max(abs(x[d]), best_scale)
        _distance_tie(b.mins[d] - x[d], best, scale) && return 2d - 1
        _distance_tie(x[d] - b.maxs[d], best, scale) && return 2d
        return 2D + 1
    end)
    return tag, cld(tag, 2), isodd(tag) ? -one(T) : one(T)
end

boundary_tag(b::Cuboid{D, T}, x::Space{D, T}) where {D, T} = max(_box_face(b, x)[1], 1)

function boundary_normal(b::Cuboid{D, T}, x::Space{D, T}) where {D, T}
    q = _box_q(b, x)
    if maximum(q) > zero(T)             # outside: towards the nearest point of the box
        g = Space{D, T}(ntuple(Val(D)) do d
            @inline
            q[d] > zero(T) ? (x[d] > b.maxs[d] ? q[d] : -q[d]) : zero(T)
        end)
        return _unit(g)
    end
    _, axis, sgn = _box_face(b, x)      # inside (or on the boundary): the nearest face
    return Space{D, T}(ntuple(@inline(d -> d == axis ? sgn : zero(T)), Val(D)))
end

# Outside two faces (an edge or corner of the ghost band) the face the point is farther outside of, the one its
# tag names; inside, and outside one face, the nearest face as `boundary_normal`
@inline function boundary_face_normal(b::Cuboid{D, T}, x::Space{D, T}) where {D, T}
    _, axis, sgn = _box_face(b, x)
    return Space{D, T}(ntuple(@inline(d -> d == axis ? sgn : zero(T)), Val(D)))
end

bounding_box(b::Cuboid{D, T}) where {D, T} = (Space{D, T}(ntuple(d -> b.open[d] ? T(-Inf) : b.mins[d], Val(D))),
                                           Space{D, T}(ntuple(d -> b.open[d] ? T(Inf) : b.maxs[d], Val(D))))
shape_volume(b::Cuboid{D, T}; kwargs...) where {D, T} = any(b.open) ? T(Inf) : prod(b.maxs .- b.mins)

"""
    Ball(center, radius)

The ball `|x - center| ≤ radius` (an interval in 1-D, a disc in 2-D). Boundary tag `1`.
"""
struct Ball{D, T} <: AbstractShape{D, T}
    center::Space{D, T}
    radius::T
    function Ball{D, T}(center, radius) where {D, T}
        radius > 0 || throw(ArgumentError("Ball: the radius must be positive"))
        return new{D, T}(_space(T, Val(D), center), T(radius))
    end
end
function Ball(center::NTuple{D, Real}, radius::Real) where {D}
    T = float(promote_type(typeof.(center)..., typeof(radius)))
    return Ball{D, T}(center, radius)
end
Ball(center::Space{D, T}, radius::Real) where {D, T} = Ball{D, T}(Tuple(center), radius)

signed_distance(b::Ball{D, T}, x::Space{D, T}) where {D, T} = sqrt(sum(abs2, x - b.center)) - b.radius
# Inside test on the squared distance: the `sqrt` of the signed distance rounds points one ulp outside onto the
# sphere (exactly as the spherical domain decided before shapes)
_inside(b::Ball{D, T}, x::Space{D, T}) where {D, T} = sum(abs2, x - b.center) <= b.radius^2
boundary_normal(b::Ball{D, T}, x::Space{D, T}) where {D, T} = _unit(x - b.center)
bounding_box(b::Ball) = (b.center .- b.radius, b.center .+ b.radius)
shape_volume(b::Ball{D, T}; kwargs...) where {D, T} =
    D == 1 ? 2b.radius : D == 2 ? T(π) * b.radius^2 : T(4π / 3) * b.radius^3

"""
    HalfSpace(point, normal)

The half space `(x - point) ⋅ normal ≤ 0` (`normal` is normalised; it points out of the region). Unbounded:
intersect it with a bounded shape to make a domain. Boundary tag `1`.
"""
struct HalfSpace{D, T} <: AbstractShape{D, T}
    point::Space{D, T}
    normal::Space{D, T}
    function HalfSpace{D, T}(point, normal) where {D, T}
        n = _space(T, Val(D), normal)
        sum(abs2, n) > zero(T) || throw(ArgumentError("HalfSpace: the normal must not vanish"))
        return new{D, T}(_space(T, Val(D), point), _unit(n))
    end
end
function HalfSpace(point::NTuple{D, Real}, normal::NTuple{D, Real}) where {D}
    T = float(promote_type(typeof.(point)..., typeof.(normal)...))
    return HalfSpace{D, T}(point, normal)
end
HalfSpace(point::Space{D, T}, normal::Space{D, T}) where {D, T} = HalfSpace{D, T}(Tuple(point), Tuple(normal))

signed_distance(h::HalfSpace{D, T}, x::Space{D, T}) where {D, T} = sum((x - h.point) .* h.normal)
boundary_normal(h::HalfSpace{D, T}, x::Space{D, T}) where {D, T} = h.normal
bounding_box(h::HalfSpace{D, T}) where {D, T} = (Space{D, T}(ntuple(_ -> T(-Inf), Val(D))), Space{D, T}(ntuple(_ -> T(Inf), Val(D))))

# -------------------------------------------------------------------------
# Combinations
# -------------------------------------------------------------------------
struct UnionShape{D, T, S <: Tuple} <: AbstractShape{D, T}
    shapes::S
end
struct IntersectionShape{D, T, S <: Tuple} <: AbstractShape{D, T}
    shapes::S
end
struct ComplementShape{D, T, S <: AbstractShape{D, T}} <: AbstractShape{D, T}
    shape::S
end

function _check_same(shapes::Tuple)
    D, T = ndims(shapes[1]), eltype(shapes[1])
    all(s -> ndims(s) == D && eltype(s) == T, shapes) ||
        throw(ArgumentError("shapes of different dimension or element type cannot be combined"))
    return D, T
end
"""
    union(a::AbstractShape, b::AbstractShape...)

The union of shapes: signed distance `min` over the pieces. Outside the union the nearest piece provides
the normal and the tag. Distances of the same sign within `8eps(T)` times the largest magnitude of the
distances and the point's coordinates tie with the minimum. The first such piece wins.
"""
function Base.union(a::AbstractShape, b::AbstractShape, rest::AbstractShape...)
    shapes = (a, b, rest...)
    D, T = _check_same(shapes)
    return UnionShape{D, T, typeof(shapes)}(shapes)
end
"""
    intersect(a::AbstractShape, b::AbstractShape...)

The intersection of shapes: signed distance `max` over the pieces. Outside the intersection the piece the
point is farthest outside of provides the normal and the tag. Distances of the same sign within `8eps(T)`
times the largest magnitude of the distances and the point's coordinates tie with the maximum. The first
such piece wins.
"""
function Base.intersect(a::AbstractShape, b::AbstractShape, rest::AbstractShape...)
    shapes = (a, b, rest...)
    D, T = _check_same(shapes)
    return IntersectionShape{D, T, typeof(shapes)}(shapes)
end
"""
    complement(a::AbstractShape)

Everything outside `a` (the signed distance changes sign, the normals flip; tags are kept). Unbounded.
`setdiff(a, b...)` and `a - b` are `intersect(a, complement(b)...)`: `a` with the other shapes cut out.
"""
complement(a::AbstractShape{D, T}) where {D, T} = ComplementShape{D, T, typeof(a)}(a)
complement(a::ComplementShape) = a.shape
Base.setdiff(a::AbstractShape, b::AbstractShape, rest::AbstractShape...) = intersect(a, complement(b), map(complement, rest)...)
Base.:-(a::AbstractShape, b::AbstractShape) = setdiff(a, b)

# Evaluate the exact extremum first, then take the first piece tied with it. Recursion over the tuple
# keeps heterogeneous shapes concrete and avoids evaluating geometry on pieces that did not win.
@inline function _select_piece(f::F, shapes, x, pick::P) where {F, P}
    distances = map(@inline(s -> signed_distance(s, x)), shapes)
    return _select_piece(f, shapes, distances, x, reduce(pick, distances), maximum(abs, x))
end
@inline _select_piece(f::F, shapes::Tuple{Any}, distances, x, best, scale) where {F} = f(shapes[1], x)
@inline function _select_piece(f::F, shapes::Tuple, distances, x, best, scale) where {F}
    _distance_tie(distances[1], best, scale) && return f(shapes[1], x)
    return _select_piece(f, Base.tail(shapes), Base.tail(distances), x, best, scale)
end
@inline _dist_select(shapes::Tuple{Any}, x, pick) = signed_distance(shapes[1], x)
@inline _dist_select(shapes::Tuple, x, pick) = pick(signed_distance(shapes[1], x), _dist_select(Base.tail(shapes), x, pick))

@inline boundary_probe(u::UnionShape, x) = _select_piece(boundary_probe, u.shapes, x, min)
@inline boundary_probe(u::IntersectionShape, x) = _select_piece(boundary_probe, u.shapes, x, max)
@inline function boundary_probe(c::ComplementShape, x)
    φ, n, tag, pc, nf = boundary_probe(c.shape, x)
    return (-φ, -n, tag, pc, -nf)
end
signed_distance(u::UnionShape{D, T}, x::Space{D, T}) where {D, T} = _dist_select(u.shapes, x, min)
signed_distance(u::IntersectionShape{D, T}, x::Space{D, T}) where {D, T} = _dist_select(u.shapes, x, max)
signed_distance(c::ComplementShape{D, T}, x::Space{D, T}) where {D, T} = -signed_distance(c.shape, x)
for S in (:UnionShape, :IntersectionShape, :ComplementShape)
    @eval boundary_normal(s::$S{D, T}, x::Space{D, T}) where {D, T} = boundary_probe(s, x)[2]
    @eval boundary_tag(s::$S{D, T}, x::Space{D, T}) where {D, T} = boundary_probe(s, x)[3]
end

function bounding_box(u::UnionShape)
    boxes = map(bounding_box, u.shapes)
    return (reduce((a, b) -> min.(a, b), first.(boxes)), reduce((a, b) -> max.(a, b), last.(boxes)))
end
function bounding_box(u::IntersectionShape)
    boxes = map(bounding_box, u.shapes)
    return (reduce((a, b) -> max.(a, b), first.(boxes)), reduce((a, b) -> min.(a, b), last.(boxes)))
end
bounding_box(c::ComplementShape{D, T}) where {D, T} = (Space{D, T}(ntuple(_ -> T(-Inf), Val(D))), Space{D, T}(ntuple(_ -> T(Inf), Val(D))))

# -------------------------------------------------------------------------
# Decorators: tags and rigid transforms
# -------------------------------------------------------------------------
"""
    Tagged(shape, tag::Int)
    Tagged(shape, f)

`shape` with its boundary tags replaced by `tag`, or renumbered by `f(tag)` (e.g. `t -> t + 4` gives the
faces of an obstacle box the tags 5–8 after the four walls of a 2-D canvas).
"""
struct Tagged{D, T, S <: AbstractShape{D, T}, F} <: AbstractShape{D, T}
    shape::S
    tag::F
    function Tagged{D, T, S, F}(shape::S, tag::F) where {D, T, S <: AbstractShape{D, T}, F}
        tag isa Integer && tag < 1 && throw(ArgumentError("Tagged: boundary tags must be ≥ 1 (0 marks interior points), got $tag"))
        return new{D, T, S, F}(shape, tag)
    end
end
Tagged(shape::AbstractShape{D, T}, tag::Integer) where {D, T} = Tagged{D, T, typeof(shape), Int}(shape, Int(tag))
Tagged(shape::AbstractShape{D, T}, f) where {D, T} = Tagged{D, T, typeof(shape), typeof(f)}(shape, f)
_inside(t::Tagged{D, T}, x::Space{D, T}) where {D, T} = _inside(t.shape, x)
@inline _retag(tag::Int, ::Int) = tag
@inline _retag(f, tag::Int) = Int(f(tag))
signed_distance(t::Tagged{D, T}, x::Space{D, T}) where {D, T} = signed_distance(t.shape, x)
boundary_normal(t::Tagged{D, T}, x::Space{D, T}) where {D, T} = boundary_normal(t.shape, x)
boundary_tag(t::Tagged{D, T}, x::Space{D, T}) where {D, T} = _retag(t.tag, boundary_tag(t.shape, x))
@inline function boundary_probe(t::Tagged, x)
    φ, n, tag, pc, nf = boundary_probe(t.shape, x)
    return (φ, n, _retag(t.tag, tag), pc, nf)
end
bounding_box(t::Tagged) = bounding_box(t.shape)
shape_volume(t::Tagged; kwargs...) = shape_volume(t.shape; kwargs...)

"""
    Translated(shape, offset)

`shape` moved by `offset`.
"""
struct Translated{D, T, S <: AbstractShape{D, T}} <: AbstractShape{D, T}
    shape::S
    offset::Space{D, T}
end
Translated(s::AbstractShape{D, T}, offset) where {D, T} = Translated{D, T, typeof(s)}(s, _space(T, Val(D), offset))
signed_distance(t::Translated{D, T}, x::Space{D, T}) where {D, T} = signed_distance(t.shape, x - t.offset)
boundary_normal(t::Translated{D, T}, x::Space{D, T}) where {D, T} = boundary_normal(t.shape, x - t.offset)
boundary_tag(t::Translated{D, T}, x::Space{D, T}) where {D, T} = boundary_tag(t.shape, x - t.offset)
@inline boundary_probe(t::Translated, x) = boundary_probe(t.shape, x - t.offset)
_inside(t::Translated{D, T}, x::Space{D, T}) where {D, T} = _inside(t.shape, x - t.offset)
bounding_box(t::Translated) = (b = bounding_box(t.shape); (b[1] + t.offset, b[2] + t.offset))
shape_volume(t::Translated; kwargs...) = shape_volume(t.shape; kwargs...)

"""
    Rotated(shape, R::SMatrix; center = 0)
    Rotated(shape, angle; center = 0)                 # 2-D
    Rotated(shape, axis, angle; center = 0)           # 3-D

`shape` rotated by the orthogonal matrix `R` about `center` (a 2-D angle in radians, counter-clockwise, or a
3-D axis and angle build `R`).
"""
struct Rotated{D, T, S <: AbstractShape{D, T}, L} <: AbstractShape{D, T}
    shape::S
    R::SMatrix{D, D, T, L}
    center::Space{D, T}
end
function Rotated(s::AbstractShape{D, T}, R::SMatrix{D, D}; center = ntuple(_ -> 0, Val(D))) where {D, T}
    Rt = SMatrix{D, D, T, D * D}(R)
    maximum(abs, Rt' * Rt - I) <= 100 * eps(T) || throw(ArgumentError("Rotated: R is not orthogonal"))
    return Rotated{D, T, typeof(s), D * D}(s, Rt, _space(T, Val(D), center))
end
function Rotated(s::AbstractShape{2, T}, angle::Real; kwargs...) where {T}
    c, sn = T(cos(angle)), T(sin(angle))
    return Rotated(s, SMatrix{2, 2, T, 4}(c, sn, -sn, c); kwargs...)
end
function Rotated(s::AbstractShape{3, T}, axis, angle::Real; kwargs...) where {T}
    k = _unit(_space(T, Val(3), axis))
    c, sn = T(cos(angle)), T(sin(angle))
    K = SMatrix{3, 3, T, 9}(0, k[3], -k[2], -k[3], 0, k[1], k[2], -k[1], 0)
    return Rotated(s, SMatrix{3, 3, T, 9}(I) + sn * K + (1 - c) * (K * K); kwargs...)
end
@inline _local(r::Rotated, x) = r.R' * (x - r.center) + r.center
_inside(r::Rotated{D, T}, x::Space{D, T}) where {D, T} = _inside(r.shape, _local(r, x))
signed_distance(r::Rotated{D, T}, x::Space{D, T}) where {D, T} = signed_distance(r.shape, _local(r, x))
boundary_normal(r::Rotated{D, T}, x::Space{D, T}) where {D, T} = r.R * boundary_normal(r.shape, _local(r, x))
boundary_tag(r::Rotated{D, T}, x::Space{D, T}) where {D, T} = boundary_tag(r.shape, _local(r, x))
@inline function boundary_probe(r::Rotated, x)
    φ, n, tag, pc, nf = boundary_probe(r.shape, _local(r, x))
    return (φ, r.R * n, tag, pc, r.R * nf)
end
function bounding_box(r::Rotated{D, T}) where {D, T}
    mins, maxs = bounding_box(r.shape)
    (all(isfinite, mins) && all(isfinite, maxs)) || return (Space{D, T}(ntuple(_ -> T(-Inf), Val(D))), Space{D, T}(ntuple(_ -> T(Inf), Val(D))))
    lo, hi = Space{D, T}(ntuple(_ -> T(Inf), Val(D))), Space{D, T}(ntuple(_ -> T(-Inf), Val(D)))
    for I in CartesianIndices(ntuple(_ -> 0:1, Val(D)))
        corner = Space{D, T}(ntuple(d -> I[d] == 0 ? mins[d] : maxs[d], Val(D)))
        y = r.R * (corner - r.center) + r.center
        lo, hi = min.(lo, y), max.(hi, y)
    end
    return (lo, hi)
end
shape_volume(r::Rotated; kwargs...) = shape_volume(r.shape; kwargs...)

# The box overlap of a cuboid (open axes span the domain box), see `_clipped_volume`
function _clipped_volume(c::Cuboid{D, T}, lo::Space{D, T}, hi::Space{D, T}) where {D, T}
    return prod(ntuple(d -> c.open[d] ? hi[d] - lo[d] : max(zero(T), min(c.maxs[d], hi[d]) - max(c.mins[d], lo[d])), Val(D)))
end

# -------------------------------------------------------------------------
# Moving pieces: rigid motions prescribed in time
# -------------------------------------------------------------------------
"""
    RigidMotion(c, R, v, Ω)

The pose and velocity of a rigid body at one instant: a point `y` of the body (in the body's own frame, the
frame its shape is described in) is at `c + R y`, the body's velocity at the world point `x` is `v + Ω (x - c)`
(`v = dc/dt`, `Ω = dR/dt Rᵀ` skew). `RigidMotion(D, T)` is the identity (at rest). The motion of a [`Moving`](@ref)
piece is a function `t -> RigidMotion`; [`translating`](@ref) and [`rotating`](@ref) build the common ones.
"""
struct RigidMotion{D, T, L}
    c::Space{D, T}
    R::SMatrix{D, D, T, L}
    v::Space{D, T}
    Ω::SMatrix{D, D, T, L}
end
RigidMotion(::Val{D}, ::Type{T}) where {D, T} = RigidMotion(zero(Space{D, T}), SMatrix{D, D, T, D * D}(I), zero(Space{D, T}), zero(SMatrix{D, D, T, D * D}))
RigidMotion(D::Int, ::Type{T} = Float64) where {T} = RigidMotion(Val(D), T)

"The world position of the body point `y`."
@inline body_to_world(m::RigidMotion, y) = m.c + m.R * y
"The body-frame coordinates of the world point `x`."
@inline world_to_body(m::RigidMotion, x) = m.R' * (x - m.c)
"The body's velocity at the world point `x`."
@inline body_velocity(m::RigidMotion, x) = m.v + m.Ω * (x - m.c)

"""
    translating(velocity) -> motion

The motion of a body translating at the constant `velocity`: `t -> RigidMotion(velocity t, I, velocity, 0)`.
"""
function translating(velocity)
    v = Space{length(velocity), float(eltype(velocity))}(velocity...)
    D, T = length(v), eltype(v)
    Id, Z = SMatrix{D, D, T, D * D}(I), zero(SMatrix{D, D, T, D * D})
    return t -> RigidMotion(v * T(t), Id, v, Z)
end

"""
    rotating(ω; center = 0) -> motion           # 2-D: angular rate ω (counter-clockwise)
    rotating(axis, ω; center = 0) -> motion     # 3-D

The motion of a body rotating at the constant angular rate `ω` about `center` (in its body frame).
"""
function rotating(ω::Real; center = (0.0, 0.0))
    T  = float(promote_type(typeof(ω), eltype(center)))
    c0 = Space{2, T}(center...)
    J  = SMatrix{2, 2, T, 4}(0, 1, -1, 0)
    Ω  = T(ω) * J
    return t -> begin
        θ = T(ω) * T(t)
        R = SMatrix{2, 2, T, 4}(cos(θ), sin(θ), -sin(θ), cos(θ))
        c = c0 - R * c0                       # x(t) = c0 + R (y - c0)
        RigidMotion(c, R, -Ω * R * c0, Ω)
    end
end
function rotating(axis, ω::Real; center = (0.0, 0.0, 0.0))
    T  = float(promote_type(typeof(ω), eltype(center), eltype(axis)))
    c0 = Space{3, T}(center...)
    k  = _unit(Space{3, T}(axis...))
    K  = SMatrix{3, 3, T, 9}(0, k[3], -k[2], -k[3], 0, k[1], k[2], -k[1], 0)
    Ω  = T(ω) * K
    return t -> begin
        θ = T(ω) * T(t)
        R = SMatrix{3, 3, T, 9}(I) + sin(θ) * K + (1 - cos(θ)) * (K * K)
        c = c0 - R * c0
        RigidMotion(c, R, -Ω * R * c0, Ω)
    end
end

"""
    Moving(shape, motion)

`shape` moved rigidly by `motion(t)::RigidMotion` (the body frame is the frame `shape` is described in; at
`t = 0` the motion should be the identity). A domain built from a shape with moving pieces moves their ghost
particles with them every stage, removes interior particles they cover and refills the region they leave
(see the docs on moving boundaries). The static methods (`signed_distance(m, x)` etc.) evaluate the piece at
`t = 0`; [`at_time`](@ref) gives the shape at a time. The motion is evaluated at `t ≥ 0` only (also by the
differences that give the piece's acceleration, [`wall_acceleration`](@ref), which are one-sided near `t = 0`), so it
may be undefined before (a `sqrt(t)` ramp). A moving piece must not contain another one. A motion in
another float type than the shape (`rotating(1.0)` on a Float32 shape) is converted to the shape's type.
"""
struct Moving{D, T, S <: AbstractShape{D, T}, F} <: AbstractShape{D, T}
    shape::S
    motion::F
    function Moving{D, T, S, F}(shape::S, motion::F) where {D, T, S <: AbstractShape{D, T}, F}
        isempty(moving_pieces(shape)) || throw(ArgumentError("Moving: the shape of a moving piece must not contain a moving piece"))
        m0 = motion(zero(T))
        m0 isa RigidMotion{D, T} || throw(ArgumentError("Moving: motion(t) must return a RigidMotion{$D, $T}, got $(typeof(m0))"))
        return new{D, T, S, F}(shape, motion)
    end
end
function Moving(shape::AbstractShape{D, T}, motion) where {D, T}
    m0 = motion(zero(T))
    if m0 isa RigidMotion{D} && !(m0 isa RigidMotion{D, T})
        motion = _MotionIn{T}(motion)          # e.g. the Float64 default centre of `rotating` on a Float32 shape
    end
    return Moving{D, T, typeof(shape), typeof(motion)}(shape, motion)
end

# A motion converted to the float type `T` of its shape
struct _MotionIn{T, F}
    motion::F
end
_MotionIn{T}(motion::F) where {T, F} = _MotionIn{T, F}(motion)
function (m::_MotionIn{T})(t) where {T}
    r = m.motion(t)
    D = length(r.c)
    return RigidMotion(Space{D, T}(r.c), SMatrix{D, D, T, D * D}(r.R), Space{D, T}(r.v), SMatrix{D, D, T, D * D}(r.Ω))
end

"The pose of the moving piece `m` at time `t`."
@inline pose(m::Moving{D, T}, t) where {D, T} = m.motion(T(t))::RigidMotion{D, T, D * D}

# A moving piece frozen at one pose (what `at_time` turns `Moving` into); carries the piece for the probe
struct Posed{D, T, S <: AbstractShape{D, T}, L, P} <: AbstractShape{D, T}
    shape::S
    motion::RigidMotion{D, T, L}
    piece::P
end
Posed(m::Moving{D, T}, t) where {D, T} = Posed(m.shape, pose(m, t), m)
_inside(p::Posed{D, T}, x::Space{D, T}) where {D, T} = _inside(p.shape, world_to_body(p.motion, x))
signed_distance(p::Posed{D, T}, x::Space{D, T}) where {D, T} = signed_distance(p.shape, world_to_body(p.motion, x))
boundary_normal(p::Posed{D, T}, x::Space{D, T}) where {D, T} = p.motion.R * boundary_normal(p.shape, world_to_body(p.motion, x))
boundary_tag(p::Posed{D, T}, x::Space{D, T}) where {D, T} = boundary_tag(p.shape, world_to_body(p.motion, x))
@inline function boundary_probe(p::Posed, x)
    φ, n, tag, _, nf = boundary_probe(p.shape, world_to_body(p.motion, x))
    return (φ, p.motion.R * n, tag, p.piece, p.motion.R * nf)
end
function bounding_box(p::Posed{D, T}) where {D, T}
    mins, maxs = bounding_box(p.shape)
    (all(isfinite, mins) && all(isfinite, maxs)) || return (Space{D, T}(ntuple(_ -> T(-Inf), Val(D))), Space{D, T}(ntuple(_ -> T(Inf), Val(D))))
    lo, hi = Space{D, T}(ntuple(_ -> T(Inf), Val(D))), Space{D, T}(ntuple(_ -> T(-Inf), Val(D)))
    for I in CartesianIndices(ntuple(_ -> 0:1, Val(D)))
        y = body_to_world(p.motion, Space{D, T}(ntuple(d -> I[d] == 0 ? mins[d] : maxs[d], Val(D))))
        lo, hi = min.(lo, y), max.(hi, y)
    end
    return (lo, hi)
end
shape_volume(p::Posed; kwargs...) = shape_volume(p.shape; kwargs...)

# The static methods of a moving piece evaluate it at t = 0
for f in (:_inside, :signed_distance, :boundary_normal, :boundary_tag)
    @eval $f(m::Moving{D, T}, x::Space{D, T}) where {D, T} = $f(Posed(m, zero(T)), x)
end
@inline boundary_probe(m::Moving{D, T}, x) where {D, T} = boundary_probe(Posed(m, zero(T)), x)
# The face normal of composites and decorators is the probe's (that of the active piece, transformed)
for S in (:UnionShape, :IntersectionShape, :ComplementShape, :Tagged, :Translated, :Rotated, :Posed, :Moving)
    @eval boundary_face_normal(s::$S{D, T}, x::Space{D, T}) where {D, T} = boundary_probe(s, x)[5]
end
bounding_box(m::Moving{D, T}) where {D, T} = bounding_box(Posed(m, zero(T)))
shape_volume(m::Moving; kwargs...) = shape_volume(m.shape; kwargs...)

"""
    at_time(shape, t) -> shape

The shape with every [`Moving`](@ref) piece frozen at its pose at time `t` (a static shape: all functions
apply). Static shapes are returned as they are.
"""
at_time(s::AbstractShape, t) = s
at_time(m::Moving, t) = Posed(m, t)
at_time(u::UnionShape{D, T}, t) where {D, T} = (sh = map(s -> at_time(s, t), u.shapes); UnionShape{D, T, typeof(sh)}(sh))
at_time(u::IntersectionShape{D, T}, t) where {D, T} = (sh = map(s -> at_time(s, t), u.shapes); IntersectionShape{D, T, typeof(sh)}(sh))
at_time(c::ComplementShape, t) = complement(at_time(c.shape, t))
at_time(g::Tagged, t) = Tagged(at_time(g.shape, t), g.tag)
at_time(g::Translated, t) = Translated(at_time(g.shape, t), g.offset)
at_time(g::Rotated, t) = Rotated(at_time(g.shape, t), g.R; center = g.center)

"""
    moving_pieces(shape) -> Tuple

The [`Moving`](@ref) pieces of a shape, in the order of the tree.
"""
moving_pieces(::AbstractShape) = ()
moving_pieces(m::Moving) = (m,)
moving_pieces(u::Union{UnionShape, IntersectionShape}) = (Iterators.flatten(map(moving_pieces, u.shapes))...,)
moving_pieces(g::Union{ComplementShape, Tagged, Translated, Rotated}) = moving_pieces(g.shape)

"""
    wall_velocity(shape, x, t) -> Space{D, T}

The velocity of the boundary piece of `shape` nearest to `x` at time `t` (zero for a static piece).
"""
function wall_velocity(s::AbstractShape{D, T}, x::Space{D, T}, t) where {D, T}
    _check_moving_frames(s)                   # a pose under Translated/Rotated is in the wrapper's frame
    _, _, _, pc = boundary_probe(at_time(s, t), x)
    pc === nothing && return zero(Space{D, T})
    return body_velocity(pose(pc, t), x)
end

"""
    wall_acceleration(shape, x, t) -> Space{D, T}

The acceleration of the boundary piece of `shape` nearest to `x` at time `t` (zero for a static piece): that of
the body point at `x`, `c̈ + (Ω̇ + Ω²) (x - c)` for the pose `(c, R, v = ċ, Ω)`, with `c̈` and `Ω̇` by central
differences of the pose in `t` (step `δ = ∛eps(T) max(1, |t|)`; exact for the built-in uniform motions), one-sided
(second order, `t`, `t + δ`, `t + 2δ`) for `0 ≤ t < δ`, so that a motion is never evaluated before `t = 0`. A `MirrorBC` operator
receives it in the [`WallPoint`](@ref).
"""
function wall_acceleration(s::AbstractShape{D, T}, x::Space{D, T}, t) where {D, T}
    _check_moving_frames(s)
    _, _, _, pc = boundary_probe(at_time(s, t), x)
    pc === nothing && return zero(Space{D, T})
    m = pose(pc, T(t))
    a, Ωdot = _pose_derivatives(pc, T(t))
    return a + (Ωdot + m.Ω * m.Ω) * (x - m.c)
end

# Time derivatives of a piece's pose: (c̈, Ω̇) at `t` by central differences (exact for the uniform motions). A motion
# is only evaluated at t ≥ 0 (it may be undefined before, e.g. a `sqrt(t)` ramp): within a step of `t = 0` the
# difference is one-sided (second order, also exact for the uniform motions)
function _pose_derivatives(pc::Moving{D, T}, t::T) where {D, T}
    δ = cbrt(eps(T)) * max(one(T), abs(t))
    if zero(T) <= t < δ
        m0, m1, m2 = pose(pc, t), pose(pc, t + δ), pose(pc, t + 2δ)
        return (4 * m1.v - 3 * m0.v - m2.v) / (2δ), (4 * m1.Ω - 3 * m0.Ω - m2.Ω) / (2δ)
    end
    mp, mm = pose(pc, t + δ), pose(pc, t - δ)
    return (mp.v - mm.v) / (2δ), (mp.Ω - mm.Ω) / (2δ)
end

# =========================================================================
# Curvature of the wall: the Hessian of the signed distance at a wall point
# =========================================================================
"""
    boundary_hessian(shape, x) -> SMatrix{D, D, T}

The Hessian ∇∇φ of the signed distance at the wall point `x` (a point of the boundary): the curvature of the wall
there (its shape operator, tangential to the wall). For a unit tangent `t`, `t ⋅ H t > 0` where the boundary bends
towards the outside of the region (concave seen from the region, `+1/r` inside a circle) and `< 0` where it bends away
(`-1/r` around a disc obstacle); zero on a flat wall. The grid evaluates curvature for each ghost on its wall and stores it per
particle (`pg.core.wall_curvatures`) and hands it to the operator of a [`MirrorBC`](@ref) as `WallPoint.hessian`: a
slip wall needs it for the normal momentum of a flow along a curved wall, `∂p/∂n = ρ u_t ⋅ H u_t`.

Analytic for [`Ball`](@ref) and [`Cylinder`](@ref) (zero for [`Cuboid`](@ref), [`HalfSpace`](@ref) and the caps of
cylinders and extrusions); composites take the active piece's, a complement the negative, transformations rotate
it. Every other shape gets second differences of [`signed_distance`](@ref) with three step sizes, and zero where they
disagree (across a kink, the corners of a polygon) or where the radius of curvature is below ten steps: that is zero
on every faceted surface. A shape that knows its curvature (a surface mesh with corner normals, a CAD face) defines a
method; it is called only on the host.
"""
function boundary_hessian(s::AbstractShape{D, T}, x::Space{D, T}) where {D, T}
    # Step for second differences of a distance of size |x| known to eps(T) |x|: (eps |x|)^(1/4) (a step of
    # eps^(1/4) |x| put a Float32 circle about (10, 10) 29 % off)
    h  = (eps(T) * max(one(T), maximum(abs, x)))^(one(T) / 4)
    H1 = _fd_hessian(s, x, h)
    # Across a kink (a corner of a polygon, an edge where two pieces meet) the second differences are of size 1/h and
    # mean nothing. A smooth wall gives the same curvature with the step, its double and its quadruple; near a vertex
    # of a polygon whose edges are not axis-aligned two of the steps could agree by coincidence (a triangle: 1/h
    # curvatures accepted at wall points 1-1.5 steps from the apex), so three must agree, and a radius below ten
    # steps, which this stencil cannot resolve, is dropped as well
    z  = zero(SMatrix{D, D, T, D * D})
    nH = maximum(abs, H1)
    h * nH <= T(0.1) || return z
    tol = T(0.1) * nH + sqrt(eps(T)) / h
    H2 = _fd_hessian(s, x, 2h)
    maximum(abs, H1 - H2) <= tol || return z
    H4 = _fd_hessian(s, x, 4h)
    return maximum(abs, H2 - H4) <= tol ? H1 : z
end
function _fd_hessian(s::AbstractShape{D, T}, x::Space{D, T}, h::T) where {D, T}
    e(i) = Space{D, T}(ntuple(d -> d == i ? h : zero(T), Val(D)))
    φ0 = signed_distance(s, x)
    return SMatrix{D, D, T, D * D}(ntuple(Val(D * D)) do k
        i, j = (k - 1) % D + 1, (k - 1) ÷ D + 1
        i == j ? (signed_distance(s, x + e(i)) - 2φ0 + signed_distance(s, x - e(i))) / h^2 :
                 (signed_distance(s, x + e(i) + e(j)) - signed_distance(s, x + e(i) - e(j)) -
                  signed_distance(s, x - e(i) + e(j)) + signed_distance(s, x - e(i) - e(j))) / (4h^2)
    end)
end
boundary_hessian(::Union{Cuboid{D, T}, HalfSpace{D, T}}, x::Space{D, T}) where {D, T} = zero(SMatrix{D, D, T, D * D})
function boundary_hessian(b::Ball{D, T}, x::Space{D, T}) where {D, T}
    r = x - b.center
    ρ = sqrt(sum(abs2, r))
    ρ > zero(T) || return zero(SMatrix{D, D, T, D * D})
    u = r / ρ
    return (SMatrix{D, D, T, D * D}(I) - u * u') / ρ
end
boundary_hessian(u::UnionShape{D, T}, x::Space{D, T}) where {D, T} = _select_piece(boundary_hessian, u.shapes, x, min)
boundary_hessian(u::IntersectionShape{D, T}, x::Space{D, T}) where {D, T} = _select_piece(boundary_hessian, u.shapes, x, max)
boundary_hessian(c::ComplementShape{D, T}, x::Space{D, T}) where {D, T} = -boundary_hessian(c.shape, x)
boundary_hessian(t::Tagged{D, T}, x::Space{D, T}) where {D, T} = boundary_hessian(t.shape, x)
boundary_hessian(t::Translated{D, T}, x::Space{D, T}) where {D, T} = boundary_hessian(t.shape, x - t.offset)
boundary_hessian(r::Rotated{D, T}, x::Space{D, T}) where {D, T} = r.R * boundary_hessian(r.shape, _local(r, x)) * r.R'
boundary_hessian(p::Posed{D, T}, x::Space{D, T}) where {D, T} = p.motion.R * boundary_hessian(p.shape, world_to_body(p.motion, x)) * p.motion.R'
boundary_hessian(m::Moving{D, T}, x::Space{D, T}) where {D, T} = boundary_hessian(Posed(m, zero(T)), x)

# Shapes with new face selection use the probe displacement as the scale for the ghost plane test.
# Combinations inherit it when they contain such a shape. Keep the legacy threshold for existing shapes.
_local_face_tolerance(::AbstractShape) = false
_local_face_tolerance(s::Union{UnionShape, IntersectionShape}) = any(_local_face_tolerance, s.shapes)
_local_face_tolerance(s::Union{Tagged, Translated, Rotated, ComplementShape, Moving, Posed}) =
    _local_face_tolerance(s.shape)

# A wall selection keeps its projection and reflection plane alongside the signed distance.
struct _FaceGeometry{D, T}
    distance::T
    normal::Space{D, T}
    tag::Int
    face_normal::Space{D, T}
    face_distance::T
    displacement::Space{D, T}
    separate::Bool
end
_face_geometry(::AbstractShape, x) = nothing
@inline function _face_geometry(b::Cuboid{D, T}, x::Space{D, T}) where {D, T}
    # On a rounded interior tie the selected plane can be farther away
    # than the minimum used for the signed distance.
    distance = signed_distance(b, x)
    distance < zero(T) || return nothing
    tag, axis, sign = _box_face(b, x)
    offset = sign > zero(T) ? x[axis] - b.maxs[axis] : b.mins[axis] - x[axis]
    offset < distance || return nothing
    n = Space{D, T}(ntuple(d -> d == axis ? sign : zero(T), Val(D)))
    return _FaceGeometry(distance, n, tag, n, offset, offset * n, true)
end
@inline function _face_geometry(s::Tagged, x)
    w = _face_geometry(s.shape, x)
    w === nothing && return nothing
    return _FaceGeometry(w.distance, w.normal, _retag(s.tag, w.tag), w.face_normal, w.face_distance, w.displacement, w.separate)
end
@inline _face_geometry(s::Translated, x) = _face_geometry(s.shape, x - s.offset)
@inline function _face_geometry(s::ComplementShape, x)
    w = _face_geometry(s.shape, x)
    w === nothing && return nothing
    return _FaceGeometry(-w.distance, -w.normal, w.tag, -w.face_normal, -w.face_distance, w.displacement, w.separate)
end
@inline function _rotate_face_geometry(R, w)
    w === nothing && return nothing
    return _FaceGeometry(w.distance, R * w.normal, w.tag, R * w.face_normal, w.face_distance, R * w.displacement, w.separate)
end
@inline _face_geometry(s::Rotated, x) = _rotate_face_geometry(s.R, _face_geometry(s.shape, _local(s, x)))
@inline _face_geometry(s::Posed, x) = _rotate_face_geometry(s.motion.R, _face_geometry(s.shape, world_to_body(s.motion, x)))
@inline _face_geometry(s::Moving{D, T}, x) where {D, T} = _face_geometry(Posed(s, zero(T)), x)
@inline _face_geometry(s::UnionShape, x) = _select_piece(_face_geometry, s.shapes, x, min)
@inline _face_geometry(s::IntersectionShape, x) = _select_piece(_face_geometry, s.shapes, x, max)

# Query x selects the face. The point p on its reflection plane can lie beyond that face's edges.
# Shapes with a face-specific estimate opt in here; the fallback preserves the two-argument wall hook.
_face_hessian(s::AbstractShape, x, p) = nothing
@inline function _ghost_hessian(s, x, p)
    H = _face_hessian(s, x, p)
    return H === nothing ? boundary_hessian(s, p) : H
end
@inline _face_hessian(u::UnionShape, x, p) = _select_piece((s, y) -> _face_hessian(s, y, p), u.shapes, x, min)
@inline _face_hessian(u::IntersectionShape, x, p) = _select_piece((s, y) -> _face_hessian(s, y, p), u.shapes, x, max)
@inline _face_hessian(t::Tagged, x, p) = _face_hessian(t.shape, x, p)
@inline _face_hessian(t::Translated, x, p) = _face_hessian(t.shape, x - t.offset, p - t.offset)
@inline function _face_hessian(c::ComplementShape, x, p)
    H = _face_hessian(c.shape, x, p)
    return H === nothing ? nothing : -H
end
@inline function _face_hessian(r::Rotated, x, p)
    H = _face_hessian(r.shape, _local(r, x), _local(r, p))
    return H === nothing ? nothing : r.R * H * r.R'
end
@inline function _face_hessian(s::Posed, x, p)
    H = _face_hessian(s.shape, world_to_body(s.motion, x), world_to_body(s.motion, p))
    return H === nothing ? nothing : s.motion.R * H * s.motion.R'
end
@inline _face_hessian(m::Moving{D, T}, x, p) where {D, T} = _face_hessian(Posed(m, zero(T)), x, p)

# The stored form of the wall curvature (`pg.core.wall_curvatures`, a `Space{D, T}` per particle like the normals):
# the Hessian in a tangent basis of the normal, 2-D `(t ⋅ H t, 0)`, 3-D `(t₁ ⋅ H t₁, t₁ ⋅ H t₂, t₂ ⋅ H t₂)`, 1-D none.
# The basis is a function of the normal alone, so a rotation of the wall (a moving piece) is a re-encoding with the
# rotated normal (`_rotate_curvature`; nothing to do in 2-D, where t turns with n). Kernel-safe.
@inline _tangent2(n::Space{2, T}) where {T} = Space{2, T}(-n[2], n[1])
@inline function _tangents3(n::Space{3, T}) where {T}
    a = abs.(n)
    e = a[1] <= a[2] && a[1] <= a[3] ? Space{3, T}(1, 0, 0) : a[2] <= a[3] ? Space{3, T}(0, 1, 0) : Space{3, T}(0, 0, 1)
    t1 = cross(n, e)
    t1 = t1 / sqrt(sum(abs2, t1))
    return t1, cross(n, t1)
end
@inline _encode_curvature(H::SMatrix{1, 1, T}, n::Space{1, T}) where {T} = zero(Space{1, T})
@inline _encode_curvature(H::SMatrix{2, 2, T}, n::Space{2, T}) where {T} = (t = _tangent2(n); Space{2, T}(t' * H * t, zero(T)))
@inline function _encode_curvature(H::SMatrix{3, 3, T}, n::Space{3, T}) where {T}
    t1, t2 = _tangents3(n)
    return Space{3, T}(t1' * H * t1, t1' * H * t2, t2' * H * t2)
end
@inline _decode_curvature(c::Space{1, T}, n::Space{1, T}) where {T} = zero(SMatrix{1, 1, T, 1})
@inline _decode_curvature(c::Space{2, T}, n::Space{2, T}) where {T} = (t = _tangent2(n); c[1] * (t * t'))
@inline function _decode_curvature(c::Space{3, T}, n::Space{3, T}) where {T}
    t1, t2 = _tangents3(n)
    return c[1] * (t1 * t1') + c[2] * (t1 * t2' + t2 * t1') + c[3] * (t2 * t2')
end
@inline _rotate_curvature(c::Space{D, T}, n_old, n_new, R) where {D, T} = c
@inline _rotate_curvature(c::Space{3, T}, n_old::Space{3, T}, n_new::Space{3, T}, R) where {T} =
    _encode_curvature(R * _decode_curvature(c, n_old) * R', n_new)
