export Cylinder, Extruded

# =========================================================================
# Cylinders and extrusions: 3-D primitives with a side and two caps
# =========================================================================
#
# Both are a 2-D cross-section (a disc, or any 2-D shape) times an interval of the axis. With q_s the signed distance
# of the cross-section and q_z = max(lo - z, z - hi) the one of the interval, the signed distance is exact:
# sqrt(max(q_s, 0)² + max(q_z, 0)²) + min(max(q_s, q_z), 0) (outside both, the nearest point is the nearest point of
# the cross-section lifted onto the cap plane). Tags, normals and the face normal behind the edges follow the rule
# of `Cuboid`: the face the point is farthest outside of (nearest to, inside) decides, the lowest tag wins a tie.

# The face of a side-and-caps shape at `x` from the side's and caps' distances: (tag, which) with which = 0 for the
# side, 1 for the lower and 2 for the upper cap; ties within `_distance_tie` go to the lowest tag
@inline function _prism_face(qs::T, ql::T, qh::T, side_tag::Int, cap_tags::NTuple{2, Int}, scale::T) where {T}
    best = max(qs, ql, qh)
    tag, which = typemax(Int), 0
    _distance_tie(qs, best, scale) && side_tag < tag && ((tag, which) = (side_tag, 0))
    _distance_tie(ql, best, scale) && cap_tags[1] < tag && ((tag, which) = (cap_tags[1], 1))
    _distance_tie(qh, best, scale) && cap_tags[2] < tag && ((tag, which) = (cap_tags[2], 2))
    tag == typemax(Int) && return (side_tag, 0)        # (NaN distances)
    return (tag, which)
end

@inline _prism_distance(qs::T, qz::T) where {T} = sqrt(max(qs, zero(T))^2 + max(qz, zero(T))^2) + min(max(qs, qz), zero(T))

# -------------------------------------------------------------------------
# Cylinder
# -------------------------------------------------------------------------
"""
    Cylinder(a, b, radius; open = false)

The solid circular cylinder (3-D) of `radius` around the segment from `a` to `b` (any direction; an axis-aligned one
is exact to round-off like a `Cuboid`). Tags: `1` the mantle, `2` the cap at `a`, `3` the cap at `b`. The signed
distance is exact (Euclidean behind the rims); behind a rim (outside the mantle and a cap) the tag and
[`boundary_face_normal`](@ref) name the face the point is farther outside of, the lowest tag on ties, as for
[`Cuboid`](@ref). `open = true` drops the caps: the unbounded cylinder through `a` and `b` (for a periodic pipe;
the domain box then has to be given along the axis). The curvature ([`boundary_hessian`](@ref)) is analytic: `+1/r`
along the circle, zero on the caps; [`shape_volume`](@ref) is `π r² |b - a|`.
"""
struct Cylinder{T} <: AbstractShape{3, T}
    a::Space{3, T}
    axis::Space{3, T}         # unit vector from a to b
    len::T                    # |b - a|
    radius::T
    open::Bool
    function Cylinder{T}(a, b, radius; open::Bool = false) where {T}
        pa, pb = _space(T, Val(3), a), _space(T, Val(3), b)
        all(isfinite, pa) && all(isfinite, pb) || throw(ArgumentError("Cylinder: the endpoints must be finite"))
        d = pb - pa
        len = norm(d)
        isfinite(len) && len > zero(T) || throw(ArgumentError("Cylinder: the endpoints must have finite positive separation"))
        r = T(radius)
        isfinite(r) && r > zero(T) || throw(ArgumentError("Cylinder: the radius must be finite and positive"))
        return new{T}(pa, d / len, len, r, open)
    end
end
function Cylinder(a::NTuple{3, Real}, b::NTuple{3, Real}, radius::Real; open::Bool = false)
    T = float(promote_type(typeof.(a)..., typeof.(b)..., typeof(radius)))
    return Cylinder{T}(a, b, radius; open = open)
end
Cylinder(a::Space{3, T}, b::Space{3, T}, radius::Real; open::Bool = false) where {T} = Cylinder{T}(Tuple(a), Tuple(b), radius; open = open)

# Local coordinates: the radial vector from the axis, its length and the position along the axis
@inline function _cyl_local(c::Cylinder{T}, x::Space{3, T}) where {T}
    w = x - c.a
    z = sum(w .* c.axis)
    r = w - z * c.axis
    ρ = sqrt(sum(abs2, r))
    # The subtraction leaves round-off of order eps(T) * |w| on oblique axes.
    return ρ <= 4eps(T) * maximum(abs, w) ? (zero(r), zero(T), z) : (r, ρ, z)
end
@inline _cyl_caps(c::Cylinder{T}, z::T) where {T} = c.open ? (T(-Inf), T(-Inf)) : (-z, z - c.len)
@inline function _cyl_radial(c::Cylinder{T}, r::Space{3, T}, ρ::T) where {T}
    ρ > zero(T) && return r / ρ
    # on the axis: the first coordinate direction across it (x for a cylinder along z, as the disc of an extrusion)
    e1 = Space{3, T}(1, 0, 0) - c.axis[1] * c.axis
    return sum(abs2, e1) > T(0.25) ? _unit(e1) : _unit(Space{3, T}(0, 1, 0) - c.axis[2] * c.axis)
end

function signed_distance(c::Cylinder{T}, x::Space{3, T}) where {T}
    _, ρ, z = _cyl_local(c, x)
    ql, qh = _cyl_caps(c, z)
    return _prism_distance(ρ - c.radius, max(ql, qh))
end
function _inside(c::Cylinder{T}, x::Space{3, T}) where {T}
    r, _, z = _cyl_local(c, x)
    return sum(abs2, r) <= c.radius^2 && (c.open || (z >= zero(T) && z <= c.len))
end

function boundary_probe(c::Cylinder{T}, x::Space{3, T}) where {T}
    r, ρ, z = _cyl_local(c, x)
    qs = ρ - c.radius
    ql, qh = _cyl_caps(c, z)
    qz = max(ql, qh)
    u  = _cyl_radial(c, r, ρ)
    tag, which = _prism_face(qs, ql, qh, 1, (2, 3), maximum(abs, x))
    nf = which == 0 ? u : which == 1 ? -c.axis : c.axis
    n  = if max(qs, qz) > zero(T)                       # outside: towards the nearest point
        _unit((qs > zero(T) ? qs : zero(T)) * u + (qz > zero(T) ? (ql > qh ? -qz : qz) : zero(T)) * c.axis)
    else
        nf
    end
    return (_prism_distance(qs, qz), n, tag, nothing, nf)
end
boundary_normal(c::Cylinder{T}, x::Space{3, T}) where {T} = boundary_probe(c, x)[2]
boundary_tag(c::Cylinder{T}, x::Space{3, T}) where {T} = boundary_probe(c, x)[3]
boundary_face_normal(c::Cylinder{T}, x::Space{3, T}) where {T} = boundary_probe(c, x)[5]
function boundary_hessian(c::Cylinder{T}, x::Space{3, T}) where {T}
    r, ρ, z = _cyl_local(c, x)
    ql, qh = _cyl_caps(c, z)
    _, which = _prism_face(ρ - c.radius, ql, qh, 1, (2, 3), maximum(abs, x))
    (which == 0 && ρ > zero(T)) || return zero(SMatrix{3, 3, T, 9})
    u = r / ρ
    return (SMatrix{3, 3, T, 9}(I) - c.axis * c.axis' - u * u') / ρ
end
function _face_hessian(c::Cylinder{T}, x, p) where {T}
    _, _, tag, _, u = boundary_probe(c, x)
    tag == 1 || return zero(SMatrix{3, 3, T, 9})
    return (SMatrix{3, 3, T, 9}(I) - c.axis * c.axis' - u * u') / c.radius
end
function bounding_box(c::Cylinder{T}) where {T}
    b = c.a + c.len * c.axis
    ext = Space{3, T}(ntuple(d -> c.radius * hypot(c.axis[mod1(d + 1, 3)], c.axis[mod1(d + 2, 3)]), Val(3)))
    lo, hi = min.(c.a, b) - ext, max.(c.a, b) + ext
    c.open || return (lo, hi)
    return (Space{3, T}(ntuple(d -> c.axis[d] == zero(T) ? lo[d] : T(-Inf), Val(3))),
            Space{3, T}(ntuple(d -> c.axis[d] == zero(T) ? hi[d] : T(Inf), Val(3))))
end
shape_volume(c::Cylinder{T}; kwargs...) where {T} = c.open ? T(Inf) : T(π) * c.radius^2 * c.len

# -------------------------------------------------------------------------
# Extrusion of a 2-D shape
# -------------------------------------------------------------------------
"""
    Extruded(shape2d, axis, lo, hi; cap_tags = (5, 6))
    Extruded(shape2d, axis)

The 3-D prism `{x : x⊥ ∈ shape2d, lo ≤ x[axis] ≤ hi}` of a 2-D shape (any `AbstractShape{2, T}`: boxes, discs,
polygons, their combinations) along the coordinate axis `axis` (1, 2 or 3). The 2-D coordinates `x⊥` are the two other
axes in increasing order (`axis = 3`: `(x, y)`; `axis = 1`: `(y, z)`; `axis = 2`: `(x, z)`). The side faces keep the 2-D
shape's tags, its normals (lifted) and its curvature ([`boundary_hessian`](@ref)); the caps at `lo` and `hi` are tagged
`cap_tags` (default `5` and `6`, after the four faces of a 2-D box, so that a box extruded along `z` is tagged like the
3-D [`Cuboid`](@ref)). The signed distance is exact where the 2-D one is; behind the rims tags and face normals
follow the rule of `Cuboid` (the face the point is farther outside of, the lowest tag on ties). Without `lo` and
`hi` the prism is unbounded along `axis` and has no caps (a periodic axis; the domain box then has to be given along
it). The volume is the 2-D shape's area times `hi - lo`. The 2-D shape must not contain [`Moving`](@ref) pieces.
"""
struct Extruded{T, S <: AbstractShape{2, T}} <: AbstractShape{3, T}
    shape::S
    axis::Int
    lo::T
    hi::T
    cap_tags::NTuple{2, Int}
    function Extruded{T, S}(shape::S, axis::Integer, lo, hi, cap_tags) where {T, S <: AbstractShape{2, T}}
        1 <= axis <= 3 || throw(ArgumentError("Extruded: the axis must be 1, 2 or 3, got $axis"))
        T(lo) <= T(hi) || throw(ArgumentError("Extruded: lo must not exceed hi"))
        all(>=(1), cap_tags) || throw(ArgumentError("Extruded: boundary tags must be ≥ 1 (0 marks interior points), got $cap_tags"))
        isempty(moving_pieces(shape)) || throw(ArgumentError("Extruded: the 2-D shape must not contain moving pieces"))
        return new{T, S}(shape, Int(axis), T(lo), T(hi), (Int(cap_tags[1]), Int(cap_tags[2])))
    end
end
function Extruded(shape::AbstractShape{2, T}, axis::Integer, lo::Real, hi::Real; cap_tags = (5, 6)) where {T}
    (isfinite(lo) && isfinite(hi)) || throw(ArgumentError("Extruded: lo and hi must be finite (leave both out for an unbounded prism)"))
    return Extruded{T, typeof(shape)}(shape, axis, lo, hi, cap_tags)
end
Extruded(shape::AbstractShape{2, T}, axis::Integer; cap_tags = (5, 6)) where {T} =
    Extruded{T, typeof(shape)}(shape, axis, T(-Inf), T(Inf), cap_tags)

_local_face_tolerance(::Union{Cylinder, Extruded}) = true

@inline _ext_axes(e::Extruded) = e.axis == 1 ? (2, 3) : e.axis == 2 ? (1, 3) : (1, 2)
@inline function _ext_split(e::Extruded{T}, x::Space{3, T}) where {T}
    i, j = _ext_axes(e)
    return Space{2, T}(x[i], x[j]), x[e.axis]
end
@inline function _ext_lift(e::Extruded{T}, v::Space{2, T}, w::T) where {T}
    i, j = _ext_axes(e)
    return Space{3, T}(ntuple(d -> d == i ? v[1] : d == j ? v[2] : w, Val(3)))
end
@inline function _extrusion_side(s, y, ::Nothing)
    qs, n, tag, _, nf = boundary_probe(s, y)
    return qs, n, tag, nf
end
@inline _extrusion_side(s, y, w::_FaceGeometry) = (w.distance, w.normal, w.tag, w.face_normal)
@inline _ext_caps(e::Extruded{T}, z::T) where {T} = isinf(e.lo) ? (T(-Inf), T(-Inf)) : (e.lo - z, z - e.hi)

function signed_distance(e::Extruded{T}, x::Space{3, T}) where {T}
    y, z = _ext_split(e, x)
    ql, qh = _ext_caps(e, z)
    return _prism_distance(signed_distance(e.shape, y), max(ql, qh))
end
function _inside(e::Extruded{T}, x::Space{3, T}) where {T}
    y, z = _ext_split(e, x)
    return _inside(e.shape, y) && z >= e.lo && z <= e.hi
end
function _extruded_probe(e::Extruded{T}, x::Space{3, T}, y, z, side) where {T}
    qs, n2, t2, nf2 = _extrusion_side(e.shape, y, side)
    ql, qh = _ext_caps(e, z)
    qz = max(ql, qh)
    # Compare planes at a rim. The selected side can have a different
    # projection from the one defining the cross-section distance.
    side_plane = side === nothing ? qs * sum(n2 .* nf2) : side.face_distance
    # Inside, the finite side can be farther away than the extension of its plane.
    side_priority = qs > zero(T) ? side_plane : qs
    scale = maximum(abs, x)
    tag, which = _prism_face(side_priority, ql, qh, t2, e.cap_tags, scale)
    ez = _ext_lift(e, zero(Space{2, T}), one(T))
    nf = which == 0 ? _ext_lift(e, nf2, zero(T)) : which == 1 ? -ez : ez
    dz = qz > zero(T) ? (ql > qh ? -qz : qz) : zero(T)
    n = if max(qs, qz) > zero(T)
        _unit(_ext_lift(e, (qs > zero(T) ? qs : zero(T)) * n2, dz))
    else
        which == 0 ? _ext_lift(e, n2, zero(T)) : nf
    end
    distance = _prism_distance(qs, qz)
    probe = (distance, n, tag, nothing, nf)
    side === nothing && return probe, which, nothing
    # Inside a capped extrusion, the nearest side and cap projections
    # lie on different walls even if the cross-section has a unique side.
    side_cap_tie = qs < zero(T) && qz < zero(T) && _distance_tie(qs, qz, scale)
    separate = side_cap_tie || (which == 0 && side.separate)
    plane = which == 0 ? side_plane : which == 1 ? ql : qh
    displ = if separate
        which == 0 ? _ext_lift(e, side.displacement, dz) : plane * nf
    else
        distance * n
    end
    return probe, which, _FaceGeometry(distance, n, tag, nf, plane, displ, separate)
end
@inline function _extruded_probe(e::Extruded, x)
    y, z = _ext_split(e, x)
    return _extruded_probe(e, x, y, z, _face_geometry(e.shape, y))
end
boundary_probe(e::Extruded{T}, x::Space{3, T}) where {T} = _extruded_probe(e, x)[1]
boundary_normal(e::Extruded{T}, x::Space{3, T}) where {T} = boundary_probe(e, x)[2]
boundary_tag(e::Extruded{T}, x::Space{3, T}) where {T} = boundary_probe(e, x)[3]
boundary_face_normal(e::Extruded{T}, x::Space{3, T}) where {T} = boundary_probe(e, x)[5]
@inline function _face_geometry(e::Extruded, x)
    y, z = _ext_split(e, x)
    side = _face_geometry(e.shape, y)
    side === nothing && return nothing
    return _exposed_face_geometry(e, x, _extruded_probe(e, x, y, z, side)[3])
end
boundary_hessian(e::Extruded{T}, x::Space{3, T}) where {T} = _extruded_hessian(e, x, x, (s, _, p) -> boundary_hessian(s, p))
_face_hessian(e::Extruded, x, p) = _extruded_hessian(e, x, p, _ghost_hessian)

function _extruded_hessian(e::Extruded{T}, x, p, hessian) where {T}
    _extruded_probe(e, x)[2] == 0 || return zero(SMatrix{3, 3, T, 9})
    y, _ = _ext_split(e, x)
    H2 = hessian(e.shape, y, _ext_split(e, p)[1])
    i, j = _ext_axes(e)
    return SMatrix{3, 3, T, 9}(ntuple(Val(9)) do k
        r, c = (k - 1) % 3 + 1, (k - 1) ÷ 3 + 1
        a = r == i ? 1 : r == j ? 2 : 0
        b = c == i ? 1 : c == j ? 2 : 0
        (a == 0 || b == 0) ? zero(T) : H2[a, b]
    end)
end
function bounding_box(e::Extruded{T}) where {T}
    lo2, hi2 = bounding_box(e.shape)
    return (_ext_lift(e, lo2, e.lo), _ext_lift(e, hi2, e.hi))
end
shape_volume(e::Extruded{T}; kwargs...) where {T} = isinf(e.lo) ? T(Inf) : T(shape_volume(e.shape; kwargs...)) * (e.hi - e.lo)
