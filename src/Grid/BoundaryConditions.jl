export FixedDirichlet, OutflowBC

"""
    FixedDirichlet <: AbstractBoundaryCondition
    (::FixedDirichlet)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t, reference = pg.rhos)

A strict, unchanging boundary condition strategy.

# Callable / Functor

Enforces a static Dirichlet condition upon boundary particles. Iterates over the grid and resets the state of any boundary particle matching the specified `tag` to the state stored in `reference` (`pg.rhos`, or the state array the time stepper advances) at the start of the step. Nothing else writes the state of a boundary
particle (the stage predictor keeps it), so that is its initial state unless the user changes `pg.rhos`.
"""
struct FixedDirichlet <: AbstractBoundaryCondition end

"""
    OutflowBC <: AbstractBoundaryCondition
    (::OutflowBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t, reference = pg.rhos)

A zero-gradient, transmissive boundary condition strategy.

# Callable / Functor

Enforces a zero-gradient outflow utilizing a multi-pass nearest-donor algorithm. 
- Initiates all active interior particles as valid state donors.
- Executes up to 5 symmetrical passes outward, dynamically locating the nearest resolved neighbor using squared distances and copying its state to the target particle.
- Safely falls back to the state in `reference` (`pg.rhos`, or the state array the time stepper advances) at the start of the step for any completely orphaned boundary particles that fail to resolve a donor.
"""
struct OutflowBC <: AbstractBoundaryCondition end

# =========================================================================
# BOUNDARY CONDITION DISPATCHER
# =========================================================================

"""
    apply_boundary_conditions!(pg::ParticleGrid, rhos_buffer, ts, eq, t, reference = pg.rhos)

Iterates over the active boundary condition map stored in the grid's geometry configuration and dispatches the corresponding strategy for each registered domain tag.
The map itself (a `Dict`) stays on the host; the conditions shipped with the package run as kernel
launches, so they work on a grid built with `device_grid` too. `reference` is the state array of the step start
(the time stepper passes its copy), which the conditions that keep or fall back to the initial state of a boundary
particle read ([`FixedDirichlet`](@ref), [`OutflowBC`](@ref)). A user-defined condition is any
`AbstractBoundaryCondition` callable as `(bc)(pg, rhos_buffer, tag, ts, eq, t, reference)`.
"""
function apply_boundary_conditions!(pg::ParticleGrid{D, M, T}, rhos_buffer::AbstractVector{State{M, T}}, ts::TimeStepper, eq::HyperbolicPDE, t::Real,
                                    reference::AbstractVector{State{M, T}} = pg.rhos) where {D, M, T}
    for (tag, bc_functor) in pg.geometry.bc_map
        bc_functor(pg, rhos_buffer, tag, ts, eq, t, reference)
    end
    return nothing
end

# =========================================================================
# CONCRETE BOUNDARY CONDITIONS
# =========================================================================

# 1. Fixed Dirichlet
"""
    (::FixedDirichlet)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t)

Enforces a static Dirichlet condition upon boundary particles. 
- Iterates over the grid and resets the state of any particle matching the specified boundary tag to the state stored in `reference` (the state array at the start of the step; `pg.rhos` in the six-argument form). Nothing else writes the state of a boundary
particle (the stage predictor keeps it), so that is its initial state unless the user changes `pg.rhos`.
"""
function (::FixedDirichlet)(pg::ParticleGrid{D, M, T}, rhos_buffer::AbstractVector{State{M, T}}, tag::Int, ts, eq::HyperbolicPDE, t::Real,
                            reference::AbstractVector{State{M, T}}) where {D, M, T}
    foreach_particle(_dirichlet_body!, get_backend(), pg.meta.N, (rhos_buffer, reference, pg.core.tags, pg.core.is_boundary, tag))
    return nothing
end
(bc::FixedDirichlet)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq::HyperbolicPDE, t::Real) = bc(pg, rhos_buffer, tag, ts, eq, t, pg.rhos)

# Kernel body (see Backend.jl): a tagged boundary particle keeps its initial state.
@inline function _dirichlet_body!(i, buf, rhos, tags, is_boundary, tag)
    (is_boundary[i] && tags[i] == tag) && (buf[i] = rhos[i])
    return nothing
end

# 2. Outflow (Zero-Divergence)
"""
    (::OutflowBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t)

Enforces a zero-gradient outflow boundary condition using a multi-pass nearest-donor algorithm.
- Initiates all active interior particles as valid state donors, and marks boundary particles matching the specific tag as requiring resolution.
- Executes up to 5 symmetrical passes outward, dynamically locating the nearest resolved neighbor using squared distances and copying its state to the target particle.
- Safely falls back to the state in `reference` (the state array at the start of the step; `pg.rhos` in the six-argument form) for any completely orphaned boundary particles that failed to resolve a donor.
"""
function (::OutflowBC)(pg::ParticleGrid{D, M, T}, rhos_buffer::AbstractVector{State{M, T}}, tag::Int, ts, eq::HyperbolicPDE, t::Real,
                       reference::AbstractVector{State{M, T}}) where {D, M, T}
    status = _outflow_search!(_outflow_pass!, pg, rhos_buffer, tag)
    foreach_particle(_outflow_fallback!, get_backend(), pg.meta.N, (rhos_buffer, reference, status))
    return nothing
end

# The donor search of the outflow targets of `tag`: up to 5 passes outward with the pass body `body` (`_outflow_pass!`
# copies the donor's state into `out`, `_outflow_donor_pass!` records the donor in `out`); returns the status array
# (1: donor (interior), 0: unresolved target, -1: other boundary; pass + 1 once resolved in `pass`). Each pass resolves
# from donors of earlier passes only, so no two particles read what another writes.
function _outflow_search!(body::F, pg::ParticleGrid{D, M, T}, out, tag::Int) where {F, D, M, T}
    N       = pg.meta.N
    nb      = pg.neighbor
    status  = pg.shared.int_buffer
    backend = get_backend()
    foreach_particle(_outflow_init!, backend, N, (status, pg.core.tags, pg.core.is_boundary, tag))
    for pass in 1:5
        foreach_particle(body, backend, N, (out, status, nb.ranges, nb.indices, nb.distances, pass, T(Inf)))
        any(==(0), view(status, 1:N)) || break
    end
    return status
end
(bc::OutflowBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq::HyperbolicPDE, t::Real) = bc(pg, rhos_buffer, tag, ts, eq, t, pg.rhos)

# Kernel bodies of the outflow donor search (see Backend.jl).
@inline function _outflow_init!(i, status, tags, is_boundary, tag)
    status[i] = !is_boundary[i] ? 1 : (tags[i] == tag ? 0 : -1)
    return nothing
end

@inline function _outflow_pass!(i, buf, status, nb_slices, nb_indices, dists, pass, inf)
    status[i] == 0 || return nothing
    closest = _outflow_closest(i, status, nb_slices, nb_indices, dists, pass, inf)
    if closest != -1
        buf[i]    = buf[closest]
        status[i] = pass + 1
    end
    return nothing
end
# The nearest neighbour of target `i` resolved before `pass` (a donor or a target of an earlier pass), `-1` if none
@inline function _outflow_closest(i, status, nb_slices, nb_indices, dists, pass, inf)
    closest = -1
    min_d2  = inf
    @inbounds for k in nb_slices[i]
        j = nb_indices[k]
        s = status[j]
        if 0 < s <= pass
            d2 = sum(abs2, dists[k])
            if d2 < min_d2
                min_d2  = d2
                closest = j
            end
        end
    end
    return closest
end

@inline function _outflow_fallback!(i, buf, rhos, status)
    status[i] == 0 && (buf[i] = rhos[i])
    return nothing
end

# The outflow condition of the blocks of a block-major state `Y` (`reference` likewise): the donor search once, on
# the particles (the passes record the donor of every resolved target in `donors` instead of copying a state), then
# every block copies in one launch from the root of the donor chain, the interior particle whose state the passes
# would have copied along it (bit-identical to the passes on every block)
function _outflow_blocks!(pg::ParticleGrid, Y, reference, tag::Int, N::Int, blocks::UnitRange{Int}, donors)
    status = _outflow_search!(_outflow_donor_pass!, pg, donors, tag)
    foreach_block(_outflow_copy!, get_backend(), N, blocks, (PerBlock(Y), PerBlock(reference), status, donors))
    return nothing
end

# Kernel bodies (see Backend.jl): `_outflow_pass!` recording the donor, and the copy of a block from the chain's root
@inline function _outflow_donor_pass!(i, donors, status, nb_slices, nb_indices, dists, pass, inf)
    status[i] == 0 || return nothing
    closest = _outflow_closest(i, status, nb_slices, nb_indices, dists, pass, inf)
    if closest != -1
        donors[i] = closest
        status[i] = pass + 1
    end
    return nothing
end
@inline function _outflow_copy!(i, buf, rhos, status, donors)
    @inbounds begin
        s = status[i]
        if s == 0
            buf[i] = rhos[i]
        elseif s > 1
            j = donors[i]
            while status[j] > 1              # a pass-`p` target's donor was resolved at an earlier pass: ≤ 5 hops
                j = donors[j]
            end
            buf[i] = buf[j]
        end
    end
    return nothing
end
# =========================================================================
# Ghost states from the interior: one-sided fits at the nearest interior particle
# =========================================================================
export ExtrapolationBC, MirrorBC, WallPoint, requires_shape, uses_wall_state

export RigidWallRotation, wall_velocity_field

"""
    RigidWallRotation(center, omega)
    RigidWallRotation(axis_point, axis_direction, omega)

Prescribed rigid rotation velocity in world coordinates, without moving the mesh.
In 2-D, positive angular speed `omega` rotates counterclockwise about `center`.
In 3-D, the velocity at `x` is `omega * (axis × (x - axis_point))`, where
`axis` is the normalized, nonzero `axis_direction`. All parameters must be finite.
The callable computes in the precision of the supplied wall point.
"""
struct RigidWallRotation{D, T, A}
    center::Space{D, T}
    axis::A
    omega::T

    function RigidWallRotation(center, omega::Real)
        c, w = _rotation_parameters(Val(2), center, omega)
        return new{2, typeof(w), Nothing}(c, nothing, w)
    end
    function RigidWallRotation(center, axis_direction, omega::Real)
        axis_direction isa Union{Tuple, AbstractVector} && length(axis_direction) == 3 &&
            all(v -> v isa Real && isfinite(v), axis_direction) ||
            throw(ArgumentError("RigidWallRotation needs a finite, nonzero 3-D axis"))
        c, w = _rotation_parameters(Val(3), center, omega, axis_direction...)
        axis = Space{3, typeof(w)}(axis_direction)
        scale = maximum(abs, axis)
        isfinite(scale) && scale > zero(scale) || throw(ArgumentError("RigidWallRotation needs a finite, nonzero 3-D axis"))
        unit = normalize(axis ./ scale)
        return new{3, typeof(w), typeof(unit)}(c, unit, w)
    end
end

function _rotation_parameters(::Val{D}, center, omega, extra...) where {D}
    center isa Union{Tuple, AbstractVector} && length(center) == D && all(v -> v isa Real, center) ||
        throw(ArgumentError("RigidWallRotation needs a real $D-dimensional center"))
    T = float(promote_type(typeof(omega), map(typeof, Tuple(center))..., map(typeof, extra)...))
    isbitstype(T) || throw(ArgumentError("RigidWallRotation needs fixed-precision parameters"))
    c, w = Space{D, T}(center), T(omega)
    all(isfinite, c) && isfinite(w) || throw(ArgumentError("RigidWallRotation needs a finite center and angular speed"))
    return c, w
end

@inline function (r::RigidWallRotation{2})(x::Space{2, T}) where {T}
    d = x - Space{2, T}(r.center)
    return T(r.omega) * Space{2, T}(-d[2], d[1])
end
@inline (r::RigidWallRotation{3})(x::Space{3, T}) where {T} =
    T(r.omega) * cross(Space{3, T}(r.axis), x - Space{3, T}(r.center))

"""
    wall_velocity_field(op) -> nothing or callable

Return the prescribed velocity field of a stationary wall operator. The default is
`nothing` and [`MirrorBC`](@ref) forwards to its operator. The field must be a pure,
kernel-compilable bits callable from a world-coordinate `Space{D,T}` to a finite
real `D`-vector. Sample at the wall point and project onto its tangent plane. The
operator is responsible for adding that velocity to its ghost-state model.
For a bits operator this hook must depend only on its stored values.
To change a parameter such as the rotation rate, replace the condition in the boundary map.
"""
wall_velocity_field(::Any) = nothing

"""
    wall_velocity_valid(op, eq, w::Space) -> Bool

Optional kernel hook to validate a wall's prescribed emission at the projected
sliding velocity `w`, for example the realizability of a fixed-temperature
Maxwellian in a mirror-only wall. Defaults to `true`. Evaluated at the tagged
ghost feet at setup and on geometry changes, without any gas state.
"""
@inline wall_velocity_valid(op, eq, w::Space) = true

@inline function _wall_sample(field, x::Space{D, T}, n::Space{D, T}) where {D, T}
    raw = field(x)
    (raw isa Union{Tuple, AbstractVector} && length(raw) == D && all(@inline(v -> v isa Real), raw)) ||
        return zero(x), false
    v = Space{D, T}(raw)
    s = v - n * dot(n, v)
    return s, all(isfinite, v) && all(isfinite, s)
end

# Common evaluation for the physics operator and the static emission and load paths.
@inline _wall_sliding_velocity(field, wall) = first(_wall_sample(field, wall.position, wall.normal))

"""
    WallPoint{D, T, L}

The wall as seen from a ghost particle, handed to the operator of a [`MirrorBC`](@ref): `position` (the wall
point the ghost is reflected in), the outward unit `normal` there, the `distance` of the ghost to the wall, the
wall `velocity` and `acceleration` (those of a [`Moving`](@ref) piece at the wall point, [`wall_velocity`](@ref)
and [`wall_acceleration`](@ref); zero for a static wall), the piece's angular velocity as the skew matrix `spin`
(`Ω`: the wall velocity is `w(x) = v + Ω (x - c)`; zero for a static wall) and the `hessian` of the region's signed
distance at the wall point (the wall's curvature: `t ⋅ hessian * t` for a unit tangent `t` is negative where the
wall is convex seen from the region, `-1/r` around a disc obstacle, and positive where it is concave, `+1/r`
inside a circle; zero for a flat wall).

An operator that mirrors the pressure of a fluid at the wall needs the normal momentum balance there, which the
even mirror (`∂p/∂n = 0`) misses at first order at accelerating, rotating or curved walls. Following a fluid
particle along the wall, `(u - w) ⋅ n = 0` gives
`∂p/∂n = -ρ (n ⋅ a + 2 n ⋅ Ω (u - w) - u_r ⋅ hessian * u_r)` with `u_r` the tangential velocity relative to the
wall (for a disc spinning in a gas at rest the three terms cancel). The four- and five-argument constructors leave
the acceleration, spin and curvature zero.
"""
struct WallPoint{D, T, L}
    position::Space{D, T}
    normal::Space{D, T}
    distance::T
    velocity::Space{D, T}
    acceleration::Space{D, T}
    spin::SMatrix{D, D, T, L}
    hessian::SMatrix{D, D, T, L}
end
WallPoint(position::Space{D, T}, normal::Space{D, T}, distance, velocity::Space{D, T},
          acceleration::Space{D, T} = zero(Space{D, T})) where {D, T} =
    WallPoint{D, T, D * D}(position, normal, T(distance), velocity, acceleration,
                           zero(SMatrix{D, D, T, D * D}), zero(SMatrix{D, D, T, D * D}))

"""
    requires_shape(bc::AbstractBoundaryCondition) -> Bool

`true` if the condition reads the wall normals and distances of the particles, which only a domain built from
an [`AbstractShape`](@ref) provides. The `ParticleGrid` constructor refuses such a condition on a domain without
a shape. Defaults to `false`; [`MirrorBC`](@ref) returns `true`.
"""
requires_shape(::AbstractBoundaryCondition) = false

function _check_bc_shape(geom::GeometricDomain)
    geom.shape === nothing || return nothing
    bad = sort!([tag for (tag, bc) in geom.bc_map if requires_shape(bc)])
    isempty(bad) && return nothing
    throw(ArgumentError("the boundary condition(s) of tag(s) $bad need the wall normals of a shape-based domain " *
                        "(GeometricDomain(shape; ...)); this domain was built from an interior test and a tag function"))
end

"""
    ExtrapolationBC(degree = 1)

Transmissive condition of polynomial degree `degree` (0–5; in 3-D at most 3 is used): every boundary particle with the tag takes the value
at its own position of an MLS fit through the interior. The data of the fit are the interior particle nearest
to the boundary particle (the donor, found in its neighbour list and refined by walking the neighbour graph)
and the donor's interior neighbours; the fit is centred at the boundary particle and weighted by the distance
to it with the grid's weight function. It is exact for polynomials up to `degree`, so an outflow of degree `q`
keeps the first `q` derivatives of the interior solution across the boundary, where [`OutflowBC`](@ref) (a
donor copy) kinks it; degree 0 is the weighted average of the data.

The degree is lowered where it is not supported: to the order of the donor particle minus one (MOOD lowered it),
to what the data count carries (1.5× the unknowns, counting the constant term; a donor at a corner with too few
interior neighbours is replaced by its best-supported interior neighbour nearest to the target first), and
whenever the one-sided moment matrix is not positive definite even after the conditional regularisation, or the
fit does not reproduce linear data to `√eps` (a degree the data count carries but the geometry of the data does not
determine, e.g. a cubic from three lattice planes: 3-D, `R = 2.5Δx`). A boundary particle without any interior particle within two hops keeps its state. The condition needs no wall
normals, so it works on every domain.

In Float32, degrees ≥ 3 lose accuracy at the ghosts farthest from the data (a cubic evaluated up to `R + 4Δx` beyond
one-sided data amplifies the round-off: 2-D, degree 3, jittered: 1e-1 relative error, against 1e-3 for degree 2);
use Float64 for them. A degree `q` needs enough interior data within the cutoff: in 1-D `R ≳ (q + 0.5)Δx`
(degree 4 runs as degree 3 at `R = 3.5Δx`).

Extrapolation is an *outflow* condition: the ghost states feed back into the interior scheme through the
stencils of the near-wall particles, and a high-degree one-sided extrapolation amplifies perturbations. At a
wall with tangential flow use [`MirrorBC`](@ref) (whose target point lies inside the cloud); see its docstring
and the docs for the degrees that were found stable.
"""
struct ExtrapolationBC{Q} <: AbstractBoundaryCondition
    function ExtrapolationBC{Q}() where {Q}
        (Q isa Int && 0 <= Q <= 5) || throw(ArgumentError("ExtrapolationBC: the degree must be an integer 0–5, got $Q"))
        return new{Q}()
    end
end
ExtrapolationBC(degree::Int = 1) = ExtrapolationBC{degree}()

"""
    MirrorBC(op = nothing; degree = 1, bounded = true)

Wall condition built from the mirror image: every boundary particle with the tag builds the interior fit of
[`ExtrapolationBC`](@ref) (same donor, data, degree rule and fallbacks) centred at its mirror point
`x - 2 φ n` behind the wall (`φ` its wall distance, `n` the outward normal; both from the domain's shape, see
[`wall_geometry`](@ref)) and stores `op(eq, U, wall::WallPoint)` of the value `U` found there (or
`op(eq, U, wall, U_wall)` with the same fit's value at the wall point, see [`uses_wall_state`](@ref)). The mirror
point lies inside the cloud, so the fit interpolates. Without `op`
the mirrored value itself is used, i.e. an even reflection of every component (a symmetry plane, zero normal
derivative). Physics packages supply the operators of their walls (reflecting the normal velocity for a slip
wall, a Maxwellian for a diffuse kinetic wall, ...); `op` must be a bits-type callable, and the state it
returns is used as it is.

With `bounded` (the default) the mirrored value is clamped, component by component, to the range of the data
of its fit (the donor and its interior neighbours) before `op` is applied: a discrete maximum principle on the
ghost state. It costs accuracy only where the value at the mirror point would lie outside the range of the
interior data around it (an extremum between the data points), and it is what keeps long runs along a wall
bounded: the ghost states feed back into the interior through the stencils of the near-wall particles, and
without the bound that loop grew without limit for degrees ≥ 2 with a 5th-order scheme on jittered clouds
(and slowly for degree 1), while every bounded case stayed below the initial maximum. `bounded = false` gives
the plain fit (exact for polynomials up to `degree` at every ghost).

For a planar wall the mirror point is the exact reflection, so the condition is as accurate as the fit; on a
curved wall the mirror image is second-order accurate. Behind a convex corner or edge (outside two faces) a ghost
is reflected in the face whose tag it carries, the one it lies farther outside of: its stored normal is that face's
and its distance is measured along it, so the mirror point lies behind the other face (outside the region; the fit
extrapolates the interior there, exactly for linear data) and `op` sees that face's normal. (The point reflection
through the corner, with the diagonal normal to it, gave `op` a normal that is right for neither face: a slip wall
turned the velocity along the wall into the wall at the corner with an inflow, and a uniform flow did not survive
the corner.) Requires a shape-based domain ([`requires_shape`](@ref)).
"""
struct MirrorBC{Q, F, B} <: AbstractBoundaryCondition
    op::F
    function MirrorBC{Q, F, B}(op::F) where {Q, F, B}
        (Q isa Int && 0 <= Q <= 5) || throw(ArgumentError("MirrorBC: the degree must be an integer 0–5, got $Q"))
        B isa Bool || throw(ArgumentError("MirrorBC: bounded must be a Bool"))
        isbits(op) || throw(ArgumentError("MirrorBC: the operator must be a bits type (a plain struct or function, no captured arrays)"))
        return new{Q, F, B}(op)
    end
end
MirrorBC(op = nothing; degree::Int = 1, bounded::Bool = true) = MirrorBC{degree, typeof(op), bounded}(op)
requires_shape(::MirrorBC) = true
wall_velocity_field(bc::MirrorBC) = wall_velocity_field(bc.op)

function (bc::ExtrapolationBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t::Real, reference = pg.rhos)
    foreach_particle(_ghost_fit_body!, get_backend(), pg.meta.N, _ghost_fit_args(bc, pg, rhos_buffer, tag, eq, t))
    return nothing
end
function (bc::MirrorBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t::Real, reference = pg.rhos)
    _validate_wall_velocity!(bc, eq, pg, tag, get_backend())
    foreach_particle(_ghost_fit_body!, get_backend(), pg.meta.N, _ghost_fit_args(bc, pg, rhos_buffer, tag, eq, t))
    return nothing
end
# Validate bits conditions once per geometry, tag, operator and equation. Mutable
# conditions can change in place and always need validation. The scratch flag is
# on the grid storage and is written for inactive particles as well.
_validate_wall_velocity!(bc, eq, pg, tag, backend) =
    _validate_wall_velocity!(wall_velocity_field(bc), bc, eq, pg, tag, backend)
_validate_wall_velocity!(::Nothing, bc, eq, pg::ParticleGrid, tag, backend) = nothing
function _validate_wall_velocity!(field, bc, eq, pg::ParticleGrid{D, M, T}, tag, backend,
                                  activate::F = Returns(nothing)) where {D, M, T, F}
    meta = pg.meta
    _wall_velocity_checked(meta, tag, bc, eq) && return nothing
    _piece_of_tag(pg.geometry, tag) == 0 || _moving_wall_field(tag)
    isbits(field) && applicable(field, zero(Space{D, T})) ||
        throw(ArgumentError("wall velocity field on tag $tag must be a bits callable accepting Space{$D,$T}"))
    activate()
    flags = pg.shared.bit_buffer
    AT = _storage_type(pg.rhos)
    foreach_particle(_validate_wall_velocity_body!, backend, pg.meta.N,
                     (flags, pg.core, tag, field, _kernel_op(AT, _wall_op(bc)), kernel_tables(AT, eq)))
    any(view(parent(flags), 1:pg.meta.N)) &&
        throw(ArgumentError("invalid wall velocity or unrealizable wall emission on tag $tag"))
    isbits(bc) && (meta.wall_velocity_checks[tag] = (meta.geometry_version, bc, eq))
    return nothing
end

@inline function _wall_velocity_checked(meta, tag, bc, eq)
    isbits(bc) || return false
    key = get(meta.wall_velocity_checks, tag, nothing)
    return key !== nothing && key[1] == meta.geometry_version && key[2] === bc && key[3] === eq
end

_moving_wall_field(tag) =
    throw(ArgumentError("wall velocity field on tag $tag is incompatible with a Moving or free-body piece"))

@inline function _check_moving_wall_fields(geom)
    has_moving_pieces(geom) || return nothing
    for (tag, bc) in geom.bc_map
        _piece_of_tag(geom, tag) == 0 && continue
        wall_velocity_field(bc) === nothing || _moving_wall_field(tag)
    end
    return nothing
end

@inline _wall_foot(x, n, distance) = x - distance * n
@inline function _wall_foot_sample(field, core, i)
    @inbounds begin
        n = core.normals[i]
        return _wall_sample(field, _wall_foot(core.positions[i], n, core.wall_distances[i]), n)
    end
end

@inline function _validate_wall_velocity_body!(i, flags, core, tag, field, op, eq)
    @inbounds begin
        flags[i] = false
        if core.is_boundary[i] && core.tags[i] == tag
            w, ok = _wall_foot_sample(field, core, i)
            flags[i] = !ok || !wall_velocity_valid(op, eq, w)
        end
    end
    return nothing
end

# The arguments of the ghost-fit launch of a condition (separate from the launch, so that the tests can check that
# building them and the launch on a concrete backend allocate nothing: the call on the abstract `get_backend()` is
# inferred only while `foreach_particle` has at most three methods, and boxes the arguments once a test defines
# another backend)
_ghost_fit_args(::ExtrapolationBC{Q}, pg, buf, tag, eq, t) where {Q} =
    _ghost_fit_args(pg, buf, tag, eq, t, Val(Q), nothing, Val(false), Val(false))
_ghost_fit_args(bc::MirrorBC{Q, F, B}, pg, buf, tag, eq, t) where {Q, F, B} =
    _ghost_fit_args(pg, buf, tag, eq, t, Val(Q), _WallOp(_kernel_op(_storage_type(buf), bc.op)), Val(true), Val(B))

# In 3-D the degree is capped at 3 (20 unknowns, the limit of the package's other 3-D fits): degrees 4-5 (35/56
# unknowns) would take StaticArrays' allocating, host-only Cholesky inside the kernel
_ghost_degree(::Val{Q}, ::Val{D}) where {Q, D} = Val(D == 3 ? min(Q, 3) : Q)

function _ghost_fit_args(pg::ParticleGrid{D, M, T}, buf, tag::Int, eq, t, valQ::Val, op, mirror::Val, bounded::Val) where {D, M, T}
    valQ = _ghost_degree(valQ, Val(D))
    nb   = pg.neighbor
    invL = one(T) / minimum(pg.meta.dx)
    gm   = _wall_motion(pg, tag, t)
    return (buf, pg.core.positions, pg.core.is_boundary, pg.core.tags, pg.core.normals, pg.core.wall_distances,
            pg.core.wall_curvatures, pg.core.particle_orders, nb.ranges, nb.indices, nb.weight_func,
            (pg.domain.L_wrap, pg.domain.invL_wrap, invL), gm, tag, valQ, op, eq, mirror, bounded, Val(D))   # (≤ 20 arguments)
end

# The operator enters the kernel inside a struct: a plain `Function` argument makes the Polyester loop allocate
# (368 bytes per launch), a struct holding it does not.
struct _WallOp{F}
    op::F
end
@inline _apply_wall_op(::_WallOp{Nothing}, eq, U, wall) = U
@inline _apply_wall_op(w::_WallOp, eq, U, wall) = w.op(eq, U, wall)
@inline _apply_wall_op(::_WallOp{Nothing}, eq, U, wall, Uw) = U
@inline _apply_wall_op(w::_WallOp, eq, U, wall, Uw) = w.op(eq, U, wall, Uw)
@inline _uses_wall_state(::_WallOp{Nothing}) = false
@inline _uses_wall_state(w::_WallOp) = uses_wall_state(w.op)

"""
    uses_wall_state(op) -> Bool

Whether a wall operator of [`MirrorBC`](@ref) takes the fit's value at the wall point (the foot of the ghost's
normal) as a fourth argument: `op(eq, U, wall, U_wall)`, with `U` the fitted value at the ghost's mirror point. A
balance imposed at the wall belongs at the wall point, a diffuse kinetic wall's returning flux for one: taken at the
mirror point, it differs from ghost to ghost by the depth of the mirror point (`O(Δx ∂f)`), a first-order error of
the scheme's flux through the wall out of equilibrium. `U_wall` is clamped to the donor's data range like `U` when
the condition is `bounded`. In the block pipeline such an operator's reduction gets the wall-point states of all
blocks as a further scratch array, `block_wall_reduce(op, eq, Y, N, nb, g, wall, Yw)`. Default `false`:
`op(eq, U, wall)`.
"""
uses_wall_state(op) = false

# The form of a wall operator its kernels get ([`kernel_tables`](@ref), as the equation's: the operator itself unless its
# package gives it one, e.g. a form whose type says which parts of the operator a wall needs). Every launch that hands a
# `MirrorBC`'s operator to a kernel takes this form; the host-side hooks (`uses_wall_state`, `wall_reduction_type` of the
# condition's checks, `wall_face`, `closes_wall_pairs`) get the operator itself, so the form must agree with it on
# `uses_wall_state`.
function _kernel_op(::Type{AT}, op) where {AT}
    k = kernel_tables(AT, op)
    uses_wall_state(k) == uses_wall_state(op) ||
        throw(ArgumentError("the kernel form $(nameof(typeof(k))) of the wall operator $(nameof(typeof(op))) disagrees with it on `uses_wall_state`"))
    return k
end
_kernel_op(::Type, ::Nothing) = nothing
# The array type of the storage of a buffer (a `Growable`, an array or a view of one)
_storage_type(x) = typeof(parent(x)).name.wrapper

@inline _min_image(dx::Space{D, T}, L::Space{D, T}, Li::Space{D, T}) where {D, T} =
    Space{D, T}(ntuple(d -> dx[d] - L[d] * round(dx[d] * Li[d]), Val(D)))

# The interior neighbour of `c` nearest to the point `x_t` (squared distance), `0` if it has none.
@inline function _nearest_interior(c, x_t, ranges, indices, isb, pos, L, Li)
    j, best = 0, typemax(eltype(x_t))
    @inbounds for k in ranges[c]
        m = indices[k]
        isb[m] && continue
        d2 = sum(abs2, _min_image(pos[m] - x_t, L, Li))
        d2 < best && (j = m; best = d2)
    end
    return j, best
end

# The donor `j` and its interior neighbours: the data of the fit.
@inline function _support_count(j, ranges, indices, isb)
    n = 1
    @inbounds for k in ranges[j]
        isb[indices[k]] || (n += 1)
    end
    return n
end

# Unknowns of the degree-`q` fit with its constant term, with the margin of 1.5× that keeps the coefficients of a
# one-sided fit bounded (an exactly determined fit amplifies noise, and the ghost states feed back into the interior).
@inline _fit_support(D, q) = (3 * (basis_count(D, q) + 1) + 1) ÷ 2

# The donor of ghost `i` for a fit at the target point `x_t`, and the degree it carries; `j == 0`: no interior neighbour.
# Donor: the interior particle nearest to the target point. Its neighbour list is the stencil of the fit (every
# interior particle within R - |x_t - x_j| of the target is in it). Searched in the ghost's own neighbour list, then
# in its neighbours' lists (the outermost ghosts of the R + dx band have no interior neighbour), then refined by
# walking the neighbour graph towards the target.
# Fit degree and donor: the requested degree, at most the donor's order - 1 (0 = order never set), lowered one step
# at a time until the donor or, failing that, its interior neighbour nearest to the target carries the degree with
# the margin. A donor at a wall or corner has too few interior neighbours for a high degree (3-4 for the 6 unknowns of
# a 2-D quadratic) while its neighbours further inside do; the fit stays exact for polynomials whatever the distance.
# (Trying the requested degree only and otherwise falling back to what the wall donor supports made a higher request
# give a lower degree: 1-D, R = 3.5Δx, degree 4 ran as degree 1 while degree 3 ran as 3.)
@inline function _ghost_donor(i, x_t, pos, isb, orders, ranges, indices, L, Li, ::Val{Q}, ::Val{D}) where {Q, D}
    @inbounds begin
        j, best = _nearest_interior(i, x_t, ranges, indices, isb, pos, L, Li)
        if j == 0
            for k in ranges[i]
                j2, best2 = _nearest_interior(indices[k], x_t, ranges, indices, isb, pos, L, Li)
                (j2 != 0 && best2 < best) && (j = j2; best = best2)
            end
        end
        j == 0 && return 0, 0
        for _ in 1:3
            j2, best2 = _nearest_interior(j, x_t, ranges, indices, isb, pos, L, Li)
            (j2 != 0 && best2 < best) || break
            j, best = j2, best2
        end
        q = Q
        n_sup = _support_count(j, ranges, indices, isb)
        jd = j
        while q > 0
            needed = _fit_support(D, q)
            n_sup >= needed && break
            jb, bb = 0, typemax(eltype(x_t))
            for k in ranges[j]
                m = indices[k]
                (isb[m] || _support_count(m, ranges, indices, isb) < needed) && continue
                d2 = sum(abs2, _min_image(pos[m] - x_t, L, Li))
                d2 < bb && (jb = m; bb = d2)
            end
            jb != 0 && (jd = jb; break)
            q -= 1
        end
        j = jd
        o = orders[j]                                  # the MOOD cap of the donor that is fitted (a lower degree
        o > 0 && (q = min(q, o - 1))                   # needs less support, so the donor still carries it)
        return j, q
    end
end

# Discrete maximum principle on the ghost state: the mirrored value stays within the range of the data it was built
# from. Without it the feedback ghost -> near-wall stencils -> ghost grew without bound for degrees >= 2 with a
# 5th-order scheme (long runs along a wall), with it every tested case stayed bounded.
@inline function _ghost_clamp(U, j, buf, ranges, indices, isb)
    @inbounds begin
        lo = buf[j]
        hi = buf[j]
        for k in ranges[j]
            m = indices[k]
            isb[m] && continue
            lo = min.(lo, buf[m])
            hi = max.(hi, buf[m])
        end
        return clamp.(U, lo, hi)
    end
end

# Both pipelines compute a ghost state the same way: the fit is linear in the data, so its value at the target point is a
# weighted sum `Σ_t a_t U_t` over the stencil (the donor and its interior neighbours), and at the wall point
# `Σ_t a_w,t U_t`. The geometry of a ghost (its target and wall points, the donor, the degree, the weights) does not depend
# on the states: the standard condition sums the weights straight into the states of its one state array
# (`_ghost_fit_body!`, no scratch), the block pipeline stores them once per ghost and sums them per (ghost, block)
# (`_ghost_geometry_body!`, `_ghost_apply_body!`).

# The wall point (the foot of the ghost's normal) and the target point of the fit of ghost `i` (its mirror point for a
# `MirrorBC`, its own position for an `ExtrapolationBC`), at the time of the motion `gm`
@inline function _ghost_points(i, pos, normals, wdist, gm, ::Val{MIRROR}) where {MIRROR}
    @inbounds begin
        x_i = move(gm, pos[i])
        n_i = rotate(gm, normals[i])
        φ_i = wdist[i]
        return _wall_foot(x_i, n_i, φ_i), MIRROR ? x_i - 2φ_i * n_i : x_i
    end
end

# Kernel body (see Backend.jl): the ghost state of particle `i` from an MLS fit centred at its target point, the weights of
# the fit summed into the states of `buf` as they are made (the block pipeline's fit with one block)
@inline function _ghost_fit_body!(i, buf, pos, isb, tags, normals, wdist, curvs, orders, ranges, indices, wf,
                                  wrap, gm, tag, ::Val{Q}, op, eq, ::Val{MIRROR}, ::Val{BOUNDED}, ::Val{D}) where {Q, MIRROR, BOUNDED, D}
    @inbounds begin
        (isb[i] && tags[i] == tag) || return nothing
        L, Li, invL = wrap
        x_w, x_t = _ghost_points(i, pos, normals, wdist, gm, Val(MIRROR))
        j, q = _ghost_donor(i, x_t, pos, isb, orders, ranges, indices, L, Li, Val(Q), Val(D))
        j == 0 && return nothing
        wall = MIRROR && _uses_wall_state(op)          # (the operator takes the fit at the wall point too)
        _, (U, Uw) = _fit_weights(Val(Q), q, _SumStates(buf, wall), x_w, j, x_t, ranges[j], indices, pos, isb, L, Li, wf, invL)
        _ghost_store!(buf, nothing, i, U, Uw, wall, j, buf, ranges, indices, isb, pos, normals, wdist, curvs, gm, op, eq,
                      Val(MIRROR), Val(BOUNDED))
    end
    return nothing
end

# The ghost state `out[i]` from the fitted values at the target (`U`) and at the wall point (`Uw`, used with `wall`): clamped
# to the donor's data range for a bounded condition, then the wall operator of a mirror condition; the wall-point state
# into `out_w` as well (`nothing`: not kept)
@inline function _ghost_store!(out, out_w, i, U, Uw, wall::Bool, j, buf, ranges, indices, isb, pos, normals, wdist, curvs, gm, op, eq,
                               ::Val{MIRROR}, ::Val{BOUNDED}, range = nothing) where {MIRROR, BOUNDED}
    @inbounds begin
        if wall
            if BOUNDED
                U  = _ghost_clamp(U, range, j, buf, ranges, indices, isb)
                Uw = _ghost_clamp(Uw, range, j, buf, ranges, indices, isb)
            end
            _store_wall_state!(out_w, i, Uw)
            out[i] = MIRROR ? _apply_wall_op(op, eq, U, _ghost_wall_point(i, pos, normals, wdist, curvs, gm), Uw) : U
        else
            BOUNDED && (U = _ghost_clamp(U, range, j, buf, ranges, indices, isb))
            out[i] = MIRROR ? _apply_wall_op(op, eq, U, _ghost_wall_point(i, pos, normals, wdist, curvs, gm)) : U
        end
    end
    return nothing
end
# (the range of the data: taken here, or `(lo, hi)` taken in the pass of the fit, `_weighted_fit`: the same values)
@inline _ghost_clamp(U, ::Nothing, j, buf, ranges, indices, isb) = _ghost_clamp(U, j, buf, ranges, indices, isb)
@inline _ghost_clamp(U, (lo, hi)::Tuple, j, buf, ranges, indices, isb) = clamp.(U, lo, hi)
@inline _store_wall_state!(::Nothing, i, Uw) = nothing
@inline _store_wall_state!(out_w, i, Uw) = (@inbounds out_w[i] = Uw; nothing)

# =========================================================================
# The ghost fits of a block-major state (the block pipeline): the geometry once per ghost, the fit per (ghost, block)
# =========================================================================
"""
    GhostFitScratch

Per-ghost geometry of the ghost fits of a block-major state, shared by every block (`_ghost_apply_body!`).
The donor (`0` means none) and the degree whose moment matrix factorised (`-1` uses the donor's value)
are indexed by particle. Weight rows follow the active tag list, with `max_nb + 1` entries per listed
ghost. The weights produce the fitted states at the target and wall points as weighted sums over the
donor and its interior neighbours. Wall-point weights are stored when the operator reads that fit.

On an exact-size static run with an invariant donor order cap, each fit keeps its rows across stages
and steps. Otherwise fits share the same scratch rows. The standard condition computes the weights
and sums them at once (`_ghost_fit_body!`).
"""
struct GhostFitScratch{T, GI <: AbstractVector{Int}, GT <: AbstractVector{T}}
    donor::GI
    degree::GI
    wt::GT
    wt_w::GT
end
_ghost_scratch(::Type{T}, donor, degree, wt, wt_w) where {T} =
    GhostFitScratch{T, typeof(donor), typeof(wt)}(donor, degree, wt, wt_w)
_ghost_scratch(::Type{T}, ::Type{AT}) where {T, AT <: AbstractArray} =
    _ghost_scratch(T, Growable{Int}(AT), Growable{Int}(AT), Growable{T}(AT), Growable{T}(AT))
Adapt.adapt_structure(to, g::GhostFitScratch{T}) where {T} =
    _ghost_scratch(T, adapt(to, g.donor), adapt(to, g.degree), adapt(to, g.wt), adapt(to, g.wt_w))
_scratch_buffers(g::GhostFitScratch) = (g.donor, g.degree)

# The ghost fits of the blocks `blocks` of the block-major state `buf` into `out`, in two launches: the geometry of
# every ghost of `tag` into `gs` (the donor, the degree and the fit's weights of the stencil's states), then the fit per
# (ghost, block) as the weighted sum of the block's states, with the block equation `BlockOf(eq, b)`.
# The standard boundary conditions sum the same weights in the same order in `_ghost_fit_body!`, for the same accepted
# degree: on a questionable stencil the block fit also checks the reproduction at the wall when the operator omits the
# wall state, the standard fit only when it is requested.
function _launch_ghost_fit_blocks!(pg::ParticleGrid{D, M, T}, buf, out, tag::Int, eq, t, valQ::Val, op, mirror::Val, bounded::Val,
                                   blocks::UnitRange{Int}, gs::GhostFitScratch; block_offset::Int = 0, out_w = nothing,
                                   list, cache = nothing) where {D, M, T}
    listed, n = list
    (n == 0 || isempty(blocks)) && return nothing
    valQ = _ghost_degree(valQ, Val(D))
    nb   = pg.neighbor
    N    = pg.meta.N
    invL = one(T) / minimum(pg.meta.dx)
    gm   = _wall_motion(pg, tag, t)
    S    = pg.meta.max_nb + 1                    # (the stencil of a fit: the donor and its neighbours)
    c = pg.core
    backend = get_backend()
    foreach(b -> ensure_capacity!(b, N), _scratch_buffers(gs))
    wall = out_w !== nothing || (mirror isa Val{true} && _uses_wall_state(op))
    offsets = cache === nothing ? nothing : get(cache.offsets, listed, nothing)
    target_row, wall_row = offsets === nothing ? (cache === nothing ? (0, 0) : cache.rows) : offsets
    wrap = (pg.domain.L_wrap, pg.domain.invL_wrap, invL, S, target_row, wall_row)
    if offsets === nothing
        ensure_capacity!(gs.wt, (target_row + n) * S)
        # Keep the wall array in both specializations: omitting it changes target weights on KA CPU.
        wall && ensure_capacity!(gs.wt_w, (wall_row + n) * S)
        foreach_particle(_ghost_geometry_body!, backend, n,
            (listed, gs, wall, c.positions, c.is_boundary, c.tags, c.normals, c.wall_distances, c.particle_orders,
             nb.ranges, nb.indices, nb.weight_func, wrap, gm, tag, valQ, mirror, Val(D)))
        if cache !== nothing
            cache.offsets[listed] = (target_row, wall_row)
            cache.rows = (target_row + n, wall_row + (wall ? n : 0))
        end
    end
    args = ((PerBlock(buf), _per_block(out), out_w === nothing ? nothing : _per_block(out_w)), gs,
            c.positions, c.is_boundary, c.tags, c.normals, c.wall_distances, c.wall_curvatures,
            nb.ranges, nb.indices, wrap, gm, tag, op, PerBlockEq(eq), mirror, bounded)
    foreach_pairs(_ghost_apply_pair!, backend, n, length(blocks), (listed, N, first(blocks), block_offset, args))
    return nothing
end

# (an output given as the ghost rows of a block-major scratch, `PerBlockRows`, or a block-major array of all particles)
_per_block(x::PerBlockRows) = x
_per_block(x) = PerBlock(x)

# Kernel bodies (see Backend.jl): the geometry of ghost `i` (its donor, the degree whose moment matrix factorises, the
# fit's weights at the target and at the wall point), and the fit of one block from it
@inline function _ghost_geometry_body!(row, listed, gs::GhostFitScratch, wall::Bool, pos, isb, tags, normals, wdist, orders, ranges,
                                       indices, wf, wrap, gm, tag, ::Val{Q}, ::Val{MIRROR}, ::Val{D}) where {Q, MIRROR, D}
    @inbounds begin
        i = listed[row]
        (isb[i] && (tag == 0 || tags[i] == tag)) || return nothing      # (tag 0: a group of walls, every listed ghost)
        L, Li, invL, S, target_row, wall_row = wrap
        x_w, x_t = _ghost_points(i, pos, normals, wdist, gm, Val(MIRROR))
        j, q = _ghost_donor(i, x_t, pos, isb, orders, ranges, indices, L, Li, Val(Q), Val(D))
        gs.donor[i] = j
        j == 0 && return nothing
        sink = _StoreWeights(gs.wt, gs.wt_w, (target_row + row - 1) * S, (wall_row + row - 1) * S, wall)
        q_ok, _ = _fit_weights(Val(Q), q, sink, x_w, j, x_t, ranges[j], indices, pos, isb, L, Li, wf, invL)
        gs.degree[i] = q_ok
    end
    return nothing
end
# The launch index selects the fit's weight row, while the particle index selects the states and geometry.
@inline function _ghost_apply_pair!(row, c, listed, N, b0, off, args)
    b = b0 + c - 1
    i = @inbounds listed[row]
    _ghost_apply_body!(row, i, map(@inline(x -> _block_arg(x, b, c, N, off)), args)...)
    return nothing
end
@inline function _ghost_apply_body!(row, i, bufs, gs::GhostFitScratch, pos, isb, tags, normals, wdist, curvs, ranges, indices,
                                    wrap, gm, tag, op, eq, mirror::Val{MIRROR}, bounded::Val) where {MIRROR}
    @inbounds begin
        (isb[i] && (tag == 0 || tags[i] == tag)) || return nothing
        buf, out, out_w = bufs
        j = gs.donor[i]
        if j == 0
            # The in-place fit leaves the ghost alone. An exchanged row must still contain initialized data.
            _init_ghost_row!(out, out_w, i, buf)
            return nothing
        end
        S    = wrap[4]
        # (the wall-point state too: into its own scratch, the fit pass of a block wall, or for the operator applied here)
        wall = out_w !== nothing || (MIRROR && _uses_wall_state(op))
        if gs.degree[i] < 0
            _ghost_store!(out, out_w, i, buf[j], buf[j], wall, j, buf, ranges, indices, isb, pos, normals, wdist, curvs, gm, op, eq, mirror,
                          bounded)
        else
            off = (wrap[5] + row - 1) * S
            off_w = (wrap[6] + row - 1) * S
            U, Uw, range = _weighted_fit(gs.wt, gs.wt_w, off, off_w, wall, j, buf, ranges[j], indices, isb, bounded)
            _ghost_store!(out, out_w, i, U, Uw, wall, j, buf, ranges, indices, isb, pos, normals, wdist, curvs, gm, op, eq, mirror,
                          bounded, range)
        end
    end
    return nothing
end

@inline _init_ghost_row!(out, out_w, i, buf) = nothing
@inline function _init_ghost_row!(out::_RowsOf, out_w, i, buf)
    U = @inbounds buf[i]
    @inbounds out[i] = U
    _store_wall_state!(out_w, i, U)
    return nothing
end

# The fit of a block from the stored weights: the donor `j`, then its interior neighbours in slot order (the order of the
# weights); the wall-point value with `wall` only. A bounded condition (`Val(true)`) takes the range of the same data in the
# same pass, `(lo, hi)` (`nothing` otherwise): the clamp of `_ghost_store!` read the stencil once more for each of the two
# values (on the 3-D cube, 80 neighbours, the fit and the two clamps were three passes over the stencil per (ghost, block)).
@inline function _weighted_fit(wt, wt_w, off, off_w, wall::Bool, j, buf, rg, indices, isb, ::Val{BOUNDED}) where {BOUNDED}
    @inbounds begin
        Uj = buf[j]
        U  = wt[off + 1] * Uj
        Uw = wall ? wt_w[off_w + 1] * Uj : U
        lo, hi = Uj, Uj
        t = 1
        for k in rg
            m = indices[k]
            isb[m] && continue
            t += 1
            Um = buf[m]
            U  += wt[off + t] * Um
            wall && (Uw += wt_w[off_w + t] * Um)
            if BOUNDED
                lo = min.(lo, Um)
                hi = max.(hi, Um)
            end
        end
        return U, Uw, (BOUNDED ? (lo, hi) : nothing)
    end
end

# What `_fit_weights` does with the weights `(a_t, a_w,t)` of the stencil's states: `_StoreWeights` stores them at
# `off + t` (the block pipeline's geometry pass), `_SumStates` sums them into the states of `buf` (the standard condition:
# the same products summed in the same order as `_weighted_fit`; the wall-point value with `wall` only) and gives
# `(U, U_w)`, the donor's state for both where no degree factorises.
struct _StoreWeights{V}
    wt::V
    wt_w::V
    off::Int
    off_w::Int
    wall::Bool
end
struct _SumStates{V}
    buf::V
    wall::Bool
end
# Always check reproduction at the wall when fitting blocks, even when its weights are not stored.
@inline _wants_wall(::_StoreWeights) = true
@inline _wants_wall(s::_SumStates) = s.wall
@inline _sink_fallback(::_StoreWeights, j) = nothing
@inline _sink_fallback(s::_SumStates, j) = (Uj = (@inbounds s.buf[j]); (Uj, Uj))
@inline _sink_first(s, j, a, aw) = _sink_add(s, nothing, 1, j, a, aw)
@inline function _sink_add(s::_StoreWeights, acc, t, m, a, aw)
    @inbounds begin
        s.wt[s.off + t] = a
        s.wall && (s.wt_w[s.off_w + t] = aw)
    end
    return nothing
end
@inline function _sink_first(s::_SumStates, j, a, aw)
    Uj = @inbounds s.buf[j]
    U  = a * Uj
    return (U, s.wall ? aw * Uj : U)
end
@inline function _sink_add(s::_SumStates, (U, Uw), t, m, a, aw)
    Um = @inbounds s.buf[m]
    return (U + a * Um, s.wall ? Uw + aw * Um : Uw)
end

# Static dispatch over the fit degrees Q, Q-1, ..., 0 (kernels cannot build a `Val` at run time): the first degree
# `≤ q_run` whose moment matrix factorises gives the fit, its weights handed to `sink` (degree 0 is the weighted
# average). Returns that degree (`-1` if none factorises) and what the sink made of the weights.
@inline function _fit_weights(::Val{q}, q_run::Int, sink, x_w, j, x_t, args...) where {q}
    if q_run >= q
        ok, r = _weights_degree(Val(q), sink, x_w, j, x_t, args...)
        ok && return q, r
    end
    return _fit_weights(Val(q - 1), q_run, sink, x_w, j, x_t, args...)
end
@inline function _fit_weights(::Val{0}, q_run::Int, sink, x_w, j, x_t, args...)
    ok, r = _weights_degree(Val(0), sink, x_w, j, x_t, args...)
    return (ok ? 0 : -1), r
end
@inline _weights_degree(::Val{q}, sink, x_w, j, x_t::Space{D, T}, args...) where {q, D, T} =
    _weights_degree_b(basis_length(Val(D), Val(q)), Val(q), sink, x_w, j, x_t, args...)
@inline _weights_degree(::Val{0}, sink, x_w, j, x_t::Space{D, T}, args...) where {D, T} =
    _weights_degree_b(Val(0), Val(0), sink, x_w, j, x_t, args...)

# MLS fit of degree `q` centred at the target point `x_t` over the donor `j` and its interior neighbours, weighted by
# their distance to the target (the weight function of the grid, no cutoff: the stencil is the donor's): the fit's
# constant term is the value at the target. Centred at the target and weighted from it, the fit interpolates where the
# target lies inside the cloud (a mirror point) and extrapolates as little as possible where it does not (a ghost
# position); a fit centred at the donor and evaluated away from it amplified noise on jittered clouds and destabilised
# the interior scheme.
# The fit is linear in the data: with the moment matrix `C` and `b = Σ_t w_t p_t U_tᵀ`, its value at the target is the
# constant coefficient `e₁ᵀ C⁻¹ b` and at the wall point `p_wᵀ C⁻¹ b`, so the weight of `U_t` is `w_t (z ⋅ p_t)` with
# `z = C⁻¹ e₁` (resp. `C⁻¹ p_w`). Returns `(false, fallback)` if the moment matrix does not factorise, or if the fit
# does not reproduce linear data (`_reproduces_linear`).
@inline function _weights_degree_b(::Val{B}, ::Val{q}, sink, x_w, j, x_t::Space{D, T}, rg, indices, pos, isb, L, Li, wf,
                                   invL) where {B, q, D, T}
    N_s, s = _ghost_moment_matrix(Val(B), Val(q), j, x_t, rg, indices, pos, isb, L, Li, wf, invL)
    C, ok  = _cholesky_moment(N_s)
    ok || return false, _sink_fallback(sink, j)
    z  = C \ SVector{B + 1, T}(ntuple(r -> r == 1 ? one(T) : zero(T), Val(B + 1)))
    zw = _wants_wall(sink) ? C \ _target_basis(Val(q), (x_w - x_t) * s) : z
    (q == 0 || _clearly_regular(C, N_s) ||
     _reproduces_linear(z, zw, _wants_wall(sink) ? (x_w - x_t) * s : nothing, Val(q), s, j, x_t, rg, indices, pos, isb, L, Li, wf)) ||
        return false, _sink_fallback(sink, j)
    @inbounds begin
        r = _min_image(pos[j] - x_t, L, Li)
        p = _target_basis(Val(q), r * s)
        w = wf(sum(abs2, r))
        acc = _sink_first(sink, j, w * dot(z, p), w * dot(zw, p))
        t = 1
        for k in rg
            m = indices[k]
            isb[m] && continue
            t += 1
            r = _min_image(pos[m] - x_t, L, Li)
            p = _target_basis(Val(q), r * s)
            w = wf(sum(abs2, r))
            acc = _sink_add(sink, acc, t, m, w * dot(z, p), w * dot(zw, p))
        end
        return true, acc
    end
end

# Whether the weights `w_t (z ⋅ p_t)` of a fit of degree `q ≥ 1` reproduce constant and linear data at the target (sum 1,
# first moments 0) and, with the wall weights `zw`, at the wall point (sum 1, first moments the scaled offset `d_w` of the
# wall point; `nothing`: no wall value wanted) to `√eps` of their absolute sums, as every such fit does in exact arithmetic. A one-sided stencil can carry
# the support count of a degree but not the degree itself: a 3-D lattice with R = 2.5Δx gives a wall donor only three
# planes of data, which cannot determine a cubic along the normal. Its moment matrix is singular; it passed the pivot
# test with pivots of 1e-15..1e-10 or was regularised, and the ghost values of linear data came out off by up to 3.7
# (data of size 2; 1e-2 regularised). The undetermined part of such a fit can vanish at the target and not at the wall
# point (two planes of data, degree 2, the target on one of them: the target exact, the wall value of linear data 0.9095
# for 0.9), so both points are checked. Such a degree is dropped like one whose matrix does not factorise. Out of line:
# inlined, it changed the compiled fit itself (the ghost states of healthy fits moved by round-off, and in Float32 with
# the thread count).
@noinline function _reproduces_linear(z, zw, d_w, ::Val{q}, s, j, x_t::Space{D, T}, rg, indices, pos, isb, L, Li, wf) where {q, D, T}
    @inbounds begin
        r  = _min_image(pos[j] - x_t, L, Li)
        w  = wf(sum(abs2, r))
        p  = _target_basis(Val(q), r * s)
        a, b = w * dot(z, p), w * dot(zw, p)
        a0, a1, aa = a, a * (r * s), abs(a)
        b0, b1, bb = b, b * (r * s), abs(b)
        for k in rg
            m = indices[k]
            isb[m] && continue
            r  = _min_image(pos[m] - x_t, L, Li)
            w  = wf(sum(abs2, r))
            p  = _target_basis(Val(q), r * s)
            a, b = w * dot(z, p), w * dot(zw, p)
            a0 += a; a1 += a * (r * s); aa += abs(a)
            b0 += b; b1 += b * (r * s); bb += abs(b)
        end
        tol, tolw = sqrt(eps(T)) * aa, sqrt(eps(T)) * bb
        return abs(a0 - one(T)) <= tol && maximum(abs, a1) <= tol &&
               (d_w === nothing || (abs(b0 - one(T)) <= tolw && maximum(abs, b1 - d_w) <= tolw))
    end
end

# Whether the factorisation of the moment matrix is clearly regular: the factor is that of `N_s` itself (not of the
# regularised `N_s + δI` of `_cholesky_moment`: its diagonal reproduces that of `N_s` to round-off, where the regularised
# one is `δ = √eps tr/B` off, at least `√eps` relative at the smallest diagonal entry) and every pivot is at least
# `eps^(1/4)` of its diagonal entry (squared). Such a fit reproduces linear data to round-off, and the check of the
# weights (`_reproduces_linear`, a second pass over the stencil, 15 % of the ghost fits of healthy degree-2 stencils) is
# skipped. Out of line, as that check.
@noinline function _clearly_regular(C, N_s::SMatrix{B, B, T}) where {B, T}
    LinearAlgebra.issuccess(C) || return false
    U = C.factors
    tol, rt = sqrt(sqrt(eps(T))), 4 * (B + 1) * eps(T)
    @inbounds for n in 1:B
        U[n, n]^2 >= tol * N_s[n, n] || return false
        d = zero(T)
        for k in 1:n
            d += U[k, n]^2
        end
        abs(d - N_s[n, n]) <= rt * N_s[n, n] || return false
    end
    return true
end

@inline _target_basis(::Val{0}, d::SVector{D, T}) where {D, T} = SVector{1, T}(one(T))
@inline _target_basis(::Val{q}, d::SVector{D, T}) where {q, D, T} = _intercept_basis(Val(q), d)

# The weighted moment matrix of the fit with the basis scale `s`. Kept out of line on purpose: accumulated in the same
# function as the Cholesky solve, Julia 1.13.3 / LLVM 20 miscompiled the Float32 3-D degree-2 case on the CPU backends
# (an unsymmetric moment matrix, ghost errors of 2-7 on data of size 4; KA and Float64 were right, and the trigger
# depended on the thread count). A separate function avoids the code shape; the Float32 3-D test guards it.
@noinline function _ghost_moment_matrix(::Val{B}, ::Val{q}, j, x_t::Space{D, T}, rg, indices, pos, isb, L, Li, wf, invL) where {B, q, D, T}
    N_s = zero(SMatrix{B + 1, B + 1, T, (B + 1) * (B + 1)})
    @inbounds begin
        # The basis is scaled by the largest data distance seen from the target, not by the grid spacing: a ghost
        # position lies up to R + 4Δx from its data, so with 1/Δx the degree-q columns were ~7^q times the constant
        # one, and the Float32 moment matrix lost the fit (2-D degree 3: 9e-2 relative error). The value at the
        # target, the constant term, does not depend on the scale.
        r2max = sum(abs2, _min_image(pos[j] - x_t, L, Li))
        for k in rg
            m = indices[k]
            isb[m] && continue
            r2max = max(r2max, sum(abs2, _min_image(pos[m] - x_t, L, Li)))
        end
        s   = r2max > zero(T) ? inv(sqrt(r2max)) : invL
        r   = _min_image(pos[j] - x_t, L, Li)
        p   = _target_basis(Val(q), r * s)
        w   = wf(sum(abs2, r))
        N_s += w * (p * p')
        for k in rg
            m = indices[k]
            isb[m] && continue
            r    = _min_image(pos[m] - x_t, L, Li)
            p    = _target_basis(Val(q), r * s)
            w    = wf(sum(abs2, r))
            N_s += w * (p * p')
        end
        return N_s, s
    end
end

# The motion of the ghosts of `tag` from `boundary_time` to `t`: a moving piece's stored ghost positions and normals belong
# to `boundary_time`, the kernels move them to the time of the state being built (the interior cloud does not move), and
# the wall point gets the velocity; the identity for static walls (inferred: the launches must not box)
_wall_motion(pg::ParticleGrid{D, M, T}, tag::Int, t) where {D, M, T} =
    (has_moving_pieces(pg.geometry) ? tag_motion(pg.geometry, tag, pg.meta.boundary_time, t) :
                                      GhostMotion(Val(D), T))::GhostMotion{D, T, D * D}

# The wall as seen from ghost `i` (the wall point: the body's velocity there, not at the ghost), at the time of `gm`
@inline function _ghost_wall_point(i, pos, normals, wdist, curvs, gm)
    @inbounds begin
        x_i = move(gm, pos[i])
        n_i = rotate(gm, normals[i])
        φ_i = wdist[i]
        x_w = _wall_foot(x_i, n_i, φ_i)
        # (stored for `normals[i]`; two products: `A * B * C` of static matrices is LinearAlgebra's `_tri_matmul`, a call
        # the GPU compiler does not inline, which took a pointer into the kernel arguments and so copied all of them to
        # local memory)
        H   = (gm.R * _decode_curvature(curvs[i], normals[i])) * gm.R'
        return WallPoint(x_w, n_i, φ_i, velocity(gm, x_w), acceleration(gm, x_w), gm.Ω, H)
    end
end
