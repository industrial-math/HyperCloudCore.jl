export RigidBody, free_body, body_state, body_history, free_bodies, has_free_bodies, advance_body!, advance_bodies!, body_load, body_surface, PointRepulsion

# =========================================================================
# FREE RIGID BODIES — moving pieces whose motion is the solution of Newton's and Euler's equations
# =========================================================================
#
# A `Moving` piece takes its pose from a function of time. A free body is such a piece whose motion is a `RigidBody`:
# a record of the body's trajectory that the time stepper extends at the start of every step, with the force and the
# torque the fluid exerts on the body at that time. Over the step the body moves with the velocities of the
# semi-implicit Euler method, so its pose stays a function of time for everything that reads it (the ghost placement
# at the stage times, the wall velocity of the boundary conditions, the sweep), and nothing else in the moving-boundary
# code knows that the motion was not prescribed.
#
#   V⁺ = V + Δt (F / M + g),   ω⁺ = ω + Δt I⁻¹ τ          (the load of the step's start)
#   X_c(t) = X_c + (t − tⁿ) V⁺,   R(t) = exp((t − tⁿ) ω̂⁺) R         for tⁿ ≤ t ≤ tⁿ + Δt
#
# The load is the integral of the fluid's traction over the body's surface. The surface is the zero set of the body's
# signed distance on a lattice (marching simplices: closed, so a uniform pressure exerts neither force nor torque to
# round-off); the traction at a surface point follows from moments of the state that the equation names
# (`stress_moments`, linear in the state, so that they can be fitted at the wall), fitted there from the interior
# particles around it (`wall_traction`). Host passes: the kernel part is the moments of every particle.

# The angular quantities of a rigid body in `D` dimensions: none in 1-D, a scalar in 2-D (counter-clockwise), a vector
# in 3-D
@inline _nang(::Val{1}) = 0
@inline _nang(::Val{2}) = 1
@inline _nang(::Val{3}) = 3
@inline _skew(w::SVector{0, T}, ::Val{1}) where {T} = zero(SMatrix{1, 1, T, 1})
@inline _skew(w::SVector{1, T}, ::Val{2}) where {T} = SMatrix{2, 2, T, 4}(0, w[1], -w[1], 0)
@inline _skew(w::SVector{3, T}, ::Val{3}) where {T} = SMatrix{3, 3, T, 9}(0, w[3], -w[2], -w[3], 0, w[1], w[2], -w[1], 0)
# r × f as the angular quantity
@inline _cross(r::Space{1, T}, f::Space{1, T}) where {T} = SVector{0, T}()
@inline _cross(r::Space{2, T}, f::Space{2, T}) where {T} = SVector{1, T}(r[1] * f[2] - r[2] * f[1])
@inline _cross(r::Space{3, T}, f::Space{3, T}) where {T} = SVector{3, T}(r[2] * f[3] - r[3] * f[2], r[3] * f[1] - r[1] * f[3], r[1] * f[2] - r[2] * f[1])
# The rotation by the angular quantity `w` (angle times axis)
@inline _rotation(w::SVector{0, T}, ::Val{1}) where {T} = SMatrix{1, 1, T, 1}(1)
@inline function _rotation(w::SVector{1, T}, ::Val{2}) where {T}
    s, c = sincos(w[1])
    return SMatrix{2, 2, T, 4}(c, s, -s, c)
end
@inline function _rotation(w::SVector{3, T}, ::Val{3}) where {T}
    θ = sqrt(sum(abs2, w))
    θ > zero(T) || return SMatrix{3, 3, T, 9}(I)
    K = _skew(w / θ, Val(3))
    return SMatrix{3, 3, T, 9}(I) + sin(θ) * K + (1 - cos(θ)) * (K * K)
end

"""
    PointRepulsion(strength, length; range, spacing = nothing)

A short-range repulsion between a free body and the other boundaries of the domain, as a contact model for a body
that the fluid drives against a wall: every pair of a body point and a wall point closer than `range` repels with
the force `strength / length · exp(−d / length)` along the line between them (the model of Tiwari, Klar, Russo for
rigid bodies in a rarefied gas, with `strength = 2e-4`, `length = 0.1` and the stencil radius as the range). The
points are those of surfaces sampled at `spacing` (default: the particle spacing of the cloud), so the force does
not depend on how finely the surfaces are integrated; it does depend on the spacing, as in the model.
"""
struct PointRepulsion{T}
    strength::T
    length::T
    range::T
    spacing::T          # 0: the particle spacing of the cloud
end
function PointRepulsion(strength::Real, length::Real; range::Real, spacing = nothing)
    (strength >= 0 && length > 0 && range > 0) || throw(ArgumentError("PointRepulsion: strength ≥ 0, length > 0 and range > 0 are needed"))
    T = float(promote_type(typeof(strength), typeof(length), typeof(range)))
    return PointRepulsion{T}(T(strength), T(length), T(range), spacing === nothing ? zero(T) : T(spacing))
end

# The surface of a body in its own frame: the facets of the zero set of its signed distance (centroids, outward unit
# normals, measures)
struct BodySurface{D, T}
    points::Vector{Space{D, T}}
    normals::Vector{Space{D, T}}
    weights::Vector{T}
    spacing::T
end

"""
    RigidBody{D, T}

The motion of a free rigid body: its mass, inertia and centre of mass, and its trajectory as the time stepper has
integrated it. Callable as the motion of a [`Moving`](@ref) piece (`body(t)::RigidMotion`); built by
[`free_body`](@ref). The trajectory is a sequence of knots, one per step: over the step that starts at a knot the
body moves with the knot's velocity and angular velocity (the semi-implicit Euler method, with the load of the
step's start). [`body_state`](@ref) and [`body_history`](@ref) read it.
"""
mutable struct RigidBody{D, T, L, A, IN, C}
    mass::T
    inertia::IN                              # nothing (1-D), the moment of inertia (2-D), the tensor in the body frame (3-D)
    com::Space{D, T}                         # the centre of mass in the body frame
    translate::NTuple{D, Bool}
    rotate::Bool
    gravity::Space{D, T}
    contact::C
    clearance::T
    fit_degree::Int
    V0::Space{D, T}
    W0::SVector{A, T}
    # the knots: time, centre of mass, rotation, accumulated angle, the velocities of the step that starts there, the
    # velocity the body keeps when the step ends (`Vc`: that of the step without what the clearance changed in it), and
    # the load of the fluid, the contact force and the accelerations at the knot
    times::Vector{T}
    X::Vector{Space{D, T}}
    R::Vector{SMatrix{D, D, T, L}}
    angle::Vector{SVector{A, T}}
    V::Vector{Space{D, T}}
    Vc::Vector{Space{D, T}}
    W::Vector{SVector{A, T}}
    F::Vector{Space{D, T}}
    torque::Vector{SVector{A, T}}
    Fc::Vector{Space{D, T}}
    acc::Vector{Space{D, T}}
    wdot::Vector{SVector{A, T}}
    surface::Union{Nothing, BodySurface{D, T}}
end

Base.show(io::IO, b::RigidBody{D, T}) where {D, T} =
    print(io, "RigidBody{$D, $T}(mass = $(b.mass), $(length(b.times)) knot(s), t = $(b.times[end]))")

"""
    free_body(shape; density = nothing, mass = nothing, inertia = nothing, center = nothing, velocity = nothing,
              angular_velocity = nothing, translate = true, rotate = true, gravity = nothing, contact = nothing,
              clearance = 0, fit_degree = 1, samples = 2_000_000) -> Moving

`shape` as a free rigid body: a [`Moving`](@ref) piece whose motion is integrated by the time stepper from the load
the fluid exerts on it (two-way coupling). Use it where a `Moving(shape, motion)` would stand, with its own boundary
tags.

- **Mass.** `density` times the volume of the shape, with the centre of mass and the inertia of a homogeneous body
  (the moment of inertia about the centre of mass in 2-D, the tensor in 3-D; integrals over the surface of the shape,
  the facets of [`body_surface`](@ref) at the spacing of a lattice of about `samples` points over its bounding box), or
  `mass`, `center` and `inertia` given (`inertia` about `center`). Without rotation (`rotate = false`, and always in
  1-D) no inertia is needed: `mass` and `center` suffice, also for an unbounded piece (the half space of a piston face).
  The mass and a given or computed inertia must be positive (positive definite in 3-D), else an `ArgumentError`.
- **Start.** `velocity` (a vector) and `angular_velocity` (a scalar in 2-D, a 3-vector in 3-D, none in 1-D) at
  `t = 0`; `nothing`: at rest.
- **Freedom.** `translate` (a `Bool`, or one per axis) and `rotate` switch degrees of freedom off; `gravity` is an
  acceleration (a vector; `nothing`: none).
- **Walls.** `contact` is a contact model ([`PointRepulsion`](@ref)); `clearance ≥ 0` is the distance the body keeps
  from the other boundaries: a step that would bring it closer is shortened along the wall normal. The body keeps its
  velocity without what it had into that wall; the correction itself moves the body for the step only (a corner that
  turns into the clearance pushes the centre away, a body that starts inside it is moved out in its first step).
  Clearance tests the body's end pose against each prescribed piece's end pose and each other free body's start pose.
  In a cuboid chamber with faces aligned with the locked and free translation subspaces, a nearby side face
  orthogonal to the free axes is omitted. See the moving-boundaries guide for the tolerance and scope. Rotation is
  never limited by the clearance.
- **Load.** The equation provides it (`stress_moments`, `wall_traction`); `fit_degree` (0 or 1) is the degree of
  the fit of the moments at the surface points. With an equation without them the body moves under gravity and
  contact alone.
"""
function free_body(shape::AbstractShape{D, T}; density = nothing, mass = nothing, inertia = nothing, center = nothing,
                   velocity = nothing, angular_velocity = nothing, translate = true, rotate::Bool = true, gravity = nothing,
                   contact = nothing, clearance::Real = 0, fit_degree::Int = 1, samples::Int = 2_000_000) where {D, T}
    isempty(moving_pieces(shape)) || throw(ArgumentError("free_body: the shape of a body must not contain a moving piece"))
    (density === nothing) != (mass === nothing) || throw(ArgumentError("free_body: give either `density` or `mass`"))
    fit_degree in (0, 1) || throw(ArgumentError("free_body: `fit_degree` is 0 or 1"))
    clearance >= 0 || throw(ArgumentError("free_body: the clearance must be ≥ 0 (got $clearance)"))
    A = _nang(Val(D))
    # the inertia is needed only for a body that rotates (none without rotation: a piston given mass and centre)
    needs_inertia = inertia === nothing && D > 1 && rotate
    vol, c, S = (mass === nothing || center === nothing || needs_inertia) ? _mass_moments(shape, samples) :
                (T(NaN), zero(Space{D, T}), zero(SMatrix{D, D, T, D * D}))
    m   = mass === nothing ? T(density) * vol : T(mass)
    m > zero(T) || throw(ArgumentError("free_body: the mass must be positive (got $m)"))
    com = center === nothing ? c : _space(T, Val(D), center)
    ρ   = density === nothing ? m / vol : T(density)
    # the second moments about the given centre (parallel axes: S is about the centroid)
    S   = inertia === nothing && D > 1 ? ρ * (S + vol * (c - com) * (c - com)') : S
    I_b = D == 1 ? nothing :
          D == 2 ? T(inertia === nothing ? S[1, 1] + S[2, 2] : inertia) :
          (inertia === nothing ? (S[1, 1] + S[2, 2] + S[3, 3]) * SMatrix{3, 3, T, 9}(I) - S : SMatrix{3, 3, T, 9}(inertia))
    # (NaN without rotation and without a given inertia: never read, `_angular_rate` runs only for a rotating body)
    (D == 1 || (inertia === nothing && !rotate) || _positive_inertia(I_b)) ||
        throw(ArgumentError("free_body: the inertia must be positive$(D == 3 ? " definite" : "") (got $I_b)"))
    V0  = velocity === nothing ? zero(Space{D, T}) : _space(T, Val(D), velocity)
    W0  = angular_velocity === nothing ? zero(SVector{A, T}) : SVector{A, T}(angular_velocity...)
    tr  = translate isa Bool ? ntuple(_ -> translate, Val(D)) : NTuple{D, Bool}(translate)
    g   = gravity === nothing ? zero(Space{D, T}) : _space(T, Val(D), gravity)
    V0  = Space{D, T}(ntuple(d -> tr[d] ? V0[d] : zero(T), Val(D)))
    rotate || (W0 = zero(W0))
    body = RigidBody{D, T, D * D, A, typeof(I_b), typeof(contact)}(
        m, I_b, com, tr, rotate, g, contact, T(clearance), fit_degree, V0, W0,
        T[zero(T)], [com], [SMatrix{D, D, T, D * D}(I)], [zero(SVector{A, T})], [V0], [V0], [W0], [zero(Space{D, T})], [zero(SVector{A, T})],
        [zero(Space{D, T})], [zero(Space{D, T})], [zero(SVector{A, T})], nothing)
    return Moving(shape, body)
end

_positive_inertia(I_b::Real) = I_b > 0 && isfinite(I_b)
_positive_inertia(I_b::SMatrix{3, 3}) = all(isfinite, I_b) && I_b ≈ I_b' && all(>(0), eigvals(Symmetric(I_b)))

# Volume, centroid and second moments about the centroid of a shape, as integrals over its surface (the divergence
# theorem on the facets of `body_surface` at a fine spacing: ∫ dV = ∮ x⋅n / D, ∫ x_a dV = ∮ x_a² n_a / 2,
# ∫ x_a x_b dV = ∮ x_a² x_b n_a / 2, ∫ x_a² dV = ∮ x_a³ n_a / 3). The signed distance of a union is not the distance
# inside it (it drops to zero along the seams of its pieces), so a lattice sum weighted by it loses mass there; the
# zero set is that of the true surface.
function _mass_moments(shape::AbstractShape{D, T}, samples::Int) where {D, T}
    lo, hi = bounding_box(shape)
    all(isfinite, lo) && all(isfinite, hi) || throw(ArgumentError("free_body: the shape is unbounded"))
    h = (prod(Float64.(hi - lo)) / samples)^(1 / D)
    surf = body_surface(shape, T(h))
    isempty(surf.points) && throw(ArgumentError("free_body: the shape is empty"))
    # (about the centre of the box: the powers of the coordinates stay small)
    x0 = (lo + hi) / 2
    vol = 0.0; first_m = zeros(D); second = zeros(D, D)
    for (x, n, w) in zip(surf.points, surf.normals, surf.weights)
        y = Float64.(x - x0)
        vol += w * sum(y .* n) / D
        for a in 1:D
            first_m[a] += w * y[a]^2 * n[a] / 2
            second[a, a] += w * y[a]^3 * n[a] / 3
            for b in (a + 1):D
                v = w * (y[a]^2 * y[b] * n[a] + y[b]^2 * y[a] * n[b]) / 4
                second[a, b] += v; second[b, a] += v
            end
        end
    end
    vol > 0 || throw(ArgumentError("free_body: the shape has no volume"))
    c = first_m / vol
    S = second - vol * c * c'
    return T(vol), x0 + Space{D, T}(c...), SMatrix{D, D, T, D * D}(S...)
end

# -------------------------------------------------------------------------
# The motion: a function of time
# -------------------------------------------------------------------------
# The tolerance of "the same time" for the knots: the round-off of `t` (64 ulps), but at most a quarter of the spacing
# of the knots concerned. Small steps at a late time in Float32 (dt below 64 eps t, i.e. dt < 7.6e-6 t) are shorter
# than the round-off bound alone: a new step's start was taken for the previous knot and replaced it (a body under
# gravity, t0 = 10, dt = 5e-5, 100 steps: 1 knot, v = -5e-5 instead of -5e-3).
@inline _time_tol(t::T) where {T} = 64 * eps(T) * max(one(T), abs(t))
@inline _time_tol(t::T, spacing::T) where {T} = spacing > zero(T) ? min(_time_tol(t), spacing / 4) : _time_tol(t)

# The knot whose step contains `t` (the last one for later times: its velocities are extrapolated; the first one before
# the record starts); a time within the tolerance below a knot belongs to that knot
@inline function _knot(b::RigidBody{D, T}, t) where {D, T}
    t = T(t)
    times = b.times
    k = searchsortedlast(times, t)
    if k < length(times)
        h = k >= 1 ? times[k + 1] - times[k] : zero(T)
        times[k + 1] - t <= _time_tol(t, h) && (k += 1)
    end
    return clamp(k, 1, length(times))
end

function (b::RigidBody{D, T, L, A})(t) where {D, T, L, A}
    k  = _knot(b, t)
    τ  = T(t) - b.times[k]
    Xc = b.X[k] + τ * b.V[k]
    R  = _rotation(τ * b.W[k], Val(D)) * b.R[k]
    Ω  = _skew(b.W[k], Val(D))
    Rc = R * b.com
    # (a point y of the body is at X_c + R (y − com), and moves with V + Ω (x − X_c))
    return RigidMotion(Xc - Rc, R, b.V[k] - Ω * Rc, Ω)
end

# The accelerations of the pose (`wall_acceleration`): those of the step the time lies in, exact for this motion
function _pose_derivatives(pc::Moving{D, T, S, B}, t::T) where {D, T, S <: AbstractShape{D, T}, B <: RigidBody}
    b  = pc.motion
    k  = _knot(b, t)
    m  = b(t)
    Ω  = m.Ω
    Ωd = _skew(b.wdot[k], Val(D))
    Rc = m.R * b.com
    # c = X_c − R com, so c̈ = Ẍ_c − (Ω̇ + Ω²) R com
    return b.acc[k] - (Ωd + Ω * Ω) * Rc, Ωd
end

"""
    free_bodies(geom_or_grid) -> Tuple

The free bodies ([`RigidBody`](@ref)) of a domain, in the order of its moving pieces.
"""
free_bodies(geom::GeometricDomain) = Tuple(pc.motion for pc in geom.pieces if pc.motion isa RigidBody)
free_bodies(pg::ParticleGrid) = free_bodies(pg.geometry)
free_bodies(::Any) = ()
"`true` for a domain (or grid) with a free body ([`free_body`](@ref))."
has_free_bodies(geom::GeometricDomain) = any(pc -> pc.motion isa RigidBody, geom.pieces)
has_free_bodies(pg::ParticleGrid) = has_free_bodies(pg.geometry)
has_free_bodies(::Any) = false

"""
    body_state(body::RigidBody, t = last time) -> NamedTuple

The state of a free body at time `t`: `center` (the centre of mass), `rotation` (the matrix), `angle` (the angle the
body has turned by since `t = 0`, not wrapped; a scalar in 2-D, the integral of the angular velocity in 3-D),
`velocity`, `angular_velocity`, and of the step `t` lies in the `force` and `torque` of the fluid about the centre of
mass and the `contact_force`.
"""
function body_state(b::RigidBody{D, T}, t = b.times[end]) where {D, T}
    k = _knot(b, t)
    τ = T(t) - b.times[k]
    ang = b.angle[k] + τ * b.W[k]
    return (time = T(t), center = b.X[k] + τ * b.V[k], rotation = _rotation(τ * b.W[k], Val(D)) * b.R[k],
            angle = D == 2 ? ang[1] : ang, velocity = b.V[k], angular_velocity = D == 2 ? b.W[k][1] : b.W[k],
            force = b.F[k], torque = D == 2 ? b.torque[k][1] : b.torque[k], contact_force = b.Fc[k])
end

"""
    body_history(body::RigidBody) -> NamedTuple of vectors

The trajectory of a free body, one entry per time step taken: `time`, `center`, `angle`, `velocity`,
`angular_velocity` (those of the step that starts at the time), `force`, `torque` (of the fluid, at the time) and
`contact_force`.
"""
function body_history(b::RigidBody{D, T}) where {D, T}
    sc(v) = D == 2 ? first.(v) : copy(v)
    return (time = copy(b.times), center = copy(b.X), angle = sc(b.angle), velocity = copy(b.V), angular_velocity = sc(b.W),
            force = copy(b.F), torque = sc(b.torque), contact_force = copy(b.Fc))
end

# The record of a body as plain data (checkpoints), and its restore into the body of a run rebuilt from its
# configuration
_body_record(b::RigidBody) = (times = copy(b.times), X = copy(b.X), R = copy(b.R), angle = copy(b.angle), V = copy(b.V), Vc = copy(b.Vc),
                              W = copy(b.W), F = copy(b.F), torque = copy(b.torque), Fc = copy(b.Fc), acc = copy(b.acc), wdot = copy(b.wdot))
function _restore_body!(b::RigidBody{D, T}, rec) where {D, T}
    (eltype(rec.times) === T && eltype(rec.X) === Space{D, T}) ||
        throw(ArgumentError("restore_checkpoint!: the record of a free body is $(eltype(rec.X)), the run's body is Space{$D, $T}"))
    # (a record of before 0.9.18 has no `Vc`: the body kept the velocity of the step)
    for (dst, src) in ((b.times, rec.times), (b.X, rec.X), (b.R, rec.R), (b.angle, rec.angle), (b.V, rec.V),
                       (b.Vc, hasproperty(rec, :Vc) ? rec.Vc : rec.V), (b.W, rec.W), (b.F, rec.F),
                       (b.torque, rec.torque), (b.Fc, rec.Fc), (b.acc, rec.acc), (b.wdot, rec.wdot))
        resize!(dst, length(src)); copyto!(dst, src)
    end
    return b
end

# What a `limit` of `advance_body!` gives: the velocity of the step and the velocity the body keeps (the same if it gives one)
_limited(V::SVector) = (V, V)
_limited(V::Tuple{SVector, SVector}) = V

# The angular velocity of the step after a torque about the centre of mass. 3-D: Euler's equations through the angular
# momentum, L = R I Rᵀ ω at the knots (`R0`, `W` at the last one, `R` now): a torque-free body keeps it exactly
@inline _angular_rate(b::RigidBody{1, T}, R0, R, W, τ, dt) where {T} = W
@inline _angular_rate(b::RigidBody{2, T}, R0, R, W, τ, dt) where {T} = W + dt * τ / b.inertia
@inline function _angular_rate(b::RigidBody{3, T}, R0, R, W, τ, dt) where {T}
    L = R0 * b.inertia * R0' * W + dt * τ
    return (R * b.inertia * R') \ L
end

# The guard of the body's update: a velocity that is not finite, or that moves the body (or turns it) by more than
# `max_move` in one step, stops the run with an error that names the body (the time stepper passes `label`), its mass,
# the step and the documentation. It is the explicit load update of a light body that is unstable for k Δt / M > 2.
_absmax(v::SVector{N, T}) where {N, T} = foldl((m, x) -> max(m, abs(x)), v; init = zero(T))

function _check_body_step(b::RigidBody{D, T}, label, t, dt, F, Vn, Wn, max_move) where {D, T}
    finite = all(isfinite, Vn) && all(isfinite, Wn)
    runaway = finite && (dt * _absmax(Vn) > max_move || dt * _absmax(Wn) > 1e3)
    (finite && !runaway) && return nothing
    name = isempty(label) ? "free body" : "free body ($label)"
    what = finite ? "runaway state (it moves by $(dt * _absmax(Vn)) in one step, more than the allowed $max_move)" :
                    "non-finite state"
    error("advance_body!: $name of mass $(b.mass) has a $what in the step from t = $t with dt = $dt: velocity $Vn, ",
          "angular velocity $Wn, load $F. A light body advanced with the load of the step's start is unstable for ",
          "k Δt / M > 2 (k: the drag coefficient of the fluid), which the fluid's CFL step does not check: use a smaller ",
          "time step or a heavier body (a tenth of the gas's density is stable in the tests); see the section ",
          "\"Limits\" of the documentation page \"Moving Boundaries\" (free bodies, explicit load and light body).")
end

"""
    advance_body!(body::RigidBody, t, dt, force, torque; contact_force = 0, contact_torque = 0, limit = nothing)

Starts the step from `t` to `t + dt` of a free body: the velocities of the step from the load at `t` (`force` and
`torque` about the centre of mass; the semi-implicit Euler method), recorded as the knot at `t`. `contact_force` and
`contact_torque` (about the centre of mass) are the load of a contact model, added to the fluid's and recorded
apart (the contact force). A step that is taken again (the same `t` up to round-off, or an earlier one) replaces what
was recorded from `t` on; "the same" is within 64 ulps of `t`, but at most a quarter of `dt` and of the last knot
spacing, so small steps at late times stay apart. `limit(X, R, V, W)` may change the velocity of the step (the
clearance to the walls): it returns the velocity the body moves with in this step, or that and the velocity the body
keeps for the next one, `(V_step, V_kept)`. The two differ where the step's velocity holds a correction of the
position, which is no momentum: kept, it launched a body whose corner had turned into the clearance. The acceleration
the boundary conditions see is that of the kept velocity. A velocity that is not finite, or that moves the body by more
than `max_move` in the step (default: no bound; the time stepper passes ten times the largest extent of the domain),
raises an error that names the body (`label`), its mass and the step, before the record or `limit` see it. The time
stepper calls this function; call it yourself to move a body without a fluid.
"""
function advance_body!(b::RigidBody{D, T, L, A}, t::Real, dt::Real, force::Space{D, T}, torque::SVector{A, T};
                       contact_force::Space{D, T} = zero(Space{D, T}), contact_torque::SVector{A, T} = zero(SVector{A, T}),
                       limit = nothing, label::AbstractString = "", max_move::Real = Inf) where {D, T, L, A}
    t, dt = T(t), T(dt)
    tol = _time_tol(t, dt)
    if length(b.times) >= 2
        h = b.times[end] - b.times[end - 1]
        h > zero(T) && (tol = min(tol, h / 4))
    end
    # Compare time differences directly: rounding `t - tol` can erase the tolerance for an exact retry
    # or round the cutoff onto an earlier knot when consecutive times are one representable value apart.
    n = searchsortedlast(b.times, t)
    while n >= 1 && t - b.times[n] <= tol
        n -= 1
    end
    if n == 0
        abs(b.times[1] - t) <= tol || t > b.times[1] ||
            throw(ArgumentError("advance_body!: the step starts at t = $t, before the body's record ($(b.times[1]))"))
    end
    # the pose and the velocities the body arrives with at `t`
    if n == 0
        Xc, R, ang, V, W = b.X[1], b.R[1], b.angle[1], b.V0, b.W0
        R0 = R
    else
        τ = t - b.times[n]
        R0 = b.R[n]
        Xc, R, ang = b.X[n] + τ * b.V[n], _rotation(τ * b.W[n], Val(D)) * R0, b.angle[n] + τ * b.W[n]
        V, W = b.Vc[n], b.W[n]
    end
    Ftot = force + contact_force
    τtot = torque + contact_torque
    a  = Space{D, T}(ntuple(d -> b.translate[d] ? Ftot[d] / b.mass + b.gravity[d] : zero(T), Val(D)))
    Vn = V + dt * a
    Wn = b.rotate ? _angular_rate(b, R0, R, W, τtot, dt) : W
    # (before `limit`, before the record is cut back to `t` and extended: a non-finite or runaway velocity would reach the geometry and index conversions)
    _check_body_step(b, label, t, dt, Ftot, Vn, Wn, max_move)
    Vn, Vk = _limited(limit === nothing ? Vn : limit(Xc, R, Vn, Wn))
    _check_body_step(b, label, t, dt, Ftot, Vn, Wn, max_move)
    for v in (b.times, b.X, b.R, b.angle, b.V, b.Vc, b.W, b.F, b.torque, b.Fc, b.acc, b.wdot)
        resize!(v, n)
    end
    push!(b.times, t); push!(b.X, Xc); push!(b.R, R); push!(b.angle, ang); push!(b.V, Vn); push!(b.Vc, Vk); push!(b.W, Wn)
    push!(b.F, force); push!(b.torque, torque); push!(b.Fc, contact_force)
    push!(b.acc, dt > zero(T) ? (Vk - V) / dt : zero(Vn)); push!(b.wdot, dt > zero(T) ? (Wn - W) / dt : zero(Wn))
    return b
end

# -------------------------------------------------------------------------
# The surface: marching simplices on a lattice in the body frame
# -------------------------------------------------------------------------
# The simplices of a lattice cell (Kuhn's triangulation: one per permutation of the axes, consistent across the faces of
# neighbouring cells, so the facets of the zero set form a closed surface)
_permutations(::Val{1}) = ((1,),)
_permutations(::Val{2}) = ((1, 2), (2, 1))
_permutations(::Val{3}) = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))

# The zero of the linear interpolant on the edge a–b
@inline _edge_zero(xa, xb, fa, fb) = xa + (fa / (fa - fb)) * (xb - xa)

# Measure and centroid of the zero set of the linear interpolant in a simplex with the vertices `x` and values `f`
# (some negative, some not)
function _facet(x::NTuple{2, Space{1, T}}, f::NTuple{2, T}) where {T}
    return one(T), _edge_zero(x[1], x[2], f[1], f[2])
end
function _facet(x::NTuple{3, Space{2, T}}, f::NTuple{3, T}) where {T}
    neg = ntuple(i -> f[i] < 0, 3)
    pts = Space{2, T}[]
    for i in 1:3, j in (i + 1):3
        neg[i] != neg[j] && push!(pts, _edge_zero(x[i], x[j], f[i], f[j]))
    end
    return sqrt(sum(abs2, pts[2] - pts[1])), (pts[1] + pts[2]) / 2
end
function _facet(x::NTuple{4, Space{3, T}}, f::NTuple{4, T}) where {T}
    neg = findall(i -> f[i] < 0, 1:4); pos = findall(i -> !(f[i] < 0), 1:4)
    e(i, j) = _edge_zero(x[i], x[j], f[i], f[j])
    tri(a, b, c) = (sqrt(sum(abs2, cross(b - a, c - a))) / 2, (a + b + c) / 3)
    if length(neg) == 1 || length(pos) == 1
        s, o = length(neg) == 1 ? (neg[1], pos) : (pos[1], neg)
        return tri(e(s, o[1]), e(s, o[2]), e(s, o[3]))
    end
    # two against two: a quadrilateral, cut in two triangles
    q = (e(neg[1], pos[1]), e(neg[1], pos[2]), e(neg[2], pos[2]), e(neg[2], pos[1]))
    a1, c1 = tri(q[1], q[2], q[3]); a2, c2 = tri(q[1], q[3], q[4])
    a = a1 + a2
    return a, a > 0 ? (a1 * c1 + a2 * c2) / a : c1
end

# The gradient of the linear interpolant (its direction is the facet's normal, towards growing distance)
function _simplex_gradient(x::NTuple{N, Space{D, T}}, f::NTuple{N, T}) where {N, D, T}
    E = SMatrix{D, D, T, D * D}(ntuple(k -> (x[(k - 1) ÷ D + 2] - x[1])[(k - 1) % D + 1], Val(D * D)))   # columns: edges from x₁
    df = SVector{D, T}(ntuple(i -> f[i + 1] - f[1], Val(D)))
    return Space{D, T}((E' \ df)...)
end

"""
    body_surface(shape, spacing; mins = nothing, maxs = nothing) -> BodySurface

The surface of a shape as the facets of the zero set of its signed distance on a lattice of the given spacing
(marching simplices): `points` (the facets' centroids), `normals` (outward) and `weights` (their measures). The facets
of a bounded shape form a closed surface: `Σ weights .* normals` and the first moments
`Σ weights .* (points × normals)` vanish to round-off, as the integrals over a closed surface do. `mins`, `maxs` cut
the lattice to a box (the part of an unbounded shape in it, e.g. the face of a half space).
"""
function body_surface(shape::AbstractShape{D, T}, spacing::Real; mins = nothing, maxs = nothing) where {D, T}
    # (`lo`, `hi` assigned once: the closures below capture them, and a reassigned capture is boxed, which left the loop
    # over the lattice uninferred: 43 million allocations and 2.7 s for the 2 million points of `free_body`)
    box = bounding_box(shape)
    lo  = mins === nothing ? box[1] : max.(box[1], _space(T, Val(D), mins))
    hi  = maxs === nothing ? box[2] : min.(box[2], _space(T, Val(D), maxs))
    all(isfinite, lo) && all(isfinite, hi) || throw(ArgumentError("body_surface: the shape is unbounded (give `mins` and `maxs`)"))
    all(hi .>= lo) || return BodySurface{D, T}(Space{D, T}[], Space{D, T}[], T[], T(spacing))
    h  = T(spacing)
    n  = ntuple(d -> max(1, ceil(Int, (hi[d] - lo[d]) / h)) + 2, Val(D))
    # (the lattice starts a cell outside the box, off the box's own planes, so that no face lies on a lattice plane's
    # outside by round-off)
    x0 = lo - Space{D, T}(ntuple(_ -> h, Val(D)))
    node(I) = x0 + Space{D, T}(ntuple(d -> (I[d] - 1) * h, Val(D)))
    φ  = [T(signed_distance(shape, node(I))) for I in CartesianIndices(ntuple(d -> n[d] + 1, Val(D)))]
    pts = Space{D, T}[]; nrm = Space{D, T}[]; wts = T[]
    perms = _permutations(Val(D))
    for I in CartesianIndices(n)
        vals = ntuple(c -> φ[I + CartesianIndex(ntuple(d -> (c - 1) >> (d - 1) & 1, Val(D)))], Val(2^D))
        (any(<(0), vals) && any(>=(0), vals)) || continue
        for perm in perms
            # the vertices of the simplex: from the cell's corner, one axis after the other
            off = ntuple(_ -> 0, Val(D))
            idx = Vector{NTuple{D, Int}}(undef, D + 1)
            idx[1] = off
            for (k, ax) in enumerate(perm)
                off = ntuple(d -> d == ax ? 1 : off[d], Val(D))
                idx[k + 1] = off
            end
            xs = ntuple(k -> node(I + CartesianIndex(idx[k])), Val(D + 1))
            fs = ntuple(k -> φ[I + CartesianIndex(idx[k])], Val(D + 1))
            (any(<(0), fs) && any(>=(0), fs)) || continue
            a, c = _facet(xs, fs)
            a > zero(T) || continue
            g = _simplex_gradient(xs, fs)
            push!(pts, c); push!(nrm, _unit(g)); push!(wts, a)
        end
    end
    return BodySurface{D, T}(pts, nrm, wts, h)
end

# The surface of the body of a piece, sampled once per spacing. An unbounded piece (the half space of a piston face) is
# cut to the domain's box with its extent as the margin (in the body frame, which is the world's at t = 0).
function _surface!(b::RigidBody{D, T}, shape, spacing::T, geom::GeometricDomain) where {D, T}
    if b.surface === nothing || b.surface.spacing != spacing
        lo, hi = bounding_box(shape)
        ext = geom.maxs - geom.mins
        b.surface = (all(isfinite, lo) && all(isfinite, hi)) ? body_surface(shape, spacing) :
                    body_surface(shape, spacing; mins = geom.mins - ext, maxs = geom.maxs + ext)
    end
    return b.surface::BodySurface{D, T}
end

# The side of a piece the fluid is on: −1 if the region is outside the piece's shape (a body cut out of the domain:
# the tree holds it under a complement), +1 if it is inside (a piece the domain is intersected with, like the half
# space of a piston face), 0 if the tree does not hold the piece. The wall's normal out of the fluid is the outward
# normal of the shape times this sign.
_fluid_side(s::AbstractShape, pc) = s === pc ? 1 : 0
_fluid_side(c::ComplementShape, pc) = -_fluid_side(c.shape, pc)
_fluid_side(g::Union{Tagged, Translated, Rotated}, pc) = _fluid_side(g.shape, pc)
function _fluid_side(u::Union{UnionShape, IntersectionShape}, pc)
    for sh in u.shapes
        v = _fluid_side(sh, pc)
        v == 0 || return v
    end
    return 0
end

# -------------------------------------------------------------------------
# The load of the fluid
# -------------------------------------------------------------------------
# A cell list of the interior particles near a box, for the fits at the surface points (host)
struct _PointBins{D, T}
    cells::Dict{NTuple{D, Int}, Vector{Int}}
    h::Space{D, T}
    periods::NTuple{D, Int}
    L::Space{D, T}
    invL::Space{D, T}
end
_body_bin(i, period) = period == 0 ? i : mod(i, period)
# Whether the coordinate `x` lies in `[lo, hi]` or, on a periodic axis (`period > 0`), in one of its periodic images
function _in_box(x::T, lo::T, hi::T, period::Int, L::T, invL::T) where {T}
    period == 0 && return lo <= x <= hi
    c, half = (lo + hi) / 2, (hi - lo) / 2
    dx = x - c
    return 2 * half >= L || abs(dx - L * round(dx * invL)) <= half
end

# (the particles `i` with `skip[i]` are left out)
function _bin_points(pos, skip, N::Int, lo::Space{D, T}, hi::Space{D, T}, h::T, L, invL) where {D, T}
    periods = ntuple(d -> iszero(L[d]) ? 0 : max(1, floor(Int, L[d] / h)), Val(D))
    widths = Space{D, T}(ntuple(d -> periods[d] == 0 ? h : L[d] / periods[d], Val(D)))
    cells = Dict{NTuple{D, Int}, Vector{Int}}()
    @inbounds for i in 1:N
        skip[i] && continue
        x = pos[i]
        # (the box, on a periodic axis with its periodic images: the particles of the whole periodic cloud were binned for
        # every body and step, 1.27 MB and 0.6 ms per load on 25 555 particles instead of 17 kB and 0.03 ms)
        all(ntuple(d -> _in_box(x[d], lo[d], hi[d], periods[d], L[d], invL[d]), Val(D))) || continue
        key = ntuple(d -> _body_bin(floor(Int, x[d] / widths[d]), periods[d]), Val(D))
        push!(get!(() -> Int[], cells, key), i)
    end
    return _PointBins{D, T}(cells, widths, periods, L, invL)
end

# The weighted least-squares fit at a surface point (degree 0 or 1) of `vals` at the particles within `r` of `x`, each
# with the weight `ω(i) w(|x_i − x|)` (`ω(i) ∈ [0, 1]`, `w` falls to zero at the reach `r`, so a particle that enters or
# leaves the reach changes the fit continuously). Returns the value at `x` and the sum of the weights, `nothing` without
# a particle of positive weight. The linear part is fitted only along the directions the particles span well enough
# for the extrapolation to `x`: on the eigenvectors of the weighted covariance `C` of the positions (centred, in a second
# pass: no cancellation of `Σ w dx²` against `(Σ w dx)²`, which gave a positive determinant to a column of collinear
# Float32 points), with the eigenvalue `λ` against the squared distance of the stencil's centroid `x̄` from `x`,
# `s = λ / (|x̄|² + κ r²)`: the full gradient for `s ≥ s₁`, none (the weighted mean along that direction) for `s ≤ s₀`,
# a smooth blend between. Leaving out a direction `v` costs `(v ⋅ x̄)(v ⋅ ∇f)`, fitting it amplifies what is not affine
# in the data by `|v ⋅ x̄| / √λ ≤ 1 / √s`: so a gradient is dropped only where its lever is long (at most `1/√s₁ ≈ 16`
# kept in full). An absolute bound in `λ / r²` alone (1e-3…4e-3 up to 0.10) could not tell the three ghosts at a
# facet next to a corner (`λ / r² ≈ 0.002`, lever 10, a linear pressure on the L 1 % off) from an almost collinear
# column. The gradient is `f(C) B`, `f(λ) = φ(s(λ)) / λ`, a continuous function of the positions (`x̄` is), so that a
# particle that spans a new direction does not switch the result, and nothing is solved with a matrix near singular:
# without any extrapolation nothing is fitted below `λ / r² = κ s₀ = 4e-5`, far above round-off in both float types
# (a collinear column in Float32: `λ / r² ~ 1e-13`).
const _FIT_S0 = 1e-3
const _FIT_S1 = 4e-3
const _FIT_KAPPA = 0.04
_keep_all(i) = true
# The weight of a ghost at a facet by the alignment `c = n_i ⋅ n` of its wall normal with the facet's: one from
# `c ≥ 0.9`, none for `c ≤ 0.5` (the ghosts of the other side of a thin body, or of another face behind a corner, hold
# the wall's condition for another normal), smooth between
@inline _align_weight(c::T) where {T} = (u = clamp((c - T(0.5)) / T(0.4), zero(T), one(T)); u * u * (3 - 2u))
@inline _fit_weight(d2, r2, ::Type{T}) where {T} = exp(-T(4) * d2 / r2) - exp(-T(4))
@inline function _fit_ramp(s::T) where {T}
    u = clamp((s - T(_FIT_S0)) / T(_FIT_S1 - _FIT_S0), zero(T), one(T))
    return u * u * (3 - 2u)
end
function _fit_support(bins::_PointBins{D, T}, pos, x::Space{D, T}, r::T, keep) where {D, T}
    ranges = ntuple(Val(D)) do d
        c = floor(Int, x[d] / bins.h[d])
        nr = ceil(Int, r / bins.h[d])
        first = c - nr
        period = bins.periods[d]
        # A short period can fit in the stencil. Visit each of its bins only once.
        last = period == 0 ? c + nr : min(c + nr, first + period - 1)
        first:last
    end
    r2 = r * r
    # the particles in reach with their weights (`ω(i) w`)
    idx = Int[]; ws = T[]
    for cell in CartesianIndices(ranges)
        key = ntuple(d -> _body_bin(cell[d], bins.periods[d]), Val(D))
        list = get(bins.cells, key, nothing)
        list === nothing && continue
        @inbounds for i in list
            d2 = sum(abs2, _wrapped_diff(pos[i], x, bins.L, bins.invL))
            d2 < r2 || continue
            w = T(keep(i)) * _fit_weight(d2, r2, T)
            w > zero(T) || continue
            push!(idx, i); push!(ws, w)
        end
    end
    return idx, ws
end

function _fit_at(bins::_PointBins{D, T}, pos, vals::AbstractVector{SVector{K, T}}, x::Space{D, T}, r::T, degree::Int,
                 keep::F = _keep_all) where {D, T, K, F}
    idx, ws = _fit_support(bins, pos, x, r, keep)
    r2 = r * r
    isempty(idx) && return nothing
    sw = sum(ws)
    s0 = zero(SVector{K, T}); b1 = zero(Space{D, T})
    @inbounds for (i, w) in zip(idx, ws)
        s0 += w * vals[i]; b1 += w * _wrapped_diff(pos[i], x, bins.L, bins.invL)
    end
    mean = s0 / sw
    degree >= 1 || return mean, sw
    xb = b1 / sw
    C = zero(SMatrix{D, D, T, D * D}); B = zero(SMatrix{D, K, T, D * K})
    @inbounds for (i, w) in zip(idx, ws)
        dx = _wrapped_diff(pos[i], x, bins.L, bins.invL) - xb
        C += w * (dx * dx'); B += w * (dx * (vals[i] - mean)')
    end
    E = eigen(Symmetric(C / sw))
    lever = sum(abs2, xb) + T(_FIT_KAPPA) * r2       # (the squared reach of the extrapolation, see above)
    G = zero(SMatrix{D, K, T, D * K})               # D × K: the gradients, along the directions the particles span
    for k in 1:D
        φ = _fit_ramp(E.values[k] / lever)
        φ > zero(T) || continue
        v = E.vectors[:, k]
        G += (φ / E.values[k]) * (v * (v' * (B / sw)))
    end
    return mean - (G' * xb), sw
end

# The same fit as a row of a linear operator, for a static stencil used repeatedly. Precompute only the
# geometric factors: sum(coefficients[k] * values[indices[k]]) applies the fit to any scalar or vector field.
function _fit_row(bins::_PointBins{D, T}, pos, x::Space{D, T}, r::T, keep = _keep_all) where {D, T}
    idx, ws = _fit_support(bins, pos, x, r, keep)
    isempty(idx) && return nothing
    sw = sum(ws)
    offsets = [_wrapped_diff(pos[i], x, bins.L, bins.invL) for i in idx]
    xb = sum(w * dx for (w, dx) in zip(ws, offsets)) / sw
    centered = [dx - xb for dx in offsets]
    C = sum(w * (dx * dx') for (w, dx) in zip(ws, centered)) / sw
    E = eigen(Symmetric(C))
    lever = sum(abs2, xb) + T(_FIT_KAPPA) * r * r
    direction = zero(Space{D, T})
    for k in 1:D
        φ = _fit_ramp(E.values[k] / lever)
        φ > zero(T) || continue
        v = E.vectors[:, k]
        direction += (φ / E.values[k]) * (v' * xb) * v
    end
    # The fit of the gradient subtracts the mean of the values before forming the cross-covariance.
    correction = sum(w * (direction' * dx) for (w, dx) in zip(ws, centered)) / sw
    weights = [(w / sw) * (one(T) - direction' * dx + correction) for (w, dx) in zip(ws, centered)]
    return idx, weights, sw
end

"""
    body_load(eq, pg, piece, moments, positions, is_boundary, t) -> (force, torque)

The force and the torque about the centre of mass that the fluid exerts on the free body of the moving `piece` at
time `t`: the sum over the facets of the body's surface of the traction
[`wall_traction`](@ref)`(eq, m, wall)` with the stress moments `m` fitted at the facet from the **body's ghost
particles** within the stencil radius (`moments[i]` = [`stress_moments`](@ref) of particle `i`, `positions` and
`is_boundary` host arrays of the grid's particles). The state of a ghost is what the wall's condition makes of the
fluid: for a diffuse kinetic wall the incident half of the distribution taken at the ghost's mirror point and the
emission of the wall at its foot point. (The interior particles carry what the wall emits only as far as the scheme
has transported it: in a uniform gas their fit has the same momentum flux on every side of the body and no force at
all, while a diffuse wall in a drifting gas takes the drag of what it emits.) The fit (degree `fit_degree` of the
body, see [`free_body`](@ref)) extrapolates the ghosts' moments to the facet; affine, it cancels the error of the
ghosts' depth to first order (a mean keeps it).

- The weights fall to zero at the stencil radius, and a ghost counts with the alignment of its stored wall normal with
  the facet's (fully from a cosine of 0.9, not at all below 0.5: the ghosts of the other face of a thin body, or of
  another face behind a corner, hold the condition for another normal).
- The linear part is fitted only along the directions the ghosts span well enough for the extrapolation to the facet
  (the eigenvalues of their weighted covariance against the squared distance of their weighted centroid from the facet
  plus `0.04 r²`: in full above `1/250`, not below `1/1000`, blended between), else the weighted mean: no solve with
  a near-singular matrix, in Float32 neither; a linear field in ghosts that span the plane, such as the three next to
  a corner, is reproduced exactly.
- Where the ghosts in reach weigh less than one ghost at half the radius, the fit of the interior particles is blended
  in; a facet without either contributes nothing.

Every weight and blend is continuous in the positions, so that a particle crossing the radius or a ghost band that
thins out does not switch the load.
"""
function body_load(eq, pg::ParticleGrid{D, M, T}, piece::Moving{D, T}, moments::AbstractVector{SVector{K, T}}, positions,
                   is_boundary, t) where {D, M, T, K}
    load = _body_quadrature(pg, piece, t)
    N = pg.meta.N
    pot = pg.geometry.piece_of_tag
    tags = Array(view(parent(pg.core.tags), 1:N))
    normals = Array(view(parent(pg.core.normals), 1:N))
    ghosts = [is_boundary[i] && tags[i] < length(pot) && pot[tags[i] + 1] == load.piece for i in 1:N]
    return _integrate_load(eq, pg, load, positions, normals, moments, ghosts, is_boundary, N)
end

function _body_quadrature(pg::ParticleGrid{D, M, T}, piece, t) where {D, M, T}
    b = piece.motion::RigidBody{D, T}
    surf = _surface!(b, piece.shape, minimum(pg.meta.dx) / 2, pg.geometry)
    side = _fluid_side(pg.geometry.shape, piece)
    side == 0 && throw(ArgumentError("body_load: the piece is not part of the domain's shape"))
    m = b(t)
    a, Ωd = _pose_derivatives(piece, T(t))
    return (; points = [body_to_world(m, y) for y in surf.points], normals = [side * (m.R * n) for n in surf.normals],
            weights = surf.weights, center = body_state(b, t).center, motion = m, acceleration = a, spin_rate = Ωd,
            degree = b.fit_degree, reference_pressure = zero(T), piece = findfirst(p -> p === piece, pg.geometry.pieces))
end

function _load_box(points::Vector{Space{D, T}}, r) where {D, T}
    lo = Space{D, T}(ntuple(d -> minimum(x -> x[d], points) - r, Val(D)))
    hi = Space{D, T}(ntuple(d -> maximum(x -> x[d], points) + r, Val(D)))
    return lo, hi
end

@inline function _load_wall(load, ::Nothing, x::Space{D, T}, n) where {D, T}
    field = get(load, :velocity_field, nothing)
    field === nothing && return WallPoint(x, n, zero(T), zero(x))
    w, ok = _wall_sample(field, x, n)
    ok || throw(ArgumentError("patch_load: invalid wall velocity field on tag $(load.tag) at $(Tuple(x))"))
    return WallPoint(x, n, zero(T), w)
end
@inline function _load_wall(load, m::RigidMotion, x::Space{D, T}, n) where {D, T}
    a = load.acceleration + (load.spin_rate + m.Ω * m.Ω) * (x - m.c)
    return WallPoint{D, T, D * D}(x, n, zero(T), body_velocity(m, x), a, m.Ω, zero(SMatrix{D, D, T, D * D}))
end

function _integrate_load(eq, pg::ParticleGrid{D, M, T}, load, pos, normals, moments, ghosts, is_boundary, N) where {D, M, T}
    F, τ = zero(Space{D, T}), zero(SVector{_nang(Val(D)), T})
    isempty(load.points) && return F, τ
    r = T(pg.meta.R)
    lo, hi = _load_box(load.points, r)
    L, invL = pg.domain.L_wrap, pg.domain.invL_wrap
    gbins = _bin_points(pos, .!ghosts, N, lo, hi, r, L, invL)
    bins = _bin_points(pos, is_boundary, N, lo, hi, r, L, invL)
    tag = get(load, :tag, nothing)
    for s in eachindex(load.points)
        x, n = load.points[s], load.normals[s]
        gf = _fit_at(gbins, pos, moments, x, r, load.degree, @inline(i -> _align_weight(sum(normals[i] .* n))))
        gf === nothing && tag !== nothing &&
            throw(ArgumentError("patch_load: tag $tag has no ghost support for facet $s at $(Tuple(x))"))
        β = gf === nothing ? zero(T) : min(one(T), last(gf) / _fit_weight(r * r / 4, r * r, T))
        if β < one(T)
            fi = _fit_at(bins, pos, moments, x, r, load.degree)
            fi === nothing && gf === nothing && continue
            mo = fi === nothing ? first(gf) : gf === nothing ? first(fi) : β * first(gf) + (one(T) - β) * first(fi)
        else
            mo = first(gf)
        end
        wall = _load_wall(load, load.motion, x, n)
        traction = wall_traction(eq, mo, wall)
        iszero(load.reference_pressure) || (traction -= load.reference_pressure * n)
        f = load.weights[s] * traction
        F += f
        τ += _cross(x - load.center, f)
    end
    return F, τ
end

include("PatchLoads.jl")

# -------------------------------------------------------------------------
# The other boundaries: contact and clearance
# -------------------------------------------------------------------------
# A shape tree without one of its moving pieces: `_Gone` where the piece was (the empty set), `_All` for its complement
struct _Gone end
struct _All end
_without(s::AbstractShape, pc) = s === pc ? _Gone() : s
_without(m::Moving, pc) = m === pc ? _Gone() : m
function _without(c::ComplementShape, pc)
    inner = _without(c.shape, pc)
    return inner isa _Gone ? _All() : inner isa _All ? _Gone() : complement(inner)
end
function _without(u::UnionShape{D, T}, pc) where {D, T}
    parts = filter(x -> !(x isa _Gone), map(s -> _without(s, pc), u.shapes))
    any(x -> x isa _All, parts) && return _All()
    isempty(parts) && return _Gone()
    return length(parts) == 1 ? parts[1] : UnionShape{D, T, typeof(parts)}(parts)
end
function _without(u::IntersectionShape{D, T}, pc) where {D, T}
    parts = filter(x -> !(x isa _All), map(s -> _without(s, pc), u.shapes))
    any(x -> x isa _Gone, parts) && return _Gone()
    isempty(parts) && return _All()
    return length(parts) == 1 ? parts[1] : IntersectionShape{D, T, typeof(parts)}(parts)
end
function _without(g::Tagged, pc)
    inner = _without(g.shape, pc)
    return inner isa Union{_Gone, _All} ? inner : Tagged(inner, g.tag)
end
function _without(g::Translated, pc)
    inner = _without(g.shape, pc)
    return inner isa Union{_Gone, _All} ? inner : Translated(inner, g.offset)
end
function _without(g::Rotated, pc)
    inner = _without(g.shape, pc)
    return inner isa Union{_Gone, _All} ? inner : Rotated(inner, g.R; center = g.center)
end

# Select the time of each piece when evaluating the surroundings for clearance.
struct _ClearanceTimes{T}
    start::T
    stop::T
end
at_time(piece::Moving, t::_ClearanceTimes) = at_time(piece, piece.motion isa RigidBody ? t.start : t.stop)

# The region the body moves in: the domain's shape without the body, the other pieces at their selected poses
# (`nothing`: no other boundary)
function _surroundings(geom::GeometricDomain, piece, t)
    geom.shape === nothing && return nothing
    rest = _without(geom.shape, piece)
    return rest isa Union{_Gone, _All} ? nothing : at_time(rest, t)
end

# The velocity of the step with the clearance to the other boundaries kept: where a surface point of the body would
# end the step closer than `clearance` to the surroundings, the body's velocity along that wall's normal is reduced
# by what is missing (at most a few walls: repeated for the worst point). Returns that velocity and the one the body
# keeps for the next step: its own without what it had into such a wall (the contact takes that), and without the
# correction itself. The correction is one of the position: a corner that turns into the clearance moves the centre
# away for the step, and a body that starts inside it is moved out once. Kept as the body's velocity (up to 0.9.17) it
# launched a spinning body off the wall for good, and gave a body at rest inside the clearance the same kick in every step.
#
# The distance to the walls is `-signed_distance(rest, x)` with the normal of the active piece, exact where the nearest
# point of that piece is a wall. Inside a union it need not be: where two pieces meet (a channel of two touching or
# overlapping boxes) the active piece's nearest point can lie on a face the other piece covers, a seam inside the
# region, and the bound dropped to 0 there (a ball moving along such a channel stopped `clearance` before the seam).
# A nearest point beyond which the region continues is such a seam: for that surface point the distance is taken from
# the real walls instead, the facets of the zero set of `rest` near the body (`_clearance_walls`, only those with the
# outside beyond them): the plane distance to the facet with the nearest centroid.
#
function _keep_clearance(b::RigidBody{D, T}, surf::BodySurface{D, T}, rest, Xc, R, V, W, dt::T) where {D, T}
    if b.clearance > zero(T) && rest !== nothing && dt > zero(T) && any(b.translate) && !all(b.translate)
        guided = _keep_clearance_box(b, surf, rest, Xc, R, V, W, dt)
        guided === nothing || return guided
    end
    return _keep_clearance_nearest(b, surf, rest, Xc, R, V, W, dt)
end

function _keep_clearance_nearest(b::RigidBody{D, T}, surf::BodySurface{D, T}, rest, Xc, R, V, W, dt::T) where {D, T}
    (b.clearance > zero(T) && rest !== nothing && dt > zero(T)) || return V, V
    Vk    = V
    h     = surf.spacing
    walls = nothing                                    # the real walls near the body, made at the first seam
    for _ in 1:(2 * D)
        Re = _rotation(dt * W, Val(D)) * R
        Xe = Xc + dt * V
        worst, nw = T(Inf), zero(Space{D, T})
        for y in surf.points
            x = Xe + Re * (y - b.com)
            d = -signed_distance(rest, x)                 # the distance to the walls (the region is inside `rest`)
            n = boundary_normal(rest, x)                  # out of the region, into the wall
            if d < b.clearance && signed_distance(rest, x + (d + h / 64) * n) < zero(T)
                # the nearest point of the active piece is a seam: the region continues beyond it
                walls === nothing && (walls = _clearance_walls(b, surf, rest, Xc, R, Xe, Re, h))
                d, n = _nearest_wall(walls, x)
            end
            if d < worst
                worst, nw = d, n
            end
        end
        worst >= b.clearance && break
        # A correction may only use the allowed axes. Divide by the squared
        # projected normal so it still supplies the full normal displacement.
        nfree = Space{D, T}(ntuple(d -> b.translate[d] ? nw[d] : zero(T), Val(D)))
        nfree_sq = sum(abs2, nfree)
        iszero(nfree_sq) && break
        V -= ((b.clearance - worst) / dt / nfree_sq) * nfree
        into = sum(Vk .* nfree)
        into > zero(T) && (Vk -= (into / nfree_sq) * nfree)
    end
    return V, Vk
end

# Express the trial centre and the world axes in the chamber's coordinates.
_clearance_box(rest, x, Q) = nothing
_clearance_box(box::Cuboid, x, Q) = (box, x, Q)
_clearance_box(r::Tagged, x, Q) = _clearance_box(r.shape, x, Q)
_clearance_box(r::Translated, x, Q) = _clearance_box(r.shape, x - r.offset, Q)
_clearance_box(r::Rotated, x, Q) = _clearance_box(r.shape, _local(r, x), r.R' * Q)
_clearance_box(r::Posed, x, Q) = _clearance_box(r.shape, world_to_body(r.motion, x), r.motion.R' * Q)

function _keep_clearance_box(b::RigidBody{D, T}, surf, rest, Xc, R, V, W, dt) where {D, T}
    local_box = _clearance_box(rest, Xc + dt * V, one(R))
    local_box === nothing && return nothing
    box, Xe, Q = local_box
    # Ignore orthogonal walls. With independent chamber faces we can omit them
    # even where every sample's nearest face is a side, or a corner is outside.
    # Eight epsilons in the unit normal allow round-off from pose transforms.
    tol = 8 * eps(T)
    translate = SVector(b.translate)
    free = abs.(Q) * translate
    locked = abs.(Q) * .!translate
    sides = .!box.open .& (free .<= tol)
    # Inclined faces that couple locked and free translation use the nearest-wall rule.
    ends = .!box.open .& .!sides
    any(ends .& (locked .> tol)) && return nothing

    Re = Q * (_rotation(dt * W, Val(D)) * R)
    hi = Space{D, T}(ntuple(_ -> T(-Inf), Val(D)))
    lo = -hi
    # Measure the sampled span from the trial centre so a distant origin
    # cannot round away a clearance deficit. End faces act as planes.
    for y in surf.points
        x = Re * (y - b.com)
        lo = min.(lo, x)
        hi = max.(hi, x)
    end
    c = b.clearance
    # Each retained face gives a bound on the displacement from the trial
    # position. If the interval is empty, centre the samples between its faces.
    span = hi .- lo
    extent = box.maxs .- box.mins
    deficit = span .- extent .+ 2c
    infeasible = ends .& (deficit .> zero(T))
    lower = (box.mins .- Xe) .- lo .+ c
    upper = (box.maxs .- Xe) .- hi .- c
    nearby_side = any(sides .& ((lower .> zero(T)) .| (upper .< zero(T))))
    (nearby_side || any(infeasible)) || return nothing

    scale = max.(span, extent, c)
    if any(infeasible .& (deficit .> tol .* scale))
        @warn "Rigid body cannot fit at the requested clearance between opposing chamber faces" clearance=c maxlog=1
    end
    shift = ifelse.(ends, ifelse.(infeasible, lower / 2 + upper / 2, min.(max.(zero(T), lower), upper)), zero(T))
    v = Q * V
    into_low = (lower .> zero(T)) .& (v .< zero(T))
    into_high = (upper .< zero(T)) .& (v .> zero(T))
    cancel = ends .& (infeasible .| into_low .| into_high)
    return V + translate .* (Q' * (shift / dt)), V - translate .* (Q' * ifelse.(cancel, v, zero(T)))
end

# The real walls near the body for `_keep_clearance`: the facets of the zero set of `rest` within the clearance (twice,
# and two facet spacings) of the body at its poses at the start and the end of the step, without those beyond which the
# region continues (a seam of two pieces on a lattice plane, the faces of the cutting box)
function _clearance_walls(b::RigidBody{D, T}, surf::BodySurface{D, T}, rest, Xc, R, Xe, Re, h::T) where {D, T}
    pts = vcat([Xc + R * (y - b.com) for y in surf.points], [Xe + Re * (y - b.com) for y in surf.points])
    m   = 2 * b.clearance + 2h
    lo  = Space{D, T}(ntuple(d -> minimum(x -> x[d], pts) - m, Val(D)))
    hi  = Space{D, T}(ntuple(d -> maximum(x -> x[d], pts) + m, Val(D)))
    s   = body_surface(intersect(rest, Cuboid{D, T}(Tuple(lo .- 2h), Tuple(hi .+ 2h))), h)
    keep = [k for k in eachindex(s.points) if signed_distance(rest, s.points[k] + (h / 4) * s.normals[k]) > zero(T)]
    return (points = s.points[keep], normals = s.normals[keep])
end

# The distance from `x` to the wall facet with the nearest centroid, along that facet's normal, and the normal (no
# facet: no wall within reach)
function _nearest_wall(walls, x::Space{D, T}) where {D, T}
    best, k = T(Inf), 0
    for j in eachindex(walls.points)
        d2 = sum(abs2, walls.points[j] - x)
        d2 < best && ((best, k) = (d2, j))
    end
    k == 0 && return (T(Inf), zero(Space{D, T}))
    n = walls.normals[k]
    return (sum((walls.points[k] - x) .* n), n)
end

# The contact force and torque of a model on the body at the pose (X_c, R)
_contact_load(::Nothing, b::RigidBody{D, T, L, A}, surf, rest, Xc, R, dx::T) where {D, T, L, A} = (zero(Space{D, T}), zero(SVector{A, T}))
function _contact_load(c::PointRepulsion, b::RigidBody{D, T, L, A}, surf::BodySurface{D, T}, rest, Xc, R, dx::T) where {D, T, L, A}
    F, τ = zero(Space{D, T}), zero(SVector{A, T})
    rest === nothing && return F, τ
    s   = c.spacing > zero(T) ? T(c.spacing) : dx
    rng = T(c.range)
    Xs  = [Xc + R * (y - b.com) for y in surf.points]
    # nothing in reach: no wall points are needed
    any(x -> -signed_distance(rest, x) < rng, Xs) || return F, τ
    lo  = Space{D, T}(ntuple(d -> minimum(x -> x[d], Xs) - rng, Val(D)))
    hi  = Space{D, T}(ntuple(d -> maximum(x -> x[d], Xs) + rng, Val(D)))
    wall = body_surface(intersect(rest, Cuboid{D, T}(Tuple(lo .- 2 * surf.spacing), Tuple(hi .+ 2 * surf.spacing))), surf.spacing)
    unit = s^(D - 1)                                       # the measure one point of the model stands for
    for (i, x) in enumerate(Xs), (j, y) in enumerate(wall.points)
        # (the faces of the cutting box are no walls)
        (all(y .> lo .- surf.spacing) && all(y .< hi .+ surf.spacing)) || continue
        r = x - y
        d = sqrt(sum(abs2, r))
        (d < rng && d > zero(T)) || continue
        f = (surf.weights[i] / unit) * (wall.weights[j] / unit) * (T(c.strength) / T(c.length)) * exp(-d / T(c.length)) * (r / d)
        F += f
        τ += _cross(x - Xc, f)
    end
    return F, τ
end

# -------------------------------------------------------------------------
# The step of the bodies (called by the time steppers at the start of a step)
# -------------------------------------------------------------------------
# Compatibility for an advance_bodies! caller that supplies a full-cloud moment kernel.
function _host_stress_moments(eq, pg::ParticleGrid, launch!)
    N = pg.meta.N
    buf = _body_scratch!(eq, pg).moments
    ensure_capacity!(buf, N)
    launch!(parent(buf))
    return Array(view(parent(buf), 1:N))
end

"""
    advance_bodies!(eq, pg, t, dt, launch!)

Starts the step from `t` to `t + dt` of every free body of the grid: the load of the fluid at `t` (if the equation
has one, [`stress_moments_type`](@ref); [`body_load`](@ref), from the states of the body's ghosts), the contact model,
the clearance. `launch!(out)` fills `out[p]` with the stress moments of particle `p`, ghosts included. (The steppers
apply the boundary conditions at `t` to a copy of their state, at the scheme's orders, and take the moments from it:
the ghosts of the state itself hold the conditions of the previous step's end, or the interpolated states of a sweep.)
"""
function advance_bodies!(eq, pg::ParticleGrid{D, M, T}, t, dt, launch!) where {D, M, T}
    has_free_bodies(pg.geometry) || return nothing
    loaded = stress_moments_type(eq) !== nothing
    moments = pos = isb = nothing
    function load(pc)
        if moments === nothing
            moments = _host_stress_moments(eq, pg, launch!)
            pos = Array(view(parent(pg.core.positions), 1:pg.meta.N))
            isb = Array(view(parent(pg.core.is_boundary), 1:pg.meta.N))
        end
        return body_load(eq, pg, pc, moments, pos, isb, t)
    end
    return _advance_bodies!(pg, t, dt, loaded ? load : nothing)
end

_body_label(pc, ip) = pc.shape isa Tagged ? "piece $ip, tag $(pc.shape.tag)" : "piece $ip"

function _advance_bodies!(pg::ParticleGrid{D, M, T}, t, dt, load) where {D, M, T}
    geom = pg.geometry
    has_free_bodies(geom) || return nothing
    prescribed = any(pc -> !(pc.motion isa RigidBody), geom.pieces)
    extent = maximum(geom.maxs .- geom.mins)
    max_move = isfinite(extent) ? 10 * extent : T(Inf)        # (ten times the domain per step is a blow-up, not motion)
    for (ip, pc) in enumerate(geom.pieces)
        b = pc.motion
        b isa RigidBody || continue
        surf = _surface!(b, pc.shape, minimum(pg.meta.dx) / 2, geom)
        F, τ = load === nothing ? (zero(Space{D, T}), zero(SVector{_nang(Val(D)), T})) : load(pc)
        m    = b(t)
        Xc   = body_state(b, t).center
        check_clearance = b.clearance > zero(T) && dt > zero(T)
        use_end_pose = check_clearance && prescribed
        rest = b.contact !== nothing || (check_clearance && !use_end_pose) ? _surroundings(geom, pc, t) : nothing
        clearance_rest = use_end_pose ? _surroundings(geom, pc, _ClearanceTimes(T(t), T(t + dt))) : rest
        Fc, τc = _contact_load(b.contact, b, surf, rest, Xc, m.R, T(minimum(pg.meta.dx)))
        advance_body!(b, t, dt, F, τ; contact_force = Fc, contact_torque = τc,
                      limit = (X, R, V, W) -> _keep_clearance(b, surf, clearance_rest, X, R, V, W, T(dt)),
                      label = _body_label(pc, ip), max_move = max_move)
    end
    return nothing
end
