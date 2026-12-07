export flux, max_eigenvalue, is_admissible, prim2cons, cons2prim, wave_speed, fluid_velocity, transport_speeds
export nonadvective_rate, state_scale, specific_entropy, entropy_density, has_specific_entropy, has_entropy_density
export shock_sensor, has_shock_sensor
export stress_moments_type, stress_moments, block_stress_moments, wall_traction
export evaluate_source, implicit_solve
export update_size!, update_content!, prepare_geometry!, uses_slot_buffers, scheme_order, divergence_degree, order_reach
export has_cached_gradients, cached_gradients

# =========================================================================
# 1. PDE API (Physical Equations)
# =========================================================================
# Every default below either is the right answer for every equation that does not override it, or derives the hook
# from a more basic one of the same equation: a linear diagonal transport (`transport_speeds`) gets `flux` and
# `max_eigenvalue`, a scalar equation (`M = 1`) with its signed speed (`wave_speed`) gets `max_eigenvalue` and
# `fluid_velocity`. A hook with neither throws an error that names it.

"""
    flux(eq::HyperbolicPDE{D, M, T}, U::State{M, T}) -> Flux{D, M, T}

The physical flux of the conservative state `U` along every axis: `flux(eq, U)[d]` is `F_d(U)`. Required, except for a
linear diagonal transport: an equation that gives its [`transport_speeds`](@ref) `a_d` gets the default
`F_d(U) = a_d .* U`. Runs inside kernels.
"""
@inline flux(eq::HyperbolicPDE, u::State) = _flux(transport_speeds(eq, 1), eq, u)
@inline _flux(::Nothing, eq, u) = error("`flux` not implemented for $(typeof(eq))")
@inline _flux(::StaticVector, eq::HyperbolicPDE{D, M, T}, u::State) where {D, M, T} =
    Flux{D, M, T}(ntuple(@inline(d -> transport_speeds(eq, d) .* u), Val(D)))

"""
    max_eigenvalue(eq::HyperbolicPDE{D, M, T}, U::State{M, T}, d::Int) -> T

The largest absolute wave speed (eigenvalue of the flux Jacobian `∂F_d/∂U`) at the state `U` along axis `d`: the
dissipation of [`RusanovFlux`](@ref) and the CFL step. Required, with two derived defaults: `maximum(abs.(a_d))` for an
equation that gives its [`transport_speeds`](@ref) `a_d` (an equation with a precomputed bound may still override it, it
is cheaper), and `abs(wave_speed(eq, U, d))` for a scalar equation (`M = 1`) that gives its [`wave_speed`](@ref). Runs
inside kernels.
"""
@inline max_eigenvalue(eq::HyperbolicPDE, u::State, dim::Int) = _max_eigenvalue(transport_speeds(eq, dim), eq, u, dim)
@inline _max_eigenvalue(a::StaticVector, eq, u, dim::Int) = maximum(abs, a)
@inline _max_eigenvalue(::Nothing, eq::HyperbolicPDE{D, 1}, u::State, dim::Int) where {D} = abs(wave_speed(eq, u, dim))
@inline _max_eigenvalue(::Nothing, eq, u, dim::Int) = error("`max_eigenvalue` not implemented for $(typeof(eq))")

"""
    is_admissible(eq::HyperbolicPDE, U::State) -> Bool

Physical admissibility of a state (the PAD of MOOD): a MOOD time stepper drops the order of a particle
whose candidate state is not admissible, whatever its criterion says. The default only rejects
non-finite states (NaN or Inf); systems with an admissible set (e.g. positive density and pressure for
the Euler equations) add a method. Runs inside kernels.
"""
@inline is_admissible(eq::HyperbolicPDE, U::State) = all(isfinite, U)

"""
    max_eigenvalue(eq::HyperbolicPDE, U::State, d::Int, shift::Real)

Maximum absolute eigenvalue of the flux Jacobian along `d` after shifting the spectrum by
`-shift` (used by `ALEFrame` on moving grids). The default is the exact `maximum(|a_d − shift|)` of the
[`transport_speeds`](@ref) `a_d` of an equation that gives them, else `max_eigenvalue(eq, U, d) + |shift|`,
a safe bound; PDEs whose spectrum is known can override it with the exact `max |λ - shift|`
to recover the full dissipation reduction of a Lagrangian frame.
"""
@inline max_eigenvalue(eq::HyperbolicPDE, u::State, dim::Int, shift::Real) = _shifted_max_eigenvalue(transport_speeds(eq, dim), eq, u, dim, shift)
@inline _shifted_max_eigenvalue(::Nothing, eq, u, dim::Int, shift::Real) = max_eigenvalue(eq, u, dim) + abs(shift)
@inline _shifted_max_eigenvalue(a::StaticVector{M, T}, eq, u, dim::Int, shift::Real) where {M, T} = maximum(abs.(a .- T(shift)))

"""
    transport_speeds(eq::HyperbolicPDE{D, M, T}, d::Int) -> State{M, T} or nothing

The speeds of a **linear diagonal transport** along axis `d`: an equation whose flux is `F_d(U) = a_d .* U` with
per-component speeds `a_d` that do not depend on the state (a discrete-velocity model: component `k` is the
distribution at the velocity `v_k`, `a_{k,d} = v_{k,d}`) returns `a_d`. The default `nothing` declares no such
structure. With the speeds the package uses the structure where the generic code would bound every component by the
largest wave speed:

- [`RusanovFlux`](@ref) (and [`UpwindFlux`](@ref), [`AlignedRusanovFlux`](@ref), which fall back to it) dissipates
  component `k` with its own speed `|a_{k,d}|`, the exact upwind flux of that component, instead of
  `max_eigenvalue` for all of them; in the moving frames with the relative speed `|a_{k,d} − w_d|` (`ALEFrame`: the
  particle's velocity, `transport_speeds(ALEFrame(eq, w), d) = a_d .- w_d`; `LagrangianFrame`: the frame velocity of the
  mean interface state of the pair, so the frame itself has no state-independent speeds);
- `UpwindFlux` with `M = 1` takes `|a_{1,d}|` instead of the secant speed;
- the default of the shifted bound [`max_eigenvalue`](@ref)`(eq, U, d, shift)` is the exact `maximum(|a_d − shift|)`;
- the defaults of [`flux`](@ref) (`a_d .* U`) and of [`max_eigenvalue`](@ref)`(eq, U, d)` (`maximum(abs.(a_d))`) follow
  from the speeds, so a linear diagonal transport implements `transport_speeds` instead of them (it may still override
  `max_eigenvalue` with a precomputed bound, which is cheaper than the maximum over the components);
- the block pipeline tabulates the speeds of every block once ([`block_transport_speeds`](@ref)) and its flux pass
  reads them from that table.

Called inside kernels (with a constant `d` after inlining: unroll over the axes with `ntuple(…, Val(D))`).
"""
@inline transport_speeds(eq::HyperbolicPDE, d::Int) = nothing

"""
    prim2cons(eq::HyperbolicPDE, V::State) -> State

The conservative state of the primitive state `V`; the inverse of [`cons2prim`](@ref). Optional: the default is the
identity (an equation whose primitive and conservative variables agree needs no method). HyperCloudCore itself never
calls it (a physics package uses it for initial data given in primitive variables).
"""
@inline prim2cons(eq::HyperbolicPDE, u::State) = u

"""
    cons2prim(eq::HyperbolicPDE, U::State) -> State

The primitive state of the conservative state `U`; the inverse of [`prim2cons`](@ref). Optional: the default is the
identity. Read by [`MOODNAD`](@ref) with `primitive = true`. Runs inside kernels.
"""
@inline cons2prim(eq::HyperbolicPDE, u::State) = u

"""
    wave_speed(eq::HyperbolicPDE{D, 1, T}, U::State{1, T}, d::Int) -> T

The characteristic speed `∂F_d/∂U` of a scalar equation (`M = 1`) at the state `U` along axis `d`, with its sign: the
speed the schemes upwind with. Read by the upwind divergences ([`TiwariAlgorithm`](@ref), [`PraveenAlgorithm`](@ref)),
[`WENO`](@ref) (both for `M = 1` only) and by [`UpwindFlux`](@ref) for `M = 1` (where the secant of the flux has lost
its digits); a system (`M > 1`) does not need it. Optional: only for these schemes; a scalar equation that gives it gets
the defaults of [`max_eigenvalue`](@ref)`(eq, U, d) = |wave_speed(eq, U, d)|` and of [`fluid_velocity`](@ref) (the
speeds along all axes). The default is the speed of a scalar linear transport that gives its
[`transport_speeds`](@ref) (`a_d[1]`). Runs inside kernels.

On a moving grid the frames ([`ALEFrame`](@ref), [`LagrangianFrame`](@ref)) subtract the frame velocity, and a block
equation gives the speed of a block with [`block_wave_speed`](@ref).

It replaces the deprecated `velocity(eq, U, d)`, the `M × M` flux Jacobian of which every scheme read only the entry
`[1, 1]`. An equation that still implements `velocity` keeps working for now: the default without transport speeds is
`velocity(eq, U, d)[1, 1]` (with a deprecation warning when the stepper is built).
"""
@inline wave_speed(eq::HyperbolicPDE, u::State, d::Int) = _wave_speed(transport_speeds(eq, d), eq, u, d)
@inline _wave_speed(a::StaticVector{1}, eq, u, d::Int) = @inbounds a[1]
@inline _wave_speed(a, eq, u, d::Int) = velocity(eq, u, d)[1, 1]

"""
    fluid_velocity(eq::HyperbolicPDE{D, M, T}, U::State{M, T}) -> Space{D, T}

The material (transport) velocity of the state: what the Lagrangian grid movers ([`LagrangianMover`](@ref),
[`ScaledLagrangianMover`](@ref)) move a particle with, and the frame velocity of [`LagrangianFrame`](@ref). Optional:
only for these movers. A scalar equation (`M = 1`) moves along its characteristics: the default is
`(wave_speed(eq, U, 1), …, wave_speed(eq, U, D))` ([`wave_speed`](@ref)); a system implements it (the Euler equations:
`m / ρ`; a discrete-velocity model: the velocity of its moments). Runs inside kernels.
"""
@inline fluid_velocity(eq::HyperbolicPDE, u::State) = _fluid_velocity(eq, u)
@inline _fluid_velocity(eq::HyperbolicPDE{D, 1, T}, u::State) where {D, T} = Space{D, T}(ntuple(@inline(d -> wave_speed(eq, u, d)), Val(D)))
@inline _fluid_velocity(eq, u) = error("`fluid_velocity` not implemented for $(typeof(eq))")

"""
    nonadvective_rate(eq, U::State, G) -> State

What the equation does to a state besides transporting it: along a particle path `DU/Dt = −N(U, ∇U)`, and this returns
`|N|` per component (term by term, so nothing cancels) for the state `U` with the gradient `G` (`G[d]` is `∂U/∂x_d` for
`d = 1 … D`, e.g. the coefficients a scheme caches, see [`has_cached_gradients`](@ref)). An exact solution leaves the
range of the states it is transported from by at most `Δt |N|` in a step `Δt`: the discrete maximum principle belongs
to the transport alone, and [`MOODu3`](@ref) relaxes it by this much.

The default is zero, the right value for a scalar conservation law (`u_t + f'(u)·∇u = 0`) and for the transport of a
kinetic model. A system adds a method where its states are not just transported, e.g. the Euler equations:
`N_ρ = ρ div u`, `N_m = m div u + ∇p`, `N_E = (E + p) div u + u·∇p`. The gradient operator of a scheme is linear in the
state, so a method written in terms of the gradients of the conserved state is exactly zero where it should be (the
Euler terms at a contact discontinuity, where `u` and `p` are uniform). Runs inside kernels; `eq` may be `nothing`.
"""
@inline nonadvective_rate(eq, U::State, G) = zero(U)

"""
    state_scale(eq, U::State) -> State

The scale of each component of the state `U`: what a change of that component is measured against ([`MOODu3`](@ref):
the cap of its tolerance, what counts as a jump or as noise, its round-off floor). The default is `abs.(U)`; a system
whose components vanish without being small gives a scale that doesn't, e.g. the Euler equations `sqrt(2ρE)` for every
momentum component (the largest momentum the state can hold; a fluid at rest has a momentum scale too). Runs inside
kernels; `eq` may be `nothing`.
"""
@inline state_scale(eq, U::State) = abs.(U)

"""
    specific_entropy(eq, U::State) -> Real

The specific (per mass) physical entropy of the state `U`, the quantity that satisfies a minimum principle for the
equation: for an ideal gas `log(p / ρ^γ)` (any increasing function of it serves the principle; the tolerance of the
criterion is in its units). Read by [`MOODsmin`](@ref). Optional: an equation with such an entropy adds this method (the
stepper refuses `MOODsmin` otherwise, see [`has_specific_entropy`](@ref)). It is a property of the
equation (the Euler equations have one), not of every entropy: a scalar conservation law has convex entropies
([`entropy_density`](@ref)) but no minimum principle of this kind. Runs inside kernels; a state without an entropy
(negative density or pressure) gives `NaN`.
"""
specific_entropy(eq, U::State) = throw(ArgumentError("`specific_entropy` is not implemented for this equation"))

"""
    entropy_density(eq, U::State) -> Real

The mathematical entropy of the state `U` per volume, the convex function whose production an entropy solution keeps
non-positive: for an ideal gas `−ρ log(p / ((γ − 1) ρ^γ))`, the entropy of eMOOD's indicator. Read by
[`MOODsprod`](@ref), whose threshold is in its units. Any convex entropy of the equation serves, e.g. `u² / 2` for a
scalar conservation law. Optional: an equation adds this method (the stepper refuses `MOODsprod` otherwise, see
[`has_entropy_density`](@ref)). Runs inside kernels; `NaN` for a state without an entropy.
"""
entropy_density(eq, U::State) = throw(ArgumentError("`entropy_density` is not implemented for this equation"))

"""
    has_specific_entropy(eq) -> Bool

Whether the equation implements [`specific_entropy`](@ref), which [`MOODsmin`](@ref) needs. Checked when the stepper is
built (host-only). Nothing to declare: the default is `true` for an equation with a method of `specific_entropy` for its
state type `State{M, T}`; a method declares it explicitly where that is not found (e.g. `eq` not a `HyperbolicPDE`).
Replaces, with [`has_entropy_density`](@ref), the deprecated `has_entropy`: the default is also `true` for an equation
that still declares `has_entropy(eq) = true`.
"""
has_specific_entropy(eq) = _declares_entropy(eq) || _implements(specific_entropy, eq)

"""
    has_entropy_density(eq) -> Bool

Whether the equation implements [`entropy_density`](@ref), which [`MOODsprod`](@ref) needs: derived from its methods as
[`has_specific_entropy`](@ref) (host-only).
"""
has_entropy_density(eq) = _declares_entropy(eq) || _implements(entropy_density, eq)

"""
    shock_sensor(eq, U::State, G) -> (div_u, grad_p)

The divergence of the velocity and the normalised pressure gradient `Σ_d |∂_d p| / p` of the state `U` with the gradient
`G` (`G[d]` is `∂U/∂x_d`, e.g. the coefficients a scheme caches), the two quantities of GP-MOOD's
compressibility–shock detection. Both are dimensional (a rate, an inverse length). [`ShockOnly`](@ref) asks its
criterion where `div_u < −σ_v` or `grad_p > σ_p`. Optional: an equation that has one adds the method (see
[`has_shock_sensor`](@ref)). Runs inside kernels.
"""
shock_sensor(eq, U::State, G) = throw(ArgumentError("`shock_sensor` is not implemented for this equation"))
"""
    has_shock_sensor(eq) -> Bool

Whether the equation implements [`shock_sensor`](@ref), which [`ShockOnly`](@ref) needs: derived from its methods as
[`has_specific_entropy`](@ref), for a method whose gradient argument `G` is untyped (one that types `G` declares
`has_shock_sensor(eq) = true`). Host-only.
"""
has_shock_sensor(eq) = _implements(shock_sensor, eq, Any)

# Whether `f` has a method for the argument types `S` other than its generic one (the method for `G`). Host-only.
_overrides(f, S::Type{<:Tuple}, G::Type{<:Tuple}) = which(f, S) !== which(f, G)
# Whether the equation implements the optional hook `f(eq, U::State{M, T}, rest...)` (the traits above). Host-only.
_state_type(::HyperbolicPDE{D, M, T}) where {D, M, T} = State{M, T}
_state_type(eq) = State
_implements(f, eq, rest::Type...) = _overrides(f, Tuple{typeof(eq), _state_type(eq), rest...}, Tuple{Any, State, rest...})

"""
    stress_moments_type(eq) -> Type{SVector{K, T}} or nothing

The type of [`stress_moments`](@ref) of the equation, `nothing` for an equation without them: its fluid exerts no load
on a free body ([`free_body`](@ref)), which then moves under gravity and contact alone. Nothing to declare: the default
is the type of `stress_moments(eq, U)` (or of [`block_stress_moments`](@ref) for a block equation that only has
those) at the zero state, for an equation that implements them (the moments are linear in the state, so the zero state
is as good as any), else `nothing`. Host-only.
"""
stress_moments_type(eq) = nothing
function stress_moments_type(eq::HyperbolicPDE{D, M, T}) where {D, M, T}
    U = zero(State{M, T})
    _implements(stress_moments, eq) && return typeof(stress_moments(eq, U))
    nb = num_blocks(eq)
    _overrides(block_stress_moments, Tuple{typeof(eq), Vector{State{M, T}}, Int, Int, Int}, Tuple{Any, Any, Int, Int, Int}) &&
        return typeof(block_stress_moments(eq, fill(U, nb), 1, nb, 1))
    return nothing
end

"""
    stress_moments(eq, U::State) -> SVector{K, T}

The moments of the state from which the traction of the fluid on a wall follows ([`wall_traction`](@ref)): what a
free body needs of the fluid next to it. They must be **linear** in the state: the load on a body is evaluated at the
points of its surface from a fit of the moments of the particles around, and for a state held in blocks
([`block_stress_moments`](@ref)) they add up over the blocks. For the Euler equations the conserved state itself
serves (the pressure is not linear, the traction takes it from the fitted state); for a kinetic model density,
momentum and the second moments `∫ v_a v_b f dv`. Optional, with [`stress_moments_type`](@ref). Runs inside kernels.
"""
stress_moments(eq, U::State) = throw(ArgumentError("`stress_moments` is not implemented for this equation"))

"""
    block_stress_moments(eq, Y, N, nb, p) -> SVector{K, T}

[`stress_moments`](@ref) of particle `p` of a state held in blocks (`Y[(b - 1) N + p]` is block `b`, `nb` blocks):
the sum over the blocks, for the block pipeline. Runs inside kernels.
"""
block_stress_moments(eq, Y, N::Int, nb::Int, p::Int) = throw(ArgumentError("`block_stress_moments` is not implemented for this equation"))

"""
    wall_traction(eq, m::SVector{K, T}, wall::WallPoint) -> Space{D, T}

The force per unit area that the fluid with the stress moments `m` ([`stress_moments`](@ref)) exerts on a wall at a
point of it: `wall.normal` points out of the fluid into the wall, `wall.velocity` is the velocity of the wall there.
For an inviscid fluid the pressure along the normal, `p n`; for a kinetic model the momentum flux in the frame of the
wall, `φ n` with `φ_ab = ∫ (v_a − w_a)(v_b − w_b) f dv`, which is the momentum the molecules hand to a wall that
neither absorbs nor emits mass. Host side (evaluated per point of a body's surface).
"""
wall_traction(eq, m, wall) = throw(ArgumentError("`wall_traction` is not implemented for this equation"))

# =========================================================================
# 2. SOURCE TERM API
# =========================================================================

"""
    evaluate_source(st::AbstractSourceTerm, U::State, p_idx::Int, pg::ParticleGrid, t::Real)

Evaluates volumetric source terms (both explicit and implicit).

# Arguments
- `st::AbstractSourceTerm`: The specific source term to evaluate.
- `U::State`: The local state vector.
- `p_idx::Int`: The index of the current particle.
- `pg::ParticleGrid`: The global particle grid.
- `t::Real`: The current physical time (or stage time).

# Returns
- A `State{M, T}` containing the computed source components. Defaults to zero if the source term is empty.
"""
@inline evaluate_source(::AbstractExplicitSourceTerm, U, p_idx, pg, t) = error("`evaluate_source` not implemented!")
@inline evaluate_source(::NoExplicitSource, U, p_idx, pg, t) = zero(U)

@inline evaluate_source(::AbstractImplicitSourceTerm, U, p_idx, pg, t) = error("`evaluate_source` not implemented!")
@inline evaluate_source(::NoImplicitSource, U, p_idx, pg, t) = zero(U)

"""
    implicit_solve(st::AbstractImplicitSourceTerm, U_in::State, dt_coeff::Real, p_idx::Int, pg::ParticleGrid, t::Real)

Executes the local implicit solve: `U_out - dt_coeff * S(U_out) = U_in`.

# Arguments
- `st::AbstractImplicitSourceTerm`: The implicit source term configuration.
- `U_in::State`: The accumulated explicit/implicit state prior to the solve.
- `dt_coeff::Real`: The stage-specific time step multiplier (e.g., `dt * a_ii`).
- `p_idx::Int`: The local particle index.
- `pg::ParticleGrid`: The global particle grid.
- `t::Real`: The current stage time.

# Returns
- The strictly solved `State{M, T}` (`U_out`). Defaults to `U_in` for empty sources.
"""
@inline implicit_solve(::AbstractImplicitSourceTerm, U_in, dt_coeff::Real, p_idx::Int, pg, t::Real) = error("`implicit_solve` not implemented!")
@inline implicit_solve(::NoImplicitSource, U_in, dt_coeff::Real, p_idx::Int, pg, t::Real) = U_in


# =========================================================================
# 3. DIVERGENCE INTERPOLATOR API
# =========================================================================

"""
    update_size!(interp::DivergenceInterpolator, N_particles::Int)

Grows the scheme's per-particle buffers (e.g. MUSCL's cached gradients) to `N_particles`; called by the stepper once per
step. Optional: the default is a no-op, for a scheme without per-particle buffers.
"""
@inline update_size!(::DivergenceInterpolator, ::Int) = nothing

"""
    update_content!(interp::DivergenceInterpolator, i::Int, f_i::State, nb_slice::OrdinalRange, pg::ParticleGrid, U::AbstractVector{State}, ib::InteractionBuffer)

Executes the pre-pass computations (such as resolving MLS gradients or limiting slopes) prior to the
primary flux pass; `U` is the stage state vector. Defaults to a no-op for stateless algorithms.
"""
@inline update_content!(::DivergenceInterpolator, args...) = nothing

"""
    prepare_geometry!(interp::DivergenceInterpolator, pg::ParticleGrid)

Called by the time stepper before every right-hand-side pass. Schemes that cache geometry-dependent data
(MUSCL caches its inverse MLS moment matrices) refresh it here when `pg.meta.geometry_version` has moved on
since the last call. Defaults to a no-op.
"""
@inline prepare_geometry!(::DivergenceInterpolator, pg) = nothing

"""
    uses_slot_buffers(interp::DivergenceInterpolator) -> Bool

`true` (default) if the scheme writes to the per-slot flux buffers of the stepper (`df_flux`, `df_scratch`,
`mask`), which are then sized to the neighbour lists; `false` for schemes that never touch them (a streamed
`MUSCL`), so the stepper does not allocate them.
"""
@inline uses_slot_buffers(::DivergenceInterpolator) = true

"""
    scheme_order(interp::DivergenceInterpolator) -> Int

The maximum **consistency order** of the scheme, in the convention every scheme reads `pg.core.particle_orders` in
(Central/WENO: fit degree; MUSCL: reconstruction degree = order − 1): the order every particle starts a time step with,
and the one [`adapt_particles!`](@ref) gives new particles. Every scheme implements it. Runs inside kernels.

Replaces the deprecated `_extract_order`; the default falls back on it, so that a scheme that still implements the old
name keeps working for now.
"""
@inline scheme_order(g::DivergenceInterpolator) = _extract_order(g)

"""
    divergence_degree(interp::DivergenceInterpolator) -> Int

Polynomial degree of the MLS fit used for the divergence at the maximum order (CFL estimate).
Defaults to [`scheme_order`](@ref); MUSCL overrides it with the degree of its divergence fit. Optional; host-only.
Replaces the deprecated `_divergence_degree` (a scheme that still implements that keeps working for now).
"""
divergence_degree(g::DivergenceInterpolator) =
    _overrides(_divergence_degree, Tuple{typeof(g)}, Tuple{DivergenceInterpolator}) ? _divergence_degree(g) : scheme_order(g)

# Per-particle divergence degree for the assembled CFL estimate: `nothing` (every particle `divergence_degree`), or a
# bits callable `neighbour count -> degree` (MUSCL: the degree its neighbour-count safeguard lowers the fit to).
@inline _cfl_degree_of(::DivergenceInterpolator) = nothing
@inline _cfl_particle_degree(degree::Int, ::Nothing, num_nb::Int) = degree
@inline _cfl_particle_degree(degree::Int, degree_of, num_nb::Int) = min(degree, degree_of(num_nb))

"""
    order_reach(interp::DivergenceInterpolator, strategy::MOODStrategy) -> Int

Hops to which the flux of a particle depends on neighbours' *orders*. Drives the MOOD recompute
set `C ⊕ reach`. Defaults to 0; MUSCL overrides (1, or 2 for `EPD2`). Optional; host-only.
Replaces the deprecated `_order_reach` (a scheme that still implements that keeps working for now).
"""
order_reach(g::DivergenceInterpolator, s::MOODStrategy) =
    _overrides(_order_reach, Tuple{typeof(g), typeof(s)}, Tuple{DivergenceInterpolator, MOODStrategy}) ? _order_reach(g, s) : 0

"""
    has_cached_gradients(interp) -> Bool

Trait for schemes that keep per-particle reconstruction coefficients between the pre-gather and flux passes (MUSCL),
which they return by [`cached_gradients`](@ref) (default: `false`). `MOODu2` uses the second-order coefficients
`D+1 … 2D` for its curvature test, `MOODu3`, `MOODk` and `ShockOnly` the first derivatives. Read inside kernels (a
compile-time branch), so it is declared rather than derived.
"""
@inline has_cached_gradients(::DivergenceInterpolator) = false

"""
    cached_gradients(interp::DivergenceInterpolator) -> AbstractVector{SVector{B_LEN, State{M, T}}}

The per-particle reconstruction coefficients a scheme keeps between its pre-gather and flux passes, for schemes for
which [`has_cached_gradients`](@ref) is `true`. Entry `i` holds the (limited) coefficients of the reconstruction
polynomial of particle `i`, which are its derivatives (the MLS basis carries the Taylor prefactors), in the order of
the basis: `1 … D` the first derivatives, `D+1 … 2D` the pure second derivatives `∂_dd U` (degree ≥ 2), then the
mixed and higher terms. `MUSCL` returns its `gradients` buffer, valid after its pre-gather pass (`update_content!`)
of the current stage. The default throws an error.
"""
cached_gradients(g::DivergenceInterpolator) = error("`cached_gradients` not implemented for $(typeof(g))")


# =========================================================================
# 3b. GRID MOVER API
# =========================================================================

"""
    grid_velocity(mover::GridMover, eq, p_idx, U, pg, t) -> Space{D, T}

Velocity of particle `p_idx` under the mover, evaluated at the current stage geometry and state.
`NoGridMover` returns zero and disables the moving-grid machinery at compile time.
"""
function grid_velocity end


# =========================================================================
# 4. TIMESTEPPER API
# =========================================================================

"""
    update_size!(ts::TimeStepper, N_particles::Int, M_neighbors::Int)

Dynamically resizes all internal Runge-Kutta / IMEX stage buffers and interaction masks.
"""
@inline update_size!(::TimeStepper, ::Int, ::Int) = error("`update_size!` not implemented!")
