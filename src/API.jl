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

"""
    flux(eq::HyperbolicPDE{D, M, T}, U::State{M, T})

Computes the physical flux vector for a given state across all spatial dimensions. 

# Arguments
- `eq::HyperbolicPDE`: The physical equation system.
- `U::State{M, T}`: The local conservative state vector.

# Returns
- A `Flux{D, M, T}` object containing the flux evaluations for all `D` dimensions.
"""
@inline flux(eq::HyperbolicPDE, u::State) = error("`flux` not implemented for $(typeof(eq))")

"""
    max_eigenvalue(eq::HyperbolicPDE{D, M, T}, U::State{M, T}, d::Int)

Calculates the maximum absolute wave speed of the system along a specific spatial axis.

# Arguments
- `eq::HyperbolicPDE`: The physical equation system.
- `U::State{M, T}`: The local conservative state.
- `d::Int`: The spatial dimension index.

# Returns
- A scalar of type `T` representing the highest observed eigenvalue for that dimension.
"""
@inline max_eigenvalue(eq::HyperbolicPDE, u::State, dim::Int) = error("`max_eigenvalue` not implemented for $(typeof(eq))")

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
- the block pipeline tabulates the speeds of every block once ([`block_transport_speeds`](@ref)) and its flux pass
  reads them from that table.

The rest of the contract stays the equation's own: `flux` (it must be `a_d .* U`), `max_eigenvalue(eq, U, d)` (the CFL
step), `velocity`. Called inside kernels (with a constant `d` after inlining: unroll over the axes with `ntuple(…, Val(D))`).
"""
@inline transport_speeds(eq::HyperbolicPDE, d::Int) = nothing

"""
    prim2cons(eq::HyperbolicPDE, U::State)

Converts a state vector from primitive to conservative variables. Defaults to identity mapping if not overridden.

# Arguments
- `eq::HyperbolicPDE`: The physical equation system.
- `U::State`: The primitive state vector.

# Returns
- The transformed conservative `State`.
"""
@inline prim2cons(eq::HyperbolicPDE, u::State) = u

"""
    cons2prim(eq::HyperbolicPDE, W::State)

Converts a state vector from conservative to primitive variables. Defaults to identity mapping if not overridden.

# Arguments
- `eq::HyperbolicPDE`: The physical equation system.
- `W::State`: The conservative state vector.

# Returns
- The transformed primitive `State`.
"""
@inline cons2prim(eq::HyperbolicPDE, u::State) = u

"""
    wave_speed(eq::HyperbolicPDE{D, 1, T}, U::State{1, T}, d::Int) -> T

The characteristic speed `∂F_d/∂U` of a scalar equation (`M = 1`) at the state `U` along axis `d`, with its sign: the
speed the schemes upwind with. Read by the upwind divergences ([`TiwariAlgorithm`](@ref), [`PraveenAlgorithm`](@ref)),
[`WENO`](@ref) (both for `M = 1` only) and by [`UpwindFlux`](@ref) for `M = 1` (where the secant of the flux has lost
its digits); a system (`M > 1`) does not need it. Optional: only for these schemes. Runs inside kernels.

On a moving grid the frames ([`ALEFrame`](@ref), [`LagrangianFrame`](@ref)) subtract the frame velocity, and a block
equation gives the speed of a block with [`block_wave_speed`](@ref).

It replaces the deprecated `velocity(eq, U, d)`, the `M × M` flux Jacobian of which every scheme read only the entry
`[1, 1]`. An equation that still implements `velocity` keeps working for now: the default is `velocity(eq, U, d)[1, 1]`
(with a deprecation warning when the stepper is built).
"""
@inline wave_speed(eq::HyperbolicPDE, u::State, d::Int) = velocity(eq, u, d)[1, 1]

"""
    fluid_velocity(eq::HyperbolicPDE{D, M, T}, U::State{M, T}) -> Space{D, T}

The material (transport) velocity of the state. Only required by Lagrangian-type grid movers
(`LagrangianMover`, `ScaledLagrangianMover`).
"""
@inline fluid_velocity(eq::HyperbolicPDE, u::State) = error("`fluid_velocity` not implemented for $(typeof(eq))")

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
criterion is in its units). Read by [`MOODsmin`](@ref). Optional: an equation with such an entropy adds this method and
[`has_specific_entropy`](@ref)`(eq) = true` (the stepper refuses `MOODsmin` otherwise). It is a property of the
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
scalar conservation law. Optional: an equation adds this method and [`has_entropy_density`](@ref)`(eq) = true` (the
stepper refuses `MOODsprod` otherwise). Runs inside kernels; `NaN` for a state without an entropy.
"""
entropy_density(eq, U::State) = throw(ArgumentError("`entropy_density` is not implemented for this equation"))

"""
    has_specific_entropy(eq) -> Bool

`true` for an equation that implements [`specific_entropy`](@ref), which [`MOODsmin`](@ref) needs (default: `false`).
Checked when the stepper is built. Replaces, with [`has_entropy_density`](@ref), the deprecated `has_entropy`: the
default is `true` for an equation that still declares `has_entropy(eq) = true`.
"""
has_specific_entropy(eq) = _declares_entropy(eq)

"""
    has_entropy_density(eq) -> Bool

`true` for an equation that implements [`entropy_density`](@ref), which [`MOODsprod`](@ref) needs (default: `false`).
Checked when the stepper is built; see [`has_specific_entropy`](@ref) for the deprecated `has_entropy`.
"""
has_entropy_density(eq) = _declares_entropy(eq)

"""
    shock_sensor(eq, U::State, G) -> (div_u, grad_p)

The divergence of the velocity and the normalised pressure gradient `Σ_d |∂_d p| / p` of the state `U` with the gradient
`G` (`G[d]` is `∂U/∂x_d`, e.g. the coefficients a scheme caches), the two quantities of GP-MOOD's
compressibility–shock detection. Both are dimensional (a rate, an inverse length). [`ShockOnly`](@ref) asks its
criterion where `div_u < −σ_v` or `grad_p > σ_p`. Optional: an equation that has one adds the method and
[`has_shock_sensor`](@ref)`(eq) = true`. Runs inside kernels.
"""
shock_sensor(eq, U::State, G) = throw(ArgumentError("`shock_sensor` is not implemented for this equation"))
"`true` for an equation that implements [`shock_sensor`](@ref) (default: `false`)."
has_shock_sensor(eq) = false

"""
    stress_moments_type(eq) -> Type{SVector{K, T}} or nothing

The type of [`stress_moments`](@ref) of the equation, `nothing` (the default) for an equation without them: its fluid
exerts no load on a free body ([`free_body`](@ref)), which then moves under gravity and contact alone.
"""
stress_moments_type(eq) = nothing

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

Dynamically resizes internal evaluation buffers (like cached gradients) to match the particle grid capacity.
"""
@inline update_size!(::DivergenceInterpolator, ::Int) = error("`update_size!` not implemented!")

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
    cached_gradients(interp) -> AbstractVector{SVector{B_LEN, State}}

Trait for schemes that keep per-particle reconstruction coefficients between the pre-gather and
flux passes (MUSCL). `MOODu2` uses the second-order coefficients `D+1 … 2D` for its curvature test.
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
