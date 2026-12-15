export MLSWeightFunction, AbstractBoundaryCondition, NoGridMover, GridMover
export AbstractSlopeLimiter, DivergenceInterpolator, NumericalFluxFunction
export HyperbolicPDE
export AbstractSourceTerm, AbstractExplicitSourceTerm, AbstractImplicitSourceTerm, NoExplicitSource, NoImplicitSource
export TimeStepper, MOODStrategy, MOODCriterion, MOOD, NoMOOD, NoStrategy

"""
    MLSWeightFunction

Base type for Moving Least Squares (MLS) kernel weight functions.

# API Requirements
- Must be callable as `(wf::MLSWeightFunction)(r²::Real) -> Real`, returning the scaling weight for a given **squared**
  distance `r²` (the neighbour search passes squared distances, which saves a square root per pair).
- `get_cutoff(wf) -> Real`: the interaction radius (the neighbour search range).
"""
abstract type MLSWeightFunction end

"""
    GridMover

Base type for Arbitrary Lagrangian-Eulerian (ALE) grid motion. The time stepper integrates the
particle positions with the explicit part of its tableau and adds the ALE term `w·∇ρ` to the
state equation, so the coupled system keeps the tableau's order.

# API Requirements
- `grid_velocity(mover, eq, U, p_idx, pg, t) -> Space{D, T}`.
- `NoGridMover` is the static grid and compiles the moving-grid path away.
"""
abstract type GridMover end
"Static grid: zero grid velocity, moving-grid code paths compiled away."
struct NoGridMover <: GridMover end

"""
    AbstractBoundaryCondition

Base type for particle grid boundary conditions.

# API Requirements
- The functor `(bc)(pg, rhos_buffer, tag, ts, eq, t, reference)`: sets the states of the ghost particles of boundary
  tag `tag` in `rhos_buffer` (called by `apply_boundary_conditions!` for every tag of the domain's `bc_map`);
  `reference` is the state of the step start, which a condition may read (or ignore).
- Optional: `requires_shape(bc)` (`true` if it needs a shape-based domain, default `false`).
"""
abstract type AbstractBoundaryCondition end

"""
    NumericalFluxFunction

Base type for approximate Riemann solvers and numerical interface fluxes.

# API Requirements
Implement `(::NumericalFluxFunction)(f_L, f_R, F_L, F_R, eq::HyperbolicPDE) -> Flux{D, M, T}`.
For each axis `d`, `f_L[d]` and `f_R[d]` are the left and right reconstructed states, and
`F_L[d]` and `F_R[d]` are their physical flux components along that axis.
"""
abstract type NumericalFluxFunction end

"""
    MOODStrategy

Base type dictating how polynomial order degradation cascades through the spatial neighborhood during Multi-Dimensional Optimal Order Detection (MOOD).

# API Requirements
- `_get_interface_orders(strategy, pg, i, j) -> (o_i, o_j)`: interface degrees of the edge `(i, j)` (MUSCL).
- `forced_order(strategy, j, pg, triggered, snapshot) -> Int`: optional forcing; the order particle
  `j` is lowered to given the particles that dropped (`triggered`) and the post-decrement `snapshot`
  of the orders (a kernel body: per-particle reads only). Defaults to `snapshot[j]`; strategies that
  force also return `true` from `forces_neighbours(strategy)`.
- `order_reach(interp, strategy)` on the interpolator side declares how far (hops) fluxes depend
  on neighbours' orders, so the stepper can recompute only `C ⊕ reach`.
"""
abstract type MOODStrategy end

"Strategy without interface rules or forcing; used by `MOOD()`."
struct NoStrategy <: MOODStrategy end

"""
    MOODCriterion

Base type for discrete maximum principles (DMP) and physical admissibility checks.

# API Requirements
- Must implement the functor: `(m::MOOD{<:MOODStrategy, C})(interp, p_idx, U_prev_i, nb_slice, U_cand_i, pg, U_prev) -> Bool`, where `U_prev` is the state vector of the previous stage (neighbour states via `neighbour_states(U_prev, pg)`)
- Returns `true` if the candidate state `U_cand_i` violates the criterion, triggering an order drop. See the MOOD page
  for the optional hooks of a criterion.
"""
abstract type MOODCriterion end
"Criterion that never flags; `MOOD()` disables order reduction."
struct NoMOOD <: MOODCriterion end

"""
    MOOD{S <: MOODStrategy, C <: MOODCriterion}

Wrapper coupling a `MOODCriterion` (the trigger) with a `MOODStrategy` (the response).
`MOOD(strategy, criterion; diagnostics = true)` makes the stepper record what MOOD does and why (`MOODDiagnostics`).
"""
struct MOOD{S <: MOODStrategy, C <: MOODCriterion}
    strategy::S
    criterion::C
    diagnostics::Bool
end
MOOD(strategy::MOODStrategy, criterion::MOODCriterion; diagnostics::Bool = false) = MOOD(strategy, criterion, diagnostics)

# Default fallback for schemes without MOOD
MOOD() = MOOD(NoStrategy(), NoMOOD())

"""
    AbstractSlopeLimiter

Base type for spatial reconstruction limiters (e.g., Venkatakrishnan, MinMod).

# API Requirements
- Must implement `_limit_slopes(limiter::AbstractSlopeLimiter, raw_grad, nb_slice, f_i, f_all, pg, dist_all, max_degree)` returning a bounded gradient `SVector`.
"""
abstract type AbstractSlopeLimiter end

"""
    DivergenceInterpolator

Central component for executing spatial reconstruction and computing the flux divergence.

# API Requirements
- Must implement the primary execution functor: `(::DivergenceInterpolator)(eq::HyperbolicPDE, i::Int, f_i::State, nb_slice::OrdinalRange, pg::ParticleGrid, U::AbstractVector{State}, ib::InteractionBuffer, strategy::MOODStrategy) -> State{M, T}`,
  the divergence `∇·F` at particle `i` (the stepper's right-hand side is its negative), where `U` is the stage state
  vector (`f_i == U[i]`); neighbour states are read through `neighbour_states(U, pg)[k]` /
  `neighbour_differences(U, pg, f_i)[k]` for a slot `k` of `nb_slice`, and `ib` holds the per-slot scratch (`df_flux`,
  `df_scratch`, `mask`).
- Must implement `@inline scheme_order(interp) -> Int`: the maximum **consistency order**. Every
  scheme reads `pg.core.particle_orders` in this convention (MUSCL: reconstruction degree = order − 1).
- Optional (see `API.jl`): `update_size!(interp, N_particles)` (grow per-particle buffers), `update_content!(interp, i,
  f_i, nb_slice, pg, U, ib)` (the pre-pass, e.g. caching gradients), `prepare_geometry!(interp, pg)` (refresh
  geometry-dependent caches), all no-ops by default; `uses_slot_buffers(interp)` (`false` if the per-slot flux buffers
  are never used), `divergence_degree(interp)`, `order_reach(interp, strategy)`,
  `cached_gradients(interp)`. On moving grids the interpolator receives the PDE wrapped in an `ALEFrame` or a
  `LagrangianFrame`.
"""
abstract type DivergenceInterpolator end

"""
    HyperbolicPDE{D, M, T}

The pure physical system of equations. 
Defines the spatial dimensions `D`, number of equations `M` and numeric type `T`.

# API Requirements
- `flux(eq::HyperbolicPDE, U::State)`: Returns the analytical `Flux{D, M, T}`.
- `max_eigenvalue(eq::HyperbolicPDE, U::State, d::Int, shift::Real)`: Returns the wave speed bound in dimension `d`,
  the largest `|λ − shift|` (`shift = 0` on a grid at rest, the frame velocity on a moving grid).

Both are derived for the two special structures: a linear diagonal transport implements `transport_speeds(eq, d)`
instead (flux `a_d .* U`, bound `maximum(abs.(a_d .- shift))`), a scalar equation (`M = 1`) gets `max_eigenvalue` from
its signed speed `wave_speed(eq, U, d)` (`|wave_speed − shift|`).

# Optional API
- `wave_speed(eq, U, d)`: the signed characteristic speed of a scalar equation (`M = 1`), for the upwind schemes,
  WENO and `UpwindFlux`. The other optional hooks (moving grids, MOOD, free bodies, block equations) are listed in
  `API.jl` and on the docs page of the API, with the feature that needs each.
"""
abstract type HyperbolicPDE{D, M, T} end

"""
    AbstractSourceTerm

Base type for RHS source terms (e.g., gravity, kinetic relaxation, reactions).
"""
abstract type AbstractSourceTerm end

"""
    AbstractExplicitSourceTerm <: AbstractSourceTerm

Source term evaluated explicitly during the explicit Runge-Kutta or IMEX explicit stages.

# API Requirements
- Must implement `evaluate_source(st::AbstractExplicitSourceTerm, f_i, i, pg, t) -> State{M, T}`.
"""
abstract type AbstractExplicitSourceTerm <: AbstractSourceTerm end

"""
    AbstractImplicitSourceTerm <: AbstractSourceTerm

Source term evaluated implicitly via stiff solvers during IMEX integration.

# API Requirements
- Must implement `implicit_solve(st::AbstractImplicitSourceTerm, f_i, dt, i, pg, t) -> State{M, T}`.
"""
abstract type AbstractImplicitSourceTerm <: AbstractSourceTerm end

"""
    NoExplicitSource()

Empty explicit source term: `evaluate_source` returns a zero state.
"""
struct NoExplicitSource <: AbstractExplicitSourceTerm end

"""
    NoImplicitSource()

Empty implicit source term: `evaluate_source` returns a zero state and `implicit_solve` returns its input state
unchanged.
"""
struct NoImplicitSource <: AbstractImplicitSourceTerm end

"""
    TimeStepper

The global orchestrator advancing the PDE over time. 

# API Requirements
- Must implement the primary execution functor: `(::TimeStepper)(eq::HyperbolicPDE, pg::ParticleGrid, t::Real, dt::T)` which updates the grid in-place.
- Must manage intermediate allocations and buffer sizing internally via `update_size!`.
"""
abstract type TimeStepper end