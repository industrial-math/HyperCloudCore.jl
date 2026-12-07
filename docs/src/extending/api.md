```@meta
CurrentModule = HyperCloudCore
```

# API Contracts

HyperCloudCore is extended by subtyping one of its abstract types and implementing a few methods. This page lists, per extension point, what is required and what is optional, followed by the reference for every method in `API.jl`.

Import the methods you extend (`import HyperCloudCore: flux, max_eigenvalue, ...`) or qualify them (`HyperCloudCore.flux(...) = ...`).

## A new PDE (`HyperbolicPDE{D, M, T}`)

| Method | Required | Used by |
|---|---|---|
| `flux(eq, U) -> Flux{D,M,T}` | always | all schemes |
| `max_eigenvalue(eq, U, d) -> T` | always | Rusanov flux, CFL estimate |
| `wave_speed(eq, U, d) -> T` | for Upwind (Tiwari, Praveen), WENO, `UpwindFlux` (scalar equations, `M = 1`) | the signed speed `∂F_d/∂U` (replaces the deprecated `velocity`) |
| `fluid_velocity(eq, U) -> Space{D,T}` | for Lagrangian movers | `LagrangianMover`, `ScaledLagrangianMover` |
| `max_eigenvalue(eq, U, d, shift) -> T` | optional | exact relative wave speed on moving grids (default: from `transport_speeds` if given, else `max_eigenvalue(eq, U, d) + \|shift\|`) |
| `transport_speeds(eq, d) -> State{M,T}` | optional | a linear diagonal transport `F_d = a_d .* U` (discrete-velocity models): per-component dissipation `\|a_{k,d}\|` in `RusanovFlux`/`UpwindFlux`/`AlignedRusanovFlux` (relative speeds in the moving frames), the exact shifted bound; block equations: `block_transport_speeds(eq, d, b)`, tabulated by the block stepper (default: `nothing`) |
| `is_admissible(eq, U) -> Bool` | optional | MOOD's physical admissibility detection (default: all components finite) |
| `nonadvective_rate(eq, U, G) -> State` | optional | what the equation does to a state besides transporting it: the tolerance of `MOODu3` (default: zero) |
| `state_scale(eq, U) -> State` | optional | the scale of each component: the cap of that tolerance, what `MOODu3` takes for a jump or for noise (default: `abs.(U)`) |
| `specific_entropy(eq, U) -> Real`, `has_specific_entropy(eq)` | optional | the specific entropy of a state, the quantity of a minimum principle (`MOODsmin`) |
| `entropy_density(eq, U) -> Real`, `has_entropy_density(eq)` | optional | a convex entropy per volume (`MOODsprod`, the indicator of eMOOD) |
| `shock_sensor(eq, U, G) -> (div u, Σ_d \|∂_d p\| / p)`, `has_shock_sensor(eq)` | optional | the divergence of the velocity and the normalised pressure gradient, for `ShockOnly` (the detection of GP-MOOD) |
| `stress_moments_type(eq)`, `stress_moments(eq, U) -> SVector`, `wall_traction(eq, m, wall) -> Space` | optional | the load of the fluid on a free body (`free_body`): moments of the state that are linear in it, and the force per area on a wall from them (`p n`; the momentum flux in the wall's frame for a kinetic model). Block states: `block_stress_moments(eq, Y, N, nb, p)` |
| `prim2cons`, `cons2prim` | optional | conversions (identity by default) |

Write PDE-dependent code against these methods rather than against fields of `eq`. On moving grids the schemes receive the PDE wrapped in an `ALEFrame`, and only the API methods are forwarded through that wrapper.

## A new source term

| Kind | Methods |
|---|---|
| `AbstractExplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)` |
| `AbstractImplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)`, `implicit_solve(st, U_in, γ, i, pg, t)` |

`implicit_solve` must return the solution $U$ of $U - \gamma S(U) = U_{\text{in}}$ for the particle `i`.

## A new spatial scheme (`DivergenceInterpolator`)

| Method | Required | Purpose |
|---|---|---|
| `(interp)(eq, i, f_i, nb_slice, pg, U, ib, strategy::MOODStrategy) -> State` | always | $\nabla\cdot F$ at particle `i` |
| `scheme_order(interp) -> Int` | always | maximum consistency order (replaces the deprecated `_extract_order`) |
| `update_size!(interp, N)` | always (may be a no-op) | grow internal per-particle buffers |
| `update_content!(interp, i, f_i, nb_slice, pg, U, ib)` | optional | pre-gather pass (e.g. cache gradients) |
| `prepare_geometry!(interp, pg)` | optional | refresh geometry-dependent caches before a right-hand side (default: no-op) |
| `uses_slot_buffers(interp) -> Bool` | optional | `false` if the scheme never writes the per-slot flux buffers (default `true`) |
| `divergence_degree(interp) -> Int` | optional | MLS degree for the CFL estimate (default: the order; replaces `_divergence_degree`) |
| `order_reach(interp, strategy) -> Int` | optional | hops over which fluxes depend on neighbours' orders (default 0; replaces `_order_reach`) |
| `has_cached_gradients(interp)`, `cached_gradients(interp)` | optional | enables `MOODu2`'s curvature test and the tolerance of `MOODu3`; the second differences of `MOODu3` and `MOODk` are taken against the linear reconstruction |

Inside the functor:

- Read the particle's order from `pg.core.particle_orders[i]` (the consistency order) and lower it locally if the neighbourhood is too small.
- `U` is the stage state vector (`f_i == U[i]`). Neighbour states are `neighbour_states(U, pg)[k]` and the differences to `f_i` are `neighbour_differences(U, pg, f_i)[k]` for a slot `k ∈ nb_slice`; `pg.neighbor.indices[k]` is the neighbour's particle index.
- Write per-neighbour scratch only to slots `k ∈ nb_slice` of `ib` (`ib.df_flux`, `ib.df_scratch`, `ib.mask`; they are disjoint between particles, which makes the passes thread-safe).
- If the scheme caches per-particle data in `update_content!`, `order_reach` must cover how far that data is read: MUSCL reads neighbours' gradients, so its reach is at least 1.

Define the optional hooks **after** the scheme's type, next to the scheme; the time-stepping files only refer to the abstract type.

## A new MOOD criterion or strategy

See [Multi-Dimensional Optimal Order Detection (MOOD)](@ref) for the signatures of the criterion functor, `_get_interface_orders` and the forcing (`forces_neighbours`, `forced_order`).

## A new grid mover, boundary condition or weight function

- **Grid mover:** `grid_velocity(mover, eq, p, U, pg, t) -> Space{D,T}`; see [Moving Grids (ALE)](@ref).
- **Boundary condition:** functor `(bc)(pg, rhos_buffer, tag, ts, eq, t)`; see [Boundary Conditions](@ref).
- **Weight function:** functor on the squared distance plus `get_cutoff`; see [MLS Weight Functions](@ref).

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["API.jl"]
```

## Deprecated

These names still work for one release: each forwards to its replacement with a deprecation warning, and an equation or
a scheme that still implements the old hook keeps working (the stepper warns when it is built).

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["Deprecated.jl"]
```
