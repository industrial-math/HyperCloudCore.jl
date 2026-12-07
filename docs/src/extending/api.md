```@meta
CurrentModule = HyperCloudCore
```

# API Contracts

HyperCloudCore is extended by subtyping one of its abstract types and implementing a few methods. This page lists, per extension point, what is required and what is optional, followed by the reference for every method in `API.jl`.

Import the methods you extend (`import HyperCloudCore: flux, max_eigenvalue, ...`) or qualify them (`HyperCloudCore.flux(...) = ...`).

## A new PDE (`HyperbolicPDE{D, M, T}`)

An equation implements two methods, `flux` and `max_eigenvalue`; everything else is optional and only needed by the
feature in the middle column. Two structures derive even the required ones: a scalar equation (`M = 1`) gives its
signed speed and gets its wave speed bound and its transport velocity from it, a linear diagonal transport (a
discrete-velocity model) gives its per-component speeds and gets its flux and its bounds from them.

| Method | Needed for | Default |
|---|---|---|
| `flux(eq, U) -> Flux{D,M,T}` | always | `a_d .* U` from `transport_speeds`, else none |
| `max_eigenvalue(eq, U, d) -> T` | always: Rusanov flux, CFL step | `maximum(abs.(a_d))` from `transport_speeds`; `\|wave_speed(eq, U, d)\|` for `M = 1`; else none |
| `wave_speed(eq, U, d) -> T` | scalar equations (`M = 1`) with the upwind divergences (Tiwari, Praveen), WENO, `UpwindFlux` | none (replaces the deprecated `velocity`) |
| `transport_speeds(eq, d) -> State{M,T}` | a linear diagonal transport `F_d = a_d .* U`: per-component dissipation `\|a_{k,d}\|` in `RusanovFlux`/`UpwindFlux`/`AlignedRusanovFlux` (relative speeds in the moving frames), the defaults of `flux` and of both bounds | `nothing` (no such structure) |
| `fluid_velocity(eq, U) -> Space{D,T}` | Lagrangian movers (`LagrangianMover`, `ScaledLagrangianMover`, `LagrangianFrame`) | `(wave_speed(eq, U, d))_d` for `M = 1`, else none |
| `max_eigenvalue(eq, U, d, shift) -> T` | moving grids: the bound `max \|λ − shift\|` in the frame of the particle | exact from `transport_speeds`, else `max_eigenvalue(eq, U, d) + \|shift\|` (safe, more dissipative) |
| `is_admissible(eq, U) -> Bool` | MOOD's physical admissibility detection (PAD) | all components finite |
| `nonadvective_rate(eq, U, G) -> State` | the tolerance of `MOODu3`: what the equation does to a state besides transporting it | zero |
| `state_scale(eq, U) -> State` | `MOODu3`: the scale of each component (the cap of that tolerance, jumps, noise) | `abs.(U)` |
| `cons2prim(eq, U)`, `prim2cons(eq, V)` | `MOODNAD` with `primitive = true` reads `cons2prim`; `prim2cons` is for the physics package's initial data | identity |
| `specific_entropy(eq, U) -> Real` | `MOODsmin` (the minimum principle of the specific entropy) | none; `has_specific_entropy(eq)` is derived from the method |
| `entropy_density(eq, U) -> Real` | `MOODsprod` (eMOOD's entropy production) | none; `has_entropy_density(eq)` is derived from the method |
| `shock_sensor(eq, U, G) -> (div u, Σ_d \|∂_d p\| / p)` | `ShockOnly` (GP-MOOD's detection) | none; `has_shock_sensor(eq)` is derived from a method with an untyped `G` |
| `stress_moments(eq, U) -> SVector`, `wall_traction(eq, m, wall) -> Space` | the load of the fluid on a free body (`free_body`): moments linear in the state, the force per area on a wall from them | none; `stress_moments_type(eq)` is derived from the moments' type (`nothing`: no load) |

So a scalar conservation law writes `flux` and `wave_speed` (plus the exact shifted bound for moving grids), a system
`flux`, `max_eigenvalue` and what its features need (`fluid_velocity`, the shifted bound, `is_admissible`, …), and a
discrete-velocity model `transport_speeds` with `fluid_velocity` and `is_admissible` (and `max_eigenvalue` if it has
a precomputed bound, cheaper than the maximum over the components). The traits `has_specific_entropy`,
`has_entropy_density`, `has_shock_sensor` and `stress_moments_type` are evaluated on the host when a stepper or a body
is built; a package declares them only where the derivation cannot see its method (an equation that is not a
`HyperbolicPDE`, a sensor with a typed gradient argument). `has_cached_gradients` of a scheme is read inside kernels
and stays declared.

Write PDE-dependent code against these methods rather than against fields of `eq`. On moving grids the schemes
receive the PDE wrapped in an `ALEFrame` or a `LagrangianFrame`, which forward `flux` (relative to the frame),
`max_eigenvalue` (as the shifted bound), `wave_speed` (shifted), `transport_speeds` (`ALEFrame` only), `prim2cons` and
`cons2prim`; the MOOD criteria and the sources always get the equation itself.

## A block equation

A block equation (see [Block States](@ref)) is a `HyperbolicPDE{D, W, T}` whose state type is one block of `W`
components. Every `HyperbolicPDE` is one with a single block, so all block hooks have defaults that reproduce the
equation's own; an equation of several blocks implements:

| Method | Needed for | Default |
|---|---|---|
| `num_blocks(eq) -> Int` | always | `1` |
| `block_transport_speeds(eq, d, b) -> State{W,T}` | a discrete-velocity block: per-component dissipation, tabulated once by the stepper | `transport_speeds(eq, d)` |
| `block_flux(eq, U, b) -> Flux{D,W,T}` | always | `a_{b,d} .* U` from `block_transport_speeds`, else `flux(eq, U)` |
| `block_max_eigenvalue(eq, U, d, b) -> T` | always: the CFL step, Rusanov without speeds | `max_eigenvalue(eq, U, d)` |
| `block_max_eigenvalue(eq, U, d, b, shift) -> T` | moving grids | `block_max_eigenvalue(eq, U, d, b) + \|shift\|` |
| `block_wave_speed(eq, U, d, b) -> T` | blocks of one component with the speed-based schemes | `wave_speed(eq, U, d)` |
| `block_is_admissible(eq, U, b) -> Bool` | MOOD's PAD per block | `is_admissible(eq, U)` |
| `admissible_partial_type(eq)`, `block_admissible_partial(eq, Y, N, nb, blocks, p)`, `finalize_admissible(eq, partial)` | MOOD's PAD across the blocks (positivity of the moments), additive over block ranges | `nothing`: no cross-block check; gives `block_admissible` |
| `fluid_velocity_partial_type(eq)`, `block_fluid_velocity_partial(eq, Y, N, nb, blocks, p)`, `finalize_fluid_velocity(eq, partial)` | Lagrangian movers on blocks | `nothing`; gives `block_fluid_velocity` |
| `block_stress_moments(eq, Y, N, nb, p) -> SVector` | free bodies on blocks (with `wall_traction`) | none |
| `wall_reduction_type(op, eq)`, `block_wall_reduce`, `block_wall_apply` | a `MirrorBC` operator that needs all blocks of a ghost | `nothing`: the operator acts block by block |

`block_admissible(eq, Y, N, nb, p)` and `block_fluid_velocity(eq, Y, N, nb, p)` follow from the additive forms, which a
state split over devices (`BlockDevices`) needs anyway; implement those rather than the whole forms.

## A new source term

| Kind | Methods |
|---|---|
| `AbstractExplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)` |
| `AbstractImplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)`, `implicit_solve(st, U_in, γ, i, pg, t)` |
| `AbstractExplicitBlockSource` (block equations, wrapped in a `BlockSourceTerm`) | `reduction_type(st)`, `block_reduce(st, p, Y, N, nb, pg, t, dt_coeff)` or its additive form, `block_source(st, U, b, params, p, pg, t)` |
| `AbstractImplicitBlockSource` | the above and `block_implicit_solve(st, U, b, params, dt_coeff, p, pg, t)` |

`implicit_solve` must return the solution $U$ of $U - \gamma S(U) = U_{\text{in}}$ for the particle `i`; an implicit term
implements `evaluate_source` too, for the stages of an IMEX tableau without an implicit diagonal. The additive form of
a block source's reduction is `reduction_partial_type(st)`, `block_partial(st, p, Y, N, nb, blocks, pg, t)` and
`finalize_reduction(st, p, partial, pg, t, dt_coeff)`: a source that gives it gets `block_reduce` and runs on a state
split over devices (see `AbstractBlockSource` on [Block States](@ref)).

## A new spatial scheme (`DivergenceInterpolator`)

| Method | Required | Purpose |
|---|---|---|
| `(interp)(eq, i, f_i, nb_slice, pg, U, ib, strategy::MOODStrategy) -> State` | always | $\nabla\cdot F$ at particle `i` |
| `scheme_order(interp) -> Int` | always | maximum consistency order (replaces the deprecated `_extract_order`) |
| `update_size!(interp, N)` | optional | grow internal per-particle buffers (default: no-op) |
| `update_content!(interp, i, f_i, nb_slice, pg, U, ib)` | optional | pre-gather pass, e.g. cache gradients (default: no-op) |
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

## A new grid mover, boundary condition, wall or weight function

- **Grid mover:** `grid_velocity(mover, eq, p, U, pg, t) -> Space{D,T}`; see [Moving Grids (ALE)](@ref).
- **Boundary condition:** functor `(bc)(pg, rhos_buffer, tag, ts, eq, t)`; see [Boundary Conditions](@ref).
- **Wall operator of a `MirrorBC`:** functor `(op)(eq, U, wall::WallPoint)` (and `(op)(eq, U, wall, U_wall)` with
  `uses_wall_state(op) = true`); a conservative wall closes its pairs through the hooks on [Wall Faces](@ref).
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
