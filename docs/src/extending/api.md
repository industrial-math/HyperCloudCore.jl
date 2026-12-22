```@meta
CurrentModule = HyperCloudCore
```

# API Contracts

HyperCloudCore is extended by subtyping one of its abstract types and implementing a few methods. This page lists, per extension point, what is required and what is optional, followed by the reference for every method in `API.jl`.

Import the methods you extend (`import HyperCloudCore: flux, max_eigenvalue, ...`) or qualify them (`HyperCloudCore.flux(...) = ...`).

## A new PDE (`HyperbolicPDE{D, M, T}`)

An equation implements two methods, `flux` and the wave speed bound `max_eigenvalue(eq, U, d, shift)`; everything else
is optional and only needed by the feature in the middle column. Two structures derive even the required ones: a scalar equation (`M = 1`) gives its
signed speed and gets its wave speed bound and its transport velocity from it, a linear diagonal transport (a
discrete-velocity model) gives its per-component speeds and gets its flux and its bounds from them.

| Method | Needed for | Default |
|---|---|---|
| `flux(eq, U) -> Flux{D,M,T}` | always | `a_d .* U` from `transport_speeds`, else none |
| `max_eigenvalue(eq, U, d, shift) -> T` | always: Rusanov flux, CFL step (`shift = 0`), moving grids (the bound `max \|λ − shift\|` in the frame of the particle) | `maximum(abs.(a_d .- shift))` from `transport_speeds`; `\|wave_speed(eq, U, d) − shift\|` for `M = 1`; else none |
| `wave_speed(eq, U, d) -> T` | scalar equations (`M = 1`) with the upwind divergences (Tiwari, Praveen), WENO, `UpwindFlux` | `a_d[1]` from `transport_speeds`, else none |
| `transport_speeds(eq, d) -> State{M,T}` | a linear diagonal transport `F_d = a_d .* U`: per-component dissipation `\|a_{k,d}\|` in `RusanovFlux`/`UpwindFlux`/`AlignedRusanovFlux` (relative speeds in the moving frames), the defaults of `flux` and of both bounds | `nothing` (no such structure) |
| `fluid_velocity(eq, U) -> Space{D,T}` | Lagrangian movers (`LagrangianMover`, `ScaledLagrangianMover`, `LagrangianFrame`) | `(wave_speed(eq, U, d))_d` for `M = 1`, else none |
| `is_admissible(eq, U) -> Bool` | MOOD's physical admissibility detection (PAD) | all components finite |
| `nonadvective_rate(eq, U, G) -> State` | the tolerance of `MOODu3`: what the equation does to a state besides transporting it | zero |
| `state_scale(eq, U) -> State` | `MOODu3`: the scale of each component (the cap of that tolerance, jumps, noise) | `abs.(U)` |
| `cons2prim(eq, U)` | `MOODNAD` with `primitive = true` | identity |
| `specific_entropy(eq, U) -> Real` | `MOODsmin` (the minimum principle of the specific entropy) | none; `has_specific_entropy(eq)` is derived from the method |
| `entropy_density(eq, U) -> Real` | `MOODsprod` (eMOOD's entropy production) | none; `has_entropy_density(eq)` is derived from the method |
| `shock_sensor(eq, U, G) -> (div u, Σ_d \|∂_d p\| / p)` | `ShockOnly` (GP-MOOD's detection) | none; `has_shock_sensor(eq)` is derived from a method with an untyped `G` |
| `stress_moments(eq, U) -> SVector`, `wall_traction(eq, m, wall) -> Space` | the load of the fluid on a free body (`free_body`): moments linear in the state, the force per area on a wall from them | none; `stress_moments_type(eq)` is derived from the moments' type (`nothing`: no load) |

So a scalar conservation law writes `flux` and `wave_speed`, a system `flux`, `max_eigenvalue(eq, U, d, shift)` and what
its features need (`fluid_velocity`, `is_admissible`, …), and a discrete-velocity model `transport_speeds` with
`fluid_velocity` and `is_admissible` (and `max_eigenvalue` if it has a precomputed bound, cheaper than the maximum over
the components). The bound is one hook for the frame at rest and the moving frames: `max_eigenvalue(eq, U, d)` is
`max_eigenvalue(eq, U, d, 0)`, and an exact `max |λ − shift|` gives a Lagrangian frame its full reduction of the
dissipation. Up to 0.9 the three-argument form was the hook, with the default `max_eigenvalue(eq, U, d) + |shift|` on
moving grids; an equation that still implements only that form keeps working for now (its own method on a grid at rest,
that safe bound on moving grids for a system, the default from `wave_speed` for a scalar equation), with a deprecation
warning when the stepper is built. A system with neither form is refused there. The traits `has_specific_entropy`,
`has_entropy_density`, `has_shock_sensor` and `stress_moments_type` are evaluated on the host when a stepper or a body
is built; a package declares them only where the derivation cannot see its method (an equation that is not a
`HyperbolicPDE`, a sensor with a typed gradient argument).

Write PDE-dependent code against these methods rather than against fields of `eq`. On moving grids the schemes
receive the PDE wrapped in an `ALEFrame` or a `LagrangianFrame`, which forward `flux` (relative to the frame),
`max_eigenvalue` (the equation's bound with the frame velocity added to the shift), `wave_speed` (shifted), `transport_speeds` (`ALEFrame` only) and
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
| `block_max_eigenvalue(eq, U, d, b, shift) -> T` | always: the CFL step, Rusanov without speeds (`shift = 0`), moving grids | `max_eigenvalue(eq, U, d, shift)` (an ordinary equation run as one block keeps its exact shifted bound) |
| `block_wave_speed(eq, U, d, b) -> T` | blocks of one component with the speed-based schemes | `wave_speed(eq, U, d)` |
| `block_is_admissible(eq, U, b) -> Bool` | MOOD's PAD per block | `is_admissible(eq, U)` |
| `block_moments(eq, U, b) -> SVector` | the per-particle moments, as the contribution of one block (linear in the state): MOOD's PAD across the blocks, the Lagrangian movers, the block sources' default reduction | `nothing`: no moments |
| `finalize_admissible(eq, m) -> Bool` | MOOD's PAD across the blocks from the summed moments (positivity) | `true`: no cross-block check |
| `finalize_fluid_velocity(eq, m) -> Space{D,T}` | Lagrangian movers on blocks, from the summed moments | an error |
| `block_stress_moments(eq, U, b) -> SVector` | free bodies on blocks (with `wall_traction`), per block | `nothing` |
| `parent_equation(eq)` | the whole equation of a block form: `wall_species`, `wall_face` and `wall_traction` forward to it | `nothing` |
| `wall_reduction_type(op, eq)`, `block_wall_reduce`, `block_wall_apply` | a `MirrorBC` operator that needs all blocks of a ghost | `nothing`: the operator acts block by block |
| [`wall_apply_reads_blocks`](@ref)`(op, eq) -> Bool` | a wall whose application reads its own block only, on a state split over devices | `true`: the rows of all blocks are gathered |
| `wall_partial_type(op, eq)`, `block_wall_partial`, `block_wall_finalize` | such a wall whose reduction is a sum over the blocks: the devices exchange the sums instead of the rows, see [Walls on blocks](@ref) | `nothing`: the rows are exchanged |
| `Adapt.adapt_structure(::KernelTables, op)` for a `MirrorBC` operator | a kernel form of the operator, `kernel_tables(AT, op)`, that the wall kernels get instead of it (the ghost fit, the block wall's reduction and application; the reduction's parameter type is the form's): e.g. a type that says which parts of the operator a wall needs, so its kernels compile only those. It must agree with the operator on `uses_wall_state`; the host-side hooks get the operator itself | the operator itself |
| `Adapt.adapt_structure(::KernelTables{AT}, eq)` (and `Adapt.adapt_structure(to, eq)` for the arrays it adds; the same for a block source that holds the equation) | data the kernel functions read with a run-time index (a velocity grid): the equation with it as arrays of type `AT`, the form `kernel_tables(AT, eq)` the stepper hands its kernels; on a GPU a run-time index into a static vector of the equation copies all kernel arguments to local memory (see [Tables for the kernels](@ref)) | the equation itself |

HyperCloudCore sums the per-block hooks over the blocks of a particle and owns the indexing of the block-major state
(`block_moments(eq, Y, N, nb, p)` is the sum, which a package's own reductions call; on a state split over devices,
`BlockDevices`, every part sums its blocks and the parts' sums are added on the host). `block_admissible(eq, Y, N, nb, p)`
and `block_fluid_velocity(eq, Y, N, nb, p)` are the finalized sums, functions to call, not hooks.

## A new source term

| Kind | Methods |
|---|---|
| `AbstractExplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)` |
| `AbstractImplicitSourceTerm` | `evaluate_source(st, U, i, pg, t)`, `implicit_solve(st, U_in, γ, i, pg, t)` |
| `AbstractExplicitBlockSource` (block equations, wrapped in a `BlockSourceTerm`) | `reduction_type(st)`, `finalize_reduction(st, m, dt_coeff, p, pg, t)`, `block_source(st, U, b, params, p, pg, t)`; optional `block_partial(st, eq, U, b)` |
| `AbstractImplicitBlockSource` | the above and `block_implicit_solve(st, U, b, params, dt_coeff, p, pg, t)` |

`implicit_solve` must return the solution $U$ of $U - \gamma S(U) = U_{\text{in}}$ for the particle `i`; an implicit term
implements `evaluate_source` too, for the stages of an IMEX tableau without an implicit diagonal. A block source's
reduction is the sum over the blocks of a particle of `block_partial(st, eq, U, b)` (by default the equation's
`block_moments`), which `finalize_reduction` turns into the parameters, on a single device and on a state split over
devices alike (see `AbstractBlockSource` on [Block States](@ref)). In every source and mover hook the particle's
context `(p, pg, t)` comes last, after the state (and the stage coefficient `dt_coeff`).

## A new spatial scheme (`DivergenceInterpolator`)

| Method | Required | Purpose |
|---|---|---|
| `(interp)(eq, i, f_i, nb_slice, pg, U, ib, strategy::MOODStrategy) -> State` | always | $\nabla\cdot F$ at particle `i` |
| `scheme_order(interp) -> Int` | always | maximum consistency order |
| `update_size!(interp, N)` | optional | grow internal per-particle buffers (default: no-op) |
| `update_content!(interp, i, f_i, nb_slice, pg, U, ib)` | optional | pre-gather pass, e.g. cache gradients (default: no-op) |
| `prepare_geometry!(interp, pg)` | optional | refresh geometry-dependent caches before a right-hand side (default: no-op) |
| `uses_slot_buffers(interp) -> Bool` | optional | `false` if the scheme never writes the per-slot flux buffers (default `true`) |
| `can_skip_stage_rhs(interp) -> Bool` | optional | `true` if the flux evaluation can be omitted when a tableau never reads the stage's RHS (default `false`) |
| `divergence_degree(interp) -> Int` | optional | MLS degree for the CFL estimate (default: the order) |
| `order_reach(interp, strategy) -> Int` | optional | hops over which fluxes depend on neighbours' orders (default 0) |
| `cached_gradients(interp)` | optional (default `nothing`: no cache) | enables `MOODu2`'s curvature test and the tolerance of `MOODu3`; the second differences of `MOODu3` and `MOODk` are taken against the linear reconstruction |

Inside the functor:

- Read the particle's order from `pg.core.particle_orders[i]` (the consistency order) and lower it locally if the neighbourhood is too small.
- `U` is the stage state vector (`f_i == U[i]`). Neighbour states are `neighbour_states(U, pg)[k]` and the differences to `f_i` are `neighbour_differences(U, pg, f_i)[k]` for a slot `k ∈ nb_slice`; `pg.neighbor.indices[k]` is the neighbour's particle index.
- Write per-neighbour scratch only to slots `k ∈ nb_slice` of `ib` (`ib.df_flux`, `ib.df_scratch`, `ib.mask`; they are disjoint between particles, which makes the passes thread-safe).
- If the scheme caches per-particle data in `update_content!`, `order_reach` must cover how far that data is read: MUSCL reads neighbours' gradients, so its reach is at least 1.
- Keep any order updates or other effects needed outside the flux evaluation in the pre-pass before opting in to
  [`can_skip_stage_rhs`](@ref). For a custom numerical flux used by MUSCL or Upwind, opt in on the flux itself.

Define the optional hooks **after** the scheme's type, next to the scheme; the time-stepping files only refer to the abstract type.

## A new MOOD criterion or strategy

See [Multi-Dimensional Optimal Order Detection (MOOD)](@ref) for the signatures of the criterion functor, `_get_interface_orders` and the forcing (`forces_neighbours`, `forced_order`).

## A new grid mover, boundary condition, wall or weight function

- **Grid mover:** `grid_velocity(mover, eq, U, p, pg, t) -> Space{D,T}`; see [Moving Grids (ALE)](@ref).
- **Boundary condition:** functor `(bc)(pg, rhos_buffer, tag, ts, eq, t, reference)`; see [Boundary Conditions](@ref).
- **Wall operator of a `MirrorBC`:** functor `(op)(eq, U, wall::WallPoint)` (and `(op)(eq, U, wall, U_wall)` with
  `uses_wall_state(op) = true`); a conservative wall closes its pairs through the hooks on [Wall Faces](@ref).
- **Prescribed wall velocity:** implement [`wall_velocity_field`](@ref) on the wall operator to return a
  callable such as [`RigidWallRotation`](@ref). At `wall.position`, project its output `v` as
  `v - wall.normal * dot(wall.normal, v)` before using it in the ghost operator. Use this same velocity
  for the standard operator and all block reduction, finalization and application hooks.
  For a fixed-temperature mirror-only wall, implement [`wall_velocity_valid`](@ref HyperCloudCore.wall_velocity_valid)
  to check emission realizability at the projected velocity. For a conservative wall, implement the state-free
  [`wall_local_face(face, eq, w)`](@ref HyperCloudCore.wall_local_face). It supplies the parameters for the emission at
  each tagged ghost foot. These pairs close in the static grid frame.
- **Weight function:** functor on the squared distance plus `get_cutoff`; see [MLS Weight Functions](@ref).

## A new shape (`AbstractShape{D, T}`)

A region of your own (a CAD face, a surface mesh, an implicit function) is a subtype of [`AbstractShape`](@ref). The
solver evaluates it only on the host: when a grid is built, when particles are inserted and when moving pieces are
swept; kernels read the normals, distances, curvatures and tags the grid stores per particle. The shape is a leaf of
the CSG tree, so `Cuboid(...) - Tagged(myshape, t -> t + 6)`, `Moving(myshape, motion)` and `free_body(myshape; …)`
work as for the built-in shapes.

| Method | Needed for | Default |
|---|---|---|
| `signed_distance(s, x) -> T` | always: the region (negative inside), the wall distances, the mirror points | none |
| `bounding_box(s) -> (mins, maxs)` | the domain box, volumes, free bodies | none |
| `boundary_normal(s, x) -> Space{D,T}` | wall normals (the gradient of the distance) | central differences of `signed_distance` |
| `boundary_tag(s, x) -> Int` | the tags of the ghosts (boundary conditions per piece) | `1` |
| `boundary_face_normal(s, x) -> Space{D,T}` | behind convex edges: the face the tag names, which the ghost is reflected in | `boundary_normal` |
| `boundary_hessian(s, x) -> SMatrix{D,D,T}` | the wall curvature `WallPoint.hessian` (slip walls on curved walls) | second differences of `signed_distance`, zero across kinks: zero on faceted surfaces |
| `boundary_probe(s, x) -> (φ, n, tag, nothing, n_face)` | the grid build and wall geometry (distance, normals, tag and owner together) | the four functions one after the other |
| `shape_volume(s) -> T` | the domain volume, free bodies | lattice integration (2e6 signed distances) |

Define `boundary_probe` when the functions share work (one closest-point query gives the distance, the normal and the
tag); its values must be those of the single functions, which other parts of the grid call directly. The default
curvature is right for smooth analytic distances; a shape whose distance is only piecewise smooth (facets) gets zero
from it and should supply its own. [`Cylinder`](@ref) and [`Extruded`](@ref) in `src/Grid/Prisms.jl` are short
examples of a shape with faces, tags and a probe of its own.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["API.jl"]
```

