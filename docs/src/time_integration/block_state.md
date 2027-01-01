# Block States

The state of a particle is an `SVector` of `M` components, and `M` is a type parameter of every struct of
the package: operations on a state unroll at compile time, which is what makes small systems fast and
allocation free, and what makes large ones impossible. A discrete-velocity model with two species of
``30^2`` velocities and the Chu reduction has 3600 components per particle: the compile time of the schemes
grows faster than ``M``, the per-slot flux buffers hold ``(D + 1) M`` values per neighbour, and a kernel
holding a 3600-wide `SVector` spills every register.

The **block pipeline** keeps the `SVector` pipeline as it is and composes it. It applies to **block
equations**: systems whose transport is block diagonal, so that the components couple through source terms
and per-particle reductions only. Every discrete-velocity model is one (each velocity is transported on its
own, the collision couples them through the moments); a system whose flux Jacobian couples its components
densely is not, and such systems are not the large ones in practice.

## Block equations

A block equation is a `HyperbolicPDE{D, W, T}` whose state type is one block of width ``W``, with
``n_b`` blocks in total. It implements the three functions of the contract: `num_blocks`, `block_flux` and
`block_max_eigenvalue` (with the shift of a moving frame; `shift = 0` on a grid at rest). Every `HyperbolicPDE` is a
block equation with one block (the defaults forward to `flux` and `max_eigenvalue`, the exact shifted bound of the
equation in a moving frame as well), so for an equation without source terms the block pipeline reproduces the
standard one on a static grid and with a prescribed mover: bit for bit with periodic, `FixedDirichlet` and
`OutflowBC` boundaries, to round-off with the fit-based conditions (`ExtrapolationBC`, `MirrorBC`), whose ghost
fits the block pipeline evaluates as weights of the donor stencil's states. The defaults end there: a source has to
be written as a block source (below), a Lagrangian mover needs the equation's moments ([`block_moments`](@ref),
[`finalize_fluid_velocity`](@ref)), which have no default, and runs in the frozen-velocity frame where the standard stepper with MUSCL uses its conservative
Lagrangian frame (see [Moving grids on blocks](@ref)), and a `MirrorBC` operator gets `BlockOf(eq, b)`, so one
whose method is typed on the equation itself is refused at the start of the step.

[`BlockOf`](@ref)`(eq, b)` is block `b` as an ordinary PDE: `flux` and `max_eigenvalue` forward to the block
functions with the block index as a run-time field, so a single compiled kernel serves every block.
A block whose flux is a linear diagonal transport (a discrete-velocity block: every component moves with its node
velocity) gives its per-component speeds by [`block_transport_speeds`](@ref)`(eq, d, b)`, the block form of
[`transport_speeds`](@ref): the numerical fluxes then dissipate every component with its own speed (also in the ALE
frame of a moving grid, with the relative speed). The stepper tabulates the speeds of all blocks once, and the flux
pass gets `BlockOf(eq, b, speeds)` and reads the speeds, and the flux `speeds[d] .* U`, from that table. On a GPU,
computing them in the kernel with a run-time index into tables inside the equation copied the whole equation to local
memory in every thread.

## The block state and the stepper

[`BlockState`](@ref) holds the ``n_b`` blocks of all particles in one array of length ``n_b N`` in
block-major order (block ``b`` of particle ``i`` at index ``(b - 1) N + i``): every block is a contiguous
vector over the particles, the layout devices want. The width ``W`` is a compile-time constant, the block
count a run-time number.

[`BlockTimeStepper`](@ref) runs the stage kernels of `GeneralRKTimeStepper` for ``W`` components block by block
on the views of the block state, with the equation wrapped as `BlockOf(eq, b)`: the grid, the neighbour search, the
MLS weights and the scheme's pre-pass are shared by all blocks. Both steppers hold the same stage buffers
(`ts.stages`, a `HyperCloudCore.StageBuffers`: the scheme, MOOD and its scratch, the static tableau, the options and
the buffers, the state buffers of the block stepper sized to ``n_b N``); the buffers are declared once with their
sizing class (per particle and block, per particle on a moving grid, per neighbour slot), which `update_size!` and
the memory budget both read. The kernels of `GeneralRKTimeStepper` take their state arrays as arguments for that
reason (the boundary conditions receive the reference state of the step start the same way,
`apply_boundary_conditions!`); the stepper's own step advances any state array, `pg.rhos` by default.
[`build_block_timestepper`](@ref) builds the block stepper from a builder context (the options of
`build_timestepper`, no memory reservation: the stepper is reserved with its state).

```julia
eq  = MyDVM(...)                                   # a HyperbolicPDE{D, W, T} with num_blocks(eq) = nb
pg  = ParticleGrid(geom, dxs, weight, W)           # W components per particle
bs  = BlockState(eq, pg)
set_block_states!((x, b) -> initial_block(x, b), bs, pg)
ts  = BlockTimeStepper(eq, MUSCL(T, D, W, 2, VenkatakrishnanLimiter(), RusanovFlux()), RK3_SSP_Tableau(T))
dt  = 0.3 * get_time_step(pg, eq, ts.stages.divergence_interpolator, bs)
ts(eq, pg, bs, t, dt)
f_b = block_view(bs, b)                            # the states of block b
```

## Source terms in two passes

A source of a block equation needs the whole distribution of a particle (the moments) but updates every
block on its own. The contract of [`AbstractBlockSource`](@ref) splits it accordingly: the reduction turns
the blocks of a particle into a small bits value of parameters (for a BGK model the moments and the
exponential parameters of the Maxwellian, for the mixture the species' velocities and temperatures after
the stage), stored per particle in a [`BlockSourceTerm`](@ref). It is additive over the blocks: every block contributes
[`block_partial`](@ref) (by default the equation's [`block_moments`](@ref), the moments of the velocities it holds),
HyperCloudCore sums the contributions of a particle's blocks ([`block_reduce`](@ref)) and [`finalize_reduction`](@ref)
turns the sum into the parameters; `block_source` and `block_implicit_solve`
then update one block from those parameters. The stepper runs the reduction once per stage and source
(with `dt_coeff = Δt a_ii` for an implicit solve, `0` for an explicit evaluation) and the per-block pass
after it. Implicit terms need an IMEX tableau (a tableau without an implicit diagonal is refused, where the standard
stepper applies its point sources explicitly with a warning, see [the feature table](@ref "One step driver for both pipelines")); at its stages
without an implicit diagonal they are evaluated explicitly, as in the standard stepper. Several implicit terms
are solved one after another. The right-hand side of a solved block stage is the sum of those increments divided
by ``\Delta t\, a_{ii}``. With several implicit sources, the standard stepper evaluates their right-hand sides
at the final solved stage state.

The sum of increments keeps the stiff limit but makes the splitting of several implicit terms **first order** in the
non-stiff regime: two mean relaxations with `τ = (0.5, 1.0)` differ from the run with the one combined source
`τ₁τ₂/(τ₁+τ₂)` by 3.2e-4 → 3.9e-5 for `Δt = 0.02 → 0.0025` (ratio 2.0, at `t = 0.2`), while for `τ = (1e-6, 2e-6)` the state
stays 5e-10 off equilibrium. The standard stepper, in contrast, does not reach the stiff limit with two stiff implicit
sources (0.27 off equilibrium against 9e-7 for one combined source). The measured table is in
[Several implicit sources](@ref "Several implicit sources"). Combine interacting implicit sources into one
[`BlockSourceTerm`](@ref); building a stepper with more than one implicit source warns once.

An implicit stage whose diagonal and entire RHS column are zero can omit its source evaluations. The
last stage still reduces each block source in this case, so its parameters remain available after the step.

## MOOD on blocks

MOOD works as in the standard stepper (the block stepper steps with the standard stepper's driver, see
[One step driver for both pipelines](@ref)), with the particle's order shared by all its blocks: at every
checkpoint the flag pass runs once per block (the criterion on the block's components against the block's
previous stage, the per-block admissibility that every block is finite), [`block_admissible`](@ref) adds the
cross-block check ([`finalize_admissible`](@ref) of the summed moments; for a discrete-velocity model their positivity), and one drop pass lowers the
order of every flagged particle; the previous stage's right-hand side is then recomputed on the affected
particles for all blocks (the explicit sources reuse their parameters there) and the candidates are re-formed,
until nothing is flagged. The Euler substeps of SSP tableaus, the forcing halos and the diagnostics
(`mood_flags`, `mood_inadmissible`) are the same. `MOODu2`'s curvature test and the second differences of `MOODu3`
and `MOODk` read the scheme's gradient cache, which holds the last block's gradients, so the block's gradients at the
previous stage are gathered before its flag pass (one pre-pass per block and checkpoint). `MOODu3` has no tolerance on
blocks (the pipeline hands it neither the equation nor the step): it is the strict principle with its smooth-extremum
test. [`MOODk`](@ref) is the criterion made for a block state: it judges every component on its own, against the scale
of the particle's whole distribution (one reduction over all blocks per check, exchanged between the parts of a state
split over devices), so its result does not depend on the block width.

## Moving grids on blocks

The block pipeline accepts `NoGridMover`, `PrescribedMover`, `LagrangianMover` and
`ScaledLagrangianMover`. For a custom velocity that depends only on position and time, wrap
the callable `f(x, t)` in `PrescribedMover`.

On a moving grid the frame velocity of every particle is reduced before each flux pass: a prescribed mover gives
it as usual, the Lagrangian movers through [`block_fluid_velocity`](@ref) (the mean velocity of the summed moments of a
discrete-velocity model, [`finalize_fluid_velocity`](@ref)). The flux pass then runs in the frozen-velocity ALE frame of the particle, `F − w_i U`
with the wave speed bound [`block_max_eigenvalue`](@ref)`(eq, U, d, b, w_i)` (the exact `|λ − w|` of a
block's velocities makes the dissipation vanish where the block moves with the frame), the positions are stage
variables as in the standard stepper and the volumes are re-estimated at the end of the step. The conservative
Lagrangian frame of the standard stepper, which evaluates the frame velocity of every interface state, has no
block form: a block cannot give the fluid velocity. Moving boundary pieces are placed and swept as in the standard
stepper (see [below](@ref "Adaptivity, reordering and moving pieces on blocks")).

## Walls on blocks

The boundary conditions of the grid apply block by block with the block's state of the step start as the
reference. A `MirrorBC` whose operator needs the whole distribution of a ghost (a diffuse kinetic wall: the
density that returns the incident flux, summed over all velocities; a specular wall: a velocity reflected into
another block) implements the wall in two passes, [`block_wall_reduce`](@ref) and [`block_wall_apply`](@ref)
with the parameter type [`wall_reduction_type`](@ref): the mirrored interior state of every block is fitted into
a scratch array first (the even reflection), the reduction runs once per ghost over the mirrored blocks, and the
application gives every block's ghost state from its mirrored value, the parameters and, where it needs them,
the other mirrored blocks of the ghost. An operator without a reduction acts block by block.

A reduction that is a sum over the blocks plus work that reads no state can say so, for a state
[split over devices](@ref "A state split over devices"). A fully diffuse wall is one: the incident flux is the sum, and
the emitted flux of the wall Maxwellian needs only the wall. Three optional hooks describe it:
[`wall_partial_type`](@ref) names the type of the sum, [`block_wall_partial`](@ref) gives the contribution of one block
and [`block_wall_finalize`](@ref) makes the parameters from the sum. The devices then exchange one sum per ghost instead
of the mirrored states of all blocks. This also needs an application that reads its own block only
([`wall_apply_reads_blocks`](@ref) returns `false`). A wall with `wall_apply_reads_blocks(op, eq) == true` still
gathers the rows even if it supplies `wall_partial_type`. A whole state or a split with one part uses
`block_wall_reduce`, which remains required. The operator must implement the same mathematical reduction in both
forms. Regrouping the sum can change floating-point results, and their agreement depends on the conditioning of
the sum and the finalizer.

## Adaptivity, reordering and moving pieces on blocks

The host routines that change the particle set take further state arrays and treat them exactly like the grid's
own state (the geometric decisions are shared, the remap of every array is that of the single state, the
compaction and the new particles' states follow): `adapt_particles!(pg, ad, order; states)`,
`sweep_boundaries!(pg, t, order; states)` and the reordering `pg.reorder(pg; extra)`. The block
pipeline uses them with its blocks: [`adapt_particles!`](@ref)`(pg, ad, order, bs)` between steps (the blocks
are copied into per-block vectors around an event, since the block-major layout depends on the particle count,
and laid out again afterwards; nothing is copied when no pair violates the spacing rules), the moving pieces
inside the step (the ghosts placed at every stage, the sweep at the end with every block remapped), and
[`reorder!`](@ref)`(pg, bs)`. Checked: with a compressing prescribed mover and the adaptivity, with a piston
sweeping a tube, the block runs reproduce the standard runs bit for bit, particle set included.

## One launch per pass

Every pass of the stepper runs in **one launch over the (particle, block) pairs** (`foreach_block`: `nb · N`
work-items, the stage kernels of the standard stepper on the views of the blocks, consecutive work-items being
consecutive particles of one block as the block-major layout stores them): the predictor, the implicit and explicit
sources, the Euler substep, the MOOD flag pass, the wall application and the package's boundary conditions
(`FixedDirichlet`; `OutflowBC` with its donor search once per tag, every block copying from the root of the donor
chain; `ExtrapolationBC` and `MirrorBC` with the geometry of the fit, the donor, the degree and the fit's weights of the
stencil's states, computed once per ghost into a scratch of the stepper and the fit per (ghost, block) as the weighted
sum of the block's states: the standard condition sums the same weights at once, so a block's ghost states are the
standard ones),
the CFL step of the state (`get_time_step` of a block state, into its `cfl` buffer), and the plateau ranges of `MOODu2`
in one reduction per launch. The passes that use per-particle
scratch of the scheme, the pre-pass and the flux pass (the interaction buffer, the gradient cache) and the `MOODu2` /
`MOODu3` / `MOODk` pre-pass, run over `blocks_per_launch` blocks at a time. `memory_estimate` prices one copy of
the scratch per block of a launch. A launch of `N` work-items per block, as the first version ran, never filled a GPU
and paid the launch latency once per block and pass. The 2-D orifice of the mixture study (5.9k particles, 450 blocks
of 8) launched 27 600 kernels per step in that version. Any other boundary condition still runs block by block
through its functor.

The default `:auto` starts with `C = min(B, max(1, 256 ÷ W))` blocks per launch, where `B` is the number of blocks
available to the stepper. In 2-D MUSCL of order 1 or 2 (a linear reconstruction basis) and `W = 8`, it halves `C` (rounding down)
while `C ≥ 16` and `8 * D * C > M`. The two sides count scalars per particle in the launch's gradient scratch and
one full state, respectively. `M` counts all state components, including all species of a mixture. For a state split over devices,
`B` counts a part's blocks and `M` still counts the whole equation. Use `blocks_per_launch = max(1, 256 ÷ W)`
for the previous default (32 at `W = 8`), or `blocks_per_launch = 0` for all available blocks in one launch.
At 32 blocks per launch, a width of 60 ran out of memory on a 16 GB GPU where a width of 8 fit.

## Devices and the velocity decomposition

The block pipeline runs on any storage: the block state, the stepper's buffers, the parameter arrays of the sources
and of the walls are `Growable`s of the `storage` array type (the stepper moves the parameter arrays of its sources to
the storage of its stage buffers), the kernels are those of the standard stepper, and the host-side passes (the
initial conditions, the snapshots, the adaptivity and the sweep of moving pieces) copy blocks between the device and
the host, the last two only when an event changes the particle set. [`memory_estimate`](@ref) and
[`reserve!`](@ref) take the block stepper and the block state (`reserve!(pg, ts, bs, scheme; limit)`): the state
arrays count `nb` elements per particle, and with the kinetic walls of the grid the block-major scratch of the
mirrored states and the wall parameters count too. Checked on the KernelAbstractions CPU backend (PoCL) and with CUDA.

## A state split over devices

[`BlockDevices`](@ref) runs a block state whose blocks are split over several devices (the velocity decomposition:
one node with several GPUs, each holding the whole cloud and a range of blocks, driven from one process). Every
part ([`BlockPart`](@ref)) is a grid on its device, a [`BlockTimeStepper`](@ref) and a [`BlockState`](@ref) built for
its block range (the `blocks` keyword of both), and a callable that makes the device current. The flux of a block
depends on that block alone, so the right-hand side needs no exchange; what couples the blocks are per-particle
reductions. Both run **one block step over a list of parts and an exchange object**: the stepper of a whole state is
the one part, whose exchanges do nothing (its reductions read all blocks in one kernel, `block_reduce`,
`block_admissible`, and nothing goes through the host); a split state runs the same phases in lockstep over its
parts and exchanges their **partial sums** through host buffers (summed in part order, `(D + 2) N` numbers at a
time). Every reduction is a sum of per-block contributions, so a part sums those of its blocks and the parts' sums
add up to the whole; no hook of the physics package sees the split:

- the sources' [`block_partial`](@ref) (by default the equation's [`block_moments`](@ref)), finalized on every part by
  [`finalize_reduction`](@ref);
- the equation's moments for the frame velocity of a Lagrangian mover ([`finalize_fluid_velocity`](@ref)) and for the
  cross-block admissibility of MOOD ([`finalize_admissible`](@ref); exchanged only when the equation has one);
- the MOOD flags, OR-ed over the parts before the drop pass that every part runs (the same orders everywhere);
- for a kinetic wall, the parts divide the ghost list of each tag or group of equal wall conditions into contiguous
  shares. On the row paths, each part reduces its share in global block order, using the same full particle stride and indices as the
  whole-state hook. Then the parts exchange the wall parameters and each applies the wall to its own blocks.
  An application that reads `Y` receives the gathered rows of all ghosts. An operator that returns `false` from
  `wall_apply_reads_blocks` receives `nothing` as `Y` and uses `U` for its mirrored value. Each part in that path
  receives the rows of all blocks for its share only. This includes the wall-point rows when the operator uses them;
- for a kinetic wall whose operator also has a `wall_partial_type`, no rows are gathered. Every part sums the
  contributions of its blocks for all ghosts, the host adds the sums of the parts, and each part finalizes its share of
  the ghosts. Every ghost with a donor is finalized once, so all its blocks get the same parameters on every device;
- the stress moments of the fluid at a free body ([`block_stress_moments`](@ref)), summed on the host, where the body is
  advanced;
- [`host_reduction`](@ref) gives a user's per-block contribution (a snapshot's moments) summed over all blocks.

[Moving boundary pieces](@ref "Moving Boundaries") and free bodies run on every part in lockstep, because every part holds
the whole cloud. Each part places its ghosts at the stage times, searches its neighbours and sweeps its own
cloud. The sweep decides which particles to remove or insert from the geometry, then remaps the part's blocks.
After each sweep, including each sub-interval of a delayed start, the step compares particle and ghost counts
and a checksum of the ordered positions, volumes, tags, boundary flags, wall distances, normals and curvatures.
The tags and flags also identify the ghost rows. The comparison covers these fields at sweep boundaries.
A mismatch raises an `ErrorException` with the first differing count or field.
Each distinct body is advanced once per step from the load summed in part order. Parts may share an entire
geometry, as with `device_grid`, or hold independent copies. A body shared by distinct geometries is rejected
during construction. Parts must have matching shapes, motion parameters, free-body settings and stage neighbour
search settings. Reuse the same
deterministic callable for prescribed motion, or use callables of the same type that compare equal with `isequal`
(for example, `translating` with identical velocities).

Each part sweeps in turn. An eligible device part queries the swept region and updates volumes on the device when
the cloud keeps its topology and the volume update needs no redistribution. Fixed reservations and weight result
types that differ from the grid's scalar type, on the host or after kernel adaptation, also trigger a host sweep
(see [`sweep_boundaries!`](@ref)). A host sweep downloads the grid and transfers the part's blocks when particles
come or go. The work of sweeping therefore grows with the number of parts.
The load on a body adds one download of `K N` numbers per part and step (`K` = 3, 6, 10 stress moments of the kinetic
equations in 1-D, 2-D, 3-D). The split exchange needs a device buffer of `K N` numbers per part plus host
receive buffers and an accumulator. The per-stepper memory estimate excludes this exchange workspace.

For domains without moving pieces, the admissible split grid movers are static, prescribed and Lagrangian,
including scaled Lagrangian for an equation with moments and a fluid-velocity finalizer. Every part must use
the same mover type and parameters. Pairwise conservative wall faces with prescribed static faces work across parts.
Build separate `wall_faces(...; first_block = first(blocks))` on each part. Every part contributes the layer's incident
half fluxes and the band's per-species residuals. The sums are formed on the host in block-range order. The first
part computes the emission correction and shares its factors with the other parts. Moving and gas-dependent faces
and `shared_wall_tags` require one part. Split stepping excludes active MOOD diagnostics and a grid mover together
with moving pieces. The particle adaptivity and reordering events are available on the single
stepper only. The block pipeline refuses the whole-state MOOD criteria `MOODsmin`, `MOODsprod`, `ShockOnly`,
`OnComponents` and `MOODNAD(; primitive = true)`, including when wrapped in `BeforeImplicit`.

On a device run the wall rows and parameters on the row paths use device-to-device copies. The array backend
chooses peer transfers or staging. Reductions, flags and wall parameters on the sum path use host buffers by
default. The internal `HyperCloudCore._WALL_PARAMS_HOST[]` switch selects device-to-device parameter copies on the
sum path when set to `false`. Per-stepper [memory estimates](@ref memory_estimate) and
reservations cover the registered buffers. The split exchange needs additional array capacity, and the split
runner has no memory limit. For a wall group with `g` ghosts and a part with `L` local blocks and `h` assigned
ghosts, the additional row payload per input to the reduction is `L*g + nb*h` states on the shared-row path and
`nb*g` states on the full-row path. The sum path holds one array of `g` sums per part in place of the rows. The
index lists, maps and reduction exchange arrays are additional.

HyperCloudCore sums contributions in a fixed order, first in block order within each part, then in part order on the
host. With deterministic hooks, the reduction is reproducible for a given partition.

[`checkpoint_state`](@ref) stores the full block order and [`restore_checkpoint!`](@ref) can redistribute it over
a different number of parts. The record of a free body is restored on every part. In HyperCloud the automatic checkpoint filename depends on the run parameters,
including `:PDE_devices`.

Scope of this version: host and single-device storage, and a split state over devices of one process. How the block pipeline was checked against the standard one (bit for bit or to round-off, with sources, MOOD, movers and walls, split over parts) is listed on the [Verification](@ref "Block pipeline against the standard pipeline") page.

What comes next: a conservative Lagrangian frame on blocks, which needs the frame velocity of a pair from the particles' velocities (a
design question: `w_ij = ½ (w_i + w_j)` from the reduction instead of the interface states' velocities).

## API

```@docs
num_blocks
block_flux
block_max_eigenvalue
block_admissible
block_wave_speed
block_is_admissible
block_transport_speeds
block_moments
finalize_admissible
block_fluid_velocity
finalize_fluid_velocity
parent_equation
wall_reduction_type
block_wall_reduce
block_wall_apply
wall_partial_type
block_wall_partial
block_wall_finalize
wall_apply_reads_blocks
reorder!
HyperCloudCore.adapt_particles!(::ParticleGrid{D, W, T}, ::ParticleAdaptivity{T}, ::Int, ::BlockState{W, T}) where {D, W, T}
BlockOf
BlockState
block_view
set_block_states!
BlockTimeStepper
AbstractBlockSource
AbstractExplicitBlockSource
AbstractImplicitBlockSource
BlockSourceTerm
reduction_type
block_reduce
block_source
block_implicit_solve
block_partial
finalize_reduction
BlockDevices
BlockPart
host_state
host_reduction
HyperCloudCore.get_time_step(::ParticleGrid{D, W, T}, ::HyperbolicPDE{D, W, T}, ::Any, ::BlockState{W, T}) where {D, W, T}
HyperCloudCore.get_time_step(::BlockDevices{D, W, T}) where {D, W, T}
```
