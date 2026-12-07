# Execution backends and the GPU roadmap

HyperCloudCore runs every parallel per-particle loop as a *kernel body* `body(i, args...)` launched with
`foreach_particle(body, backend, N, args)` (see `src/Backend.jl`). The backend is a global setting:

```julia
set_backend!(PolyesterBackend())            # default: Polyester `@batch per=core`
set_backend!(ThreadsBackend())              # Base.Threads `@threads :dynamic`
set_backend!(KernelAbstractions.CPU())      # KernelAbstractions kernels, compiled through PoCL on the host
set_backend!(CUDABackend())                 # from CUDA.jl (likewise ROCBackend(), MetalBackend(), oneAPIBackend())
```

## What runs as a kernel today

| pass | kernel body | file |
|---|---|---|
| neighbour gather + scheme caches | `_rhs_gather!` | `TimeStepping/TimeSteppers.jl` |
| flux divergence + explicit sources | `_rhs_flux!` | `TimeStepping/TimeSteppers.jl` |
| stage assembly, implicit solve, implicit RHS; the Euler substep MOOD checks with an SSP tableau; the count of the candidates accepted although not admissible | `_stage_predictor!`, `_stage_implicit_step!`, `_stage_implicit_rhs!`, `_substep_body!`, `_inadmissible_body!` | `TimeStepping/TimeSteppers.jl` |
| cloud-quality check (moving grids) | `_closest_neighbour!` | `TimeStepping/TimeSteppers.jl` |
| block pipeline: every pass in one launch over the (particle, block) pairs (`foreach_block`, a two-dimensional launch through `foreach_pairs`: the stage kernels of the standard stepper on the views of the blocks; the passes with per-particle scratch over `blocks_per_launch` blocks at a time); passes that only some particles do run over a list of them (`foreach_listed`, `foreach_block(…; list)`: the flux pass over the interior particles, the ghost fits and walls over the ghosts of a tag or of a group of tags with the same condition); the copies between the block state and the stage buffers are host-side | `BlockTimeStepper`, `_block_pairs_body!`, `_listed_pairs_body!`, `_listed_body!`, `_pairs_linear_body!` (the pairs as one linear launch: the CPU backends, and a second dimension beyond 65535 on a `KABackend`), `_boundary_rhs_body!` | `TimeStepping/BlockStepper.jl`, `Backend.jl` |
| block pipeline: the reduction of a block source over the blocks of a particle (`block_reduce`, or the additive form `block_partial` + `finalize_reduction`), the per-block source and implicit solve, the cross-block admissibility flag and count of MOOD (the count's kernel takes the cross-block check as an argument: in the kernel for a whole state, from the exchanged partials on a split one), the regather of a block's gradients before its `MOODu2` / `MOODu3` / `MOODk` flag pass (the standard `_rhs_gather!`) | `_block_reduce_body!`, `_block_explicit_source!`, `_block_implicit_step!`, `_block_implicit_rhs!`, `_block_admissible_flag!`, `_block_inadmissible_body!` | `TimeStepping/BlockStepper.jl` |
| block pipeline, a state split over devices (the block step of the single stepper over the parts, `_step_parts!`, with the exchanges where a phase reduces over all blocks): the partial reductions of a part (the sources, the frame velocity, the admissibility, a user's partial for `host_reduction`) and their finalization from the exchanged sums, the gather of the mirrored ghost rows of a wall or of a group of walls (the wall's reduction and application then run on them as on one device); the exchange itself is host-side | `_block_partial_body!`, `_block_finalize_body!`, `_velocity_partial_body!`, `_velocity_finalize_body!`, `_admissible_partial_body!`, `_admissible_finalize_body!`, `_host_reduction_body!`, `_gather_rows_body!` | `TimeStepping/BlockDevices.jl` |
| block pipeline: the frame velocity of every particle on a moving grid, the wall reduction per ghost and the wall application over the (ghost, block) pairs; the outflow condition's donor passes once per tag and the copy per block; the ghost fits of a block state with the geometry per ghost (the fit as weights of the donor stencil's states) and the fit per (ghost, block) as a weighted sum; the CFL step over the pairs | `_block_velocity_body!`, `_block_wall_reduce_body!`, `_block_wall_apply_body!`, `_outflow_donor_pass!`, `_outflow_copy!`, `_ghost_geometry_body!`, `_ghost_apply_body!` | `TimeStepping/BlockStepper.jl`, `Grid/BoundaryConditions.jl` |
| walls that close their pairs ([Wall Faces](@ref)): the roles of the particles, the partners' face vectors and the tag of the moving wall next to a particle, once per cloud; before the flux pass the half mass fluxes of every layer particle (and its local face and those in the frame of a moving wall; block pipeline: reduced over its blocks), with the run's numerical flux; in the flux pass the density of the emission of a pair from them and the wall's emission on the ghost side of the pair, and the particle's residual (hooks of the flux body); the factors (three passes over the particles); the emission pass, the flux pass in its emission mode over the layer particles; block pipeline: the residuals of a launch's blocks gathered per species (the list of the layer particles is built on the host, once per cloud; the motion of the moving pieces is a host table of one entry per tag, refreshed before every pass) | `_wall_layer_body!`, `_wall_band_body!`, `_wall_tag_layer_body!`, `_wall_tag_band_body!`, `_wall_rev_body!`, `_wall_zz_body!`, `_wall_handover_body!`, `_wall_mu_body!`, `_wall_emit_body!`, `_wall_pre_body!`, `_wall_half_body!`, `_wall_gather_body!` | `Interpolation/WallFaces.jl` |
| MOOD candidate check, decrement, forcing, mask expansion; the scale of every particle's state for `MOODk` (over the blocks of a block state; the maximum over the parts of a split state is exchanged host-side) | `_mood_flag!`, `_mood_drop!`, `_mood_force!`, `_expand_body!`, `_scale_body!` | `TimeStepping/MOOD.jl` |
| MOOD diagnostics (only with `MOOD(…; diagnostics = true)`): the record of a rejection inside the candidate check, the counters of the decrement, the edge orders at the end of a step | `_record!` (in `_mood_flag!`), `_count_drop!` (in `_mood_drop!`), `_edge_level_body!`, `_edge_count_body!` | `TimeStepping/MOODDiagnostics.jl` |
| geometry refresh (moving grids) | `_refresh_slots!` | `TimeStepping/GridMovers.jl` |
| inverse MLS moment matrices | `_moment_body!` | `Interpolation/Interpolators.jl` |
| Shepard volumes | `_shepard_sums!`, `_shepard_sweep!` | `Grid/Volumes.jl` |
| CFL estimate (from the cached per-slot weights of the scheme, or assembled per particle) | `_cfl_weights_body!`, `_cfl_body!` | `Grid/ParticleGrids.jl` |
| per-slot divergence weights (streamed divergence, `AlignedRusanovFlux`; with the divergence cache) | `_weights_body!` | `Interpolation/MUSCL.jl` |
| per-slot moment-correction weights (first-order `moment_correction`; with the divergence cache) | `_mweights_body!` | `Interpolation/MUSCL.jl` |
| cell list (bin histogram, scatter, per-bin sort) | `_bin_count!`, `_bin_scatter!`, `_bin_sort!` | `Grid/NeighborLogic.jl` |
| periodic wrap, neighbour counting, slot ranges, writing | `_wrap_position!`, `_count_neighbours!`, `_neighbour_ranges!`, `_write_neighbours!` | `Grid/NeighborLogic.jl` |
| boundary conditions (Dirichlet; outflow donor search, one pass per hop) | `_dirichlet_body!`, `_outflow_init!`, `_outflow_pass!`, `_outflow_fallback!` | `Grid/BoundaryConditions.jl` |
| boundary conditions from one-sided fits (`ExtrapolationBC`, `MirrorBC`: donor search, target-centred MLS fit, mirror operator) | `_ghost_fit_body!` | `Grid/BoundaryConditions.jl` |
| ghosts of moving pieces placed at a stage time (positions and normals) | `_place_ghost!` | `Grid/MovingBoundaries.jl` |
| the stress moments of every particle for the load on a free body (over the blocks of a block state) | `_stress_moments_body!`, `_block_stress_moments_body!` | `Grid/RigidBodies.jl` |
| adaptivity pre-check (any pair violating the spacing rules) | `_adapt_candidate!` | `Grid/Adaptivity.jl` |
| repair of the neighbour lists after a change of the particle set (host grids, row-major slots): the counting and writing passes of the search for the particles next to the change, the renumbering of the kept lists | `_count_listed!`, `_write_listed!`, `_renumber_slots!` | `Grid/NeighborLogic.jl` |
| adaptivity pre-check of a moving cloud: the interior particles next to the boundary (the region test of those runs on the host, on a copy of the positions) | `_near_boundary!` | `Grid/Adaptivity.jl` |

With the KernelAbstractions backend these bodies are compiled as device kernels. The 0.10 `CPU()`
backend compiles through PoCL (OpenCL on the host), so running the test suite with it validates the
GPU kernel rules (bits-type arguments, no dynamic dispatch, no allocation) without a GPU. Results agree
with the Polyester path to round-off (the OpenCL compiler contracts floating-point operations differently).

## Data layout

The storage containers (`ParticleGridCore`, `NeighborData`, `SharedBuffers`, `GlobalBins`,
`InteractionBuffer`, `MUSCL.gradients`, `MLSWeights`, `IMEXButcherTableau`) are parametric in their array
types. `Adapt.adapt_structure` methods in `src/DeviceAdapt.jl` turn the host objects into bits types for a
kernel launch: arrays become device arrays, the mutable `GridMetadata` an immutable `GridMetadataView`,
`Ref`s plain values, and the host-only parts of a `ParticleGrid` (geometry closures and boundary map, scratch
buffers, reordering state) become `nothing`. `device_grid(CuArray, pg)` builds a grid whose arrays live on a
device.

The per-particle scratch of the time stepper and the interpolators (stage states, neighbour gathers, MOOD
masks, cached gradients and moment matrices) grows with the particle count. Those buffers are `Growable`s
(`src/Growable.jl`): a mutable holder of an array of the `storage` type given to the constructor, reallocated
with `similar` when the capacity is exceeded (`resize!` only exists for `Vector`). `Adapt` unwraps a
`Growable` to the array it holds, and *every* `foreach_particle` launch passes its arguments through
`kernel_view` (`adapt(KernelView(), args)`), so kernel bodies see the same argument types on the CPU
backends as on a device. A step on a device therefore reads

```julia
dg     = device_grid(ROCArray, pg)
interp = MUSCL(Float64, D, M, 3, NoLimiter(), RusanovFlux(); storage = ROCArray)
ts     = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64); storage = ROCArray)
set_backend!(ROCBackend())
ts(eq, dg, t, dt)
```

## Memory budget

A `Growable` that runs out of capacity is reallocated, and for a moment the old and the new array exist at
the same time: on a device that is short of memory this is where a run dies, typically in the neighbour
search, whose slot arrays are by far the largest buffers. `reserve!` removes the surprise. Every growable
buffer of a run is either per particle or per neighbour slot (the cell list of the bins is the only fixed
cost), so `memory_estimate` prices a run from the element types of the buffers alone, and `reserve!` sizes
them once, to the largest particle capacity that fits a byte limit, and freezes them:

```julia
dg     = device_grid(ROCArray, pg)
interp = MUSCL(Float64, D, M, 3, NoLimiter(), RusanovFlux(); storage = ROCArray)
ts     = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64); storage = ROCArray)
memory_estimate(dg, ts, interp)                   # bytes for the current particles and neighbour lists
r = reserve!(dg, ts, interp; limit = 12 * 2^30)   # (; particles, slots, bytes, limit)
```

The neighbour slots per particle default to what the current lists occupy (the host grid's search, which
every run starts with, is the CPU pretest of the run; on a device grid that is the maximum neighbour count,
its slot-major layout holds `max_nb` slots per particle). Raise `slots_per_particle` for moving or adaptive
grids whose neighbourhoods grow, and keep `tolerance` (5 % of the limit by default) for what the vendor
runtime and the reductions allocate. From then on a step that needs more than the reserved capacity, more
particles from adaptivity or more neighbours per particle, throws a `CapacityError` instead of reallocating.
The builders do the same with `context[:MemoryLimit]` (see [`build_timestepper`](@ref) and
[Context keys](@ref)); HyperCloud.jl sets it from its session-wide `set_memory_limit!`.

Known platform issue (AMDGPU.jl 2.9.1, ROCm 7.2, gfx1201): once a process has run device simulations, the
contents copied by `reserve!` into the newly allocated device buffers can turn into zeros shortly afterwards
(on the device as well as on the host; a read right after the copy still sees the data). It reproduced in
every attempt and was unaffected by how the block was written (`copyto!` or a kernel), garbage collection,
stream synchronisation, pool trimming, waiting or system-scope fences (`AMD_OPT_FLUSH=0`); the one condition
under which the data stayed intact was keeping the replaced arrays alive. The cause is in the ROCm or AMDGPU.jl
layer and is not worked around here; [HyperCloud.jl's runners](@extref HyperCloud Simulation-Engine) compare a
fingerprint of the grid before and after the reservation and refuse to run on corrupted data (reproducer: a reserved device run after earlier device
runs in the same session; a fresh session is unaffected).

```@docs
ExecutionBackend
set_backend!
get_backend
PolyesterBackend
ThreadsBackend
KABackend
foreach_particle
HyperCloudCore.device_grid
Growable
memory_estimate
reserve!
slots_per_particle
CapacityError
```

With the [config-driven builders](@ref "Config-Driven Builders"), `context[:Storage] = ROCArray` does the
same: [`build_particle_grid`](@ref) returns the device grid, [`build_scheme`](@ref) and
[`build_timestepper`](@ref) allocate on it. HyperCloud.jl's runners set it from the active backend, so
`set_backend!(ROCBackend())` alone moves a [`run_direct_simulation`](@extref HyperCloud HyperCloud.run_direct_simulation)
to the GPU.

Before a `KABackend` launch, `check_resident` walks the arguments and throws if an array does not live on
that backend. Without it AMDGPU.jl would copy a host array to the device for the launch and silently drop
the kernel's writes to it.

A `KABackend` launches with work-groups of its `workgroupsize` (default 256). A kernel that allows fewer
work-items per group (private memory or registers grow with the state size: on PoCL the flux kernel of a
2-D state with 36 components allows 231) is relaunched with a size KernelAbstractions picks within the
kernel's limit, and keeps that choice; the limit is checked before anything runs, so the first launch has
no side effects.

## Rules for kernel bodies

- Only `args` as input; no closures over the enclosing method's variables or static parameters.
- No allocation, no `Dict` access, no `@warn`/`@info`, no exceptions with interpolated messages.
- No dynamic dispatch: a runtime integer must not become a `Val` (use `basis_count(D, degree)` for the
  basis size of a runtime degree; the interpolator tables are selected by the generated dispatchers).
- Arrays of arrays are not device-indexable; the stage arrays of the stepper are tuples for that reason.
- No two particles write the same entry: neighbour-to-neighbour effects are written in the *pull* form
  (every particle gathers from its neighbours, as the MOOD forcing and `expand_mask!` do), which the
  symmetric neighbour relation allows and which keeps the result independent of the launch order.

## Not yet on the device

| part | status | plan |
|---|---|---|
| Morton reordering | host (`sort!`); only runs when a grid is constructed | device sort of the keys + permutation kernels, if ever needed between steps |
| particle adaptivity (events, in rounds; escaped particles and boundary seeds of a moving cloud) | host: detection, remap and compaction are serial per event | stays there; a kernel pre-check (`_adapt_candidate!`) skips the round trip when the cloud is well spaced, otherwise the particle arrays are copied to a host grid that is kept between the calls (`_event_grid`), which searches the neighbour lists the events read (`_ensure_lists!`: those around the flagged candidates; the neighbour slots are not copied), and copied back in place, followed by one search on the device. Still whole-grid round trips: the sweep of moving boundaries and `MLSVolumes` on a device grid (`device_grid(Array, pg)`) |
| data residency | the grid (`device_grid`), the stepper and MUSCL (`storage`) live on the device; static and moving grids step entirely there, neighbour search, MOOD, boundary conditions and the reductions included (the `bc_map` loop itself is on the host, its conditions are kernels); the builders follow `context[:Storage]` | |
| growing a device grid | every per-particle and per-slot array of the grid is a `Growable`, so `ensure_capacity!` works on the device (adaptivity relies on it) | |
| free bodies (`free_body`): the load on a body (the fit of the stress moments at its surface points, the sum over the facets), the contact model, the clearance, the step of the body | host, once per step: the moments of all particles (a kernel) and the positions are copied out (`N` values each) | the fits at the surface points as a kernel over the facets, if a body ever has enough of them to matter |
| checkpoints (`checkpoint_state`, `restore_checkpoint!`) | host: one copy per per-particle array of the first `N` particles (and of the block state) out of the device and back; the restore's neighbour search runs on the device | stays there (once per checkpoint, not per step) |
| MLS volumes | host (point queries on the cell list) | `ShepardVolumes` is on the device; `update_volumes!` with `MLSVolumes` on a device grid runs on a host copy of the grid and copies the volumes back (correct, but a full grid transfer per call: a moving device grid with MLS volumes pays it every step) |

## Slot layout

The per-slot arrays (`indices`, `weights`, `distances`, and the stepper's gather buffers) have two
layouts, selected by the element type of `neighbor.ranges`:

- **row-major** (`UnitRange` slots, host grids): a particle's slots are contiguous, which is what the
  CPU's caches want;
- **slot-major** (`StepRange` slots with stride `N`, device grids): slot `k` of all particles is
  contiguous, so the threads of a wavefront, which handle consecutive particles, read consecutive
  addresses. Every particle is padded to `max_nb` slots.

Kernel bodies only iterate `ranges[i]`, so they serve both; `device_grid` converts between the
layouts on host arrays, and the search writes whichever layout the grid has. On the RX 9070 XT the
neighbour gather and flux passes, which are over 90 % of a step, run 2.7 times faster slot-major (a step 2.4 times, 250 000 particles, Float64).

Neighbour states are not buffered per slot either: the schemes read them from the stage state vector
through the lazy views `neighbour_states(U, pg)` and `neighbour_differences(U, pg, f_i)`
(`src/NeighbourViews.jl`), which index like the former gather buffers, so the MLS solves, limiters
and MOOD criteria are unchanged. That removed a write and a read of every neighbour state per stage
(a step 5 % faster in Float64, 8 % in Float32 at 250 000 particles).

```@docs
neighbour_states
neighbour_differences
```

Where the two passes stand now, 250 000 particles on the RX 9070 XT: in Float32 they stream their
bytes at about the card's bandwidth (600 GB/s), so the next byte saver would be 32-bit neighbour
indices (a third of the slot traffic in Float32). In Float64 they are bound by the card's Float64
arithmetic rate instead, which on this consumer part is a small fraction of its Float32 rate; the
Float32 step is 2.5 times faster for that reason, and fewer bytes no longer help Float64 much.
The moment matrices of a moving grid (`_moment_body!`, a fifth of a moving step) are recomputed at
every stage because every stage has its own geometry; that is the scheme, not the layout.

## The neighbour search

The cell list is a counting sort: a kernel writes every particle's bin and bumps the bin's count with
an atomic add, a prefix sum over the bins gives the segment starts, a second kernel scatters the
particles into their segments through an atomic cursor, and a kernel per bin sorts its (small) segment
by descending particle index. That last sort removes the only nondeterminism the atomics introduce,
so the neighbour lists are identical on every backend and in every run, and in the order the former
linked list produced. The counting and writing passes then walk the `3^D` bins around a particle's bin
as contiguous segments. The slot ranges come from a prefix sum of the counts (`cumsum!`) and two
reductions (total and maximum), all on the device.

## Testing on the device

`HYPERCLOUD_BACKEND=amdgpu` adds the device tests (`test/gpu_tests.jl`) to the suite. They need AMDGPU.jl,
which is not a test dependency of the package (the registered release 2.9 supports KernelAbstractions
0.10), so they run in the `test/gpu` environment:

```sh
julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'     # once
HYPERCLOUD_BACKEND=amdgpu julia --project=test/gpu test/runtests.jl
```

Float64 throughput on consumer GPUs is a small fraction of Float32; everything is parametric in `T`.

## Measured throughput

`benchmark/step.jl`, 2026-10-15: one RK3 step of linear advection with MUSCL3 on a uniform periodic
cloud, RX 9070 XT (gfx1201, ROCm 7.2) against an i5-13600K limited to 8 cores, milliseconds per step.
"both" is the Venkatakrishnan limiter plus MOOD (EPD1 / u1); "moving" runs a prescribed grid motion
with a neighbour search every step.

| case | particles | Float64 CPU | Float64 GPU | Float32 CPU | Float32 GPU |
|---|---|---|---|---|---|
| 2-D, both, static | 250 000 | 98 | 8.7 | 71 | 3.5 |
| 2-D, both, static | 1 000 000 | 387 | 29 | 284 | 9.8 |
| 2-D, both, moving | 1 000 000 | 744 | 57 | 539 | 23 |
| 2-D, both, 5 equations | 250 000 | 323 | 31 | | 5.8 |
| 2-D, unlimited | 250 000 | 71 | 5.3 | | 2.1 |
| 2-D, limiter only | 250 000 | 87 | 7.1 | | 2.3 |
| 2-D, MOOD only | 250 000 | 82 | 7.3 | | 3.8 |
| 3-D, both, static | 262 144 | 468 | 49 | | 14 |
| 3-D, both, moving | 262 144 | 990 | 106 | | 33 |
| 3-D, both, static | 1 000 000 | 1450 | 176 | | 48 |
| 3-D, both, moving | 1 000 000 | | 379 | | 118 |

Reading the table: a 5-equation system costs 3.6 times a scalar in Float64 on the GPU but only 1.7
times in Float32, the signature of the Float64 passes being arithmetic-bound and the Float32 passes
bandwidth-bound. The limiter and MOOD each add about a third to a Float64 step; in Float32 MOOD costs
more than the limiter because `MOODu1(1e-6)` sits below Float32 round-off on a smooth profile and
triggers spurious iterations (scale `δ` with the precision). A 3-D particle costs about six times a 2-D
one: three times the neighbours (about 65 against 20) and twice the basis length.

### Block pipeline on NVIDIA GPUs

2026-11-20, HyperCloud's runners (`run_bgk_simulation` with `:PDE_block_width`), seconds per step from the runner's
`Runtime` (the time loop: CFL estimate, steps, snapshots) of a second run, CUDA through KernelAbstractions, Float64.
The orifice is the He–Ar mixture of HyperCloud (two species, 2 × 30² velocities = 3600 components, ARS222, MUSCL2 with
the Venkatakrishnan limiter, four diffuse walls and an outflow, `R = 3.5 Δx`); the wave a periodic one-species BGK
(16² velocities, `R = 2.5 Δx`). "before" is 0.9.7, "after" the version that runs the walls over the ghosts of each
group of tags, the flux pass over the interior particles, the ghost fits from precomputed weights, the limiter's
extrema in the pass of the cached fit and the stage predictor without run-time stage indices; "streamed" adds the
scheme option `streamed` (`:Scheme_streamed => true`; per-slot divergence weights, no per-slot flux buffer).

| case | particles × components | V100-SXM3 before | after | streamed | A30 before | after | streamed |
|---|---|---|---|---|---|---|---|
| orifice, W = 8 | 4 483 × 3600 | 1.051 | 0.630 | 0.530 | 0.865 | 0.588 | 0.480 |
| orifice, W = 8 | 9 949 × 3600 | 1.958 | 1.185 | | 1.640 | 1.129 | |
| periodic BGK wave, W = 8 | 16 384 × 256 | 0.0817 | 0.0660 | 0.0516 | 0.0672 | 0.0615 | 0.0462 |
| 1-D BGK Sod, W = 8 | 4 001 × 128 | 0.0090 | 0.0080 | | 0.0100 | 0.0087 | |
| 2-D Euler (standard stepper) | 1 002 001 × 4 | 0.117 | 0.106 | | 0.112 | 0.102 | |

Where an orifice step goes after these changes (V100): the scheme's pre-pass (gradients and limiter) 39 % and the flux
pass 40 %, the walls 10 % (they were a third of the step, launched over all particles), the mixture collision (reduction,
implicit step) 10 %, the predictor 0.7 % (6 % before: its stage tuples were in local memory). The flux and pre-pass
kernels sat at the register limit (255 registers, several KB of local memory per work-item); the next section
removes the local memory. The block-major layout of `SVector` states is not what limits the light
passes: the predictor moves about 0.7–1 GB per call in 1.0 ms on the V100, at the memory bandwidth, although a
work-item loads a whole 64-byte state (the caches absorb the strided loads); it was slow because of its stage tuples in
local memory. The
memory of a block state is dominated by the per-slot flux buffer of the default (buffered) divergence: the streamed
divergence needs 0.6 instead of 3.1 GB for the wave and 2.8 instead of 4.6 GB for the orifice.

### The pre-pass and flux kernels

The two kernels that do the work of a block step had a stack frame of several KB per work-item. Three things put
them there. The causes were found by compiling the kernels for `sm_70` without a GPU (GPUCompiler and ptxas `-v`)
and reading the stack frames and the allocas of the LLVM module.

- **Calls that were not inlined.** The VK/BJ limiter and the `ntuple` closures of the fits passed their gradients
  through the stack. With them inlined, the pre-pass frame of the orifice (W = 8) went from 3320 to 2176 bytes and
  the flux frame from 4528 to 2904 bytes.
- **The rare path set the size of the common one.** A GPU sizes a kernel's registers and stack for its heaviest path.
  The dynamic fits of the few particles without a cached fit made every particle pay for them. On a KA backend MUSCL
  now runs both passes twice (`_CommonPath`, `_RarePath`): first over the particles with the cached full-order fit,
  with a kernel that has only that path, then over the others. Every particle computes what it computed before.
  The common pre-pass dropped to 162 registers and no stack.
- **Run-time indices into the equation.** The node speeds of a discrete-velocity block came from a run-time index
  into the node tables of the equation, a kernel argument. That copied the whole equation (about 1 KB for the
  orifice mixture) to local memory in every work-item. A block equation now gives the speeds through
  [`block_transport_speeds`](@ref): the stepper tabulates them once, and the flux pass reads them from that table. The common
  flux kernel has 8 bytes of stack left, and its time fell from 152 to 42 ms per orifice step.

The streamed pre-pass also runs with the blocks of one particle along the warp (`foreach_block(…; slots_fastest)`):

- The particle's neighbour list, distances, weights and fit become one broadcast load per warp.
- The lanes of a warp loop over the same neighbours.
- The pre-pass time drops from 185 to 135 ms per step.

The flux pass is slower that way, because its lanes no longer share their block speeds. A buffered pre-pass is
slower too, because its per-slot writes lose coalescing. Both keep the particles along the warp.

V100-SXM3, seconds per step (median of three runs, the same environment apart from the two packages). "before" is
the version of the previous section.

| case | before, buffered | after | before, streamed | after |
|---|---|---|---|---|
| orifice, W = 8, 4 483 particles | 0.631 | 0.500 | 0.531 | 0.311 |
| orifice, W = 8, 9 949 particles | 1.187 | 0.898 | 0.961 | 0.506 |
| periodic BGK wave, W = 8 | 0.0659 | 0.0539 | 0.0513 | 0.0320 |
| 1-D BGK Sod, W = 8 | 0.0078 | 0.0059 | | |
| 2-D Euler (standard stepper) | 0.1058 | 0.0902 | | |

The pre-pass is now the largest kernel of an orifice step, at about 43 %. The flux pass is about 14 %; the collision
(reduction and implicit step) and the walls take about 20 % each. Both hot kernels still need up to 255 registers at
W = 8 in Float64. A work-item holds the states, gradients, reconstructions and fluxes of a pair, more than 127
doubles, so the occupancy is low. Smaller per-work-item state (fewer components per work-item, or Float32) is what
remains.

