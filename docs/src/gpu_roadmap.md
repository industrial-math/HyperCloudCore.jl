# Execution backends and the GPU roadmap

HyperCloudCore runs every parallel per-particle loop as a *kernel body* `body(i, args...)` launched with
`foreach_particle(body, backend, N, args)` (see `src/Backend.jl`). The same backend also runs listed particles and
(particle, block) pairs. The backend is a global setting:

```julia
set_backend!(PolyesterBackend())            # default: Polyester `@batch per=core`
set_backend!(ThreadsBackend())              # Base.Threads `@threads :dynamic`
set_backend!(KernelAbstractions.CPU())      # KernelAbstractions kernels, compiled through PoCL on the host
set_backend!(CUDABackend())                 # from CUDA.jl (likewise ROCBackend(), MetalBackend(), oneAPIBackend())
```

## Rules for kernel bodies

- Only `args` as input; no closures over the enclosing method's variables or static parameters.
- No allocation, no `Dict` access, no `@warn`/`@info`, no exceptions with interpolated messages.
- No dynamic dispatch: a runtime integer must not become a `Val` (use `basis_count(D, degree)` for the
  basis size of a runtime degree; the interpolator tables are selected by the generated dispatchers).
- Arrays of arrays are not device-indexable; the stage arrays of the stepper are tuples for that reason.
- No two particles write the same entry: neighbour-to-neighbour effects are written in the *pull* form
  (every particle gathers from its neighbours, as the MOOD forcing and `expand_mask!` do), which the
  symmetric neighbour relation allows and which keeps the result independent of the launch order.
- No run-time index into a fixed-size vector (`SVector`, tuple) that is part of the kernel arguments (a field of the
  equation, of a face, of a wall motion): on a GPU it makes the compiler copy **all** arguments of the kernel to local
  memory, kilobytes per thread, and every access to any argument then goes there. Tabulate what a kernel reads with a
  run-time index: per block, as the stepper does with `block_transport_speeds`, or as an array the equation holds in
  its kernel form ([`kernel_tables`](@ref): a velocity grid); select a short vector's entry with a chain of `ifelse`;
  unroll short loops over the axes or the components of a block (`ntuple`, `_axes_fold` in `WallFaces.jl`), which also
  keeps local static vectors (a `Flux`, a block's state) out of local memory.
- `@inline` every closure on a kernel path (`ntuple(@inline(d -> …), Val(D))`, `@inline` as the first statement of a
  `do` block) and avoid calls the compiler keeps (LinearAlgebra's three-factor `A * B * C` is `_tri_matmul`; write
  `(A * B) * C`). A call that is not inlined and gets the equation, or anything else that lives in the arguments, gets
  a pointer into them, with the same copy of all arguments as a consequence.

Both were found with a compiler probe outside the repository that builds the CUDA kernels of a run for `sm_70` without
a GPU (the run on a recording `KABackend`, the arguments through `cudaconvert`, the kernels through CUDA.jl's compiler
configuration and `ptxas -v`) and reports their registers, local memory, the source lines of the run-time indices and the
calls that were not inlined; it matched a V100 profile to within 16 bytes. Without CUDA packages,
`HyperCloudCore.kernel_ir_findings` (`src/KernelIR.jl`, with a recording backend of the tests, `record_launch!`) checks
the same two things on the host: it records the launches of a run and looks at the optimised Julia IR of every kernel
body for calls that were not inlined and for run-time indices into a static vector that comes from the arguments (the
block tests and HyperCloud's tests of the conservative walls run it on their kernels).

## Tables for the kernels

An equation whose kernel functions read data with a run-time index (the node of a block's component in a velocity
grid) keeps that data in arrays for the kernels. The `BlockTimeStepper` builds the form of its equation and of its
sources for its storage once ([`kernel_tables`](@ref)) and hands that form to every kernel it launches (on a state split
over devices each part its own, on its device); host-side hooks get the equation itself. A physics package opts in
with one `Adapt.adapt_structure(::KernelTables{AT}, eq)` method that returns its equation with the arrays (and
`Adapt.adapt_structure(to, eq)` that moves them, for the kernel views); everything else is unchanged.

The operator of a [`MirrorBC`](@ref) reaches its kernels (the ghost fit of the standard pipeline, the block wall's
reduction and application, also on a split state) in the same form, `kernel_tables(AT, op)`: the operator itself unless
its package gives it a kernel form, e.g. one whose type says which parts of the operator a wall needs, so the kernels of
a wall compile only those (HyperCloud's fully diffuse wall carries no specular share). The parameters of a block wall are
those of the kernel form (`wall_reduction_type(kernel_tables(AT, op), eq)`); the host-side hooks and checks get the
operator itself, and the form must agree with it on `uses_wall_state`.

```@docs
KernelTables
kernel_tables
```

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

When a `Growable` outgrows its capacity, the old and new arrays coexist during reallocation. Large arrays such as
neighbour slots can then exceed the memory available on a device. `memory_estimate` prices the registered buffers
from their element types and capacities. The capacities follow the particle count, the neighbour slots, or a fixed
size. With static ghost-fit reuse, the weight arrays sum the rows across fitted tags and wall groups,
independently for the target and wall points. Only operators that read wall-point values contribute
rows to that array. Without reuse, each array holds the rows of its largest fitted launch. For a
growable reservation, each needed weight array is budgeted for the largest stencil and ghost count
that the layout can hold. `reserve!` sizes and freezes the buffers for the largest particle capacity
that fits the byte limit after the fixed costs. Regrouping walls can require a new reservation for
the new index list even when the number of fit rows stays the same. Reserve again before stepping
if a wall switches from a per-block operator to one that reduces over blocks. The stepper can
allocate a new wall parameter buffer for the existing tag even when its index list already fits.

```julia
dg     = device_grid(ROCArray, pg)
interp = MUSCL(Float64, D, M, 3, NoLimiter(), RusanovFlux(); storage = ROCArray)
ts     = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64); storage = ROCArray)
memory_estimate(dg, ts, interp)                   # bytes for the current particles and neighbour lists
r = reserve!(dg, ts, interp; limit = 12 * 2^30)   # (; particles, slots, bytes, limit)
```

`memory_estimate` prepares any lazily created buffers needed to price the run. This can allocate,
for example when a fresh block stepper needs particle tag lists, wall parameter buffers or the reverse-row map.

Without a reservation a buffer that grows takes the headroom `GROWTH_HEADROOM` (25 %) beyond the request, so that a
growing run does not reallocate at every step. HyperCloud's block runner marks static grids without adaptivity
with `_exact_sizes!` before creating the state, including the scheme before the first CFL calculation. Registered
buffers for such a run allocate without growth headroom. `memory_estimate(…).allocated` estimates their array payloads.
For conservative wall velocity fields, the budget includes the per-ghost cache and the additional
kernel equation arrays exposed by its `Adapt` rules.
Split exchange arrays are additional. Count the capacities of the gathered or send/receive rows (or the wall sums, for a
wall using the sum path), their index lists and maps, and per-device reduction scratch separately from the stepper
estimate. `HyperCloudCore._exchange_bytes(devs)` reports logical array payloads per part and on the host after
a step. With `Array` storage, per-part ghost lists can alias the host list and maps can alias across parts.
The tally counts each reference and excludes staging, runtime overhead and other device allocations.

What a block step holds besides the grid and the scheme (a 3-D cube with 16³ velocities: about 6 state arrays at 64³):

- the state, which is also the reference `rho_n` of the step (no copy);
- the stage arrays of the storage plan (`_storage_plan`): the arrays `Y_i`, `K_E[i]`, `K_I[i]` and the final combination
  share a buffer where their lifetimes in a step (from the tableau's coefficients and MOOD) do not overlap. ARS222
  without MOOD: 4 buffers (its final combination is the last stage's predictor plus `Δt γ K_I[3]`, a stiffly accurate
  tableau); with MOOD 6, or 7 with MOOD and wall faces, which require every explicit RHS;
- the mirrored states of the kinetic walls, and wall-point states for operators that use them. Each scratch holds
  one state per (ghost, block). The fit also uses donor indices, degrees and stencil weights. On a growable grid a reservation budgets for the largest stencil its particle and
  neighbour capacities can hold;
- the gradient cache of the blocks of a launch (`blocks_per_launch`), the CFL per (particle, block).

The experimental internal switch `_CHUNK_E2[]` defaults to `false`. For an eligible ARS222 block step
with all blocks on one part, implicit sources, and a static grid marked with `_exact_sizes!`, it sizes
`K_E[2]` to the launch width. Each chunk finishes both flux paths
before launching the stage-three predictor on those blocks. The predictor overwrites `K_E[1]` pointwise.
`Y_2` remains available to the fluxes until the final chunk and then holds `Y_3` and the final candidate.
The usual full implicit reduction and final gather still run. With `B` blocks and `C` per launch, an exact
reservation saves `(B − C) * sizeof(State{W,T})` per particle. Set the switch before reserving scratch or
taking the first step. Enabling it after full storage has been allocated keeps that capacity until calling
`reserve!` again. After disabling it on a compact reservation, call `reserve!` for the full storage before
stepping to avoid a `CapacityError`. One chunk, MOOD, explicit sources, conservative wall faces, diagnostics,
motion, adaptivity, an unused E2 derivative and forced full stages use the ordinary plan.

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

A split `BlockDevices` state runs moving boundary pieces and free bodies on every part in lockstep. It supports
pairwise conservative wall faces with prescribed static faces. The `_wall_pack_body!` and `_wall_unpack_body!`
kernels in `TimeStepping/BlockDevices.jl` transfer compact lists of half fluxes, band residuals and emission factors
between device arrays and the part-ordered host exchange. The host checks closing tags and face parameters at
construction and compares ordered index lists after each build. The first part computes one correction per right-hand-side evaluation.
Active MOOD diagnostics require a single stepper. When MOOD is off, the diagnostics flag creates no recorder and is accepted. Adaptivity and reordering
are single-stepper host events. Whole-state MOOD criteria are unavailable on the block pipeline. See
[Block state](@ref "A state split over devices") for the supported reductions, movers and restart behavior.

## Slot layout

The per-slot arrays (`indices`, `weights`, `distances`, and the stepper's gather buffers) have two
layouts, selected by the element type of `neighbor.ranges`:

- **row-major** (`UnitRange` slots, host grids): a particle's slots are contiguous, which is what the
  CPU's caches want;
- **slot-major** (`StepRange` slots with stride `N`, device grids): slot `k` of all particles is
  contiguous, so the threads of a wavefront, which handle consecutive particles, read consecutive
  addresses. Every particle is padded to `max_nb` slots.

Kernel bodies only iterate `ranges[i]`, so they serve both; `device_grid` converts between the
layouts on host arrays, and the search writes whichever layout the grid has. On a GPU the neighbour gather and flux passes run more than twice as fast slot-major
([Benchmarks](@ref "Slot layout and neighbour views")).

`WallFaces` keeps a separate reverse-vector cache. A host layout packs the live slots of the three wall rings.
The device layout packs those same rows slot-major with a stride equal to the number of wall-ring particles,
padding each row to `max_nb`. An integer per particle locates its row. Classification and host packing run when
the geometry version or the neighbour ranges buffer changes. A geometry refresh can trigger this work at every
stage even when the neighbour topology is fixed. Device runs copy the packed starts back to the device.
The reverse-vector kernel fills the cache whenever the row map, cached divergence weights or particle volumes change.

Neighbour states are not buffered per slot either: the schemes read them from the stage state vector
through the lazy views `neighbour_states(U, pg)` and `neighbour_differences(U, pg, f_i)`
(`src/NeighbourViews.jl`), which index like the former gather buffers, so the MLS solves, limiters
and MOOD criteria are unchanged. That removed a write and a read of every neighbour state per stage.

```@docs
neighbour_states
neighbour_differences
```

## The neighbour search

The cell list is a counting sort: a kernel writes every particle's bin and bumps the bin's count with
an atomic add, a prefix sum over the bins gives the segment starts, a second kernel scatters the
particles into their segments through an atomic cursor, and a kernel per bin sorts its (small) segment
by descending particle index. That last sort removes the only nondeterminism the atomics introduce,
so the neighbour lists are identical on every backend and in every run, and in the order the former
linked list produced. The counting and writing passes then walk the `3^D` bins around a particle's bin
as contiguous segments. Row-major slot ranges use the prefix sum of the counts and their total. Slot-major ranges
use the particle stride and the maximum count, so they skip the slot scan and the
total-count reduction. A nonperiodic cloud also skips the coordinate wrap.

## Testing on the device

`HYPERCLOUD_BACKEND=amdgpu` adds the device tests (`test/gpu_tests.jl`) to the suite. They need AMDGPU.jl,
which is not a test dependency of the package (the registered release 2.9 supports KernelAbstractions
0.10), so they run in the `test/gpu` environment:

```sh
julia --project=test/gpu -e 'using Pkg; Pkg.instantiate()'     # once
HYPERCLOUD_BACKEND=amdgpu julia --project=test/gpu test/runtests.jl
```

Float64 throughput on consumer GPUs is a small fraction of Float32; everything is parametric in `T`.

## Register pressure of the block kernels

A GPU sizes a kernel's registers and stack for its heaviest path. Three things keep the pre-pass and flux kernels of the
block pipeline off the stack: the limiter and the `ntuple` closures of the fits are inlined (calls that are not inlined
pass their gradients through the stack); on a KA backend MUSCL runs both passes twice (`_CommonPath`, `_RarePath`),
first over the particles with the cached full-order fit, with a kernel that has only that path, then over the others
(every particle computes what it computed before); and a block equation gives its node speeds through
[`block_transport_speeds`](@ref), which the stepper tabulates once, instead of a run-time index into the node tables of
the equation, which copied the whole equation to local memory in every work-item. The streamed pre-pass also runs with
the blocks of one particle along the warp (`foreach_block(…; slots_fastest)`); the flux pass and a buffered pre-pass keep
the particles along the warp. How these were found and what they gained is on the
[Benchmarks](@ref "The pre-pass and flux kernels") page.

An offline sm_70 probe of the wall-face band flux used 255 registers per thread in both the common and rare
paths with `RusanovFlux` and `AlignedRusanovFlux`. The aligned common-path stack grew from 440 to 504 B per
thread during the wall-budget changes, and the aligned rare path stayed at 4584 B. These are compiler figures.
Actual spill traffic and launch times remain unmeasured on device. Stack size alone cannot establish either.

## What runs as a kernel today

| pass | kernel body | file |
|---|---|---|
| Scheme pre-pass (gradients, limiter extrema and order caps). The standard pipeline includes ghosts on full passes. The pre-pass still runs when the step skips an unread RHS. On a KA backend the MUSCL rare gather inlines the reconstruction-order dispatcher. | `_rhs_gather!` | `TimeStepping/TimeSteppers.jl` |
| Flux divergence and explicit point sources in the standard pipeline. The block pipeline uses a separate kernel for explicit block sources. Its rare buffered MUSCL flux inlines the divergence-order dispatcher. | `_rhs_flux!` | `TimeStepping/TimeSteppers.jl` |
| stage assembly, implicit solve, implicit RHS; the final combination of a stiffly accurate tableau from the last stage's predictor (the storage plan of the block stepper); the Euler substep MOOD checks with an SSP tableau; the count of the candidates accepted although not admissible. Only the first block of each part writes its positions and volumes. | `_stage_predictor!`, `_stiff_final_body!`, `_stage_implicit_step!`, `_stage_implicit_rhs!`, `_substep_body!`, `_inadmissible_body!` | `TimeStepping/TimeSteppers.jl` |
| cloud-quality check (moving grids) | `_closest_neighbour!` | `TimeStepping/TimeSteppers.jl` |
| block pipeline: every pass in one launch over the (particle, block) pairs (`foreach_block`, a two-dimensional launch through `foreach_pairs`: the stage kernels of the standard stepper on the views of the blocks; the passes with per-particle scratch over `blocks_per_launch` blocks at a time); passes over selected particles use index lists: interior and boundary flux passes use the lists through `foreach_block`, and ghost fits and walls use the ghosts of a tag or a group of tags with the same condition; by default the driver aliases the block state as its step-start reference (a stepper built from supplied stage buffers copies it) and copies out the final combination | `BlockTimeStepper`, `_block_pairs_body!`, `_listed_pairs_body!`, `_listed_body!`, `_pairs_linear_body!` (the pairs as one linear launch: the CPU backends, and a second dimension beyond 65535 on a `KABackend`), `_boundary_rhs_body!` | `TimeStepping/BlockStepper.jl`, `Backend.jl` |
| block pipeline: the reduction of a block source over the blocks of a particle (`block_reduce`: the sum of the blocks' `block_partial`, then `finalize_reduction`), the per-block source and implicit solve, the cross-block admissibility flag and count of MOOD (the count's kernel takes the cross-block check as an argument: in the kernel for a whole state, from the exchanged partials on a split one), the regather of a block's gradients before its `MOODu2` / `MOODu3` / `MOODk` flag pass (the standard `_rhs_gather!`) | `_block_reduce_body!`, `_block_explicit_source!`, `_block_implicit_step!`, `_block_implicit_rhs!`, `_block_admissible_flag!`, `_block_inadmissible_body!` | `TimeStepping/BlockStepper.jl` |
| block pipeline, a state split over devices: partial reductions for sources, frame velocity, admissibility and user contributions, and finalization from the exchanged sums. Downloads and uploads use one task per device when concurrent, with the host reduction in part order between them. The wall gather packs either the full ghost rows or send rows grouped by the destination's ghost share. The parts copy the rows, reduce disjoint ghost shares and copy the parameters before applying the wall. On the wall sum path, when the operator supplies `wall_partial_type` and returns `false` from `wall_apply_reads_blocks`, the gather is replaced by one launch per part over the wall's ghosts for the partial sums, their exchange through the host and one launch over the part's ghost share that finalizes them. The resulting parameters pass through the host by default. Tasks finish their streams before the next phase. Peer copies use a barrier on the issuing task for every participating device. | `_block_partial_body!`, `_block_finalize_body!`, `_velocity_partial_body!`, `_velocity_finalize_body!`, `_admissible_partial_body!`, `_admissible_finalize_body!`, `_host_reduction_body!`, `_gather_rows_body!`, `_gather_share_body!`, `_block_wall_partial_body!`, `_block_wall_finalize_body!` | `TimeStepping/BlockDevices.jl` (the wall bodies in `BlockStepper.jl`) |
| block pipeline: the frame velocity of every particle on a moving grid, the wall reduction per ghost and the wall application over the (ghost, block) pairs; the outflow condition's donor passes once per tag and the copy per block; the ghost fits of a block state with the geometry per ghost (the fit as weights of the donor stencil's states) and the fit per (ghost, block) as a weighted sum. Exact-size static runs reuse donor indices, fit degrees and weights across stages and steps with MOOD disabled, the stepper's own equation, built-in schemes and weight functions, and only `FixedDirichlet`, `OutflowBC`, `ExtrapolationBC` or `MirrorBC` boundaries. Each fitted boundary group keeps its own weight rows. A new geometry version, including after checkpoint restore, rebuilds the fits | `_block_velocity_body!`, `_block_wall_reduce_body!`, `_block_wall_apply_body!`, `_outflow_donor_pass!`, `_outflow_copy!`, `_ghost_geometry_body!`, `_ghost_apply_pair!` | `TimeStepping/BlockStepper.jl`, `Grid/BoundaryConditions.jl` |
| walls that close their pairs ([Wall Faces](@ref)): the roles of the particles (layer, band, the outer ring behind the band), the partners' face vectors and the tag of the moving wall next to a particle, once per cloud; before the flux pass, over the layer, the half mass fluxes of every layer particle (block pipeline: reduced over its blocks, and the local face and those in the frame of a moving wall in a launch of their own), with the run's numerical flux; the flux pass of the outer ring, the band and the layer with the slots of the ghosts of closing walls skipped and the residual of the interior pairs (a hook of the flux body; a reference flux when the aligned flux uses a different state ordering); the wall pairs of the layer after it, a kernel of their own over the layer (the density of the emission of a pair, the pair's flux difference, what the particle sends and the residual of the pairs that cannot be closed, plus tangential mass flux for shared wall tags); the factors (four passes over the particles: the sums, the outer ring's residuals handed to the band, the band's to the layer, the factor); the emission pass over the layer (the slots of the ghosts of closing walls only); the wall pairs and the emission split like the flux pass on a device (cached / dynamic slot weights); block pipeline: the residuals of a launch's blocks gathered per species, over the outer ring, band and layer (the lists are built on the host, once per cloud; the motion of the moving pieces is a host table of one entry per tag, refreshed before every pass) | `_wall_layer_body!`, `_wall_ring_body!`, `_wall_tag_layer_body!`, `_wall_tag_band_body!`, `_wall_rev_body!`, `_wall_zz_body!`, `_wall_outer_handover_body!`, `_wall_handover_body!`, `_wall_mu_body!`, `_wall_pair_body!`, `_wall_emit_body!`, `_wall_pre_body!`, `_wall_reset_body!`, `_wall_half_body!`, `_wall_local_block_body!`, `_wall_gather_body!` | `Interpolation/WallFaces.jl` |
| mirror transport with residual hand-back: tabulate physical entering mass flux per ghost on geometry setup (ghosts of open faces are skipped: the kernel searches the short array of the sorted active open tags), book the raw ghost-slot mass in the band flux pass and reduce the stage capacity across velocity blocks. Reuse the wall rings for return and reduce integer status before the entering emission pass | `_handback_emission_body!`, `_handback_capacity_body!`, `_handback_mu_body!`, `_handback_emit_body!` | `Interpolation/MirrorHandback.jl` |
| prescribed wall velocity fields: validate tagged ghost feet on the active storage when the validation cache misses. The split block pipeline selects the first part's device for this work and checks cache hits on the host. For conservative tags also tabulate fixed-temperature emission parameters and half fluxes in the static grid frame. The host checks a representative active emission against the flux and mass contracts | `_validate_wall_velocity_body!`, `_wall_field_body!` | `Grid/BoundaryConditions.jl`, `Interpolation/WallFaces.jl` |
| the opt-in conservative-wall mass trace copies the transport RHS and closure data to the host, reduces stage mass rates, replays the half-flux closure and counts failed pairs. With explicit block sources and MOOD, extra readbacks track source increments in reused RHS rows | host-only `wall_mass_trace!` | `Interpolation/WallMassTrace.jl` |
| MOOD candidate check, decrement, forcing, mask expansion; the scale of every particle's state for `MOODk` (over the blocks of a block state; the maximum over the parts of a split state is exchanged host-side); the neighbourhood minimum of the orders for the interface orders of `EPD2`, once per flux pass | `_mood_flag!`, `_mood_drop!`, `_mood_force!`, `_expand_body!`, `_scale_body!`, `_levels_body!` | `TimeStepping/MOOD.jl` |
| MOOD diagnostics (only with `MOOD(…; diagnostics = true)`): the record of a rejection inside the candidate check, the counters of the decrement, the edge orders at the end of a step | `_record!` (in `_mood_flag!`), `_count_drop!` (in `_mood_drop!`), `_edge_level_body!`, `_edge_count_body!` | `TimeStepping/MOODDiagnostics.jl` |
| geometry refresh (moving grids) | `_refresh_slots!` | `TimeStepping/GridMovers.jl` |
| inverse MLS moment matrices | `_moment_body!` | `Interpolation/Interpolators.jl` |
| Shepard volumes | `_shepard_sums!`, `_shepard_sweep!` | `Grid/Volumes.jl` |
| CFL estimate. The kernel uses cached per-slot weights when available and otherwise assembles weights per particle. The block pipeline runs the same bodies over (particle, block) pairs. | `_cfl_weights_body!`, `_cfl_body!` | `Grid/ParticleGrids.jl`, `TimeStepping/BlockStepper.jl` |
| per-slot divergence weights (streamed divergence, `AlignedRusanovFlux`; with the divergence cache) | `_weights_body!` | `Interpolation/MUSCL.jl` |
| per-slot moment-correction weights (first-order `moment_correction`; with the divergence cache) | `_mweights_body!` | `Interpolation/MUSCL.jl` |
| cell list (bin histogram, scatter, per-bin sort) | `_bin_count!`, `_bin_scatter!`, `_bin_sort!` | `Grid/NeighborLogic.jl` |
| periodic wrap, neighbour counting, slot ranges, writing | `_wrap_position!`, `_count_neighbours!`, `_neighbour_ranges!`, `_write_neighbours!` | `Grid/NeighborLogic.jl` |
| boundary conditions (Dirichlet; outflow donor search, one pass per hop) | `_dirichlet_body!`, `_outflow_init!`, `_outflow_pass!`, `_outflow_fallback!` | `Grid/BoundaryConditions.jl` |
| boundary conditions from one-sided fits (`ExtrapolationBC`, `MirrorBC`: donor search, target-centred MLS fit as weights of the stencil's states summed at once (the block pipeline's fit with one block, no scratch), mirror operator) | `_ghost_fit_body!` | `Grid/BoundaryConditions.jl` |
| ghosts of moving pieces placed at a stage time (positions and normals) | `_place_ghost!` | `Grid/MovingBoundaries.jl` |
| the geometric donor query and stress moments of those donors for a free body or static patch (summing per-block stresses on a block state) | `_collect_load_donor!`, `_load_stress!`, `_load_block_stress!` | `Grid/PatchLoads.jl` |
| moving-boundary sweep without events on unreserved grids with matching weight and grid types: swept-box particle gather, lattice neighbour queries, volume quadrature and commit | `_sweep_positions!`, `_sweep_lattice_event!`, `_sweep_point_scale!`, `_sweep_bin_delta!`, `_sweep_commit_bin!` | `Grid/DeviceSweep.jl` |
| the stress moments of every particle for the load on a free body (the sum of the per-block `block_stress_moments` over the blocks of a block state) | `_stress_moments_body!`, `_block_stress_moments_body!` | `Grid/RigidBodies.jl` |
| adaptivity pre-check (any pair violating the spacing rules) | `_adapt_candidate!` | `Grid/Adaptivity.jl` |
| repair of the neighbour lists after a change of the particle set (host grids, row-major slots): the counting and writing passes of the search for the particles next to the change, the renumbering of the kept lists | `_count_listed!`, `_write_listed!`, `_renumber_slots!` | `Grid/NeighborLogic.jl` |
| adaptivity pre-check of a moving cloud: the interior particles next to the boundary (the region test of those runs on the host, on a copy of the positions) | `_near_boundary!` | `Grid/Adaptivity.jl` |

The experimental `shared_wall_tags` mode scans the closing slots of each selected face within the wall
pair and emission kernels, using the existing species half sums. At corners a change of stored tag
can repeat a scan. The extra work uses local accumulators and the existing residual and factor passes.
It adds no array scratch or device launches. Device splits remain unsupported.

With the KernelAbstractions backend these bodies are compiled as device kernels. The 0.10 `CPU()`
backend compiles through PoCL (OpenCL on the host), so running the test suite with it validates the
GPU kernel rules (bits-type arguments, no dynamic dispatch, no allocation) without a GPU. Results agree
with the Polyester path to round-off (the OpenCL compiler contracts floating-point operations differently).

## Not yet on the device

| part | status | plan |
|---|---|---|
| [Conservative plain-pair weights](@ref) | optional sparse solve on the host once per fixed cloud. Check symbolic Cholesky fill before numerical factorization. On large CG components, launch the normal-operator sweep across disjoint host row partitions | copy the result into the existing device slot-weight buffer |
| the initial cloud next to moving pieces (`_settle_initial_cloud!`: the sweep's own removal, insertion and static-ghost tests at `t = 0`, without states) | host; only runs when a grid is constructed (the `ParticleGrid` constructor, before the volumes and before `device_grid`) | stays there (once per run; a zero-velocity sweep afterwards changes nothing) |
| shape queries (`signed_distance`, `boundary_probe`, `boundary_hessian` of every `AbstractShape`, `Cylinder`, `Extruded` and the surface meshes `TriangleSurface` / `PolylineShape` with their bounding-volume trees included): the wall geometry, tags and curvature of the particles | host: grid construction uses the threads backend for independent lattice classification and final tag and wall arrays on large built-in shape trees; RNG draws, stable compaction, snap conflicts and user callbacks are serial. Queries also run on the host when particles are inserted and in the sweeps of moving pieces; device kernels read the per-particle arrays these queries fill (`normals`, `wall_distances`, `wall_curvatures`, `tags`) | stays there (shapes are not bits types; a lattice cache of the distance if a moving body ever needs it per step) |
| [Geometry preflight](@ref) (`check_geometry`): facet sampling, exposed tags, crossing links and donor fits | host, after initial settling and before `device_grid`, enabled by default for mesh trees | also available as a surface-only query before grid construction |
| Morton reordering | host (`sort!`); only runs when a grid is constructed | device sort of the keys + permutation kernels, if ever needed between steps |
| particle adaptivity (events, in rounds; escaped particles and boundary seeds of a moving cloud) | host: detection, remap and compaction are serial per event | stays there; a kernel pre-check (`_adapt_candidate!`) skips the round trip when the cloud is well spaced, otherwise the particle arrays are copied to a host grid that is kept between the calls (`_event_grid`), which searches the neighbour lists the events read (`_ensure_lists!`: those around the flagged candidates; the neighbour slots are not copied), and copied back in place, followed by one search on the device. Eligible event-free moving-boundary sweeps query the swept boxes and update volumes on the device. Remaps, volume redistribution, fixed reservations and mismatched weight result types use a host copy of the grid (see [`sweep_boundaries!`](@ref)). On a state split over devices the sweep runs once per part, one after the other, each on its own grid copy and blocks |
| data residency | the grid (`device_grid`), the stepper and MUSCL (`storage`) live on the device. Host control reads scalar reduction results and selects the boundary kernels. The block stepper builds its index lists on the host from one copy of the boundary flags and tags per geometry version. Moving pieces also invoke host shape queries and, on events, host remaps. The builders follow `context[:Storage]` | |
| growing a device grid | every per-particle and per-slot array of the grid is a `Growable`, so `ensure_capacity!` works on the device (adaptivity relies on it) | |
| free bodies (`free_body`): the load on a body (the fit of the stress moments of its ghosts at its surface points, the sum over the facets), the contact model, the clearance, the step of the body | host fit on compact donor records and their moments. At the start of each step the boundary conditions run on a copy of the state in the first stage's buffer before the donor pass. On a split state the parts send partial moments of the same donors and the host sums them in part order | the fits at the surface points as a kernel over the facets, if a body ever has enough of them to matter |
| checkpoints (`checkpoint_state`, `restore_checkpoint!`) | host copies of the live particle arrays and block state, plus neighbour slots through the last live index. Restore reconstructs the saved neighbour lists and builds the cell list on the device | stays there (once per checkpoint, not per step) |
| MLS volumes | host (point queries on the cell list) | `ShepardVolumes` is on the device; `update_volumes!` with `MLSVolumes` on a device grid runs on a host copy of the grid and copies the volumes back (correct, but a full grid transfer per call: a moving device grid with MLS volumes pays it every step) |

Measured step times on CPUs and GPUs, and the history of the block kernels on NVIDIA GPUs, are on the
[Benchmarks](@ref) page.

### Static fit rows for external diagnostics

HyperCloud's lagged open-flow runs build compact, indexed fit rows from the same weighted support used
by the host body-load fit. The host computes the row weights once from the static geometry. HyperCloud
launches the donor moment gather, fit evaluation and tagged Maxwellian write with `foreach_particle`.
A single part keeps donor moments on its device. A split exchanges partial moments of the indexed
donors across parts. Snapshots and checkpoints follow the normal block-run data path.
