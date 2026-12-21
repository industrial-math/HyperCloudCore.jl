# Benchmarks

Run times measured with the package: step throughput on CPUs and GPUs, the block pipeline on NVIDIA GPUs, and the cost
of single features. Each section names the version, machine and setup it was measured with; the pages that describe the
features link here. The accuracy and conservation results are on the [Verification](@ref) page.

`benchmark/step.jl` measures one time step (see the `BENCH_*` variables in the file); HyperCloud.jl's
`benchmark/runners.jl` whole runs on the CPU against the GPU.

## Host grid construction

Run `bash scripts/benchmark_grid_queries.sh [inverse_spacing [mesh.txt]]` from the repository root in an
instantiated package environment. It measures domain construction and particle-grid builds, with geometry checks
off and on, at 1, 4 and 16 Julia threads. Set `GRID_QUERY_THREADS` and `GRID_QUERY_MODES` to select the runs.
The default mesh is a 2,760-triangle channel.

A custom mesh is plain text with whitespace-separated values and the following rows in order.

1. A header such as `Float64 4 4 false false` gives the precision (`Float32` or `Float64`), vertex count,
   triangle count, and whether vertex normals and vertex curvatures are present.
2. One `x y z` row per vertex.
3. One `i j k tag` row per triangle, with one-based vertex indices and a positive tag.
4. If normals are present, one `nx ny nz` row per vertex.
5. If curvatures are present, one row of nine values per vertex, with the entries of the symmetric
   curvature matrix in column-major order.

The mesh is passed to [`TriangleSurface`](@ref), which checks the boundary and any supplied CAD data.

## Step throughput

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

## Block pipeline on NVIDIA GPUs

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

## The pre-pass and flux kernels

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

## Slot layout and neighbour views

The [slot layout](@ref "Slot layout") of a device grid is slot-major. On the RX 9070 XT the neighbour gather and flux
passes, which are over 90 % of a step, run 2.7 times faster slot-major (a step 2.4 times, 250 000 particles, Float64).
Reading the neighbour states through the lazy views instead of per-slot gather buffers made a step 5 % faster in
Float64 and 8 % in Float32 at 250 000 particles.

Where the two passes stand now, 250 000 particles on the RX 9070 XT: in Float32 they stream their
bytes at about the card's bandwidth (600 GB/s), so the next byte saver would be 32-bit neighbour
indices (a third of the slot traffic in Float32). In Float64 they are bound by the card's Float64
arithmetic rate instead, which on this consumer part is a small fraction of its Float32 rate; the
Float32 step is 2.5 times faster for that reason, and fewer bytes no longer help Float64 much.
The moment matrices of a moving grid (`_moment_body!`, a fifth of a moving step) are recomputed at
every stage because every stage has its own geometry; that is the scheme, not the layout.

## Cost of the fit-based boundary conditions

[`ExtrapolationBC`](@ref) and [`MirrorBC`](@ref) cost one small fit per boundary particle per stage. On a 200² grid with
2 700 ghosts, 2 threads: 0.34 ms for `ExtrapolationBC(1)`, 0.53/0.86 ms for `MirrorBC` degree 1/2, against 0.16 ms for
`OutflowBC` and 7.5 ms for a step; degree 3 with R = 3.5Δx costs 2–3 ms.

The gather of the ghosts (their reconstruction gradients, see [Stability](@ref)) costs up to about 20 % of a step where
they are many: 3-D MUSCL5 at N = 16, 59 % ghosts: 29 → 35 ms; 2-D a few percent.

## Cost of the particle adaptivity

[Particle insertion and merging](@ref), with the neighbour lists repaired between the rounds (0.9.11) instead of a full
search per round (0.9.10). Measured with $R = 2.5\,\Delta x$, 8 threads, as the cost of a call in time steps of the scheme (`RK2MUSCL2` with the VK limiter unless stated), with a full search per round (0.9.10) and with the repair:

| case | particles | full search per round | repair |
|:--|:--|:--|:--|
| 3-D blast, 48³ | 114 k | 0.91 | 0.37 |
| 3-D blast, 64³ | 268 k | 0.89 | 0.32 |
| 3-D blast, 100³ | 1.02 M | 0.82 | 0.29 |
| 3-D vortex, 64³ | 273 k | 0.49 | 0.29 |
| 3-D vortex, 100³ | 1.03 M | 0.33 | 0.20 |
| 2-D Riemann C6, 800², `RK2MUSCL1` | 703 k | 0.71 | 0.39 |
| 2-D Riemann C6, 800² | 702 k | 0.48 | 0.27 |
| 2-D Kelvin–Helmholtz, 512² | 298 k | 0.27 | 0.20 |
| 2-D Sedov, 400², `RK2MUSCL1` | 179 k | 0.74 | 0.47 |

The management is then 16 to 32 % of the run time (21 to 48 % before). One full neighbour search costs about a tenth of a time step; where the active region is smaller than the event spacing (the blast) a round serves one or two events, and a call ran to the limit of eight rounds, each with a search. (Before the measures of 0.9.10 a call cost about 10 time steps on C6 at 100²: 42 % the estimator's sweep over the region, 20 % the allocation of a scratch over all neighbour slots of the grid, 20 % detection over all particles.)

Up to 0.9.10 a call copied the whole grid with its neighbour slots to the host (in the slot-major layout of the device, converted in a serial loop), allocated that copy anew every time and searched all lists on the host. Measured in single precision (`RK2MUSCL2` with the VK limiter unless stated, $R = 2.5\,\Delta x$, 16 host threads), per call of the management:

| case | GPU | particles | time step | call, 0.9.10 | call | in time steps |
|:--|:--|:--|:--|:--|:--|:--|
| 2-D Riemann C6, 800² | V100 | 702 k | 64 ms | 1950 ms | 227 ms | 30 → 3.5 |
| 2-D Kelvin–Helmholtz, 512² | V100 | 290 k | 32 ms | 656 ms | 42 ms | 18 → 1.3 |
| 2-D Sedov, 400², `RK2MUSCL1` | V100 | 179 k | 16 ms | 484 ms | 63 ms | 35 → 3.9 |
| 3-D blast, 64³ | V100 | 266 k | 194 ms | 1705 ms | 212 ms | 8.8 → 1.1 |
| 3-D blast, 100³ | A40 | 1.01 M | 610 ms | 4277 ms | 557 ms | 7.0 → 0.91 |
| 3-D vortex, 100³ | A40 | 1.02 M | 592 ms | 3215 ms | 470 ms | 5.4 → 0.79 |

The copies between the device and the host are then 10 to 30 ms of a call. The quadrature of a remap and the limited reconstruction of its local set run in fixed chunks on the threads of the host; serial, they were about 200 ms of a call at 100³, now 50 to 65 ms (a call of the 3-D vortex: 342 ms, 0.58 time steps; of the blast: 408 ms, 0.67). What is left in 3-D is the device search at the end (96 ms), the pre-check (43 ms) and the host passes of the rounds; in 2-D the passes over the whole cloud that every round makes on the host (the compaction, the list repair, the index maps), five rounds per call on C6.

## Cost of moving boundary pieces

[Moving boundaries](@ref "Moving Boundaries"): a step with a moving piece is about 5× a static one (channel with the
plate, 13.8k particles, 2 threads: 26 ms against 5.5 ms, 13 MB allocated). The sweep takes 3.4 ms (rounds and neighbour
searches when particles are removed or inserted, 0.2 ms otherwise); most of the rest is the moving-grid path, which
recomputes the geometry of every particle each stage although only ghosts move.

3-D: a sweep that removes a row costs seconds (N = 24, 16k particles: 4.8 s and 0.9 GB allocated, down from 13 s and
3 GB when the remap integrated over a box of half-width 2R around every event instead of R; 2-D rows: 50 ms), mostly the
per-event remap.

## Cost of the cached MUSCL weights

The [divergence cache](@ref "Supported orders") of `MUSCL` holds every particle's fit of the degree its stencil carries
(up to 0.7.9 only the full degree, which particles with a lowered degree never hit). Measured on 1-D MUSCL3,
$R = 2.5\Delta x$, $N = 2\cdot 10^5$, 8 threads: 16.0 → 12.1 ms per step, plus the 2.3 times larger step (see
[Verification](@ref "MUSCL schemes")).

## Cost of the wall faces

[Wall Faces](@ref): the limiter run of the mixture orifice ($\Delta x = 1/55$) took 35 % longer, where a quarter of the
particles are layer particles (the wall's Maxwellian is evaluated for every pair with a ghost and block, and the emission
pass is a second flux pass over the layer). The share of the layer falls with the resolution. The free body in the
lid-driven cavity takes a third longer (37 % to $t = 2$, 34 % to $t = 5$).

The outer ring adds one launch per closure, including a partial pass of MOOD, one per geometry rebuild, and an extra
tag pass per rebuild when the wall faces are local. It reuses the role and tag buffers. A step of a closed disc
(36² particles, 10² velocities, block BGK, MUSCL2, 4 threads, medians of 5 runs in
two rounds) took 13.1 and 13.5 ms before and 13.6 and 13.7 ms after with Polyester, 20.6 and 20.0 ms before and 20.3
and 20.6 ms after with the KernelAbstractions CPU backend; the same run without wall faces varied by ±3 % between the
two builds.
