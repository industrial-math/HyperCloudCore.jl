# HyperCloudCore.jl

Physics-agnostic meshless solver engine for hyperbolic PDEs: particle grids, MLS
(generalized finite difference) operators, Central/Upwind/MUSCL/WENO schemes, limiters,
MOOD, SSP-RK and IMEX time stepping, moving grids, and CPU/GPU execution backends.
Concrete physics lives in HyperCloud.jl, not here.

## Commands

```bash
julia --project -e 'using Pkg; Pkg.test()'                       # full CPU suite
julia -t 8 --project=test test/runtests.jl                        # same suite, faster to iterate (test env)
julia --project=test -e 'using Pkg; Pkg.instantiate()'            # once, for the line above
julia --project=docs -e 'using Pkg; Pkg.instantiate()'            # docs env, once
julia --project=docs docs/make.jl                                 # build docs into docs/build
pipx run --spec aisignoff==0.20.1 aisignoff report --html docs/src/assets/aisignoff.html --with-source  # optional, before make.jl: the AI Signoff Report page (CI does it)
HYPERCLOUD_BACKEND=amdgpu julia --project=test/gpu test/runtests.jl   # device tests (AMD GPU only)
julia -t 8 --project benchmark/step.jl                            # step throughput, see BENCH_* in the file
```

`test/runtests.jl` runs its test groups (`blocks-2`, `walls`, `core`, `schemes`, `blocks`, `backends-a`, `pipeline`,
`backends-b`) in parallel child processes with the same julia flags (CI can run one job per group: keep the groups
balanced, a new test file goes into a short group, and the CI caller's `test-groups` list in step); `HYPERCLOUDCORE_TEST_GROUP=<group>` runs one group in the current
process, `HYPERCLOUDCORE_TEST_JOBS=1` all of them one after the other. The suite is dominated by compilation
(every new scheme/MOOD/tableau type combination compiles the stepper anew, 10-20 s): keep new tests on type
combinations that already exist, and on small stencils (degree-5 2-D fits cost ~50 s of compilation). A testset that
costs minutes of compilation is usually inference on abstract types (a scheme or stepper built from run-time values
inside a function): `--trace-compile=file --trace-compile-timing` shows it, a function barrier fixes it.

## Layout

| Path | Contents |
|:-----|:---------|
| `src/HyperCloudCore.jl` | Module, `Space`/`State`/`Flux`/`Velocity` aliases, include order |
| `src/API.jl`, `src/Types.jl` | API contracts physics packages implement (`flux`, `max_eigenvalue`, `wave_speed`, sources, …) and abstract types |
| `src/Backend.jl` | Execution backends and `foreach_particle` (every parallel per-particle loop) |
| `src/DeviceAdapt.jl`, `src/Growable.jl`, `src/MemoryBudget.jl` | `Adapt` rules / `KernelView`, growable buffers, memory estimate and `reserve!` |
| `src/Grid/` | Shapes (signed distances), domains, particle grids, neighbour search (cell lists), BCs, volumes, adaptivity, reordering |
| `src/Interpolation/` | MLS interpolators, schemes, numerical fluxes, limiters |
| `src/TimeStepping/` | RK/IMEX time stepper, Butcher tableaus, MOOD, grid movers |
| `src/Builders/` | Config-driven builders (`build_*`) used by HyperCloud |
| `docs/src/gpu_roadmap.md` | Which passes run as kernels, data layout, what is still host-only |

## Rules for kernel code

Every parallel per-particle loop is a kernel body `body(i, args...)` launched with
`foreach_particle(body, backend, N, args)`; never write a raw `@threads`/`@batch` loop or
backend-specific code elsewhere. Kernel bodies must work on every backend:

- At most 20 arguments per kernel body (the kernel view of a longer argument tuple is not inferred and
  allocates at every launch; pack related values into a tuple).
- No allocation, no dynamic dispatch, no `Dict` access, only bits-type arguments
  (`kernel_view`/`Adapt` turns host structs into their kernel form; add an
  `adapt_structure` method in `src/DeviceAdapt.jl` for new containers).
- No scalar indexing of device arrays outside kernels (device tests run with
  `allowscalar(false)`).
- No run-time index into a fixed-size vector (`SVector`, tuple) inside the kernel arguments (a field of
  an equation, a face, a motion): on a GPU it copies **all** arguments of the kernel to local memory. Tabulate
  it (per block like `block_transport_speeds`, or as an array of the equation's kernel form, `kernel_tables`),
  select short vectors' entries with `ifelse` chains, unroll loops over axes / block components
  (`ntuple`, `_axes_fold`).
- `@inline` every closure on a kernel path (`ntuple(@inline(d -> …), Val(D))`, `@inline` first in a `do`
  block), and avoid calls the compiler keeps (`A * B * C` of static matrices is LinearAlgebra's
  `_tri_matmul`: write `(A * B) * C`): a non-inlined call that gets the equation or anything else from the
  arguments gets a pointer into them, with the same copy.
- Polyester rules (from `src/Backend.jl`): a body must not use the static parameters of
  the enclosing method (`T`, `D`, `Val(D)`, `zero(T)`), and every captured variable must
  be assigned exactly once in the enclosing function (reassigned captures get boxed and
  allocate).
- Per-particle scratch goes into `Growable`s with the `storage` array type, and must be
  registered in `src/MemoryBudget.jl` (`particle_buffers`/`slot_buffers`) so
  `memory_estimate` and `reserve!` stay correct.
- Without a GPU, check new or changed kernels with
  `set_backend!(HyperCloudCore.KA.CPU())` (PoCL). Results match the Polyester path to
  round-off, not bit for bit.
- New kernels or host-only passes: update the tables in `docs/src/gpu_roadmap.md`.

## Conventions

- Requires **Julia 1.12** (`[compat] julia = "1.12"`; CI tests 1.12 and the latest release). Julia 1.10
  support was dropped in e89da77, so 1.11/1.12 features may be used.
- Stay generic in `T` (Float32 and Float64 both work: no `Float64` literals in numerics,
  use `T(…)`/`zero(T)`/`eps(T)`), in `D` (1–3) and in `M`.
- Use the `SVector` aliases (`State{M,T}`, `Flux{D,M,T}`, …) and keep hot paths type
  stable and allocation free; check with `@allocated`/`@code_warntype` when touching them.
- Every exported function needs a docstring and a test, and must appear in the docs:
  `docs/make.jl` uses `checkdocs = :exports`, so an undocumented export fails the build.
  New pages need an entry in `pages` in `docs/make.jl`.
- Docs cross-link to HyperCloud via DocumenterInterLinks, which downloads an inventory
  from github.io (may be blocked here). For a local build point
  `HYPERCLOUD_INVENTORY` at `../HyperCloud.jl/docs/build/objects.inv` after building
  HyperCloud's docs, or report the cross-reference warnings.
- Numerics changes (schemes, weights, MOOD, tableaus) come with a convergence or
  accuracy check: state the observed order or error before and after in the PR.
- Commit subjects follow the repo style: `Area: what changed`
  (e.g. `MOOD: drop orders per particle`, `Docs: zero-sum divergence weights`).
- Every user-visible change gets a line in `CHANGELOG.md` (the full discussion, measurements) and, if a user has to
  act on it or would notice it (breaking change, changed results, stricter inputs, new API, big speed or memory
  change), a short line in `RELEASE_NOTES.md` under "Unreleased". At a release (the bump PR, on the user's request)
  that section becomes the version's heading. Keep the notes short; link to the changelog for details.

## Orchestration

State lives in files, not in any agent's memory: `.agents/state/` (tasks, decisions,
handoff) and `.agents/runs/` (worker output). Read and change it through the `agents`
MCP server (or the `agents` command), so that any model can take over at any time.

- Start a session as orchestrator with `get_briefing`; end it with `write_handoff`.
- Route work, don't do it: create tasks, `dispatch` them to the aliases in
  `.agents/config.json`, check the runs, review, mark tasks done.
- Record every decision that a later orchestrator must not undo with `add_decision`.
- Your own memory or notes system is a cache. If it disagrees with `.agents/state/`,
  the files win.

<!-- aisignoff:begin -->
## AI signoff

This repository declares AI use with [aisignoff](https://www.industrial-mathematics.org/aisignoff/).
Before you commit or open a pull request, run `aisignoff guide --role dev` and follow it.
If you are reviewing a change instead, run `aisignoff guide --role review`: a reviewer only reviews and changes nothing.
<!-- aisignoff:end -->
