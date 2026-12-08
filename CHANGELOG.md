# Changelog

All notable changes to HyperCloudCore.jl are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package uses
[semantic versioning](https://semver.org/); before 1.0, a minor release may break. Numbers in parentheses are pull
requests on GitHub (`industrial-math/HyperCloudCore.jl`); releases before the move to GitHub (early November 2026)
were developed on a private Forgejo server and carry no numbers. The physics and the configuration pipeline that
use this package live in [HyperCloud.jl](https://github.com/industrial-math/HyperCloud.jl), which has its own
changelog.

## [Unreleased]

See the open pull requests; filled in at release.

## [0.9.17] - 2026-12-06

### Added

- Wall faces on moving walls: the conservative walls of 0.9.16 also work on `Moving` pieces and free bodies (pairs
  closed in the frame of the wall), and for walls whose emission depends on the gas. (#57)

## [0.9.16] - 2026-12-05

### Added

- Wall faces (`WallFaces`, `wall_faces`, `closes_wall_pairs`, `wall_pair_state`, …): an opt-in treatment of the
  pairs between interior particles and wall ghosts that makes a closed vessel keep its content, in the standard and
  the block stepper. A physics package switches it on per boundary condition; nothing changes without one. (#53)
- `MOODk(d; relative_wall)` (key `:relative_wall`, off by default): a share for rough components at walls. (#55)

### Changed

- `MOODk` counts every implicit term of a candidate, also those of earlier IMEX stages: changes `MOODk` runs with
  IMEX tableaus. (#55)

### Fixed

- The remap of particle events no longer compiles anew for each number of state arrays: free bodies on the block
  pipeline with hundreds of blocks hung or ran out of memory at the first remap. (#54)

## [0.9.15] - 2026-12-05

### Added

- Free rigid bodies: moving pieces whose motion is integrated from the fluid's load (`free_body`, `RigidBody`,
  `advance_bodies!`, `body_state`, `body_history`, contact through `PointRepulsion`), saved in checkpoints. Physics
  packages supply the load through the new contracts `stress_moments`, `block_stress_moments` and `wall_traction`.
  (#49)

## [0.9.14] - 2026-12-02

### Added

- MOOD criteria from the literature, for comparisons in the same scheme: `MOODNAD`, `MOODsmin`, `MOODsprod`, and
  the wrappers `BeforeImplicit`, `ShockOnly` and `OnComponents`, with builder keys (`:NAD`, `:SMIN`, `:SPROD`,
  `:before_implicit`, `:shock_only`, `:components`, …) and a docs page with the setup of each paper. New contracts
  `specific_entropy`, `entropy_density` and `shock_sensor`. (#47)

## [0.9.13] - 2026-12-02

### Added

- `MOODk` (`:K`), a MOOD criterion for kinetic models that does not call the smooth variation of the distribution
  a jump. (#46)
- MOOD diagnostics (`MOOD(...; diagnostics = true)`, key `:diagnostics`): a `MOODDiagnostics` record of which test
  rejected which candidate, in which component and by how much. Off by default. (#45)

### Changed

- Links point to the renamed GitHub organisation `industrial-math` and the custom docs domain. (#44)

## [0.9.12] - 2026-11-30

### Added

- `MOODu3` (`:U3`), a criterion that keeps smooth flow of a system at full order (Gresho vortex, Kelvin–Helmholtz)
  and stays strict at jumps, with the contracts `nonadvective_rate` and `state_scale`. (#43)

## [0.9.11] - 2026-11-26

### Changed

- Faster particle management: neighbour lists repaired between rounds instead of searched anew (#39); on device
  grids a call costs 0.8–3.9 time steps instead of 5–35 (#40); remaps run in chunks on the host threads (#41).
  Results are unchanged.

## [0.9.10] - 2026-11-25

### Added

- `ParticleAdaptivity(...; max_rounds)` (default 8; 1 is the old behaviour), `is_wall`, `keeps_own_volumes`. (#37)

### Changed

- The insertion thresholds of the particle management (`max_gap`, `clearance`) default to values per dimension:
  changes 3-D runs with adaptivity. (#38)

### Fixed

- Particle management at small stencil radii and open boundaries ("Remap produced no volume" on 2-D Riemann
  problems, Sedov, implosion): several rounds of events per call, particles that left the region, gaps at inflow
  boundaries, the remap's volume clamp. (#37)

## [0.9.9] - 2026-11-22

### Changed

- MOOD checks IMEX stage candidates against the state of the step start (tableaus without substep checks, e.g.
  ARS(2,3,3), whose stage times are not increasing): fewer spurious drops, so particle management works with
  ARS233 again (numerics change). (#34)

### Fixed

- Lagrangian blow-ups and the loss of accuracy of 0.9.8 with small stencils: the content form keeps the scheme's
  own volumes instead of remapping onto re-estimated ones. (#35)
- A NaN position no longer crashes the cell-list binning; the run stops with the blow-up warning. (#34)

## [0.9.8] - 2026-11-20

### Changed

- GPU runtime of the block pipeline: walls over ghost lists, kernels without local memory, split passes; the
  He–Ar orifice runs about 40 % faster on a V100, the standard stepper about 9 %. (#32, #33)

## [0.9.7] - 2026-11-19

### Added

- Checkpoints for exact restarts: `checkpoint_state` and `restore_checkpoint!` (single, block and multi-device
  states, bit for bit). (#29)

## [0.9.6] - 2026-11-19

### Added

- `uses_wall_state(op)`: a wall operator of `MirrorBC` can take the fit's value at the wall point instead of the
  mirror point (used by HyperCloud's diffuse wall). (#28)

## [0.9.5] - 2026-11-19

### Added

- `foreach_block`: one launch per pass over all (particle, block) pairs instead of one per block. (#25)
- `BlockDevices` and `BlockPart`: a block state split over the GPUs of one node, with additive partial reductions
  (`*_partial_type`, `block_*_partial`, `finalize_*`). (#26)

### Fixed

- Interaction buffer too small after a mid-step neighbour search on moving block grids (out-of-bounds writes), and
  further fixes for shared grids and concurrent devices. (#27)

## [0.9.4] - 2026-11-18

### Added

- The block pipeline gains MOOD (`block_admissible`), moving grids (`block_fluid_velocity`), kinetic walls
  (`block_wall_reduce`, `block_wall_apply`), adaptivity, reordering (`reorder!`) and moving pieces, `MOODu2` and
  device storage. (#20–#23)

### Fixed

- Block runs on CUDA devices failed at the first source reduction (host parameter arrays); moving pieces and
  adaptivity with blocks were refused on device grids. (#24)

## [0.9.3] - 2026-11-17

### Added

- Block pipeline for block-diagonal systems with many components (discrete-velocity models): `BlockState`,
  `BlockTimeStepper`, `block_flux`, `block_max_eigenvalue`, and block sources in two passes (`AbstractBlockSource`,
  `BlockSourceTerm`, `block_reduce`, `block_source`, `block_implicit_solve`). (#18, #19)

### Changed

- The step advances any state array (`(ts)(eq, pg, t, dt, U)`), and `apply_boundary_conditions!` takes a reference
  state; conditions with the old signature still work. (#18)

## [0.9.2] - 2026-11-17

### Changed

- Lagrangian frames integrate the content `V U` with the scheme's volume rate (content form): exact mass on
  periodic Lagrangian clouds (Woodward–Colella blast +78 % before). A warning reports degenerate clouds. (#17)

## [0.9.1] - 2026-11-17

### Added

- `LagrangianFrame`: Lagrangian movers with MUSCL use a conservative frame and pair-antisymmetric dissipation,
  which removes the mass gain at shocks on Lagrangian particles. (#16)

## [0.9.0] - 2026-11-16

### Breaking

- Ghost particles carry no volume: the interior volumes sum to the region's volume and `total_mass` is the content
  of the region (before, the ghosts took up to 30–40 % of it on coarse 2-D boxes). (#11)
- Boundary particles take part in the gradient gather, so wall rows are no longer first order; results near walls
  change. (#11)

### Added

- Domains from signed-distance shapes: `Cuboid`, `Ball`, `HalfSpace`, unions, intersections, `complement`,
  `Translated`, `Rotated`, `Tagged`; builder `:domain => :shape`; `wall_geometry`, `signed_distance`,
  `boundary_normal`, `shape_volume`. (#11)
- Fit-based boundary conditions `ExtrapolationBC(degree)` and `MirrorBC(op; degree, bounded)` with wall operators
  that receive a `WallPoint` (normal, distance, velocity, acceleration, spin, curvature). (#11)
- Moving boundaries: rigid pieces (`Moving`, `RigidMotion`, `translating`, `rotating`) with placed ghosts and a
  conservative sweep of the covered and uncovered region (`place_ghosts!`, `sweep_boundaries!`). (#11)

### Fixed

- Fits on NVIDIA GPUs in Float64 were only single-precision accurate (fast square root in the Cholesky
  factorisation). (#11)
- Corner ghosts are reflected in their own face: a uniform flow along slip walls is now exact. (#11)

## [0.8.0] - 2026-11-06

### Breaking

- 1-D and 3-D boxes tag every face (1-D: 1 left, 2 right; 3-D: 1–6); a `bc_map` with only tag 1 now covers the
  lower wall only, and the grid warns about uncovered tags. 2-D ghosts are tagged by the face they lie outside of.
  (#3)
- `IMEX_ARS222_Tableau` is the published three-stage ARS(2,2,2) and `IMEX_PRSSP3_Tableau` is Pareschi–Russo
  SSP3(3,3,2): both were first order on coupled problems before. (#2)
- Implicit sources with an explicit tableau are applied explicitly instead of silently dropped. (#2)

### Added

- `MOODPAD` (`:PAD`): MOOD through the admissibility check alone.
- `mood_inadmissible(ts)` and a warning when a first-order candidate is still inadmissible; a warning when no
  particle limits the time step; `interior_mass`. (#3)

### Changed

- The CFL estimate uses pair speeds `max(λ_i, λ_j)` including boundary particles (fast inflow states limited the
  first steps too late) and the cached divergence weights instead of a Cholesky per particle.
- Limiters, WENO and `UpwindFlux` use thresholds relative to the local data (tiny fields were left unlimited); a
  starved MUSCL particle drops to the highest order its neighbours support instead of order 1. (#3)

### Fixed

- Lattice points on a non-periodic wall were lost to round-off on many spacings (asymmetric clouds); ghosts at the
  seam of a periodic axis got uncovered tags; Venkatakrishnan overflow for large ratios; adaptivity events next to
  walls moved content across the wall; `KABackend` respects the kernel's work-group limit. (#2, #3)

## [0.7.9] - 2026-10-29

### Added

- `moment_correction` for first-order MUSCL: corrects the first moment of the dissipation, so waves on jittered
  clouds no longer lag. Off by default.

## [0.7.8] - 2026-10-28

### Fixed

- `AlignedRusanovFlux` took its signs from the cached full-degree weights also for particles fitted with another
  degree: anti-dissipative slots (1-D, R = 2.5, MLS order 3 blew up).

## [0.7.7] - 2026-10-28

### Changed

- MOOD checks the Euler substeps of SSP tableaus, so the result is admissible for any SSP method (key
  `:mood_substeps`, `ssp_coefficient`); the aligned orientation also covers first-order schemes.

## [0.7.6] - 2026-10-28

### Changed

- `MOODu2` keeps smooth flows at full order: plateau test, only DMP-violating components curvature-tested, ratio
  test among the nearest neighbours (keys `:plateau`, `:curvature_ratio`).

## [0.7.5] - 2026-10-27

### Fixed

- Mass conservation of the particle management: the stepper's volume estimator is used, events are spaced so that
  their remaps do not overlap, and volumes are re-estimated with a bounded repair; `:max_events` is read.

## [0.7.4] - 2026-10-27

### Added

- `streamed = true` for MUSCL: per-slot divergence weights instead of the flux buffer (up to 10× less memory with
  many components, faster steps).

### Changed

- The divergence uses only the derivative rows of the fit (12 % faster at 16 components); a diagonal implicit stage
  no longer evaluates its source twice.

## [0.7.3] - 2026-10-26

### Added

- `RK4_SSP_Tableau`, the SSPRK(5,4) of Spiteri and Ruuth (`:RK4SSP`).

## [0.7.2] - 2026-10-26

### Added

- `AlignedRusanovFlux` (`:AlignedRusanov`): a monotone fallback for MOOD-dropped particles with a uniform
  divergence degree, which removes the mass loss of mixed-degree pairs.
- A (host-only, unexported) `conservation_defect` diagnostic of the pair antisymmetry.

## [0.7.1] - 2026-10-25

### Changed

- MLS moment matrices are regularised only when the plain factorisation fails (with `sqrt(eps(T))`): exact fits on
  healthy stencils in both precisions.

## [0.7.0] - 2026-10-21

### Breaking

- Requires Julia 1.12 (Julia 1.10 support dropped).

## [0.6.3] - 2026-10-21

### Fixed

- Allocations in kernels and limiters (`MVector` scratch replaced).

## [0.6.2] - 2026-10-18

### Changed

- Divergence fits use zero-sum weights (mass drift on jittered clouds 2–19× smaller) and one degree more for odd
  orders (MUSCL3 is third order, was second); MLS regularisation scales with the precision.

### Fixed

- Jittered points across the seam of a periodic axis became frozen boundary particles (about 4 % of a jittered
  periodic 2-D grid).

## [0.6.1] - 2026-10-17

### Added

- `is_admissible`: physical admissibility detection in MOOD (default: finite states; equations add e.g. positive
  pressure).

### Fixed

- WENO, Tiwari upwind and the sinusoidal mover compile as GPU kernels.

## [0.6.0] - 2026-10-16

### Breaking

- `set_threads!`, `get_use_threads` and `@smart_parallel` are removed: parallel loops go through execution backends
  (`set_backend!`, `PolyesterBackend`, `ThreadsBackend`, `KABackend`, `foreach_particle`).
- Interpolator API: schemes read neighbour states from the stage vector (`neighbour_states`,
  `neighbour_differences`).

### Added

- GPU support through KernelAbstractions: device-resident grids, steppers and schemes, neighbour search, boundary
  conditions, MOOD and adaptivity on the device.
- Memory budget: `memory_estimate`, `reserve!`, `CapacityError`, growable buffers.

### Fixed

- Per-particle allocations of the Polyester loops with a single Julia thread.

## [0.5.3] - 2026-10-15

### Changed

- Threaded loops scale (one Polyester thread per core); cached inverse MLS moment matrices for a frozen geometry.

## [0.5.2] - 2026-10-14

### Fixed

- Ghost layers with mixed periodicity, duplicate neighbours on small periodic axes, first-order MUSCL not advancing
  the solution; 1-D limiters are rejected in more dimensions.

## [0.5.1] - 2026-10-13

### Changed

- The domain builder passes general domains through.

## [0.5.0] - 2026-10-13

### Breaking

- The `Builders` submodule is flattened: the `build_*` functions live in `HyperCloudCore` itself.

## [0.4.0] - 2026-10-13

### Added

- Config-driven builders for everything that is not physics (`build_particle_grid`, `build_scheme`,
  `build_timestepper`, `build_mood`, `build_adaptivity`, …), moved here from the physics package.

## [0.3.1] - 2026-10-13

### Added

- Particle merging and gap filling for moving grids.

## [0.3.0] - 2026-10-12

Tagged later, on 2026-10-13, at the commit of 0.5.1; the date is that of the version commit.

### Added

- Grid movers.

### Fixed

- MOOD.

## [0.2.0] - 2026-10-03

Tagged later, on 2026-10-13, at the commit of 0.5.1; the date is that of the version commit.

### Changed

- Renamed from Meshfree4HypEq to HyperCloudCore, with the physics moved out to HyperCloud.jl. MOOD is coupled to
  the time stepper (all interpolators); unified scheme and MLS orders and interpolator constructors.

## [0.1.0] - 2026-09-15

Tagged later, on 2026-10-13, at the commit of 0.5.1; the date is that of the version commit.

- First version, as Meshfree4HypEq: particle grids with cell-list neighbour search, MLS operators,
  Upwind/MUSCL/WENO schemes with limiters, MOOD, explicit RK and IMEX time stepping.

[Unreleased]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.17...HEAD
[0.9.17]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.16...v0.9.17
[0.9.16]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.15...v0.9.16
[0.9.15]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.14...v0.9.15
[0.9.14]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.13...v0.9.14
[0.9.13]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.12...v0.9.13
[0.9.12]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.11...v0.9.12
[0.9.11]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.10...v0.9.11
[0.9.10]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.9...v0.9.10
[0.9.9]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.8...v0.9.9
[0.9.8]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.7...v0.9.8
[0.9.7]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.6...v0.9.7
[0.9.6]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.5...v0.9.6
[0.9.5]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.4...v0.9.5
[0.9.4]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.3...v0.9.4
[0.9.3]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.2...v0.9.3
[0.9.2]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.1...v0.9.2
[0.9.1]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.9...v0.8.0
[0.7.9]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.8...v0.7.9
[0.7.8]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.7...v0.7.8
[0.7.7]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.6...v0.7.7
[0.7.6]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.5...v0.7.6
[0.7.5]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.4...v0.7.5
[0.7.4]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.3...v0.7.4
[0.7.3]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.2...v0.7.3
[0.7.2]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.1...v0.7.2
[0.7.1]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.5.3...v0.6.0
[0.5.3]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/industrial-math/HyperCloudCore.jl/releases/tag/v0.3.1
[0.3.0]: https://github.com/industrial-math/HyperCloudCore.jl/releases/tag/v0.3.0
[0.2.0]: https://github.com/industrial-math/HyperCloudCore.jl/releases/tag/v0.2.0
[0.1.0]: https://github.com/industrial-math/HyperCloudCore.jl/releases/tag/v0.1.0
