# Release notes

Short notes for each release: what to check before upgrading and what is new. The [changelog](CHANGELOG.md) has the
full list with measurements and the reasoning; the physics package
[HyperCloud.jl](https://github.com/industrial-math/HyperCloud.jl) has its own notes. Before 1.0 a minor release may
break.

## Unreleased

- Changed results: block runs with an explicit block source, conservative walls (`wall_faces`) and MOOD added the
  source twice at a few wall-layer particles when MOOD lowered an order next to the wall (in HyperCloud: BGK and
  mixture block relaxation with an explicit tableau). Fixed. Results can change when a MOOD partial pass adds
  wall-layer particles outside the original flux mask and an explicit block source contributes there; other runs
  (including IMEX runs without explicit sources) are unchanged.
- A stepper built with more than one implicit source now logs a warning once (standard stepper: not asymptotic
  preserving, the stiff limit is not reached; block stepper: first order in the splitting). Results are unchanged;
  combine interacting implicit sources into one source term. Measurements in the changelog.

## 0.12.6 (2027-01-01)

- New opt-in `handback_plain_tolerance` of `wall_faces`: `:mirror_handback` can run without
  `conservative_plain_weights` on clouds whose plain pairs do not oppose (jittered clouds), with a measured
  defect (`handback_plain_defect`) and a warning above the bound instead of an error. Mass then drifts
  (2-D jittered box: ~5e-5 per unit time). The default `:strict` is unchanged.
- `:mirror_handback` walls can now be combined with open faces (`FixedDirichlet`, `OutflowBC`), e.g. a
  channel between reservoirs. Mass is conserved up to the flux through the open faces. Other mixed wall
  conditions are still rejected, with a message that names them.
- The hand-back "emission factor" error names the factor and the violated bound of `[-1, cap]`; steep
  jumps at open-face corners can fall below −1, so start such runs from a smooth state.

## 0.12.5 (2026-12-23)

- Opt-in `:mirror_handback` preserves mirror transport while conserving the integrated MLS mass
  of supported closed static single-gas runs. The policy requires streamed MUSCL2 with
  Rusanov or AlignedRusanov, and disabled MOOD.
- Hand-back requires reciprocal interior slots with finite, nonzero displacements, the complete
  stage RHS, and known MLS volumes after restart. Malformed MLS provenance is rejected before
  restoring the grid. Nonfinite emission errors identify the stage and row.
- Mirror hand-back refines conservative plain weights on jittered clouds to satisfy the
  zero-sum divergence check at roundoff scale. If the check fails in a thin channel,
  use wider support or more particle rows across the channel.
- Prescribe surface sliding by patch with `wall_velocity_field` and `RigidWallRotation`. Static conservative
  faces support prescribed temperatures, and `patch_load` includes the field in its traction.
  Rebuild conservative faces after changing a field or its equation. Steppers reject those changes
  before synchronizing moving pieces, including changes made through bulk boundary map edits. Fields
  on moving tags are rejected before synchronization and during MUSCL geometry preparation.

- Conservative wall pairs can underpredict shear and torque at sliding diffuse walls. See
  [Wall Faces](docs/src/particle_grids/wall_faces.md) for measurements and alternatives.

## 0.12.4 (2026-12-22)

- Conservative plain-weight setup uses host threads for large conjugate-gradient solves and skips
  numeric Cholesky work if the fill budget would be exceeded. On the same build and inputs, serial and
  threaded sweeps produce identical bytes across dimensions, partition counts, and backends. Comparisons
  with the previous release matched with default compiler settings. The previous release could round
  differently under `--inline=no`. The iteration count can still grow with the size of a connected 3-D cloud.
- Static weighted linear fits can precompute their geometric weights for HyperCloud’s lagged open-flow boundaries.
- Pairwise conservative wall faces with prescribed static faces work across `BlockDevices` parts. Each part must use
  the same closing tags, face settings and ordered layer and band indices.
- Construct a split state with `BlockDevices(eq, parts)`. The constructor validates the parts and allocates its
  exchange caches.
- Gather surface donors and their stress moments on the active storage for free-body loads, including split block states. The host fit and body integration retain their original ordering.
- Add `PatchLoad` and `patch_load` for force and torque on static tagged surfaces. The diagnostic reports donor counts and host-copy payload and rejects facets without ghost support for their tag. Use `prepare_patch_loads!` to include static patch scratch in a fixed memory reservation.
- Moving-boundary sweeps can keep the grid, neighbour slots and states resident on unreserved device
  grids when both forms of the weight function (host and kernel-adapted) are inferred to return the
  grid's scalar type and the volume update needs neither a remap nor redistribution.
- Static block runs with MOOD disabled can reuse ghost-fit geometry across steps, avoiding repeated
  donor searches and MLS fits.
- Split block runs require matching boundary maps on every part. Reserve again if regrouped walls
  need a new index list or if a wall switches to an operator that reduces over blocks.
- Conservative wall faces pack reverse vectors for the three wall rings. Savings depend on the share of slots
  outside those rings. Growable reservations budget every reverse slot and one row index per particle.

## 0.12.3 (2026-12-21)

- Call `check_geometry(geom, dx, R)` to screen CAD-derived domains before building a particle cloud.
  The report identifies unresolved probes and facets where triangle sampling reached its cap.
  Mesh-grid builds default to `geometry_check = :warn`, adding a host preflight to existing CAD
  setups. Set `geometry_check = :off` to skip that cost or `:strict` to stop on warnings,
  including unresolved surface or grid probes.

- Large grids on built-in shapes now use Julia threads during construction while preserving the seeded cloud.

## 0.12.2 (2026-12-20)

- Set `conservative_plain_weights = true` for streamed MUSCL with a linear divergence fit on fixed clouds to
  conserve the flux across plain interior pairs, including when MOOD lowers the reconstruction order. The
  100-step mass drift in a jittered 32² BGK cavity with MOODk and pairwise walls fell from `+2.29e-6` to
  `-1.39e-13`. Volume updates and same-cloud checkpoint restores refresh the projection. Setup raises an
  error when the constraints cannot be satisfied to round-off and can be slow above about 16³ particles in 3-D.
- Opt in to shared wall emission density on selected fixed box faces with `shared_wall_tags`. The shared closure requires MUSCL.
  In an 8 × 32 jittered Couette channel, the near-lid gas speed rose from 0.703 to 0.980 times the lid speed and
  the fitted slope from 0.707 to 1.046. Relative MLS mass change at `t = 60` went from −2.004 % to −2.905 %
  despite a balanced wall budget. The conservative plain weights option removes the plain-pair defect behind
  the drift for supported cached fits (see the option's documentation). Sharing can activate the existing emission
  clamp (8 of 22 evaluations in a two-species test, with a peak absolute mass-rate gap of 0.01754).
- New keyword `corner_curvatures` for `TriangleSurface` (a symmetric matrix per triangle corner) and `PolylineShape`
  (a number per segment end): CAD curvature on each element's own face, so flat faces next to fillets no longer get
  false curvature (on CAD test parts the 95th percentile of the curvature error fell from up to 194 % to below 4 %).
  Give it instead of `curvatures`, not with it. Meshes without it are unchanged. Packages that hash a mesh's stored
  input should add the new field.

## 0.12.1 (2026-12-19)

- Conservative walls (`WallFaces`) now hold the species mass of closed lattice vessels with stationary curved, oblique
  or polygonal walls to round-off when the wall budget covers the pair defects, receiving sums are positive, emission
  factors are unclipped, and plain interior particles keep their cached weights without MOOD order drops.
  A BGK disc went from `-1.1e-5` to `-1.6e-13` by `t = 0.5`. With plain MOOD drops, drift can grow or shrink
  relative to `main`. It shrank in the measured 32² Rusanov disc and 16² periodic channel, and grew in the 40²
  aligned disc (`+1.97e-4` → `+3.26e-4` in both precisions, rounded). Runs with such walls change slightly (densities
  by up to `8e-4` in that vessel, also on boxes, through the sorting of pairs along a tied axis); runs without them are
  bit for bit unchanged. A step of the measured BGK disc took a few percent longer.
- Mesh wall queries carry the selected projection through snapping and reflection at exposed ties.
  Mesh extrusions check exposure after lifting the projection, and coplanar subdivisions share one wall.
  Equal-distance ties across disconnected components follow input order. Baked rotations and
  translations can shift ties at the rounding scale.

## 0.12.0 (2026-12-18)

- Cylinder wall queries handle points on oblique axes and include the full mantle in their bounds.
  Cylinder and extrusion rim ghosts use the selected face normal and curvature even on small geometries.
  Cylinder endpoints and radius are checked in the requested precision.
- New 3-D primitives `Cylinder` and `Extruded` (a 2-D shape along an axis).
- Surface meshes as shapes: `TriangleSurface` (3-D) and `PolylineShape` (2-D) from plain arrays with tags per element
  from a CAD converter. Supply closed, non-intersecting boundaries, with solid components facing out and cavities
  facing in. Intake checks connectivity, component orientation, element conditioning, tags and CAD data.
  Sign ties use ray parity. Curvature at geometric creases comes from the incident patch.
  Membership very near the surface depends on floating-point rounding. See the new page "Surface Meshes".
- Shapes of your own can supply the face normal (`boundary_face_normal`), the wall curvature (`boundary_hessian`,
  which reaches `WallPoint.hessian`) and a one-call `boundary_probe`. These were internal (`_face_normal`,
  `_sdf_hessian`, `_probe`); code that extended the internal names must rename its methods.
- **Breaking:** `ParticleGrid.curvatures` (an unused state-sized array) is removed; the positional `ParticleGrid`
  constructor loses its last argument. A particle costs one state less, so the same memory limit reserves more
  particles. Wall curvatures (`pg.core.wall_curvatures`) and checkpoints are unchanged.
- **Breaking:** the field `InverseWeightFunction.alpha` is removed. Use `InverseWeightFunction{T}(range)` to retain
  the promoted precision of the deprecated constructor.
- An implicit source is solved at a stage only when `abs(a[i, i]) > sqrt(eps(T))` (was `T(1e-14)`); smaller diagonals
  are evaluated explicitly like zero ones. Built-in tableaus are unaffected; custom tableaus with tiny diagonals no
  longer lose the stage RHS to cancellation. The point stepper warns if the threshold leaves no solving stages.
  MOOD accounts for a stage's own diagonal only when that stage solves.
- Deprecated (forwarding, with a warning): `sweep_boundaries!(pg, t_old, t_new, order)` → `sweep_boundaries!(pg, t_new,
  order)`; `InverseWeightFunction(alpha, range)` → `InverseWeightFunction(range)` (`alpha` never had an effect); `:alpha`
  for `:name => :inverse` weights is ignored with a one-time warning (saved configurations keep working and keep their
  hash).

## 0.11.2 (2026-12-18)

- A kinetic wall operator can give its reduction as a sum over the blocks (`wall_partial_type`, `block_wall_partial`,
  `block_wall_finalize`). On a block state split over devices the parts then exchange one small sum per wall ghost instead
  of the ghost's whole state when the operator also opts in through the now exported `wall_apply_reads_blocks`.
  The numerical effect of regrouping the sum depends on the conditioning of the wall reduction.
- A guided slab or piston stops at the clearance from a cuboid's end walls when a side gap is smaller than
  the clearance and each closed face's unit normal has at most `8eps(T)` in summed absolute components
  outside the locked or free translation subspace it aligns with.
  Infeasible axes centre the sampled body and cancel its velocity even with ample side gaps. Core warns
  once when the shortfall exceeds `8eps(T)` times the largest of the chamber extent, sampled span, and clearance.
  The test uses facet centroids, including overhangs, so refine the sampling for under-resolved shapes.
  Rods in a neck and inclined composites retain the nearest-wall scan and its potential to miss an end wall.
  Rotation remains unrestricted.
- Moving boundary pieces and free bodies now run on a block state split over devices (`BlockDevices`). Every part sweeps
  its own copy of the cloud on the host. The step compares particle counts and checksums of the particle and wall
  geometry after each sweep. Use matching shapes and motions across the parts. Conservative wall faces remain
  unavailable on a split state.
- Central and WENO warn when a run requests conservative walls. Use MUSCL with a wall-face flux for wall closure.
- Conservative wall pairs stay open when the emission density overflows.

## 0.11.1 (2026-12-17)

- Moving-boundary sweeps reconstruct the state of a newly inserted point with zero quadrature volume instead of dividing by zero. Under-resolved gaps still require care.
- Kinetic wall reductions now share the ghost work across devices. A wall apply hook that opts out of the
  full gather receives its own mirrored block as `U` and `nothing` as `Y`.
- The block stepper saves memory on 2-D kinetic runs with MUSCL order 1 or 2 and few velocity components (measured:
  the 256-component wave and lid cavity; larger states keep the former width). Median steps were as fast
  or faster at the narrower width in the measured wave and lid cavity. Set `blocks_per_launch = 32`
  (`:PDE_blocks_per_launch => 32` in HyperCloud) for the previous width with eight components per block.
- Block ghost fits use smaller weight buffers. Static wall runs can fit more particles under the same byte limit.
  Reserve again before stepping with a boundary operator that needs more fit scratch.
- Custom tableaus for implicit block sources now need at least one stage with `abs(a[i, i]) > T(1e-14)`.

## 0.11.0 (2026-12-14)

**Check before upgrading**

- **Free bodies:** the load is now the traction of the wall ghosts' states instead of a fit of the gas, so every
  free-body run changes (a body in a drifting gas now receives about 90 % of the momentum the gas loses; it was
  31–83 %). The clearance against a prescribed moving piece uses the piece's pose at the end of the step. (#94)
- **MOODu3:** the stage tolerance follows the stage's explicit abscissa for RK4, ARS222, ARS233, PRSSP3 and SSP2332
  stages; the final combination is unchanged.
- **Stricter inputs:** a static obstacle that cuts a periodic seam without its image, a misspelled limiter mode,
  grid mover or mover option, and grid movers other than the four built-in ones in the block pipeline now raise an
  error (wrap a state-independent `f(x, t)` in `PrescribedMover`). A legacy `Grid_*` domain key warns.
- **Round-off:** Venkatakrishnan limiting, the upwind flux loop and the ghost fits change at round-off (a few ulp).
  Barth–Jespersen limiting and the Euler runs are unchanged bit for bit.
- **Memory reservations:** `reserve!` and `set_memory_limit!` are now exact, so the particle count a byte limit
  admits changes.

**New**

- `can_skip_stage_rhs`: opt-in trait for skipping stage evaluations a tableau never reads. Schemes and fluxes
  outside Core run in full unless they opt in. (#99)
- `memory_estimate` also returns `allocated`; `MirrorBC` operators can have a kernel form (`kernel_tables`).

**Faster and smaller (kinetic block pipeline)**

- Unread stage evaluations are skipped; flux loops, ghost fits and MOOD re-forming are faster. (#99)
- Stage arrays share buffers by lifetime and a static run without adaptivity allocates exactly: ARS222 holds 4 stage
  buffers instead of 10 arrays, and a 3-D cube with 16³ velocities needs 6.0 instead of 15.6 state arrays per
  particle. (#100)
- Several devices: ghost rows are copied device to device and synchronised once per phase; two B200 run the 2-D
  orifice 1.07–1.46 times as fast as one. (#95, #96)

**Fixed**

- A stepper reused on another grid used the old grid's cached weights.
- MOOD checks the particles next to conservative walls again.
- Neighbour lists on lattices with R an exact multiple of the spacing include every pair at distance R.
- Ghosts at box corners get the same face tag in Float32 and Float64.
- A zero-length step no longer gives NaN with stiff sources.
- Adaptive runs and checkpoints with a reservation no longer throw `CapacityError`; custom wall callbacks see the
  same ghost indices on whole and split states; a donorless ghost no longer reads stale scratch. (#90, #99, #100)

## 0.10.1 (2026-12-08)

- New: `kernel_tables` (equation tables as arrays on the stepper's storage) and `kernel_ir_findings` (host-side check
  of the GPU kernel rules).
- Conservative walls on GPUs use small dedicated kernels: a He–Ar lid cavity on a V100 costs 1.32 times the ordinary
  walls per step instead of 2.4. Results change at round-off (at most 5e-14).

## 0.10.0 (2026-12-08)

A breaking release that simplifies the API contracts; the migration table is in the
[changelog](CHANGELOG.md#0100---2026-12-08).

- `velocity` becomes the scalar `wave_speed`; `has_entropy` splits into `has_specific_entropy` and
  `has_entropy_density`; `max_eigenvalue(eq, U, d, shift)` is the one wave-speed bound.
- Block equations give moments per block (`block_moments`) instead of additive reductions; `block_data` and the
  four-argument `block_flux` give way to `transport_speeds`; the wall-face hooks are reduced to `wall_emission` and
  `wall_local_face`.
- `ts.inner`, `GeneralIMEXTimeStepper`, `reset_orders_per_stage` and the separate-state step call are removed;
  `nc_jump` and `pre_solve_update!` are gone.
- The standard and block pipelines share one step driver; first-run compilation is about 150 s shorter.
