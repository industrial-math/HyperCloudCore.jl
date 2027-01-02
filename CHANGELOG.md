# Changelog

All notable changes to HyperCloudCore.jl are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package uses
[semantic versioning](https://semver.org/); before 1.0, a minor release may break. Numbers in parentheses are pull
requests on GitHub (`industrial-math/HyperCloudCore.jl`); releases before the move to GitHub (early November 2026)
were developed on a private Forgejo server and carry no numbers. The physics and the configuration pipeline that
use this package live in [HyperCloud.jl](https://github.com/industrial-math/HyperCloud.jl), which has its own
changelog.

## [Unreleased]

- Block pipeline: a MOOD re-form (partial pass) with conservative wall faces (`wall_faces`) no longer adds the explicit
  block sources (`BlockSourceTerm` of an `AbstractExplicitBlockSource`) a second time to the layer particles that the
  wall factors add to MOOD's dirty mask during the flux pass. Their right-hand side is not recomputed there (only the
  change of the emission is applied), so it already held the sources of the earlier pass; `_parts_rhs!` now adds the
  sources on the mask as it was before the flux pass (a copy in MOOD's `work.scratch`, no new buffer), and the added
  particles are still re-checked by MOOD. The partial pass now equals the full pass to round-off on every interior
  particle (one part and split `BlockDevices`, Polyester and KernelAbstractions CPU); before, the layer particles of
  the order-drop fixture of `test/unit_wallfaces.jl` with `ExplicitMeanRelaxation(0.2)` were off by exactly one source
  (0.119, 0.083, 0.075). **Results can change** when a MOOD partial pass adds wall-layer particles outside the original
  flux mask and an explicit block source contributes there (block runs with conservative walls and MOOD; in
  HyperCloud: BGK and mixture block relaxation with an explicit tableau); on a 1-D jump next to a closed wall
  (MOODu1, τ = 0.05, t = 0.3) the states moved by 3e-8 (RK1) and 6e-10 (RK3). Runs without an explicit block source,
  without conservative walls, without MOOD, IMEX runs without explicit sources, the standard pipeline and
  `:mirror_handback` (which refuses MOOD) are bit for bit unchanged.
- Several implicit sources: the consequences are documented (time stepper and block state pages, docstrings of
  `GeneralRKTimeStepper` / `BlockTimeStepper`) and building a stepper with more than one implicit source now warns
  once per pipeline: the standard stepper is "not asymptotic preserving" (it evaluates `S_I(Y_k)` of all sources at
  the stage state; two relaxations with `τ = (1e-6, 2e-6)` stay 0.27 off equilibrium at `Δt = 0.02`, 0.11 at
  `Δt = 0.0025`, where the one combined source `τ₁τ₂/(τ₁+τ₂)` gives 9e-7; with `τ = (0.5, 1.0)` it keeps second order),
  the block stepper is "first order in the splitting" (sum of the sources' increments: the stiff limit is kept, 5e-10
  off equilibrium, but in the non-stiff regime the error against the combined source is 3.2e-4 → 3.9e-5 for
  `Δt = 0.02 → 0.0025`, ratio 2.0). Measured on a 1-D transport of 8 velocities with ARS222 at `t = 0.2`
  (hyperclouddev-T220, from the T6 triage item 5). Advice: combine interacting implicit sources into one source term.
  No result changes (a two-source block and standard run is bit-identical with the warning disabled); HyperCloud
  builds one implicit source per run and is not affected.

## 0.12.6 (2027-01-01)

- `wall_faces` takes `handback_plain_tolerance` (default `:strict`, today's behaviour: hand-back refuses plain
  pairs whose volume-weighted divergence coefficients do not oppose, with the same error). A nonnegative real
  bound runs hand-back without the plain-weight projection: setup measures the relative plain-pair defect
  `Σ |V_p c_pq + V_q c_qp| / Σ ½(|V_p c_pq| + |V_q c_qp|)` over the unordered plain pairs (the normalisation of
  `conservation_defect`, restricted to the pairs outside the wall rings; both sums accumulated in at least
  Float64, the ratio rounded once), stores it in the closure's host setup and warns once when it exceeds the bound
  (`rel > tol`, equality does not warn) and some pair fails the strict test; the unbooked mass rate is
  `-2 Σ [a⋅m(F*_pq) + b⋅m(F*_qp)]` over the directed plain slots. The option value is always validated, also
  without hand-back tags. The new exported `handback_plain_defect(w)` (or of the scheme) returns
  `(; rel, max, pairs, defective, tolerance)`. Host set-up code only, no kernel change. Measured on the closed 2-D BGK
  lid box of hyperclouddev-T213 (25 % jitter, no projection): rel 0.137 / 0.152 / 0.152 and relative mass drift
  −1.9e-5 / +6.2e-5 / −5.3e-5 per unit time at 16² / 32² / 64² (bit for bit the drift of T213's session patch);
  lattice clouds whose pairs pass the strict test keep a round-off defect and unchanged results. In 3-D the
  lattice box is unchanged (rel 6.7e-16, drift 2e-13 per unit time at 16³, BGK Nv = 6³); a jittered 16³ box
  (25 %) has rel 0.140 like the 2-D clouds and drifts (BGK lid box −4.0e-6 per unit time over t ≤ 0.05 while the
  flow starts from rest; the Core test fixture's pulse −7.8e-5 / +8.5e-6 per unit time at 16³ / 24³), so the
  relaxed mode is a degraded mode on jittered clouds in 3-D as in 2-D. Projection cost for comparison (fixture
  cavities, 3 threads): 0.4 / 0.9 s on 32³ / 48³ lattices, 1.2 / 8.0 / 35.6 / 311 s for 9 261 / 24 389 / 50 653 /
  148 877 plain rows on jittered 32³ / 40³ / 48³ / 64³ clouds (growing faster than linearly).
- `:mirror_handback` accepts open faces next to its walls: active tags with `FixedDirichlet` or `OutflowBC`
  are excluded from the hand-back tags and returned as `open_tags` in the hand-back setup, and the emission
  kernel skips their ghosts (it searches the short array of the sorted active open tags, so no memory grows
  with the largest tag id; every other ghost without a closing tag still fails with "missing wall tag").
  Their ghost slots stay ordinary boundary fluxes, outside the ledger, so the total transport mass rate
  equals the signed mass flux through the open ghost slots to round-off (a global balance; an individual
  wall has no separate zero-flux guarantee). Checked on a jittered open box for both stages of every step
  against the flux rebuilt from the re-gathered stage gradients, for the stage rates and their RK2-weighted
  sum; block states match the standard state componentwise; Polyester and KernelAbstractions CPU. The exact free-molecular Couette field keeps zero
  half-domain mass and momentum residuals with Dirichlet faces present (hyperclouddev-T212 §1b). Pairwise,
  mirror-only and gas-temperature walls and tags without a condition stay refused next to hand-back walls:
  the message names the condition found and the accepted ones. The plain-pair error names HyperCloud's run
  key `:Scheme_conservative_plain_weights`.
- The hand-back "emission factor would clip" error now gives the factor μ, the allowed interval
  `[-1, cap]` and the bound it violates. A steep jump next to the walls can violate either bound: in a
  channel between reservoirs a density jump of 1 against 0.5 at the inlet face gave μ ≈ −1.31 to −1.39
  next to the inlet corners, below the lower bound, so raising `cap` does not help there; start from a
  smooth state. Hand-back still never clips the factor.

## 0.12.5 (2026-12-23)

- Add the opt-in `:mirror_handback` wall policy for static single-gas diffuse transport with streamed
  MUSCL2 and either Rusanov or AlignedRusanov. It retains reconstructed mirror transport, books raw wall-slot mass, and
  returns the stage defect through each receiving ghost's physical entering velocities. The
  standard and block pipelines validate stage capacity and factor limits before emission.
- Reject unsupported hand-back launches before changing stage data. Validate reciprocal stencil slots
  and finite emission updates, persist MLS volume provenance, and retain legacy BC hook selection
  and pairwise stage allocation.
- Require finite, nonzero interior displacements for hand-back. Reject malformed MLS volume
  provenance before copying a checkpoint, and check live BCs and prepared geometry before a
  direct block flux launch writes stage data. Preserve split-step allocations with abstract part vectors.
- Refine plain-pair projection for mirror hand-back on jittered clouds. Check the stored
  divergence row sums against a componentwise roundoff bound based on the stencil length.
  A failed check reports the row's slot count and each axis's residual relative to its limit.
- Add `RigidWallRotation` and `wall_velocity_field` for static tagged walls. Fixed-temperature conservative
  faces cache projected emission parameters and half fluxes per ghost. Patch loads include projected sliding
  velocity at quadrature points. Wall faces reject changes to the attached field or equation until
  the flux is rebuilt. Steppers reject incompatible changes before synchronizing moving pieces.
  Failed emission refreshes invalidate the cache, and split mirror validation selects the first
  part's device on a miss. Live boundary checks detect bulk map edits, and mutable custom conditions
  are revalidated on each use. Exact sizing invalidates any trimmed field cache before it can be reused
  on another grid. Warm block stages reuse field validation without dispatching the sampling launch.
  Split block parts keep separate field caches with full emission half fluxes. Each part's memory budget includes
  its field cache and the added kernel tables.

### Documentation

- Document the sliding-wall limitation of conservative wall pairs. In a free-molecular periodic channel
  the pair closure gave 16.7 % less shear than the discrete reference. In the annulus it gave about
  18 % less torque and unbalanced inner and outer loads. The Wall Faces page in the documentation
  describes the orientation dependence and the mirror-only and shared planar alternatives.

## 0.12.4 (2026-12-22)

### Changed

- Conservative plain-weight setup checks Cholesky fill before forming numeric factors. Large components
  using the conjugate-gradient fallback split the normal-operator sweep over host threads and preserve
  the order of additions within each row. Serial and threaded sweeps share the compiled edge correction
  and produce identical bytes for the same inputs and build, in every supported dimension and for any
  partition count and backend. Comparisons with the previous release matched byte for byte with default
  compiler settings. The previous release could round differently under `--inline=no`.
- Gather surface donors and their stress moments on the active storage for free-body loads, including split block states. The host fit and body integration retain their original ordering.
  In the 72×72 diffuse BGK disc and static cylinder controls on KA CPU, the load
  downloads fell by over 94% and forces and torques matched the full-cloud fit bit for bit.
- The body-load fitting code can precompute weighted linear rows for repeated queries on a static cloud.
### Added

- Split block steppers support pairwise conservative wall faces with prescribed static faces. They exchange compact layer half fluxes and per-species band residuals in part order and share a single emission correction.
- Gather surface donors and their stress moments on the active storage for free-body loads, including split block states. The host fit and body integration retain their original ordering.
  In the 72×72 diffuse BGK disc and static cylinder controls on KA CPU, the load
  downloads fell by over 94% and forces and torques matched the full-cloud fit bit for bit.
- Add `PatchLoad` and `patch_load` for force and torque on static tagged surfaces. The diagnostic reports donor counts and host-copy payload and rejects facets without ghost support for their tag. Use `prepare_patch_loads!` to include static patch scratch in a fixed memory reservation.

### Fixed

- The block mass-table check uses the local emission sample when the first conservative wall tag needs a local face.
- `BlockDevices` validates closing tags and prescribed wall face settings at construction and owns its exchange
  caches. The first exchange after each list build rejects mismatched ordered layer or band particle indices.

### Changed

- Moving-boundary sweeps on device grids use compact swept-box queries and update volumes on the device when
  no topology change or volume redistribution is needed. The queries use cell lists and keep arbitrary shape
  evaluation on the host. Eventful sweeps still use the host remap, with lazy copies of the block states.
  Weights whose inferred results differ from the grid's scalar type on the host or after kernel adaptation
  use the host sweep to preserve depletion decisions. Reserved grids also use
  the host sweep because the temporary query and donor-map arrays are outside the memory reservation.
  For a translating disc (32² box, displacement `dx/16`, eight scalar blocks, KA CPU with counted transfers),
  median event-free sweep payload dropped from 1.67 MB to 11.7 KB. Median payload with remaps rose from
  1.973 MB to 1.978 MB. The cloud and states matched the original bit for bit over the measured run.
- The block stepper reuses ghost-fit geometry across stages and time steps on exact-size static runs
  with MOOD disabled, the stepper's own equation, built-in schemes and weight functions, and
  `FixedDirichlet`, `OutflowBC`, `ExtrapolationBC` or `MirrorBC` boundaries. Each fitted group retains its
  donor stencil weights. The memory budget sums the retained target and wall-point rows independently.
  Neighbour searches, geometry changes, reservations and checkpoint restores invalidate the fits.
  Wall states and operators still run at each stage. On the CAD
  vessel and channel cases, the KA CPU backend went from four geometry launches per step to one on the
  first step and zero thereafter, with bit-identical checkpoints.
- Each `BlockDevices` step checks that all parts use the same boundary conditions. A fixed
  reservation raises `CapacityError` when changed conditions need a newly grouped wall list.
  Switching a per-block wall operator to one that reduces over blocks can allocate a parameter
  buffer for the existing tag. Reserve again before stepping after that change.
- Conservative wall faces store reverse vectors only for the layer, band and outer ring, in the same slot order and
  precision. The live memory estimate and exact-sized static reservations price those rows. Growable reservations
  allow every neighbour slot to enter the wall cache after a geometry change. On a slot-major Float64 BGK vessel
  with 237,908 particles and 82 slots per particle, the registered live payload fell from 24,052 to 22,442 bytes
  per particle on the KernelAbstractions CPU backend. The final fields matched bit for bit after five steps.
  Host estimates work with a device backend selected. The default `allocated` estimate includes any retained
  reverse slots from a reservation after a geometry change or when the cache uses only part of its capacity.

### Added

- Add `PatchLoad` and `patch_load` for force and torque on static tagged surfaces. The diagnostic reports donor counts and host-copy payload and rejects facets without ghost support for their tag. Use `prepare_patch_loads!` to include static patch scratch in a fixed memory reservation.

## 0.12.3 (2026-12-21)

### Added

- `check_geometry(geom, dx, R)` screens exposed mesh and box boundaries for thin solids, fluid gaps, small patches,
  smooth curvature and coarse tessellation before building a cloud. The silent report includes final tags, coverage
  and representative world coordinates. Width thresholds follow the measured rib and slot cases documented in
  Geometry Preflight. Probe tolerances follow the facet normal, and coverage reports unresolved probes and
  capped triangle sampling. Shorten probes that step across nearby parallel faces, and use the same
  length tolerance for the width search and warning cutoff. Clip box sampling ranges to the domain window
  before allocating. Patch measures follow connected exposed sample regions and use compensated sums.

- `check_geometry(pg)` checks the snapped cloud for exposed tags without active ghosts, links crossing opposed walls,
  and rank loss or degree fallback in suspect mirror fits. Direct links are counted once per pair and
  checked from either endpoint. Unresolved probes warn and stop strict setup. Mesh-grid construction
  defaults to `:warn` and runs this host pass on existing CAD configurations.
  `geometry_check = :strict` stops on warnings and `:off` skips the check. The grid builder saves the report before
  device transfer.

### Changed

- Grid construction threads lattice classification and the final tag and wall queries on large, read-only built-in
  shape trees. Jitter draws, lattice order and snap conflicts follow the serial build, and user geometry callbacks
  run on the calling task. On the 202,796-particle channel mesh (2,760 triangles), the four-thread build took
  0.76 s with geometry checks off and 1.05 s with checks on, versus 1.15 s on main with checks off
  (Ryzen 9950X3D2, Float64, spacing 1/32, median of three warm runs). At spacing 1/74 (1,974,086 particles), the
  respective times were 5.56 s, 5.95 s and 10.52 s, with peak process memory below 8 GB.

- Docs: the Wall Faces page documents a known limit and two optional fixes. A moving diffusive conservative wall
  on a jittered cloud with the pairwise closure drives the adjacent gas to about 0.70 of the wall speed.
  `shared_wall_tags` fixes the speed, and `conservative_plain_weights` brings the mass drift to round-off. The page
  gives their measured costs and when to enable them. Defaults are unchanged: both options are off.

## 0.12.2 (2026-12-20)

### Added

- Streamed MUSCL can project its linear divergence weights on a fixed cloud with
  `conservative_plain_weights = true`. The projection preserves constant and linear moments and gives reciprocal
  plain pairs opposite volume-weighted face vectors. MOOD reconstruction drops and CFL estimates use those same
  weights. Conservative wall faces include the projected plain slots in their reverse weights. In a jittered 32²
  BGK cavity with MOODk and pairwise walls, the 100-step mass drift fell from `+2.29e-6` to `-1.39e-13`.
  Setup checks the original moments and reciprocal faces at storage precision and rejects an uncertified projection.
  Volume re-estimation and same-cloud checkpoint restores refresh projected weights. The conservation diagnostic
  reports the weights in use, and wall reverse weights follow the scheme that prepared them. On the jittered
  periodic 12² regression, six MUSCL2 steps after switching volume estimators conserve mass to round-off.
  The MUSCL documentation includes setup measurements for the 3-D CG fallback.
- Experimental `wall_faces(...; shared_wall_tags = (...,))` shares a normal emission density per particle, face and species on selected fixed Cuboid faces. A shared selection requires MUSCL. When a group falls back to pairwise closure, a non-finite or zero density leaves that pair open.
  In an 8 × 32 Couette channel with 20 % jitter (seed 42), sharing tags `(3, 4)` raised the near-lid gas speed
  from 0.703 to 0.980 times the lid speed and the fitted slope from 0.707 to 1.046 (ghost-wall references 0.970
  and 1.013). At `t = 60`, the relative MLS mass change went from −2.004 % to −2.905 % with sharing alone.
  The wall budget balanced, while plain interior pair defects caused the drift. The conservative plain weights
  option removes that defect for supported cached fits (see the option's documentation). Sharing can activate
  the existing emission clamp. In a jittered two-species box with tags `(1, 4)`, 8 of 22 evaluations clipped
  and the peak absolute gap between the booked and emitted mass rates was 0.01754.
- `TriangleSurface` and `PolylineShape` take the CAD curvature per element corner: `corner_curvatures`, one symmetric
  `3 × 3` matrix per triangle corner (corner `c` of triangle `f` at `3(f - 1) + c`, or a `3 × nt` matrix of matrices)
  or one number per segment end (`2s - 1` the start, `2s` the end of segment `s`, or a `2 × ns` matrix), each
  evaluated on the element's own CAD face. The element interpolates its own corners, at every corner and regardless of
  the crease angle, the CAD normals and `smooth_normals`. One value per vertex (`curvatures`) can't be right on both
  sides of a tangent seam: where a flat face meets a fillet it put half the fillet's curvature on the flat face (0.12–0.16
  /mm at the 95th percentile next to an r = 3 mm fillet, 0.33 /mm) and half the flat's on the fillet. On CAD meshes of a
  cylinder with filleted rims and of a bracket (gmsh and OCC BRepMesh, 1–4 mm elements, 4000 reference points within
  1 mm of the wall, analytic Hessian for the cylinder), the relative curvature error on curved faces went from median /
  95th percentile 0.04–5 % / 2.5–81 % (B0, a mesh whose vertices all sit on seams: 159–167 % / 183–194 %) with the
  vertex values to 0.04–2 % / 0.5–3.7 %, and the flat faces carry zero curvature wherever the closest triangle lies on
  them. The largest remaining errors are points whose closest triangle lies on the neighbouring CAD face (up to 15 of
  4000). The fields `corner_curvatures` hold the converted input (`nothing` without it); `curvatures` and
  `corner_curvatures` together are an error, as are a wrong count and non-finite or (3-D) non-symmetric values.
  Without the keyword everything is unchanged, bit for bit. The CAD normals stay per vertex: they are continuous
  across tangent seams, and the measured normal error next to seams is no larger than elsewhere.

## 0.12.1 (2026-12-19)

### Fixed

- Conservative walls (`WallFaces`) keep the species mass of a closed lattice vessel with stationary curved or oblique
  walls to round-off when the wall budget covers the pair defects, receiving sums are positive, emission factors are
  unclipped, and plain interior particles keep their cached divergence weights without MOOD order drops.
  Two parts of the interior's pair budget were not handed back: the defects of the face vectors reach a third ring of
  particles next to a curved wall (the band now holds the layer, the band and an outer ring, whose residual is handed to
  the band particles of its stencil), and a pair along a tied axis (a zero component of its distance) was upwinded with
  the partner's state on the left in both slots, so its two slots carried different fluxes. In a run with wall faces a
  zero component of the distance now takes the sign of the first nonzero one, so displacement-based sorting agrees
  across both slots. Accounted slots contribute their actual flux and cancel their cached shares
  with a shared ordering, including when aligned fluxes change direction after a MOOD drop. First-order moment
  dissipation of accounted pairs enters the same residual. A closed 2-D vessel (a disc in a lattice of 18² particles, 10² velocities, block BGK,
  MUSCL2, to `t = 0.5`) changed its content by `-1.1e-5` and now by `-1.6e-13`; the octagon, 16-gon and 128-gon by
  `2.8e-5`, `-1.9e-5`, `-1.2e-5` and now below `2e-13`; MOODk with MUSCL3 by `4.6e-5`, now `2.8e-13`. Aligned boxes stay
  conserved (`1.7e-13`). With MOOD drops on plain interior particles, the wall budget leaves a residual that can
  increase or decrease the drift relative to `main`, depending on the resolution. After ten steps in Float64, the
  drift magnitude fell in the measured 32² Rusanov disc (`-9.24e-4` → `-7.08e-4`) and 16² periodic channel
  (`+4.49e-4` → `-2.49e-4`). The final drift grew in the aligned discs at 28² (`+6.62e-5` → `+2.32e-4`),
  36² (`+7.54e-4` → `+7.93e-4`), 38² (`+3.60e-4` → `+4.85e-4`) and 40² (`+1.97e-4` → `+3.26e-4`).
  Float32 shows the same increases to this precision. At 28² the peak drift fell in both precisions.
  The densities vary by `1.2e-4` on average and `8e-4` at most on the BGK disc,
  up to `5e-4` on the aligned box (the sorting of the tied axes). Runs without conservative walls are bit for bit
  unchanged (52 of the 57 comparison configurations; the five with conservative walls are 1-D and change by
  `1e-15` to `1e-14`, the one with a free body by `5.5e-4`). Cost: no new buffers (the outer ring reuses the
  role and tag buffers), one extra pass per closure (including MOOD recomputations), one per geometry rebuild,
  and one tag pass per rebuild for local wall faces. A step of the disc at 36² took 1 to 4 % longer with Polyester and
  the same within the noise (±3 %) with the KernelAbstractions CPU backend (4 threads, medians of 5 runs, two rounds).
  In the initial offline sm_70 probe with `RusanovFlux`, the band flux stack grew from 40 to 48 B in the common
  path and 352 to 376 B in the rare path. The wall-enabled plain-particle flux went from 250 to 252 registers
  with zero stack.
  In the follow-up probe, the common and rare band flux kernels used 255 registers with both `RusanovFlux` and
  `AlignedRusanovFlux`. The aligned common-path stack grew from 440 to 504 B per thread and the rare path stayed
  at 4584 B. Stack size alone cannot establish spill traffic or execution time, and both remain unmeasured on device.
- Mesh probes retain the closest displacement for signed distance and its gradient. Face priority
  uses the lowest eligible tag within a connected boundary and scales tolerance along the relevant
  face normals. Disconnected components at equal squared distance follow input order. At ties
  with separate mesh wall projections, snapping and reflection use the selected wall when the
  projection lies on the exposed boundary, including the lifted projection at extrusion side and
  cap ties. Redundant projections on the same oriented plane keep the closest-point reflection.
  Baked rotations and translations can shift the tie threshold.

## 0.12.0 (2026-12-18)

### Added

- The host extension points of `AbstractShape` are public and documented: `boundary_probe(shape, x)` returns the signed
  distance, normal, tag, moving piece and face normal in one call (what the grid build and the wall geometry use; it
  was the internal `_probe`), `boundary_face_normal` gives the normal of the face a tag names behind convex edges
  (internal `_face_normal`), and `boundary_hessian` the wall curvature (internal `_sdf_hessian`). A shape of your own
  that defines `boundary_hessian` now hands its curvature to boundary operators as `WallPoint.hessian`; the finite
  differences of the default return zero on faceted surfaces. Renamed only: results of the existing shapes are
  unchanged (bit for bit on the reference configurations).
- Cylinder wall queries handle points on oblique axes and include the full mantle in their bounds.
  Cylinder and extrusion rim ghosts use the selected face normal and curvature even on small geometries.
  Cylinder endpoints and radius are checked in the requested precision.
- `Cylinder(a, b, radius; open = false)`: the 3-D solid cylinder around any axis, exact signed distance, tags 1
  (mantle), 2 and 3 (caps), analytic curvature and volume. `Extruded(shape2d, axis, lo, hi; cap_tags = (5, 6))`: a 2-D
  shape extruded along a coordinate axis (unbounded without `lo`, `hi`), keeping the 2-D shape's tags, normals and
  curvature on its side. Behind their rims both choose tags and face normals by the rule of `Cuboid`; a 2-D box
  extruded along `z` is tagged like the 3-D box.
- Surface meshes as shapes: `TriangleSurface` (a closed triangle mesh, 3-D) and `PolylineShape` (closed polylines,
  2-D), built from plain arrays with one tag per element and optional CAD normals and curvatures per vertex; a page
  "Surface Meshes" in the docs. The bounding-volume tree computes closest-point distances to floating-point
  precision. An independent ray test resolves sign disagreements on ties and certifies the interior cache centre.
  Mesh intake checks connectivity, orientation at each nesting depth, element conditioning, tags and CAD data,
  and reports defects with `MeshDefectError`. Supply surfaces free of intersections and component contact.
  Round-off ties use the lowest tag on the selected side. The tie interval depends on local distances,
  including on translated meshes.
  Connected smoothing fans share corner normals. CAD curvature follows compatible corner fans, and small
  meshes use the selected face for convex corner ghosts with positive reflection distance. Static array inputs
  are normalised to vectors. Component-local analytic integrals provide volume, centroid and inertia for
  `shape_volume` and `free_body`, excluding unused vertices. Validated against `Ball`, `Cuboid`, `Cylinder` and CSG.
  HyperCloud's Euler runner past a polygonal disc differed from the run past the `Ball` by 6.58e-3 / 1.62e-3 / 3.18e-4
  in density with segment normals and 9.39e-4 / 1.48e-4 / 3.19e-5 with
  interpolated normals at 128 / 512 / 2048 segments.
  Building a 327,680-triangle sphere allocated 0.747 GB and took 0.863 s. A certified centroid ball
  reduced grid construction from 1.266 s to 0.986 s with 24 intervals per diameter and identical particle
  and wall arrays. Measurements used Float64, three Julia threads and one BLAS thread.

### Changed

- An implicit source is solved at a stage only when `abs(a[i, i]) > sqrt(eps(T))` (`1.5e-8` in Float64, `3.5e-4` in
  Float32; it was `T(1e-14)`). The stage RHS of a single implicit source is recovered from the solve,
  `(U_out - U_in) / (Δt a_ii)`, and the rounding of `U_out` costs the stage `eps(T) / |a_ii|` of the state, so tiny
  diagonals lost the RHS to cancellation; a stage below the threshold now evaluates the source explicitly, like a zero
  diagonal, and gives the same result bit for bit. On `u' = -λu` from 1 with 20 and 40 steps, before → after: a
  Float32 sole diagonal `1e-12` with `b = 1` and `λ = 1e4` to `t = 5e-4` returned 1 (order 0) → explicit Euler as with a
  zero diagonal (order 0.87, error 3.6e-3 against `exp(-5)`); a Float64 first diagonal `nextfloat(1e-14)` before the row
  `(1/2, 1/2) = b`, `λ = 200` to `t = 0.025`: order -2.3 → 2.0 (the trapezoidal rule), and with the block stepper
  (mean relaxation): order -2.6 → 2.0. Every built-in tableau is untouched: its smallest nonzero diagonal is 1/4
  (`IMEX_SSP2332`), and the stages that solve are the same in Float32 and Float64. Custom tableaus with a diagonal
  between `1e-14` and the new threshold no longer solve at that stage. The point stepper warns at construction
  when a tableau has nonzero implicit diagonals but every stage evaluates the source explicitly. The block stepper
  requires at least one solving stage.

### Fixed

- MOOD accounts for a stage's own implicit diagonal only when that stage solves. In a Float32 decay check with a
  skipped diagonal of `3e-4`, `BeforeImplicit` now flags zero particles, matching the zero-diagonal case.

### Deprecated

- `sweep_boundaries!(pg, t_old, t_new, max_order; ...)`: use `sweep_boundaries!(pg, t_new, max_order; ...)`. The start
  time was never used (the sweep starts at `pg.meta.sweep_time`); the old method forwards with a deprecation warning.
- `InverseWeightFunction(alpha, range)` (and `InverseWeightFunction{T}(alpha, range)`): use
  `InverseWeightFunction(range)` or `InverseWeightFunction{T}(range)` to preserve the old precision `T`.
  The old forms retain their original precision and issue a deprecation warning for one release.
- `:alpha` with `:name => :inverse` in a weight configuration (`build_weights`): no longer required, and ignored with a
  one-time warning when given. Configurations that still give it keep working and keep their parameter hash (the
  hash is taken from the configuration, which does not change); configurations without it have their own hash.

### Removed

- **Breaking:** the field `InverseWeightFunction.alpha`. The inverse kernel used the range type and distance.
- **Breaking:** the field `ParticleGrid.curvatures`, a state-sized array that was allocated, budgeted, moved to devices,
  permuted and reset but never read (the wall curvature is `pg.core.wall_curvatures`, unchanged). Code that read the
  field or called the positional `ParticleGrid(meta, geometry, domain, core, shared, neighbor, reorder, bins, mover,
  rhos, curvatures)` constructor must drop the last argument. A particle costs one state less in `memory_estimate`
  (e.g. 1-D, 3 Float64 components: 210 → 186 bytes per particle), and `reserve!` admits correspondingly more particles
  (163 397 → 177 303 for 50 MB on that grid). Checkpoints (`checkpoint_state`, format unchanged) and the lockstep
  checksum of `BlockDevices` never contained the field: saved checkpoints load as before.

## 0.11.2 (2026-12-18)

### Added

- Three optional hooks for a kinetic wall whose reduction is a sum over the blocks, on a state split over devices
  (`BlockDevices`): `wall_partial_type`, `block_wall_partial` and `block_wall_finalize`. The parts then exchange one sum
  per ghost through the host instead of the mirrored rows of all blocks, and hold no rows. With 16³ velocities in Float64
  a ghost's rows are 2 × 32 kB (the mirrored and the wall-point state), the sum of a fully diffuse wall 48 B. The wall
  parameters on the sum path pass through the host by default. HyperCloud's walls use the row paths until they
  implement the hooks. For operators using the sum path, partitioning changes the grouping of the sum and
  numerical agreement depends on conditioning.
- Export `wall_apply_reads_blocks`. An operator returns `false` to declare that its apply hook can use its own
  mirrored block from `U`. The partial-sum path requires this opt-in.
- Moving boundary pieces and free bodies on a block state split over devices (`BlockDevices`), which refused them. Every
  part sweeps its own copy of the cloud in lockstep. Particle counts and a checksum of the ordered particle and wall
  geometry are compared after each sweep, including every sub-interval of a delayed start. A free body's load is the
  sum of the parts' partial stress moments in part order. Parts must use matching pieces and motions, and one body
  may be shared only through a shared geometry. On two and four host parts, the tested prescribed pistons and rotating
  bar without a cross-block source matched the single stepper bit for bit. A prescribed piston with an implicit
  cross-block source and the tested free bodies agreed with the single stepper to round-off. Checkpoints restore
  into another number of parts. Each part repeats the sweep on the host. Conservative wall faces remain unavailable
  on a split state.

### Fixed

- A guided slab that fills a cuboid chamber now stops at the requested clearance from a lid. The former
  nearest-wall scan picked the zero side gap, so a trial gap of 0.01985 went uncorrected with clearance 0.02.
  The cuboid correction applies when each closed face's unit normal lies in the locked or free translation
  subspace (sum of absolute components in the other subspace at most `8eps(T)`) and a side gap is smaller than
  the clearance. It also checks for infeasible clearance before falling back, even with ample side gaps.
  On an infeasible axis it centres the samples, cancels the velocity along that axis, and warns once if
  the shortfall exceeds `8eps(T)` times the largest of the chamber extent, sampled span, and clearance.
  It uses facet centroids and treats the end faces as planes, so overhanging samples can constrain translation.
  Refine the surface sampling when an under-resolved body could miss a face. Rotation remains unrestricted.
  Rods in a neck and inclined composites retain the nearest-wall scan, where a side face can mask an end wall.
- The Central and WENO builders warn once per scheme when conservative walls are requested and the scheme uses ordinary ghost walls.
- A conservative wall pair uses the open-pair fallback when its emission density is non-finite, including when a tiny incoming half flux makes the density overflow.
- A moving-boundary sweep no longer divides by zero when quadrature misses a newly inserted point's share. It uses the remap's bounded nearest-donor reconstruction at that point; the volume remains zero. Finite donor data give a finite state, but this fallback does not resolve an under-resolved gap.

### Changed

- The moving-boundary sweep warning reports particles found inside a piece without asserting an unmeasured
  displacement; it still advises checking wall displacement against the clearance.
- Split kinetic walls reduce disjoint shares of the ghosts and exchange their wall parameters. Walls whose
  application uses only its local mirrored block gather all blocks for their own ghost share. The default
  keeps the full gather for operators that read the ghost rows during application. The per-stepper memory
  estimate excludes the split exchange buffers.
- On one multi-GPU node with V100-SXM3-32GB GPUs, the Float64 prototype used a cube with a 40³ particle cloud
  and 16³ velocities. It took 2.49, 1.88 and 1.55 s/step on 2, 4 and 8 GPUs, respectively, with one part per GPU.
  At 8 GPUs the row exchange took 52% of the step.
- Experimental internal switch `_CHUNK_E2`, off by default. Eligible static unsplit ARS222 block steps can
  keep the second explicit derivative in launch-sized scratch, with one stage-three predictor launch per
  chunk. With 512 blocks of 8 Float64 components and a launch width of 32, this saves 30,720 bytes per
  particle in an exact reservation.
- The automatic launch width for 2-D MUSCL of order 1 or 2 (a linear reconstruction basis; order 3 keeps the former
  width) with block width 8 shrinks, from a width of at least 16 blocks, when the per-launch gradient scratch
  exceeds one full state. The measured 256-component wave and conservative lid
  cavity use 16 blocks instead of 32.
  Their peak memory went from 4.00 to 3.50 GiB and from 3.81 to 3.39 GiB. Median seconds per step on the B200
  (PCIe V100) went from 0.0672 to 0.0557 (0.1737 to 0.1464) for the wave and from 0.1199 to 0.1191
  (0.2383 to 0.2289) for the cavity. The measured states were bitwise identical. Set `blocks_per_launch = 32`
  (`:PDE_blocks_per_launch => 32` in HyperCloud) to recover the previous width for those runs.
- Block ghost fits reuse weight rows across fitted tags and wall groups. Only operators that read the wall-point
  fit reserve its weights. On a static Float64 BGK box with 429 particles, mixed fitted boundaries and diffuse
  walls, target weights fell from 126,984 to 20,128 bytes and wall-point weights from 126,984 to 18,352 bytes
  (215,488 bytes saved). A reservation freezes unused fit weights at zero capacity. Reserve again
  before stepping with a boundary operator that needs more fit scratch.
- The stepper constructors and the stage driver use `abs(a[i, i]) > T(1e-14)` to identify implicit solves.
  Implicit block sources require at least one such stage. Default tableau coefficients and the standard
  stepper's warnings are unchanged.

## [0.11.0] - 2026-12-14

### Changed

- The initial cloud next to a moving piece or free body is settled by the sweep's rules: the grid constructor applies
  the sweep's removal, insertion and static-ghost tests at `t = 0`, so a sweep at zero velocity changes nothing. A
  jittered cloud left lattice points next to a piece empty, which the first sweep of a body at rest inserted (1–8
  per jittered grid of the test, n = 24). Runs with moving pieces and a jittered cloud can change (their initial
  cloud); runs without moving pieces are bit for bit the same.
- Performance of the step: the flux pass of a stage evaluation a tableau never reads is skipped (ARS222: one flux pass
  and one source evaluation per step less). A skipped evaluation omits only the launches whose sole output is that
  right-hand side; the rest of the pass runs as in the full evaluation, in both pipelines and at the first stage too
  (the scheme's pre-pass with its order caps and limited gradients, the frame velocities of a moving grid, the
  reductions of explicit sources). A skipped final implicit stage still reduces its block sources so callers can
  read their final parameters. Schemes and numerical fluxes must opt in to skipping. Wall faces and extensions
  without an opt-in run in full. Tests comparing the skip to full evaluations found bitwise identical orders, MOOD
  flags, counters and diagnostics, cached gradients, adaptivity decisions and results for built-in MUSCL with every
  built-in tableau in both pipelines, on static and moving grids, with and without MOOD. The
  bounding limiters take φ of the largest increment per sign (Barth–Jespersen bit for bit unchanged, Venkatakrishnan
  to round-off: φ may differ by at most 2 ulp, and a reconstruction may overshoot the neighbour bound by a few ulp, up
  to 3 ulp measured in Float32); ghost fits clamp in the fitting pass; blocks with tabulated transport speeds use an
  upwind flux loop (round-off, at most 1e-15 relative per step, with the range of the general loop in Float32; it
  rounds a difference of a few ulp between neighbouring states to zero in under 1 % of such pairs); EPD2 takes its
  interface orders from a table per flux pass of the built-in MUSCL (other schemes get `EPD2` at their interpolator
  call as before); MOOD re-forms the candidates of the dirty particles only; right-hand sides a step never writes take
  no memory (two state arrays fewer with ARS222: −13 to −14 % peak device memory, a 3-D cube of 24³ particles with 16³
  velocities in Float64 now fits a 16 GB V100; with wall faces one array fewer); host index lists and launch arguments
  are reused per geometry version. Seconds per step with Float64 and block width 8 on a B200 (a V100), before → after: 2-D BGK wave 512² 0.120 → 0.060
  (0.352 → 0.208), He–Ar orifice 166×110 0.193 → 0.118 (0.557 → 0.294), lid cavity 448² with conservative walls 0.136
  → 0.113 (0.335 → 0.282), 3-D cube 24³ 0.695 → 0.302 (2.77 → 1.13; cube 20³ on the V100 1.77 → 0.75); the Euler
  equations (standard pipeline) are unchanged (0.0548 → 0.0541 on the B200, 0.123 → 0.123 on the V100). The
  conservative lid cavity gains least because wall faces run in full. Results agree to round-off (largest relative
  difference of a final state 1.0e-14 in Float64), the Euler run bit for bit. On a CPU (local measurements, 4 threads)
  the corrections cost 25 % of a 2-D BGK wave step (the skip saves 7 % instead of 26 %: the pre-pass is most of a
  skipped pass there), 30 % of a lid cavity with conservative walls (which lose the skip) and 4 % of the orifice and
  the 3-D cube, whose steps are still 2.0–2.2 times as fast as without these changes (the conservative cavity 1.56
  times); in the standard pipeline the pre-pass takes back the skip's 5–11 %.
- Memory of the block stepper: its stage arrays share buffers where their lifetimes in a step do not overlap (a
  storage plan from the tableau and MOOD), its reference state is the state itself, and a stiffly accurate tableau
  (ARS222, IMEX Euler) without MOOD forms its final combination from the last stage's predictor: ARS222 holds 4 stage
  buffers instead of 10 arrays (6 with MOOD; 7 with MOOD and wall faces, which write every right-hand side). The
  mirrored ghost states of the kinetic walls are held per ghost, not per particle. A run marked as one that cannot
  grow (`_exact_sizes!`: a static grid without adaptivity) sizes its buffers exactly instead of with 25 % headroom
  (`GROWTH_HEADROOM`), and `memory_estimate` returns `allocated` too. The measured device peaks exceeded it by
  0.1–0.2 % for the 3-D cubes, 0.9 % for the static 2-D BGK wave and 1.9 % for the static conservative lid cavity.
  A 3-D cube with 16³ velocities holds 6.0 instead of 15.6 state arrays per particle. With 64³ particles in Float64 it
  runs in 65 GiB on a B200, and at 24³ particles it takes 5.7 GiB instead of 13.7 GiB. The 2-D kinetic cases take
  50–63 % less memory. In the performance comparisons the results matched bit for bit and step times were similar.
- The operator of a `MirrorBC` reaches its kernels in its kernel form (`kernel_tables`, as the equation does): a
  physics package can give a wall operator a form whose type says which parts a wall needs, so the wall's kernels
  compile only those. Nothing changes for operators without such a form.
- Several devices (`BlockDevices`): the ghost rows of a split state are copied device to device. They went through
  pageable host buffers, one part after the other, twice per wall application (1.6–3.2 GB per step for a mixture
  with 3600 components), which made two devices slower than one: now 1.07–1.40 times one device (orifice 330×220 on
  two B200: 0.92 → 0.58 s per step). Results are bit for bit unchanged.
- Several devices: the launches of a part's task are synchronised once at the end of a phase instead of one by
  one (with two devices every wait returned 0.3–1.6 ms after its kernel had ended), and both ghost-row buffers go in
  one gather round: the orifice at 330×220 on two B200 takes 0.50 → 0.36 s per step, 1.46 times one device. Bit for
  bit unchanged.
- With a moving piece or a free body, the static walls of one condition stay one group of wall passes; every tag
  ran alone before (wall reduce 20 → 12 launches per step in a lid cavity with a body, 32 launches fewer; the step
  on a V100 0.108 → 0.073 s for one gas and 0.230 → 0.170 s for a mixture). Bit for bit unchanged.
- `free_body`: the lattice loop of the body's surface and mass moments is inferred (2.7 s → 0.02 s for the default
  two million samples; the same values bit for bit).
- `memory_estimate` reports exact sizing for the registered buffers in `bytes` and accounts for growth headroom in
  `allocated`. `reserve!` and HyperCloud's `set_memory_limit!` reserve the registered buffers without that headroom.
- GPU: MUSCL's rare path (the particles without a cached fit) inlines its order dispatchers in the gather pass
  and in the buffered block flux: 0.3 kB of local memory per work item instead of 2.2–2.8 kB. CPU code and
  results are unchanged. (#88)

Decided findings of the bug hunt (inputs that were silently wrong now raise an error or a warning):

- A static obstacle that cuts a periodic seam without its periodic image is refused when the grid is built (the
  volume and the interior set were wrong: a ball of radius 0.2 at x = 0 left 19 particles inside its image). The two
  faces are compared up to a tolerance of 1e-6 spacings, so walls that are periodic up to round-off build.
- The builders check the values of the built-in limiter modes, grid movers and their options, and spherical bounds:
  `:haard`, `:moveer`, a mover option that belongs to no built-in mover, or two coordinates per bound of a 1-D sphere
  raise an `ArgumentError` naming the key and what is accepted. Options of a built-in mover that is not the active
  one stay accepted (sweeps over methods with shared keys).
- A domain object found under a legacy `Grid_*` key, or several of them, gives a warning that names the key used
  (once per set of keys).
- The block pipeline refuses grid movers other than the four built-in ones before the first step (they failed
  inside a kernel); wrap a state-independent `f(x, t)` in `PrescribedMover`.
- MOODu3 scales the tolerance of an explicit or IMEX stage by the stage's explicit abscissa (the time from the step
  start to the candidate) instead of the full step: RK4 stages 2 and 3, ARS222 stage 2, ARS233 stages 2 and 3,
  PRSSP3 stage 3, SSP2332 stage 2, and the SSP tableaus without substep checks. The final combination and the Euler
  substeps are unchanged; none of the 57 comparison configurations changes.

### Fixed

- The sweep of moving boundaries removes without a remap only the particles its region pass emptied in that call.
  It removed every interior particle without a volume, also those a volume estimator gave none (`MLSVolumes(2)`
  clamps negative weights to zero, e.g. for the row behind a piece's ghost shell): the first sweep of a free body at
  rest removed them, refilled the holes in up to 17 insertion rounds (about 400 particles at 448², 0.8 s on top of a
  1.2 s step on the CPU, 3.6 times a step on a V100) and warned that particles had been inside the moving piece. The
  warning counts only particles that were inside a piece. When a covered share exceeds a particle's available
  volume, the sweep redistributes the excess among particles with volume left around the covered quadrature points.
  This preserves the signed volume change when the participating particles have enough volume.
- Boundary-tag ownership and boundary-condition warnings use the settled cloud, including any static ghosts it adds.

Found in the bug hunt of 2026-12-09/10 (#90); each with a regression test.

- A ghost equally far beyond two or three faces of a box (the edges and corners of the ghost band on a lattice)
  gets the same face tag in Float32 and Float64: distances within 8 eps of the largest tie, and the lowest tag (the
  first piece of a union or intersection) wins. Round-off decided before: 180 of 4066 ghosts of a 12³ lattice box
  differed between the precisions, and the moments next to a moving lid by 8e-3 after five steps.
- A time stepper or scheme reused on another grid used the previous grid's cached weights (wrong results, or an
  out-of-bounds read with another particle count): geometry versions now come from one process-wide counter.
- MOOD checks again the particles next to a conservative wall whose wall emission a lowered order changed: a
  partial pass changes the residuals around the recomputed particles and with them the emission into layer particles
  up to two stencils away, which were outside the dirty mask and accepted unchecked (final states differed by up to
  8e-4 from a run with a wide check).
- Neighbour lists on a lattice whose stencil radius is an exact multiple of the spacing (R = 2Δx, 3Δx, …) include
  every pair at distance R, wherever the cloud lies; round-off decided pair by pair before (lopsided stencils,
  Shepard volumes off by up to 10 %). The geometry refresh and the adaptivity's slot estimate use the same cutoff.
- `ExtrapolationBC` and `MirrorBC` lower a ghost-fit degree that one-sided data cannot determine (e.g. degree 3 on a
  3-D lattice with R = 2.5Δx gave ghost values off by O(1) for linear data), also when only the wall value is wrong.
- The point queries of particle management, moving boundaries and MLS volumes no longer miss particles beyond the
  canvas of a non-periodic axis.
- A `BlockTimeStepper` called with an equation other than its own uses that equation's transport speeds.
- A time step of length zero leaves the state unchanged, also with stiff implicit sources (it gave NaN).
- Legacy scalar equations with only the three-argument `max_eigenvalue` run on the block pipeline on grids at rest.
- MOOD: MOODu2, MOODu3 and MOODk keep smooth extrema at very small state scales (a product of second differences
  underflowed); MOODu2 can step an empty cloud; conserved NAD works on the KA backend without an equation; the
  diagnostics measure primitive NAD in primitive variables, use each component's threshold, mark the wall tolerance
  only where it was used, and no longer throw for an inadmissible transport-only state.
- The load of a free body is the traction of its ghosts' states (the wall's condition: incident half and emission),
  evaluated at the start of every step on a copy of the state, instead of a fit of the gas next to the wall. A body
  in a drifting gas with a diffuse wall started with no force and received only 31 / 64 / 83 % of the momentum the
  gas lost at 12 / 24 / 48 particles per axis; now 91 / 88 / 92 %, with the body's impulse converged from 12 on. The
  fit is conditioned (round-off under uniform pressure in Float32, also for bodies thinner than the spacing) and
  continuous as particles cross its reach. All free-body runs change. Not covered: bodies with a kinetic slip wall
  (no drag from the fitted load, as before) and the wall-pair fluxes of conservative walls.
- Free bodies: the stress fit and the swept volumes of moving boundaries use neighbours across periodic seams (a
  slab near a seam accelerated under uniform pressure); a body restricted to one translation axis keeps its
  clearance from an oblique wall; steps one representable time apart keep their trajectory knots.
- Adaptivity: a departing particle no longer blocks a valid inflow seed, and an exact reservation holds the seed
  that replaces it.
- Memory: `reserve!` stays within the byte limit for fractional slot allowances and any number type of tolerance,
  accepts exact-fit budgets and an exact-fit empty grid, and counts the block stepper's per-block scratch.
- Checkpoints restore saved neighbour lists without a temporary neighbour search (a reserved grid could run out of
  capacity on restore).
- The upwind builder refuses algorithms outside their dimension when the scheme is built; `kernel_ir_findings`
  handles launches that wrap closures with captured values.

Decided findings of the bug hunt, each with a regression test:

- The clearance of a free body against a prescribed moving piece uses the piece's pose at the end of the step
  (a requested gap of 0.10 was 0.09).
- Copying a `Growable` into a `PermutedDimsArray` was ambiguous; copies into host views and reshapes keep the bulk
  path with device storage.
- Docs: `memory_estimate` prepares lazily allocated buffers; the cached and the Taylor CFL estimates agree up to
  effective degree 4 and differ by 1.6–1.7 for degree-5 fits on a lattice.

## [0.10.1] - 2026-12-08

### Added

- `kernel_tables(AT, x)` / `KernelTables{AT}`: an opt-in `Adapt` target for the form of an equation that kernels get.
  A physics package with fixed-size tables in its equation (a velocity grid) gives them as arrays on the stepper's
  storage with one `adapt_structure` method; the block stepper hands that form to every launch. (#82)
- `HyperCloudCore.kernel_ir_findings`: a host-side check of recorded kernels for run-time indices into argument
  vectors and calls that were not inlined (the two new kernel rules of the GPU page). (#82)

### Changed

- Conservative walls (`WallFaces`) on GPUs: the pairs with the ghosts of closing walls and the emission run in small
  dedicated kernels over the layer particles, and the flux kernel carries no wall-pair state; the kernels no longer
  keep a copy of their argument tuple in local memory (3.5–15 kB per work item before, mostly under 400 B now).
  On a V100 the conservative walls of a He–Ar lid cavity cost 1.32× the ordinary ones per step instead of 2.4×
  (measured with #81 alone). Results change at round-off (≤ 5e-14); CPU steps are slightly faster. (#81, #82)
- The same argument copies are gone from the implicit-source, ghost, stress and block-reduce kernels of every block
  run. (#82)

## [0.10.0] - 2026-12-08

A breaking release: the API contracts were simplified after the design review of 2026-12-06. A physics package writes
fewer methods (HyperCloud: 144 → about 100 methods on this package's functions). See *Migration* at the end of this
section.

### Breaking

- `velocity(eq, U, d)` (an `M × M` matrix of which only `[1, 1]` was read) is replaced by the scalar
  `wave_speed(eq, U, d)`, `block_velocity` by `block_wave_speed`; the deprecated names are removed. (#66, #74)
- `has_entropy` is split into `has_specific_entropy` (`MOODsmin`) and `has_entropy_density` (`MOODsprod`); both are
  derived from the methods an equation implements. The exported underscore names `_extract_order`,
  `_divergence_degree`, `_order_reach` are `scheme_order`, `divergence_degree`, `order_reach`. (#66, #71, #74)
- The option `reset_orders_per_stage` and the step's separate state argument `ts(eq, pg, t, dt, U)` are removed; the
  builders refuse the `Time` key. (#66)
- One wave-speed bound: equations implement `max_eigenvalue(eq, U, d, shift)` (the bound of `|λ − shift|`); the
  3-argument form is the shift-0 call. Scalar equations get `abs(wave_speed − shift)`, transports
  `maximum(abs.(a_d .- shift))` by default; the over-dissipative default `max_eigenvalue + |shift|` is gone. An
  equation with only the 3-argument form keeps working with a deprecation warning when the stepper is built. Block
  equations: `block_max_eigenvalue(eq, U, d, b, shift)`. (#76)
- Block equations give their moments per block: `block_moments(eq, U::State{W}, b)`; the stepper sums them over the
  blocks (or a part's block range on split states) and owns all state indexing. This replaces the additive
  reductions `admissible_partial_type`/`block_admissible_partial`, `fluid_velocity_partial_type`/
  `block_fluid_velocity_partial` and the sources' `reduction_partial_type`/`block_partial(st, p, Y, …)`;
  `block_stress_moments(eq, U, b)` is per block too. `block_admissible`, `block_fluid_velocity` and `block_reduce` are
  no longer extension hooks. Argument order of the reduction hooks: state, `dt_coeff`, then `(p, pg, t)`:
  `finalize_reduction(st, m, dt_coeff, p, pg, t)`, `grid_velocity(mover, eq, U, p, pg, t)`. (#75)
- `block_data` and the 4-argument `block_flux` are removed: a discrete-velocity model gives
  `transport_speeds`/`block_transport_speeds` instead. (#67)
- The wall-face hooks: Core closes the wall pairs with the run's own flux; `wall_half_fluxes`, `wall_half_zero`,
  `wall_pair_state`/`_emission`/`_outflow`/`_target` and `wall_local_zero` are removed, `wall_emission(face, eq, loc)`
  is new, `wall_local_face(face, eq, U_i, w)` loses its `half` argument. (#69)
- `BlockTimeStepper(eq, inner::GeneralRKTimeStepper, sources)` and `ts.inner` are removed (`ts.stages`); the
  `GeneralIMEXTimeStepper` alias, the 0.9.1 form of `compute_explicit_rhs!` and the six-argument boundary-condition
  call are removed (conditions implement `(bc)(pg, rhos_buffer, tag, ts, eq, t, reference)`). (#74)
- `prim2cons` moves to HyperCloud (Core never called it); `has_cached_gradients` is gone,
  `cached_gradients(interp) === nothing` means no cache. (#74)
- `BlockDevices` refuses free bodies (the split step left them at rest). (#68)

### Added

- `transport_speeds(eq, d)` / `block_transport_speeds(eq, d, b)`: the speeds of a linear diagonal transport;
  `RusanovFlux`, `UpwindFlux` and `AlignedRusanovFlux` give such an equation the per-component upwind dissipation,
  and `flux`, `max_eigenvalue`, `wave_speed` and the block flux derive from them. (#67, #71)
- `build_block_timestepper(context, sources; …)` with the options of `build_timestepper`. (#68)
- `parent_equation(eq)`: a block form names its whole equation, and the wall hooks (`wall_species`, `wall_face`,
  `wall_traction`) forward to it. (#75)
- Derived defaults: `max_eigenvalue` and `fluid_velocity` of scalar equations from `wave_speed`, the entropy and
  shock-sensor traits and `stress_moments_type` from the methods an equation has, `update_size!` of a scheme as a
  no-op. (#71)
- Docs: Verification and Benchmarks pages (the measured results moved out of the explanations), a Changelog page,
  API contract tables that match the code. (#73)

### Changed

- The standard and block pipelines share one block step over parts (`StageBuffers`; `BlockDevices` only adds the
  exchanges), one MOOD criterion setup, one outflow donor search and one ghost fit (the standard condition is the
  one-block case of the weights form: ghost states change at round-off, at most 1.8e-14 relative in Float64; the
  block scratch shrinks to 16 bytes per particle). (#68, #70, #77); the standard stepper is the one-part case of the block step driver, which decides the feature differences of the two pipelines in one place (#78)
- A one-block ordinary equation run through the block pipeline on a moving grid gets its exact shifted bound and
  matches the standard stepper (it differed by 3e-3). (#76)
- Block runs differ at round-off (≤ 5e-14) from the per-block summation of the moments. (#75)
- Compilation: the `WallFaces` constructor is inferred for concrete arguments only, which removes about 150 s from
  the first run of every session (and of every test process). (#72)
- The wall-face flux pass runs in three launches (bulk, band, layer), and the wall kernels carry less state. (#64, #69)

### Fixed

- MOODu3 had no tolerance on the block pipeline. (#63)
- Wall faces at degree ≥ 3, the clearance velocity of free bodies, block `K_I`, MOOD forcing, float types, domain
  checks, `Moving` at t = 0, free-body clearance and knots (A1 review). (#58, #60, #61)
- The SSP coefficient is taken from the tableau as given (implicit sources with an explicit tableau got a substep
  ratio of 0). (#68)
- Wall faces are refused outside MUSCL; unwrapped closing walls warn. (#65)

### Removed

- The non-conservative jump (`nc_jump`) and `pre_solve_update!`. (#62)

### Migration

| Old | New |
|:--|:--|
| `velocity(eq, U, d)` | `wave_speed(eq, U, d)` (a scalar) |
| `block_velocity` | `block_wave_speed` |
| `has_entropy` | implement `specific_entropy` / `entropy_density` (the traits follow) |
| `_extract_order`, `_divergence_degree`, `_order_reach` | `scheme_order`, `divergence_degree`, `order_reach` |
| `max_eigenvalue(eq, U, d)` (and a shifted 4-arg form) | `max_eigenvalue(eq, U, d, shift)` only |
| `block_max_eigenvalue(eq, U, d, b)` | `block_max_eigenvalue(eq, U, d, b, shift)` |
| `admissible_partial_type`, `block_admissible_partial`, `fluid_velocity_partial_type`, `block_fluid_velocity_partial` | `block_moments(eq, U, b)` + `finalize_admissible`/`finalize_fluid_velocity` |
| overriding `block_admissible` / `block_fluid_velocity` | implement the finalizers |
| `reduction_partial_type`, `block_partial(st, p, Y, N, nb, blocks, pg, t)` | nothing (the equation's moments), or `block_partial(st, eq, U, b)` |
| `finalize_reduction(st, p, m, pg, t, dt_coeff)` | `finalize_reduction(st, m, dt_coeff, p, pg, t)` |
| `block_stress_moments(eq, Y, N, nb, p)` | `block_stress_moments(eq, U, b)` |
| `grid_velocity(mover, eq, p, U, pg, t)` | `grid_velocity(mover, eq, U, p, pg, t)` |
| `host_reduction(f(Y, N, nb, blocks, p), devs, P)` | `host_reduction(f(U, b), devs)` |
| `block_data`, 4-argument `block_flux` | `transport_speeds` / `block_transport_speeds` |
| `wall_pair_*`, `wall_half_*`, `wall_local_zero` | `wall_emission`, `wall_local_face(face, eq, U_i, w)` |
| `ts.inner`, `BlockTimeStepper(eq, ts, src)` | `ts.stages`, `BlockTimeStepper(eq, ts.stages, src)` |
| `GeneralIMEXTimeStepper` | `GeneralRKTimeStepper` |
| `compute_explicit_rhs!` with 8 arguments | the 10-argument form |
| six-argument boundary-condition functor | add the 7th argument `reference` |
| `HyperCloudCore.prim2cons` | `HyperCloud.prim2cons` |
| `has_cached_gradients(g)` | `cached_gradients(g) !== nothing` |
| `reset_orders_per_stage` | removed |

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

[Unreleased]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.10.1...HEAD
[0.10.1]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/industrial-math/HyperCloudCore.jl/compare/v0.9.17...v0.10.0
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
