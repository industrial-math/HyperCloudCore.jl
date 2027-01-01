# Moving Boundaries

A piece of the domain's shape can move: `Moving(shape, motion)` turns a shape into a rigid body whose pose at time $t$ is `motion(t)::RigidMotion` (translation $c$, rotation $R$, velocity $v$ and angular velocity $\Omega$; `translating(v)` and `rotating(ω; center)` build the common motions, any function returning a `RigidMotion` works). The region is still described by one shape, for example a channel with a rotating plate:

```julia
plate = Moving(Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4), rotating(1.0))
geom  = GeometricDomain(Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate;
                        is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                        bc_map = Dict{Int, AbstractBoundaryCondition}(t => wall for t in 3:8))
```

`at_time(shape, t)` is the shape with every moving piece at its pose at `t` (a static shape); `wall_velocity(shape, x, t)` and `wall_acceleration(shape, x, t)` the velocity and acceleration of the piece nearest to `x` (the acceleration by central differences of the pose, one-sided within a difference step of `t = 0`: a motion is evaluated at `t ≥ 0` only, so it may be undefined before). The moving pieces are looked up by **tag**: every tag of a moving piece must belong to that piece alone (give it its own tags with `Tagged`; tags up to 63), and the grid records the piece of each tag when the particles are generated. A transformation of a moving piece goes inside `Moving` (`Moving(Translated(shape, offset), motion)`): a `Moving` under `Translated` or `Rotated` would move in the wrapper's frame and is refused. A motion in another float type than its shape (`rotating(1.0)` on a Float32 shape) is converted to the shape's type.

## How the cloud follows

The interior cloud stays where it is (Eulerian); only the ghost particles of a moving piece move, and the interior particles make way:

1. **Ghosts.** The ghost particles generated inside a piece at $t = 0$ are placed at the piece's pose at every stage time and at the end of every step (`place_ghosts!`): an exact rigid displacement of their positions and normals from the step start, so they never drift from the body. The time stepper runs its moving-grid path for this (position stages, a neighbour search per step) with grid velocity zero for the interior particles. The interior must stay static (`NoGridMover`): the volume estimators integrate the region at $t = 0$, so a grid mover together with moving pieces is refused, and so is a `volume_estimator` of the adaptivity. The grid is generated at the pieces' poses at $t = 0$; a step that starts at another time (a run from $t_0 > 0$, a restart) first places the ghosts and sweeps the cloud to its start time, in sub-steps over which no piece moves more than a quarter spacing.
2. **Boundary conditions** see the ghosts at the time of the state they build. The stored positions and normals belong to `pg.meta.boundary_time`; the fit-based conditions displace them to the stage time themselves (`tag_motion`), and the `WallPoint` their operator receives carries the wall velocity and acceleration at the wall point, the piece's spin `Ω` and the wall's curvature. An operator for a moving wall reflects the velocity relative to the wall, `u_rel = u - w.velocity`, and can give the mirrored pressure the normal gradient of the fluid's momentum along the wall, `∂p/∂n = -ρ (n ⋅ a + 2 n ⋅ Ω u_rel - u_t ⋅ H u_t)` (`u_t` the tangential part of `u_rel`, `H = w.hessian`; HyperCloud's `SlipWall` uses it). The material acceleration alone is wrong for a rotating wall: a disc spinning about its centre has a centripetal `a` but a surface that does not move, and the term stirred a gas at rest (1 % in the density); the spin and curvature terms cancel it.
3. **Sweep** (`sweep_boundaries!(pg, t, order)`, after every step, from the poses at the last sweep, `pg.meta.sweep_time`, to those at `t`; the older form with a start time `t_old` is deprecated, the start time was never used), in two steps, neither of which touches the state of a particle that stays: the states are point values of a collocation scheme, and rewriting them as the volume-weighted blend with the reconstructed content of the swept points (a cell-average operation, O(h) per event for every particle within $R$ of a face, at every step) was amplified by the scheme into an error behind a receding face that did not converge ([Verification](@ref "Moving boundary pieces")).
   - First the **region**: on a lattice with two points per spacing, the points a piece has covered since the last sweep leave the volumes of the interior particles that shared them, and the points it has uncovered join them. The particle volumes follow the region exactly up to the quadrature.
   - Then the **topology**: interior particles inside a moving piece or closer than a quarter spacing to it are removed, lattice points of the canvas inside the region, within reach of a moving piece and at least half a spacing from it and from every remaining particle are inserted (on a static wall the lattice point lies on the wall, as in the initial cloud), each through the remap of the [adaptivity](@ref "Particle Volumes and Adaptivity") on the new region in its point-value mode: a removed particle's remaining share goes to its neighbours, an inserted one takes its share from them and its state is the limited linear reconstruction of its neighbourhood averaged over that share, clipped to the old states within $R$. The content of what was covered is gone and what was uncovered appears with the local state: an **interpolation**, which is what a collocation scheme needs at a moving wall. The transport of the swept fluid is the equations' business, through the wall velocity in the conditions; enforcing the old content on the new region instead (a conservative remap) flattened the solution around every insertion in a growing region.
   - The removals run in rounds of independent remaps (centres at least the adaptivity's event spacing apart), each followed by the topology change and a neighbour search: all removals of a sweep at once, on the old topology, handed every remap the shares of all particles removed in its box and changed volumes far from the face. The insertions follow in rounds of their own (all at once, every inserted particle took its share as if alone and the volumes swung). Particles whose whole share a fast piece covered are dropped first, without a remap (they have no volume left).
   - Last, where a piece uncovered the ghost band of a static wall (a piece receding along a wall), the wall's ghosts are added with the state of the nearest ghost of the same tag (a `FixedDirichlet` wall with data that vary along it gets the neighbour's value), and the static ghosts in the region take the wall geometry at the current time. `sweep_boundaries!` returns the counts and the content change of the call.

When quadrature gives an inserted point no volume, the point keeps zero volume and its state is the bounded linear reconstruction from the nearest donor evaluated at the point. For finite donor data this keeps its collocation state finite but does not make an under-resolved gap accurate.

Keep the step small enough that a piece moves less than the clearance per step, $|w|\,\Delta t \le \Delta x/4$ (the sweep warns once when a particle was covered before it was removed). The time step estimate does not know the wall speed. Lattice points on or within half a spacing of a moving piece become its ghosts half a spacing outside instead of interior particles (a particle on a moving wall would be covered as soon as it moves; at a corner the push is repeated along the second face). A moving face must have ghosts of its own: a piston face on the end of the canvas shares the end's lattice row with the static wall there (the tie between the two pieces goes to the first), and the grid refuses such a domain. Extend the canvas beyond the face.

## The initial cloud next to a piece

The grid is built with the pieces at their poses at $t = 0$, and it is the cloud the sweep leaves: a sweep at zero velocity (a body at rest, a prescribed piece before it moves) changes nothing, bitwise. The lattice is laid out as above (points on or within half a spacing of a piece become its ghosts half a spacing outside); then the grid constructor applies the sweep's own tests at $t = 0$ (`_settle_initial_cloud!`, with the sweep's defaults `clearance = 0.25`, `min_gap = 0.5` spacings): interior particles a piece covers or comes closer to than the clearance are removed, lattice points within reach of a piece that have no particle within the gap become interior particles (the jitter is applied before the cut, so a jittered point that became a ghost can leave its lattice point empty), and the ghosts of static walls are added where the band lacks them. There are no states yet, so nothing is remapped; the volumes are estimated afterwards. Without this, the first sweep of a body at rest inserted those particles (1–8 per jittered grid at $n = 24$).

The sweep removes without a remap only the particles its region pass emptied in that call. An interior particle that gets zero volume from the estimator stays when the piece is at rest. This can happen with degree-2 [`MLSVolumes`](@ref), which clamps negative weights to zero, for example behind a piece's ghost shell. Dropping every particle without volume caused about 400 removals and 17 insertion rounds at $448^2$ on the first sweep of a body at rest, along with a warning that the body had moved too far.

When motion covers a quadrature point, each neighbouring interior particle owes a share of its volume. If a particle runs out of volume, the sweep takes the same fraction of the available volume from each neighbour of the covered points to make up the shortfall. With sufficient volume in those neighbours, the change in total particle volume equals the signed quadrature change to round-off.

A static wall is not built like this: its lattice points within half a spacing outside are snapped onto the wall, and the interior reaches it. The sweep could not keep a particle on a moving wall, and building static walls like moving ones would change every run with a curved static wall, so the two differ on purpose.

## Free bodies

`free_body(shape; density, …)` stands where a `Moving(shape, motion)` would and makes the piece a **free rigid body**: its motion is not prescribed but integrated by the time stepper from the load the fluid exerts on it (two-way coupling).

```julia
L    = union(Cuboid((0.4, 0.35), (0.6, 0.45)), Cuboid((0.5, 0.45), (0.6, 0.65)))
body = free_body(Tagged(L, 5); density = 10 * ρ_gas, clearance = Δx,
                 contact = PointRepulsion(2e-4, 0.1; range = 3.5Δx))
geom = GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - body; mins = (0.0, 0.0), maxs = (1.0, 1.0), bc_map = …)
…                                                                    # time steps as usual
body_state(body.motion)        # (time, center, rotation, angle, velocity, angular_velocity, force, torque, contact_force)
body_history(body.motion)      # the same without `rotation`, per time step taken, as vectors
```

- **The motion is a record.** The motion of the piece is a [`RigidBody`](@ref): mass, inertia and centre of mass, and the trajectory as a sequence of knots, one per step. At the start of every step the stepper evaluates the load at the step's time and sets the velocities of the step with the semi-implicit Euler method, ``V^+ = V + \Delta t\,(F/M + g)``, ``\omega^+ = \omega + \Delta t\, I^{-1}\tau`` (3-D: through the angular momentum ``R I R^T \omega``, which a torque-free body keeps to round-off); over the step the body moves with them, ``X_c(t) = X_c + (t - t^n) V^+``, ``R(t) = \exp((t - t^n)\hat\omega^+) R``. The pose is therefore a function of time for everything that reads it, and the rest of this page applies unchanged: the ghosts at the stage times, the wall velocity and acceleration in the `WallPoint`, the sweep. A step that is taken again replaces the record from its start on. The body is first order in time (one load per step); the stages of the fluid see the body's motion of the step, not a motion re-evaluated per stage.
- **Mass.** `density` times the volume, with the centre of mass and the inertia of a homogeneous body (integrals over the surface, exact for polygons up to the corner cells: the L above has `M = 0.4`, `X_c = (0.525, 0.475)`, `I = 4.1667e-3` to six digits), or `mass`, `center`, `inertia` given. A piece the domain is intersected with (the half space of a piston face) has no volume of its own: give `mass` and `center` (and `inertia` for a piece that rotates in 2-D or 3-D; with `rotate = false` none is needed).
- **The load** is the integral of the fluid's traction over the body's surface, ``F = \oint t\,dA``, ``\tau = \oint (x - X_c) \times t\,dA``. The equation provides it through two functions: [`stress_moments`](@ref)`(eq, U)`, moments of the state that are linear in it, and [`wall_traction`](@ref)`(eq, m, wall)`, the force per area on a wall from those moments (`p n` for a gas, the momentum flux in the frame of the wall for a kinetic model). A device pass gathers the donors within reach of the surface facets, and a second pass takes their moments (over the blocks of a block state, which give theirs per block, [`block_stress_moments`](@ref)`(eq, U, b)`, summed by HyperCloudCore; `wall_traction` of a block equation defaults to that of its [`parent_equation`](@ref)); on the host they are fitted at the surface points from the **body's ghosts** and summed (see [`body_load`](@ref)). A ghost's state is what the wall's condition makes of the fluid; it is not the state at the wall: for a diffuse kinetic wall it holds the incident half of the distribution taken at the ghost's mirror point and the emission of the wall at its foot point, so its moments differ from those at the wall by its depth times their normal derivative. The fit (degree `fit_degree`, 1 by default) extrapolates the ghosts' moments to the surface point: an affine fit that is well conditioned cancels that depth term, which leaves a local error of second order for smooth data, while the mean (degree 0) keeps it, first order (a 1-D slab in a drifting BGK gas with a linear density: degree 1 exact to round-off, degree 0 off by 0.039, 0.018, 0.010, 0.005 at 20 to 160 particles). The weights vanish at the stencil radius; a ghost counts with the alignment of its wall normal with the surface point's (the ghosts of the other face of a thin body or of another face behind a corner hold the condition for another normal); the linear part is fitted only along the directions the ghosts span well enough for the extrapolation to the surface point (a covariance eigenvalue against the squared distance of their centroid, so the three ghosts of a face next to a corner reproduce a linear field exactly), the mean across the others (a column of ghosts in a body thinner than the spacing); where the ghosts thin out the fit of the interior particles is blended in. All of these are continuous in the positions, so the load does not jump when a particle crosses the radius. The interior particles alone carry what a wall emits only as far as the scheme has transported it: fitted from them, the load of a disc in a drifting BGK gas with a diffuse wall started at zero (the moments of a uniform gas have no resultant on a closed surface); see [Verification](@ref "Free bodies: checks"). **Every step** the stepper applies the boundary conditions at the step's time to a copy of the state (the first stage's buffer, after the orders were set to the scheme's maximum) and takes the moments from it, because the ghosts of the state itself hold the conditions of the previous step's end, or the interpolated states of a sweep; the state, the orders and MOOD's state are not written, and a step of length zero leaves every particle as it was. An equation without them ([`stress_moments_type`](@ref)` === nothing`) exerts no load: the body moves under `gravity`, its initial velocities and the contact model.
- **The surface** is the zero set of the body's signed distance on a lattice of half the particle spacing, as facets (marching simplices, [`body_surface`](@ref)). The facets of a bounded body form a closed surface, so a uniform pressure exerts neither force nor torque to round-off; a pressure field with the gradient ``g`` gives ``-g\,|S|`` to 1 % at 6 spacings per diameter (the quadrature of the faces; the corners are cut within a cell). An unbounded piece is cut to the domain's box, and the facets without fluid in reach count nothing.
- **Walls.** The clearance test compares the body's sampled end pose with the end pose of each prescribed piece
  and the start pose of each other free body. The usual correction uses the nearest wall normal and the portion of it
  along the permitted translation axes. In a cuboid chamber (including a tagged, translated, rotated or prescribed
  cuboid), the correction can omit the locked side faces and use each remaining face to bound the end displacement.
  This requires every closed face's unit normal to lie in the locked or free translation subspace. The sum of its
  absolute components in the other subspace must be at most `8eps(T)` (where `T` is the coordinate type).
  For a feasible fit, at least one side gap measured along the face normal must be smaller than the clearance
  for this correction to apply. If the available space along a free axis cannot fit the body at the requested
  clearance, Core centres the samples and cancels the velocity along that axis even when the side gaps are wider
  than the clearance. It warns once if the shortfall exceeds `8eps(T)` times the largest of the chamber extent,
  sampled span, and clearance along that axis. Clearance is tested at facet-centroid samples against the end face
  planes, including samples that overhang the sides. An under-resolved body can pass the test even when part of its
  surface is too close to a face. Refine the body surface sampling in that case.
  Unions (including rods in a neck), intersections, curved obstacles and cuboids with coupled face normals use the
  nearest-wall rule, where a side wall can still mask a different wall. Rotation is never limited by clearance.
  `contact = PointRepulsion(strength, length; range)` adds short-range repulsion between sampled points of the body
  and the walls at the start of the step (pairs closer than `range` repel with
  `strength / length · exp(−d / length)`).
- **Freedoms.** `translate = (true, false)`, `rotate = false` switch degrees of freedom off; `velocity` and `angular_velocity` are the values at ``t = 0``.
- **Pipelines.** The standard and the block pipeline, on every backend. Only the gathered donor records and their moments cross to the host for the fit. On a [state split over devices](@ref "A state split over devices") every part uses the same donor indices, sums their moments over its blocks, and the host adds the parts' sums in part order.

The checks of the load, of the pipelines and of the backends are on the [Verification](@ref "Free bodies: checks") page.

## Limits

- A free body ([Free bodies](@ref)) takes one load per step (first order in time for the body). Its record is part of a checkpoint (`bodies`), so a restored run continues its trajectory.
- The load is that of the ghosts' states, which is the momentum the wall exchanges only where the ghost holds the wall's condition evaluated for the wall: diffuse kinetic walls (also partially accommodating and of mixtures), the slip wall of the Euler equations. Two walls of HyperCloud are not of that kind. The kinetic `SlipWall` stores the whole reflected distribution in its ghosts, whose moments have no drag: a slab in a drifting BGK gas has a load of 0 against the exact specular drag 0.957 (the fit of the interior particles had 0 as well). A wall with `conservative = true` exchanges the gas's momentum through the fluxes of its wall pairs, which the ghosts' load does not balance: a disc held in a drifting gas takes 0.63 and 0.68 of the momentum the gas loses at 12 and 24 particles across (0.22 and 0.46 with the fit of the interior particles).
- An explicit load and a light body: the body's velocity is updated with the load of the step's start, which for a body in a gas contains a drag ``-k V``; that update is stable at best for ``k \Delta t / M < 2``, which the fluid's CFL step does not check. A 1-D slab of a hundredth of the gas's density in a BGK gas (``k \Delta t / M \approx 2.5`` at CFL 0.3, ``N = 24``) diverges after a few steps, and at CFL 0.16 (``k \Delta t / M \approx 1.3``) before ``t = 0.2``; with the fit of the interior particles, whose drag lagged behind the body, it diverged later (after ``t = 0.05`` at CFL 0.3). Bodies of a tenth of the gas's density and more ran stably in these tests. The step stops with an error instead of running on: a body velocity that is not finite, or that moves the body by more than ten times the largest extent of the domain in one step, raises an `ErrorException` from `advance_body!` that names the body (piece index and tag), its mass and the step (before it reaches the geometry, where it used to end as an `InexactError` in an index conversion). The error is a last guard against a blow-up, not a stability check: a body that is unstable by a smaller factor runs until it reaches that bound, so use a smaller time step or a heavier body.
- The fluid does not stop a body at a wall (the sweep removes the particles in a closing gap): a free body needs `clearance` or a contact model where it can reach one.
- The ghost band of a piece is the one generated at $t = 0$ inside it: a thin piece has few ghost rows, and a piece that approaches a wall or another piece keeps its own normals and wall distances (the composite geometry is not re-evaluated for the ghosts).
- The interior particles' stored wall distances and normals are not updated as a piece moves; only the conditions on the ghosts read them.
- The volume of the region at $t = 0$ (`domain_volume`) is what the volume estimators renormalise to; the stepper does not re-estimate volumes while only pieces move, so the sweep's volumes stand. Grid movers and the adaptivity's volume estimators are refused together with moving pieces.
- Pieces have no periodic images: a piece with points on a periodic end (sampled at half a spacing) is refused at the sweep.
- At a face that moves with the flow the error is first order (order 0.6–0.8 in the maximum) at the particles next to the face and grows linearly in time: the truncation error of the stencils there, which hold the moving ghosts, is stationary in the frame of the face (a degree-2 mirror fit changes nothing). Further away it converges; the errors are on the [Verification](@ref "Moving boundary pieces") page.
- The inserted particles' volumes differ from a generated cloud's (0.59–1.28 h² in the uncovered part behind the 2-D piston, wall rows included). The volumes do not enter the scheme (they are the remap's partition and the conservation diagnostics), and `interior_mass` follows the region's content to the quadrature; a local re-estimate for inserted particles is possible but would break the exact volume balance of the sweep.
- Static ghosts are never removed: a piece that moves back over a wall's band keeps the static ghosts it covers inside it (no interior particle reads them). They are kept on purpose: a `FixedDirichlet` wall's data live in its ghosts, and ghosts added behind a receding piece can only copy a neighbour's value.
- `mass_residual` is the content change of the sweep (the volumes follow the region, the states of the particles that stay do not change), which is not conservative: the content of the covered part is lost, the uncovered part appears with the local state. The transport of the swept fluid is the wall's: a wall that closes its pairs ([Wall Faces](@ref), "Moving walls") carries the flux of its motion through every pair, and the mass of a gas that a piston compresses then stays to the first order of the region's bookkeeping.
- 3-D: a sweep that removes a row costs seconds (2-D rows: tens of milliseconds), mostly the per-event remap; 3-D moving boundaries are not practical yet.
- Cost: a step with a moving piece is about 5× a static one. The sweep is a small part of it; most of the rest is the moving-grid path, which recomputes the geometry of every particle each stage although only ghosts move ([Benchmarks](@ref "Cost of moving boundary pieces")).
- On an unreserved device grid, the sweep checks the swept boxes using the device cell list when the weight
  function is inferred to return the grid's scalar type both on the host and after kernel adaptation. The host
  evaluates the shape on the queried interior positions and lattice points. The device checks for missing
  particles and updates the volumes if there is no
  topology change or volume redistribution. The volume sums preserve their order, with weight evaluations
  subject to device round-off. Events, redistribution and weight results of other types use the host sweep.
  Grids fixed by [`reserve!`](@ref) use the host sweep as well. Temporary device arrays for the queries and
  donor map are outside [`memory_estimate`](@ref). For a state split over devices, each eligible part probes
  its own copy of the cloud.

## Static patch loads

Construct a [`PatchLoad`](@ref) using the final boundary tag and surface quadrature. Each facet gives
its centroid, unit normal pointing out of the fluid, and length or area. For a tagged mesh that
bounds the fluid directly, use `PatchLoad(mesh, tag)`. Use `flip_normal = true` when the mesh is a
solid obstacle subtracted from the fluid. Supply the facets explicitly when the shape retags the mesh.

Call [`patch_load`](@ref) with the grid and the equation, with an additional block state for the
block pipeline, or with a split `BlockDevices` state. Use the center keyword to set the origin for
torque. The diagnostic requires the equation's stress moment hooks and uses the stored ghost
states, including the initial-condition ghosts at time zero. It reports the donor counts and the
bytes copied back for the host fit. Every facet needs positively weighted ghosts of the
specified tag. If support is missing, the error names the tag and facet.

For a fixed memory reservation, call [`prepare_patch_loads!`](@ref) on the grid, equation and
patches before [`memory_estimate`](@ref) or [`reserve!`](@ref). For a block state, pass
`timestepper = ts` to `patch_load` to reuse its kernel tables.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["MovingBoundaries.jl", "RigidBodies.jl", "PatchLoads.jl"]
Private = false
```

```@docs
prepare_patch_loads!
```
