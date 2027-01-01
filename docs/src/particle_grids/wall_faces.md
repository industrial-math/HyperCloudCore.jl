# Wall Faces

A wall is represented by boundary particles behind it, the ghosts, whose states a [`MirrorBC`](@ref) sets from the mirror image of the interior (see [Boundary Conditions](@ref)). A single ghost state generally leaves different mass fluxes in its pairs with different interior particles. By default, `WallFaces` closes the wall pairs individually and corrects the mass budget of nearby interior pairs.

## The mass budget of the scheme

With the face vectors $S_{ij} = 2 V_i c_{ij}$ of the divergence weights (they sum to zero over the stencil of a particle) and no volume for a ghost, the numerical flux contributes to the rate of change of the interior content as

```math
\frac{d}{dt}\sum_i V_i U_i \;=\; -\sum_i \sum_{\text{ghosts } g} S_{ig}\cdot F^*_{ig} \;-\; \sum_{\text{pairs of interior particles}} \big(S_{ij}\cdot F^*_{ij} + S_{ji}\cdot F^*_{ji}\big).
```

The wall budget applies [`wall_mass`](@ref) to these terms for each species.

- **The pairs with the ghosts.** A ghost carries one state: the mirror image across its face, and for a kinetic wall an emission that is balanced along the normal of that face at its wall point. The flux through a pair has the pair's own direction and weight. The two do not match anywhere exactly, and next to a corner they have nothing to do with each other: a ghost is also the neighbour of particles on the other face's side, and through such a pair gas is exchanged between the two sides of the corner through the solid. On the orifice of the mixture study (a vessel whose separating wall has an opening) 86 % of the scheme's mass rate went through the 4 % of the ghost pairs whose connecting line crosses another face than the one the ghost mirrors.
- **The pair defects of the interior.** $S_{ij} + S_{ji}$ vanishes on a lattice with uniform volumes and opposing derivative weights. Near a wall, the volumes of a quadrature are smaller (half a cell for a particle on the wall) and a stencil cut by the wall can have non-opposing weights. These effects reach the two rings of particles beyond the ones that see a ghost. MLS volumes can also vary on an interior lattice when the midpoint quadrature samples its stencils at different phases. Volume-weighted face vectors can then fail to cancel beyond the outer ring even when the derivative weights oppose each other.
- **Pairs whose two slots carry different fluxes.** The usual defect $(S_{ij} + S_{ji})\cdot F^*_{ij}$ assumes $F^*_{ji} = F^*_{ij}$. With the ordinary displacement ordering, a zero displacement component puts the partner's state on the left in both slots. Different upwind states then matter where the face vectors have a component along that axis. Aligned fluxes can also use different orderings in the two slots when MOOD lowers an order.

## What `WallFaces` does

[`wall_faces`](@ref) wraps the scheme's numerical flux when a condition of the grid closes its pairs ([`closes_wall_pairs`](@ref)); otherwise it returns the flux as it is, and nothing changes.

1. **By default, every pair with a ghost of such a wall is a wall face of its own.** The particle's side of the pair is the particle's own state $U_i$, the ghost's side the wall's emission $E$ ([`wall_emission`](@ref), given by the physics package) with the density that returns what the particle sends through *this* pair. The faces compute that density from the run's numerical flux: with the states sorted per axis as the flux pass sorts them,

   ```math
   a = \mathrm{mass}\big[c\cdot F^*(U_i, 0)\big], \qquad b = \mathrm{mass}\big[c\cdot F^*(0, E)\big], \qquad \lambda = -\frac{a}{b},
   ```

   $a$ what the particle sends, $b$ what the wall sends, and for a flux that is linear in the states the mass flux $a + \lambda b$ of the pair is zero by construction, whatever the direction of the pair and wherever the ghost sits. A pair with $a \le 0$ or $b \ge 0$ cannot be closed (the weights of a one-sided stencil can point that way) and keeps $U_i$ on both sides. Both numbers are sums over the axes of the half mass fluxes $\mathrm{mass}[F^*_d(U, 0)]$ and $\mathrm{mass}[F^*_d(0, U)]$ of the two states (per conserved quantity), which a pass before the flux pass evaluates once per layer particle; the pass of the wall pairs gets $\lambda$ of a pair from $2D$ numbers per side and quantity. The ghost's state enters the fluxes no more; it still enters the gradients of its neighbours and the stencils of the limiter and of MOOD.
2. **The pair defects next to the wall are handed back through the wall's emission.** The band holds three rings: the layer (the interior particles with a ghost of a closing wall in the stencil), the band particles with a layer particle in their stencil, and the outer ring with a band particle in its stencil. At a stationary wall, the contribution of the accounted interior slots to the residual of particle $q$ is

   ```math
   r_q = \mathrm{mass}\Big[\sum_j \big(S_{qj}\cdot F^*_{qj} + (\sigma_{qj}\bar S_{jq} - (1 - \sigma_{qj})\bar S_{qj})\cdot F_{\mathrm{ref}}\big)\Big].
   ```

   Here $\sigma = \tfrac12$ between accounted particles and 1 at the outer edge, $\bar S$ comes from the cached fit, and $F^*_{qj}$ uses the slot's actual weights and ordering. Two accounted slots use a common reference ordering based on displacement, so their cached terms cancel even when the aligned flux sorts their actual states differently. Displacement ordering takes the sign of the first nonzero displacement component on a tied axis, including on plain interior particles. At the outer edge the residual counts the plain partner using its cached weights and its flux ordering.

   The emission into layer particle $p$ is scaled by $1 + \mu_p$. With $a_{pg}$ the mass rate $p$ sends through its pair with ghost $g$, set $e_p = 2 V_p \sum_g a_{pg}$ and use

   ```math
   \mu_p = \sum_{q \in \{p\}\cup\,\text{stencil}(p),\ \text{layer}} \frac{\tilde r_q}{Z_q}, \qquad Z_q = \sum_{p' \in \{q\}\cup\,\text{stencil}(q),\ \text{layer}} e_{p'},
   ```

   where $\tilde r$ are the residuals after the outer ring has handed its residuals to the band particles of its stencil (in equal parts), and the band particles outside the layer theirs to the layer particles of their stencil (in proportion to $e$). With positive receiving sums and unclipped factors, $\sum_p \mu_p e_p = \sum_q r_q$. Spreading the factor over the stencil returns the residual over the depth of the wall region. The clamp keeps $\mu$ in $[-1, \text{cap}]$.

The scaled emission uses the same slot weights as the flux pass. Closing ghost slots keep the original displacement tie rule and use the untied rule with first-order moment correction. With that correction, the mass of the additional dissipation on accounted interior and closing ghost slots enters the residual. The numerical flux of the scaled emission returns that residual using the original half-flux normalization. MOOD's partial passes recompute the residual of each updated particle and the emission factors of all layer particles. A layer particle whose right-hand side was kept receives the difference between the new and previous emission factors.

**The passes.** On a device every hook of the walls compiled into MUSCL's flux kernel costs registers and local memory in each of its work-items, so the flux kernel carries no wall state of the pairs with the ghosts:

| pass | over | does |
|:-----|:-----|:-----|
| half fluxes (and local faces) | the layer | the half mass fluxes of the particle's state (block pipeline: summed over its blocks); next to a wall with local faces its local face and the half fluxes in the wall's frame (a launch of its own) |
| flux pass, away from the walls | role 0 | the flux the faces wrap, using the untied displacement ordering |
| flux pass, next to the walls | outer ring, band and layer | the same flux; the slots of the ghosts of closing walls are skipped, and the residual of the interior pairs is accumulated |
| wall pairs | the layer (whose fluxes are computed) | per slot of a ghost of a closing wall: the density of the emission from the half fluxes, the pair's flux difference $c \cdot (F^*(U_i, \lambda E + \chi U_i) - F(U_i))$ added to the right-hand side, what the particle sends, and what a pair that cannot be closed carries into the residual |
| factors | outer ring, band and layer | $Z$, the handing over (outer ring to band, band to layer) and $\mu$ (four passes) |
| emission | the layer | $c \cdot F^*(0, \mu \lambda E)$ per slot of a ghost of a closing wall, subtracted from the right-hand side |

The wall pairs and the emission loop over the particle's slots directly (no reconstruction, no MOOD order, no scheme dispatch); on a device they run, like the flux pass, once for the particles with the cached fit and once for the others (whose dynamic fit they factorise themselves).

**The volumes have to be a quadrature up to the wall.** What is conserved is $\sum V U$ with the grid's volumes. The default [`ShepardVolumes`](@ref) give a particle on a wall a whole cell, and their content is not the mass: in a 1-D tube next to a hot wall it is conserved to round-off while the mass by the trapezoid rule changes by $4.6\cdot10^{-3}$ at 50 particles (and by $6.9\cdot10^{-5}$ with MLS volumes). Use [`MLSVolumes`](@ref) (`:volumes => :mls` in the `Grid` namespace).

## Experimental shared wall density

Pass `shared_wall_tags = (3, 4)` to [`wall_faces`](@ref) to select both walls of a 2-D channel periodic
in x. Tags `2d - 1` and `2d` identify the lower and upper faces on axis `d`. The keyword validates the
domain and its boundary condition map, including the closing condition on each selected face. A selected
face may have zero ghost particles. The option uses the pairwise closure on unselected tags and defaults to `()`.

For each layer particle, face and species, the closure sums the signed outgoing and incoming half fluxes
using only the slot weights along the face normal. It takes their ratio after summing, so an accepted
group has zero signed **normal** mass flux before hand-back. If either sum has the wrong sign or is too
small relative to the absolute contributions, the group falls back to pairwise closure on that same
axis. The tangential axes use the particle state on both sides. Their raw mass flux enters the same
residual as open normal pairs. The existing budget returns the layer, band and outer-ring residuals
through the emission pass. That pass uses the same normal weights and shared ratio, with the factor
clamped to `[-1, cap]` (default cap 4). Sharing can activate this clamp and leave a gap between the
booked and emitted mass rates. In a jittered two-species box with tags `(1, 4)`, 8 of 22 evaluations
clipped and the peak absolute gap was 0.01754.

Use fixed 2-D or 3-D boxes and MUSCL without active first-order moment correction. Opt-in combinations
with grid movers, moving pieces, free bodies, any local closing face (including gas-temperature
walls), or a state split across devices are refused.

In an 8 × 32 Couette channel with 20 % jitter (seed 42), sharing tags `(3, 4)` raised the near-lid
gas speed from 0.703 to 0.980 times the lid speed and the fitted slope from 0.707 to 1.046
(ghost-wall references 0.970 and 1.013). At `t = 60`, the relative MLS mass change went from
−2.004 % to −2.905 % with sharing alone, despite a balanced wall budget. The drift comes from the
plain interior pair defect, which the conservative plain weights option removes for supported
cached fits (see the option's documentation). MOOD order drops can change the defects both on plain
pairs and where the plain interior meets the outer ring. Local return can perturb a matching state
on jittered clouds. At a corner each diagonal slot uses the single face tag stored on its ghost.

## Known limitation: sliding walls

HyperCloud's `conservative = true` uses the per-pair closure by default. This closure can
underpredict shear and torque at tangentially sliding diffuse walls, including lids with a constant
wall velocity. It uses coordinate-wise half fluxes along oblique MLS slots and scales the emission
to cancel the full slot mass flux. This cancels a tangential mass contribution as well and changes
the tangential momentum exchange.

In free-molecular CPU runs with 24 × 24 velocity nodes over ±5, a flat periodic channel with lid
speed 0.04 gave shear errors of −16.7 % with the pair closure, +0.11 % with mirror-only walls and
+0.20 % with the shared planar closure, relative to the discrete reference. Both conservative
closures preserved MLS mass to roundoff. The mirror-only run had an MLS mass change of
`+1.43e-6`. Rotating a wall by 45° roughly doubled the pair closure's shear with quiescent
incidence. In an annulus with radii 1 and 1.5 and inner-wall speed 0.04, the pair closure preserved
MLS mass to roundoff but gave torque about 18 % low and an imbalance between the inner and outer
walls. The mirror-only torque error was −0.15 %.

Use mirror-only diffuse walls for shear or torque. For supported flat box faces, use the
[shared planar closure](@ref "Experimental shared wall density") (`:Flux_shared_wall_tags` in
HyperCloud) when you also need conservative closure.

## Known limit: moving diffusive walls on jittered clouds

Both options below are off by default, and the defaults are unchanged. A conservative diffuse wall that moves
along its own face (a lid: a wall at rest with a tangential wall velocity) on a **jittered** cloud with the
default pairwise closure drives the adjacent gas to only about 0.70 of the wall speed. On lattices, and with
ghost-state walls, the gas next to the wall reaches about 0.95 to 1.0 of the wall speed. In an 8 × 32 Couette
channel the near-wall gas speed was 0.703 of the wall speed (fitted slope 0.707).

## Optional fixes

**Option 1: `shared_wall_tags`** (fixed box faces, MUSCL; see [Experimental shared wall density](@ref)) fixes the
wall speed: 0.980 of the wall speed in the same Couette channel (fitted slope 0.707 → 1.046). Alone it makes the
mass drift on jittered clouds worse: a relative drift of magnitude 3.6e-2 in a 16 × 64 Couette channel, and from
−2.4e-2 to −6.1e-2 in a 128² lid-driven cavity at Re 400 on a V100. On a device the dynamic wall-pair kernel goes
from 254 to 255 registers and from 136 B to 216 B of stack (NVPTX probe; not yet profiled on a GPU). The step
time grows by about 3 to 5 %.

**Option 2: `conservative_plain_weights`** (static clouds, streamed MUSCL with a linear divergence fit, the MUSCL2
family; see [Conservative plain-pair weights](@ref)) brings the mass drift to round-off. Higher-degree fits
(MUSCL3 and up), moving grids and moving wall geometry, and particle adaptivity are refused, and the option needs
`streamed = true`. In the 128² cavity at Re 400 on a V100 the drift went from −6.05e-2 to −9e-10 together with
option 1. With option 2 alone the drift is at round-off and the lid speed is unchanged. Warm setup took 1.2, 2.8,
12.2 and 36.9 ms at 24², 32², 48² and 64² in 2-D. A 32³ cloud in 3-D took 130 s and 2.75 GB (CG), so setup in 3-D
beyond 16³ is slow. Peak device memory was unchanged in the 2-D V100 runs (442 MiB at 128²); it was not measured
in 3-D. The step time grows by about 2 to 5 %.

**Both together** (V100, cavity at Re 100, 128²): the mass drift went from −3.0e-2 to −2.2e-10, the gas next to
the lid moves at 0.98 to 1.0 of the lid speed, and the centreline error against Ghia et al. went from 0.245 to
0.092 U (Re 400, 128²: from 0.352 to 0.273 U). The options do **not** remove the remaining error against Ghia
et al.: that error is numerical viscosity (under investigation), not the walls.

**Guidance.** Do not enable the options by default. Enable option 1 when the speed of a moving diffusive wall
matters, option 2 when round-off mass conservation matters in a closed domain on a static MUSCL2 cloud, and both
for a cavity-type case. Ghost-state walls ([`MirrorBC`](@ref), [`ExtrapolationBC`](@ref); see [Boundary Conditions](@ref) for where
each applies) are an alternative where mass conservation is not critical: at Re 100 their centreline error was 0.064 U at 128² and 0.0165 U at
256².

## Moving walls

The walls may move ([Moving Boundaries](@ref), [Free bodies](@ref)); the interior cloud stays where it is. Three things change for a wall that moves with the velocity $w$:

1. **The pair is closed in the frame of the wall.** $a$ and $b$ are the half mass fluxes of the flux of `ALEFrame(eq, w)`, so what the particle sends *relative to the wall* returns. For a discrete-velocity transport that is the impermeability of a diffuse wall in its own frame: the velocities that hit the wall are those with $(v - w)\cdot n > 0$, and the wall emits the others. The pair then carries, in the frame of the cloud, the flux of the wall's motion: the gas in front of an advancing wall is compressed by it. The content $\sum V U$ of the cloud changes by this flux between the sweeps of the region, which take the swept volume away (`sweep_boundaries!`: the volumes follow the region, the states of the particles that stay do not change). A pair that cannot be closed puts its flux relative to the wall, $c\cdot(F(U_i) - w\,n_i)$, into the residual of its particle. (Up to 0.9 the physics package closed the pair with the velocities split at 0 and the flux of the wall's motion subtracted; the two differ only for velocity nodes between 0 and $w_d$, see [Verification](@ref "Wall faces: mass budgets").)
2. **The residual of the interior pairs is that of the flux relative to the wall**, $F^* - w\,n^*$ with the mean density $n^* = \tfrac12(n_L + n_R)$ of the two interface states and $w$ the velocity of the wall's piece at the pair. The pair defects next to a wall carry a part of the boundary term (in 1-D about 8 % of the wall's measure, the pairs with the ghosts the rest). At a wall at rest that part meets a flux that vanishes at the wall. At a moving wall it carries its share of the flux of the wall's motion, which has to stay: handed back, a piston lost 2.3 % of the gas it compressed where the mirrored ghosts lose 0.5 %. A gas that moves with the wall has no residual at all in the wall's frame.

   *Why two densities.* Both are the density that the flux in the wall's frame implies, $F^*_w = F^* - w\,n^*$. The two states of an interior pair are reconstructions of the gas at the same point, which differ by the reconstruction's jump: there the mean is that density up to $O(w\,|U_R - U_L|)$ (for the upwind flux of a discrete-velocity model the frame splits the velocities at $w$ instead of 0) and costs no second flux evaluation per pair. The two states of a wall pair are a gas and a half-range emission: the mean of their densities is wrong at first order in $w$ (for HyperCloud's diffuse wall moving with 0.2 into a gas at rest the mean is 8 % below the density of the gas at the wall, the velocities that hit the wall from the gas and the others from the wall; 8 % above it for a receding wall), so the wall pair takes the frame's flux itself.
3. **The wall's emission is made per particle** where it depends on the wall's velocity or on the gas ([`wall_local_face`](@ref HyperCloudCore.wall_local_face); a condition says that its face depends on the gas with [`wall_face_local`](@ref HyperCloudCore.wall_face_local), the tags of moving pieces always have such faces): once per layer particle and pass, at the velocity $w$ of the wall's piece between the particle and the wall's nearest ghost, which is also the frame its pairs with the ghosts of such walls are closed in. The velocity of the piece is refreshed before every pass (a free body's changes from step to step); the residual of a pair takes the velocity at the pair's midpoint.

The stepper runs its moving-grid path for moving pieces, with the frame velocity zero for the interior particles: the faces see the equation itself there. A pair that cannot be closed (the weights of a one-sided stencil can point the wrong way) puts what it carries relative to the wall into the residual of its particle, at walls at rest too (that changed nothing measurable: such pairs carry little).

What stays first order is the bookkeeping of the region: the sweep's volumes follow the region in steps (a quadrature point is covered at some instant), so $\sum V U$ of a snapshot carries the content of up to a quarter spacing along the moving faces, and the content of what a wall covers or uncovers is interpolated, not transported.

## Results

With wall faces the vessel of the orifice keeps its content to about $10^{-4}$ ($10^{-3}$ without a limiter) where the mirrored ghosts lose or gain percents. The mass error of a hot-wall tube becomes second order. The tested closed 2-D lattice vessels (disc, polygons and boxes) keep their content to round-off when the conditions below hold. See the [verification results](@ref "Wall faces: mass budgets") and the [benchmark timings](@ref "Cost of the wall faces").

## Scope

Wall faces use MUSCL schemes and a static interior cloud. On one device, the standard and block pipelines support static walls, prescribed moving pieces and free bodies. Across devices, the block pipeline supports static, prescribed faces with pairwise closure. Each part must use the same closing tags, face parameters, velocity fields and ordered layer and band index lists. Each part caches the full emission half flux at each field ghost foot and applies the emission to its own block range. The physics package decides which conditions close their pairs and what a wall emits.

Two assumptions of the closure, met by the kinetic models it was written for:

- **A flux linear in the states.** The closure evaluates the scheme's numerical flux with one side set to zero, `F*(U_i, 0)` and `F*(0, E)`, and the emission pass `F*(0, μ λ E)` on top of the right-hand side of the flux pass. That splits a pair's flux exactly only for a flux that is linear in the states (the upwind transport of a discrete-velocity model). For a nonlinear equation (Euler, Burgers) the split is wrong, and `F*(0, ·)` may not be defined (the wave speed of a zero density); use the ordinary ghost conditions there. [`wall_faces`](@ref) checks the flux on the emission of every wall at rest (and on the emission of a zero state's local face) and refuses a flux that is not linear there.
- **Symmetric neighbour lists.** The residual of an interior particle is handed to the layer particles in its stencil, and each layer particle collects what is handed to it over its own stencil. The sums agree only if every particle in a stencil also has the other in its own: the case for one interaction radius for all particles, not for per-particle radii.

**Conservation conditions.** For a closed vessel with walls at rest, the interior mass computed with [`wall_mass`](@ref) and the grid volumes is conserved to round-off per species when

- All walls close their pairs, and pairs behind the outer ring are conservative, as in the bulk of a regular lattice with flat volumes and opposing face vectors. With first-order moment correction this condition includes the additional dissipation.
- The receiving sums are positive and the factors are unclipped.
- Plain interior particles keep their cached divergence weights. For fits that change with the particle order,
  this requires that MOOD leave the plain particles at full order.

With the default weights, when MOOD drops order on plain interior particles, the wall budget still uses cached reverse weights at the outer edge and omits the residual of pairs between plain particles. Correcting the near-wall defects can remove cancellation with that residual, so drift can increase or decrease relative to `main`. In ten-step Float64 runs its magnitude fell from $9.24\cdot10^{-4}$ to $7.08\cdot10^{-4}$ on a 32² Rusanov disc and from $4.49\cdot10^{-4}$ to $2.49\cdot10^{-4}$ in a 16² periodic channel with its other two sides closed. It rose from $1.97\cdot10^{-4}$ to $3.26\cdot10^{-4}$ on a 40² aligned disc in both precisions (rounded). The [verification table](@ref "Wall faces: mass budgets") also gives the increases in final drift at 28², 36² and 38².

On a static cloud with a linear divergence fit, [conservative plain-pair weights](@ref "Conservative plain-pair weights")
give the two slots of each plain pair opposite volume-weighted face vectors. MOOD retains these divergence weights
at every reconstruction order, and the wall budget reads the projected weights for the plain partners of the outer ring.
A successful projection resolves the plain-order-drop limitation documented in D30 and D33 for these fits.
Stationary closing walls, positive receiving sums and unclipped emission factors are still required.

A moving wall changes the content by the flux of its motion, which is wanted, and the residual handed back is the one relative to the wall (see "Moving walls"). In Float32 the round-off is that of the run, a few $10^{-8}$ of the content to $t = 0.5$ in the collisionless vessels of the [Verification](@ref "Wall faces: mass budgets") page; what a source term loses in its own arithmetic is not the walls'.

## For a physics package

A condition (the operator of a `MirrorBC`) that closes its pairs defines `closes_wall_pairs(op) = true` and [`wall_face`](@ref)`(op, eq)`, a bits value with what the kernels need of the wall. The equation says what the wall emits and what is conserved; the faces close the pairs with the run's numerical flux themselves (it has to be linear in the states, see "Scope"). The functions are called in the kernels, so they must not allocate:

| function | gives |
|:--|:--|
| [`wall_species`](@ref)`(eq)` | the number `L` of quantities conserved one by one |
| [`wall_mass`](@ref)`(eq, U)` | their values for a state (linear), `SVector{L}` |
| [`wall_emission`](@ref)`(face, eq, nothing)` | what the wall emits, up to its density per quantity (unit density by convention; zero: the wall cannot emit) |
| `wall_scale(eq, U, s)` | `U` with quantity `l` scaled by `s[l]`; only for `L > 1` (a mixture: each species' block by its factor) |

For a wall that moves, or whose emission depends on the gas (`wall_face_local(op) = true`):

| function | gives |
|:--|:--|
| `wall_local_face(face, eq, U_i, w)` | what the emission of the pairs of a particle needs of the wall besides the face of its tag (a bits value): for a kinetic wall its Maxwellian at the wall's velocity `w` next to the particle and, for a wall at the temperature of the gas, at the particle's temperature; once per particle and pass, and once on a zero state for its type |
| `wall_emission(face, eq, loc)` | the emission with the local face `loc` |

A static tag with a [`wall_velocity_field`](@ref) and prescribed temperature uses
`wall_local_face(face, eq, w::Space)`, with the projected velocity at the ghost foot. The geometry-versioned
cache stores its parameters and half fluxes by ghost. Each slot reads the entry for its ghost in both the
pair closure and the residual return. The field is incompatible with gas-dependent conservative faces,
moving pieces, and `shared_wall_tags`. Rebuild the flux and stepper when changing a closing tag's
velocity field or using a different equation with a field. Pass the original host equation to the
stepper and keep its data and derived kernel tables fixed for the lifetime of the cache. The
standard, whole-block and split-block steppers check the equation and live boundary conditions before
synchronizing moving pieces. Geometry preparation also checks that every field is on a static tag. The live checks
detect replacements made through bulk edits of the boundary map.
For bits operators, `wall_velocity_field`, `wall_face`, `wall_face_local` and `closes_wall_pairs`
must depend only on the operator's stored values and the fixed equation where applicable. To change
a parameter such as the rotation rate, replace the condition in the boundary map.
Custom conditions containing mutable data are rechecked even when their identity is unchanged.
A failed emission refresh invalidates the cache so it is rebuilt on the next use.

In the block pipeline (`wall_faces(…; blocks = true)`, the default for an equation of several blocks) `wall_species` and `wall_face` of a block equation default to those of its [`parent_equation`](@ref), `wall_local_face(face, eq, Y, N, nb, p, w)` reduces over the blocks of a particle (e.g. with the summed [`block_moments`](@ref)), `wall_emission(face, BlockOf(eq, b), loc)` gives one block of the emission, `wall_mass(::BlockOf, U)` is the scalar of the block's species and `wall_block_species(eq, b)` names it.

The closure of one pair can be checked on the host with `HyperCloudCore._wall_pair_ghost(flux, eq, face, U_i, c, dir[, loc, w])`, which gives the ghost side, the densities and what the particle sends (HyperCloud's tests do).

## Mirror transport with residual hand-back

Select `:mirror_handback` through [`wall_closure_mode`](@ref) on each active physical wall.
[`MirrorBC`](@ref) forwards the selection to its operator. The physics package supplies
[`mirror_handback_support`](@ref) and the existing emission hooks for a fixed-temperature,
fully accommodating diffuse wall. Periodic seams require no wall condition.

Other active tags may be open faces with [`FixedDirichlet`](@ref) or [`OutflowBC`](@ref)
(an inlet, an outlet, a reservoir face). Their ghosts hold boundary data, not a wall: their slots
stay ordinary boundary fluxes, outside the ledger (which books the interior pairs and the slots of
hand-back wall ghosts), and the emission skips them. Any other condition on an active tag is rejected: a pairwise
or mirror-only wall, a gas-temperature wall, another condition, or a tag without one. Both OutflowBC
and FixedDirichlet ghosts are fixed during a stage RHS, which is all the ledger relies on.

The streamed MUSCL2 flux pass reconstructs each ghost slot from the interior state and that slot's own
ghost state: the mirror state for a closing wall ghost, the boundary data for an open ghost. Each raw outward numerical mass flux through a hand-back wall ghost slot joins the interior-pair ledger, including
the flux through slots that have no capacity to receive a correction. For a ghost with
outward normal $n_g$, write $c_n = c_{pg}\cdot n_g$ and $v_n = v\cdot n_g$. The stage
uses $A = m(\max(v_n,0) U_p)$ and the cached $B = m(\min(v_n,0) E_g)$, where $U_p$ is
the stage center state and $E_g$ is unit-density emission at the ghost's foot. A slot with
$c_n A > 0$ and $c_n B < 0$ contributes capacity with coefficient $\gamma = c_n (-A/B)$
when that ratio is finite.

The outer ring and band hand their defects to the layer. The layer adds the physical entering
population $\mu_p\gamma\min(v_n,0)E_g$ to its flux. Emission uses the lab-frame transport
speeds and each slot's own ghost normal and wall parameters. A prescribed sliding velocity
changes the diffuse population. A constant slide must be tangent to every active normal of the
tag. For a curved patch use [`wall_velocity_field`](@ref), sampled and projected at each foot.

With reciprocal neighbours, positive mass quadrature, fixed MLS volumes and opposing volume-weighted
coefficients of the unbooked plain pairs, the return cancels the booked contribution of the closing wall
slots (the interior pairs and the hand-back wall ghost slots), so the volume-weighted transport mass rate
vanishes to roundoff at each complete stage when no open ghost slot carries flux. Sources contribute their own mass rates. Enable
`conservative_plain_weights = true` to project the plain weights when necessary (see
[Plain pairs without the projection](@ref) for running without it). The check covers
integrated mass in a closed domain. With open faces, the total transport mass rate equals the signed
mass flux through the open ghost slots to roundoff. This is a global balance: an individual wall has
no separate zero-flux guarantee, and individual wall ghost slots can carry raw mass. The wall can
exchange momentum and energy with the gas.

The factor $\mu$ of a layer row must lie in $[-1, \text{cap}]$ (`cap` of [`wall_faces`](@ref), 4 by
default). Hand-back never clips it: a stage whose factor leaves the interval fails with the row, the
factor and the bound it violates. A steep jump next to the walls, for example a reservoir state
against a different gas state at the corner where an open face meets a wall, can violate either
bound (in a channel between reservoirs a density jump of 1 against 0.5 at the inlet face gave
$\mu \approx -1.3$ next to the inlet corners). Start from a smooth state.

Use a static cloud and surface, a single discrete-velocity gas, streamed MUSCL2, and disabled MOOD.
Choose [`RusanovFlux`](@ref) or [`AlignedRusanovFlux`](@ref). At full reconstruction order both
sort the interface states by displacement, using the first nonzero component to break an axis tie.
If either endpoint drops reconstruction order, AlignedRusanov sorts by the directed divergence weight. The
ledger uses the actual ghost flux and the plain partner’s own flux at the edge of the outer ring. Both standard and block states can run on a host or on one KernelAbstractions
device. Block launch chunking is supported when the state and RHS remain available for the full
stage. Mixed wall policies, mixtures, partial accommodation, gas-temperature walls, moving or
free surfaces, grid movers, adaptivity, split devices, nonempty `shared_wall_tags` and partial
RHS computations are rejected.

Geometry setup requires one reciprocal slot with the opposite displacement for each interior
neighbor link. The displacement must be finite and have at least one nonzero component.
The center-flux term cancels when the divergence weights sum to zero over the complete
stored row, including ghost slots. For each axis, setup permits a residual of at most
`4n eps(T)` times the sum of the absolute weights in that axis, where `n` is the row's
slot count. This allowance covers summation and weight rounding at the scale of that
axis's flux. When enabled for hand-back, plain-pair projection refines its solve before
this check while preserving the linear moment and opposing-pair constraints.
A full-rank stencil can still fail when its fit leaves a larger residual, especially in
thin channels. The error reports the row, slot count and residual divided by the limit
for each axis. Try increasing the support radius or using more particle rows across the channel.

### Plain pairs without the projection

By default (`handback_plain_tolerance = :strict` of [`wall_faces`](@ref)) setup refuses a plain pair whose
volume-weighted coefficients $a = V_p c_{pq}$ and $b = V_q c_{qp}$ do not oppose to roundoff
($|a + b| \le 64\epsilon(T)\max(|a|, |b|)$), as on a jittered cloud or a 3-D cloud with varying MLS volumes
without the projection. A nonnegative real bound `tol` permits running such clouds without the projection. The
unbooked plain-pair fluxes then change the integrated mass at the rate

```math
-2 \sum_{\text{plain pairs}} \left[ a \cdot m(F^*_{pq}) + b \cdot m(F^*_{qp}) \right],
```

which the closure does not return, with $m(F^*_{pq})$ the mass part of the flux evaluated in the slot of $p$
towards $q$ (and $F^*_{qp}$ in the slot of $q$). When both slots evaluate the same interface flux
($F^*_{qp} = F^*_{pq}$, as with either flux at full reconstruction order) this is
$-2 \sum (a + b) \cdot m(F^*_{pq})$; AlignedRusanov sorts by the directed weight on rows of reduced order, so the two
slots can differ there. With open faces the total transport mass rate is then the signed open flux plus this
rate. Setup measures the relative plain-pair defect

```math
\text{rel} = \frac{\sum_{\text{plain pairs}} |a + b|}{\sum_{\text{plain pairs}} \tfrac12 (|a| + |b|)},
```

the normalisation of [`HyperCloudCore.conservation_defect`](@ref) restricted to the plain pairs (unordered pairs whose particles
are both outside the three wall rings). Both sums are accumulated in at least `Float64` and the ratio is rounded to
the grid's precision once. The closure warns once when `rel > tol` and at least one pair fails the strict test
(`rel == tol` does not warn; `Inf` never warns); the warning names the defect, the bound, the failing pairs and the
projection as the remedy. [`handback_plain_defect`](@ref) returns `rel` with the largest per-pair defect and the
pair counts (also under `:strict`), as measured by the last successful preparation. The value of
`handback_plain_tolerance` is always validated, also without hand-back tags, and has no effect on other wall
policies or on the projection flag of the scheme.

`rel` measures the geometry and the weights only. The drift also depends on the flow (no mass flux, no drift) and
on cancellation over the cloud, so `rel` does not bound it and the drift need not grow monotonically with `rel`.
Measured (closed 2-D BGK lid box, lid 0.1, Nv = 8², τ = 0.05, 25 % jitter, no projection): rel = 0.137 / 0.152 /
0.152 and a relative mass drift of −1.9e-5 / +6.2e-5 / −5.3e-5 per unit time at 16² / 32² / 64², not shrinking with
the resolution; in the collisionless test fixture, other jitter seeds of the same 32² cavity drift up to 4e-4 per
unit time. A jittered 3-D cloud behaves alike (rel 0.140 at 16³, drift 1e-5 to 1e-4 per unit time in the test
fixture). A lattice cloud whose pairs pass the strict test runs as under `:strict`, with rel at roundoff; a
roundoff-sized `rel` alone does not imply that every pair passes it. The bound only decides the warning: the run is
the same for every `tol`.

Hand-back checkpoints carry the MLS volume provenance as a Boolean. Restoring a checkpoint
without that provenance requires updating MLS volumes before using the policy. A malformed
provenance field is rejected before the restore changes the grid.

The closure fails the stage with a row diagnostic if a residual lacks a receiver, a factor would
leave `[-1, cap]`, or emission produces a nonfinite RHS. At zero receiving capacity it permits a residual up to $64\epsilon(T)V_p$ in
unit-density, unit-rate units. The factor bound offers no positivity guarantee for the corrected
transport update.

This mode is opt-in. It stores one scalar per particle for the ghost entering half and one scalar per packed
near slot, including slot padding. Standard states also tabulate the equation's axis speeds and mass weights once.
Block states reuse the block tables. A layer capacity pass replaces the pairwise half-flux and
pair-flux passes. It reads the center population across all blocks for each eligible ghost slot. Stage validation
reduces status before and after emission on a device. Relative performance against pairwise closure
depends on the stencil, quadrature and backend.

## Mass budget trace

Attach `wall_mass_trace!(observe, walls)` to the configured stepper's `WallFaces` flux to
sample signed transport mass rates of the pairwise closure (the trace refuses `:mirror_handback` walls and split
block states). `sample.plain` is the part the closure never booked,
`sample.band` is its booked outward flux with the sign reversed, and `sample.emission` is what
the second pass returned. The handover, receiving-sum, clip and emission errors add up to
`sample.band + sample.emission`. Counts of receiving sums and the booked flux are indexed by
role plus one, in order plain, band, layer and outer ring. Failed closing slots are counted per
species and patch. The geometry summary gives the sum of norms of the plain-pair face-vector
defects. The fit and volume terms use the decomposition
`2Vᵢcᵢⱼ + 2Vⱼcⱼᵢ = (Vᵢ+Vⱼ)(cᵢⱼ+cⱼᵢ) + (Vᵢ−Vⱼ)(cᵢⱼ−cⱼᵢ)`.
The fit and volume vectors can cancel before the norm of their sum is taken.

For a fixed grid, multiply each stage's latest sample by its explicit tableau weight and the step
size. The sum is the transport contribution to the change in `Σ Vρ`. A partial MOOD evaluation
replaces that stage's earlier sample. Collision and any other sources need their own budget.
The standard pipeline requires an empty explicit source tuple when tracing. The single-device
block pipeline tracks explicit source increments separately when MOOD can reuse rows.
Split block runs retain their usual source and MOOD phases.
Use `unmatched_wall_mirrors` separately to test point-cloud symmetry. It works with both closing
walls and ordinary ghost boundaries and supports nonzero reflection centres at tight tolerances.
The trace copies device data to the host when enabled.

On the block pipeline, `patch_moments = true` additionally replays the wall slots and reports
their signed moment rates in `sample.patches.base[tag]` and
`sample.patches.emission[tag]`. Each vector uses the equation's linear `block_moments`
ordering. For BGK walls at rest, the energy entry gives the heat transfer and
there is zero mechanical wall work. The patch rates contain the wall exchange itself.
The interior pair defects are in the global mass trace.

## API

```@docs
WallFaces
wall_faces
wall_mass_trace!
unmatched_wall_mirrors
closes_wall_pairs
wall_closure_mode
mirror_handback_support
mirror_handback_velocity
handback_plain_defect
wall_face
wall_species
wall_mass
wall_emission
HyperCloudCore.wall_scale
HyperCloudCore.wall_block_species
HyperCloudCore.wall_face_local
HyperCloudCore.wall_local_face
```
