# Wall Faces

A wall is represented by boundary particles behind it, the ghosts, whose states a [`MirrorBC`](@ref) sets from the mirror image of the interior (see [Boundary Conditions](@ref)). For a wall that has to hold a gas this has a defect that no choice of the ghost state repairs. `WallFaces` treats the pairs with such ghosts differently, and with it the content of a closed vessel stays what it is.

## The mass budget of the scheme

With the face vectors $S_{ij} = 2 V_i c_{ij}$ of the divergence weights (they sum to zero over the stencil of a particle) and no volume for a ghost, the content $\sum_i V_i U_i$ of the interior changes by

```math
\frac{d}{dt}\sum_i V_i U_i \;=\; -\sum_i \sum_{\text{ghosts } g} S_{ig}\cdot F^*_{ig} \;-\; \sum_{\text{pairs of interior particles}} (S_{ij} + S_{ji})\cdot F^*_{ij}
```

exactly. A wall holds the mass when both sums vanish for it.

- **The pairs with the ghosts.** A ghost carries one state: the mirror image across its face, and for a kinetic wall an emission that is balanced along the normal of that face at its wall point. The flux through a pair has the pair's own direction and weight. The two do not match anywhere exactly, and next to a corner they have nothing to do with each other: a ghost is also the neighbour of particles on the other face's side, and through such a pair gas is exchanged between the two sides of the corner through the solid. On the orifice of the mixture study (a vessel whose separating wall has an opening) 86 % of the scheme's mass rate went through the 4 % of the ghost pairs whose connecting line crosses another face than the one the ghost mirrors.
- **The pair defects of the interior.** $S_{ij} + S_{ji}$ vanishes on a lattice with uniform volumes and lives where the volumes vary, which is next to the walls (the volumes of a quadrature are smaller there: half a cell for a particle on the wall).

## What `WallFaces` does

[`wall_faces`](@ref) wraps the scheme's numerical flux when a condition of the grid closes its pairs ([`closes_wall_pairs`](@ref)); otherwise it returns the flux as it is, and nothing changes.

1. **Every pair with a ghost of such a wall is a wall face of its own.** The particle's side of the pair is the particle's own state $U_i$, the ghost's side the wall's emission $E$ ([`wall_emission`](@ref), given by the physics package) with the density that returns what the particle sends through *this* pair. The faces compute that density from the run's numerical flux: with the states sorted per axis as the flux pass sorts them,

   ```math
   a = \mathrm{mass}\big[c\cdot F^*(U_i, 0)\big], \qquad b = \mathrm{mass}\big[c\cdot F^*(0, E)\big], \qquad \lambda = -\frac{a}{b},
   ```

   $a$ what the particle sends, $b$ what the wall sends, and for a flux that is linear in the states the mass flux $a + \lambda b$ of the pair is zero by construction, whatever the direction of the pair and wherever the ghost sits. A pair with $a \le 0$ or $b \ge 0$ cannot be closed (the weights of a one-sided stencil can point that way) and keeps $U_i$ on both sides. Both numbers are sums over the axes of the half mass fluxes $\mathrm{mass}[F^*_d(U, 0)]$ and $\mathrm{mass}[F^*_d(0, U)]$ of the two states (per conserved quantity), which a pass before the flux pass evaluates once per layer particle; the pass of the wall pairs gets $\lambda$ of a pair from $2D$ numbers per side and quantity. The ghost's state enters the fluxes no more; it still enters the gradients of its neighbours and the stencils of the limiter and of MOOD.
2. **The pair defects next to the wall are handed back through the wall's emission.** With the residual of a band particle $q$ (an interior particle with a layer particle in its stencil; a layer particle has a ghost of a closing wall in its stencil) and what a layer particle $p$ receives from the wall,

   ```math
   r_q = \mathrm{mass}\Big[\sum_j \sigma_{qj}\,(S_{qj} + S_{jq})\cdot F^*_{qj}\Big], \qquad e_p = 2 V_p \sum_g a_{pg},
   ```

   ($\sigma = \tfrac12$ inside the band, 1 at its edge; $a_{pg}$ what $p$ sends through its pair with $g$), the emission into $p$ is scaled by $1 + \mu_p$,

   ```math
   \mu_p = \sum_{q \in \{p\}\cup\,\text{stencil}(p),\ \text{layer}} \frac{\tilde r_q}{Z_q}, \qquad Z_q = \sum_{p' \in \{q\}\cup\,\text{stencil}(q),\ \text{layer}} e_{p'},
   ```

   where $\tilde r$ are the residuals after the band particles outside the layer have handed theirs to the layer particles of their stencil. So $\sum_p \mu_p e_p = \sum_q r_q$: the layer gets back what the band lost. The pieces of the budget do not vanish particle by particle for a consistent solution (they cancel over the depth of the layer), which is why the factor is spread over the stencil; $\mu$ is kept in $[-1, \text{cap}]$ (a wall emits no less than nothing).

The scaled emission is the scheme's own divergence of the emitted parts: it is contracted with the slot weights the flux pass took (the cached fit, or the dynamic fit of a particle MOOD lowered). MOOD's partial passes recompute the fluxes of some particles of a stage: the residuals of those are recomputed, the factors of all, and the others get the difference to the factor their right-hand side holds.

**The passes.** On a device every hook of the walls compiled into MUSCL's flux kernel costs registers and local memory in each of its work-items, so the flux kernel carries no wall state of the pairs with the ghosts:

| pass | over | does |
|:-----|:-----|:-----|
| half fluxes (and local faces) | the layer | the half mass fluxes of the particle's state (block pipeline: summed over its blocks); next to a wall with local faces its local face and the half fluxes in the frame of the normal motion of its nearest ghost of such a wall (a launch of its own) |
| half fluxes of the pairs with their own frame | the (layer particle, slot) pairs | with moving walls only: the local face and the half fluxes of a pair whose ghost has another frame than the particle's nearest one, stored per slot (one work-item per pair) |
| flux pass, away from the walls | role 0 | the flux the faces wrap, as without walls |
| flux pass, next to the walls | band and layer | the same flux; the slots of the ghosts of closing walls are skipped, and the residual of the interior pairs is accumulated |
| wall pairs | the layer (whose fluxes are computed) | per slot of a ghost of a closing wall: the density of the emission from the half fluxes, the pair's flux difference $c \cdot (F^*(U_i, \lambda E + \chi U_i) - F(U_i))$ added to the right-hand side, what the particle sends, and what a pair that cannot be closed carries into the residual |
| factors | band and layer | $Z$, the handing over and $\mu$ (three passes) |
| emission | the layer | $c \cdot F^*(0, \mu \lambda E)$ per slot of a ghost of a closing wall, subtracted from the right-hand side |

The wall pairs and the emission loop over the particle's slots directly (no reconstruction, no MOOD order, no scheme dispatch); on a device they run, like the flux pass, once for the particles with the cached fit and once for the others (whose dynamic fit they factorise themselves).

**The volumes have to be a quadrature up to the wall.** What is conserved is $\sum V U$ with the grid's volumes. The default [`ShepardVolumes`](@ref) give a particle on a wall a whole cell, and their content is not the mass: in a 1-D tube next to a hot wall it is conserved to round-off while the mass by the trapezoid rule changes by $4.6\cdot10^{-3}$ at 50 particles (and by $6.9\cdot10^{-5}$ with MLS volumes). Use [`MLSVolumes`](@ref) (`:volumes => :mls` in the `Grid` namespace).

## Moving walls

The walls may move ([Moving Boundaries](@ref), [Free bodies](@ref)); the interior cloud stays where it is. Between two sweeps of the region the volumes $V_i$ are fixed, so the content $\sum V U$ of the cloud changes by what the wall's motion sweeps: for a region $\Omega(t)$ whose wall moves with the velocity $w$ and lets nothing through,

```math
0 = \frac{d}{dt}\int_{\Omega(t)} n \;=\; \int_{\Omega} \partial_t n \;+\; \oint n\,(w\cdot\nu)\,dA ,
```

with $\nu$ the outward normal: the content of the fixed volumes changes by $-\oint n\,(w\cdot\nu)\,dA$, and the sweep (`sweep_boundaries!`: the volumes follow the region, the states of the particles that stay do not change) then takes away or adds the volume the wall has covered or uncovered. Only the **normal** speed $w\cdot\nu$ enters: a wall that slides along itself sweeps nothing, whatever the gas does next to it. Its velocity belongs in what it emits (the Maxwellian at its velocity drifts with it, item 3), not in the balance of the pairs.

### What a pair carries

The scheme's budget hands the boundary term to two kinds of pairs, the pairs with the ghosts and the pair defects $S_{ij} + S_{ji}$ of the interior next to the wall. For a constant vector $a$ the zero-sum weights give $\sum_g S_{ig}\cdot a + \sum_{\text{band}} (S_{ij} + S_{ji})\cdot a$ = the discrete $\oint a\cdot\nu\,dA$ over the wall (the band ends where the weights are those of the lattice and the defects vanish). Neither kind is normal one by one: a slot weight $c$ points along its pair, to the ghosts beside the particle too, and the defects next to a corner point along the wall. A pair that carries $c\cdot w\,\bar n$ of the whole velocity therefore carries a tangential flux, and summed over the wall these do not cancel. So the swept flux has to be put on the normal motion alone:

```math
w_n = (w_g\cdot\nu_g)\,\nu_g ,
```

with $g$ the pair's own ghost, $\nu_g$ its outward unit normal (the normal of the face it mirrors, moved with the piece) and $w_g$ the velocity of the ghost's piece at the ghost (for a rigid motion $w_g\cdot\nu_g$ is the normal speed of the ghost's wall point: a disc spinning about its centre gives zero). Every pair has its own frame: next to a corner of two walls, or of two faces of a body, the pairs of one particle are closed in different frames.

1. **The pair is closed in the frame of its ghost's normal motion.** $a$ and $b$ are the half mass fluxes of the flux of `ALEFrame(eq, w_n)`, $b$ with the emission of the ghost's wall, so what the particle sends *relative to the advancing or receding wall* returns, $\lambda = -a/b$. For a discrete-velocity transport that is the impermeability of a diffuse wall, up to the direction of the face vector: the velocities that hit the wall are those with $(v - w)\cdot\nu > 0$, and the wall emits the others, while the pair selects per axis with the signs of its face vector (for an oblique $c$ a velocity node with $(v - w)\cdot\nu < 0$ can count as sent by the particle). In the frame of the cloud the pair then carries $c\cdot F^*(U_i, \lambda E) = (c\cdot w_n)\,n^* + c\cdot(F^*_{\text{lab}} - F^*_{\text{frame}} - w_n n^*)$, with $n^* = \tfrac12(n_i + \lambda n_E)$ the density of the gas at the wall: the swept flux of the wall's normal motion, plus the difference of the flux's dissipation between the two frames (for the Rusanov flux with a common bound $\alpha$ per axis $(\alpha_{\text{lab}} - \alpha_{\text{frame}})(n_L - n_R)/2$, for the exact upwind flux of a discrete-velocity model the velocity nodes between 0 and $w_n$; in the advancing-lid test below $-0.65$ of a swept $3.75$). Of the tangential motion it carries nothing; that is in the emission (the Maxwellian at the wall's velocity drifts with it, see below). A pair that cannot be closed keeps $U_i$ on both sides and puts what it carries beyond its share, $c\cdot(F(U_i) - w_n\,n_i)$, into the residual of its particle.
2. **The residual of the interior pairs leaves out the normal motion**: that of $F^* - w_n\,n^*$, with the mean density $n^* = \tfrac12(n_L + n_R)$ of the two interface states (two reconstructions of the gas at the pair's midpoint) and $w_n$ of the ghost nearest to the band particle (of the layer particle nearest to it that has one, for a band particle outside the layer). The defects carry their share of the swept flux, which has to stay: handed back, a piston lost 2.3 % of the gas it compressed where the mirrored ghosts lose 0.5 %. An interior pair belongs to no wall, and the residual of a particle is one sum handed back through the emission of all walls next to it, so next to a corner of two walls with different normal motions the swept share of the defects is taken with the nearest wall's $w_n$: what moves between the two walls' shares there is not defined by the closure (the handing back stays exact).
3. **The residuals are handed back with what the emission adds**: the weights $e_p = 2V_p\sum_g (-\lambda_{pg} b^{\text{run}}_{pg})$, with $b^{\text{run}}$ what the pair's wall sends with the run's flux (the emission pass adds $\mu_p$ times that), which differs from $b$ in the wall's frame by the normal motion; at a wall at rest the two are the same and $e_p = 2V_p\sum_g a_{pg}$ as before. With $b^{\text{run}}$ of each pair's own emission $\sum_p \mu_p e_p = \sum_q r_q$ holds also next to several walls of different emissions.

The content of the cloud then changes per right-hand side by

```math
\frac{d}{dt}\sum_i V_i U_i \;=\; -\sum_{\text{closed pairs}} 2V_i\, c\cdot F^*(U_i, \lambda E) \;-\; \sum_{\text{open pairs}} 2V_i\,(c\cdot w_n)\,n_i \;-\; \sum_{\text{band}} \big((S_{ij} + S_{ji})\cdot w_n\big)\,n^* \;+\; \delta ,
```

where the handing back is exact ($\sum_p \mu_p e_p = \sum_q r_q$ to round-off, $10^{-15}$ in every case below, also at the corner of two moving walls with different emissions) as long as the factor's bounds cut nothing, the flux is linear in the states and the neighbour lists are symmetric. Of the tangential motion nothing enters; at a wall at rest $w_n = 0$ and everything is as before, bit for bit; a wall sliding along itself is that wall at rest with its own emission (the test wall, whose emission does not move: the same right-hand side bit for bit). The closed pairs carry the swept flux of item 1 and the frames' dissipation difference; the open pairs keep their share of the swept flux with the particle's density. $\delta$ is what the closure does not see; with the default scheme (no moment correction) and on a lattice whose walls lie on lattice lines it is round-off. Measured on the right-hand side of the test transport (Rusanov, $\Delta x = 1/16$, a pulse in the gas; unnormalised rates, of right-hand sides of order 1–6):

| outside the closure | where | size |
|:--|:--|--:|
| pairs with a zero component of their distance (sorted the other way round from the other side, see "Scope") | a lid whose ghosts sit half a spacing outside, order 1 / MUSCL2; the corner of two moving walls, MUSCL2 | $1.3\cdot10^{-4}$ / $-7.1\cdot10^{-5}$; $8.1\cdot10^{-4}$ |
| pair defects outside the band | a static lid 0.6 spacings off the lattice, MUSCL2; a jittered cloud (0.15), order 1; the rotating bar, MUSCL2 | $6.5\cdot10^{-4}$; $-1.1\cdot10^{-3}$; $-4.8\cdot10^{-5}$ |
| the moment correction of a first-order scheme (`moment_correction = true`): its terms are not in the residuals | the jittered oblique lid, order 1 | $+1.80$ (right-hand side 3.99 against 2.19 without) |

and, inside the budget but not swept flux: the open pairs' share, $-2.10$ from six open pairs of the 1-D piston (MUSCL3, stencil radius 3.5), $-2.18$ from 890 of the oblique lid; the dissipation difference of the closed pairs, $-0.65$ of $3.75$ (advancing lid, MUSCL2).

*Up to 0.10.1 the pairs were closed in the frame of the whole velocity* $w$ (the velocity between the particle and its nearest ghost, of any wall: at a corner of two moving walls a pair was closed in the frame of the other wall), the band's residual left out $w\,n^*$, and the handing back used the weights of the wall's frame. A gas at rest under a lid sliding with half the thermal speed gained 5.6 % of its content per unit time (MUSCL2; 6.4 % with MUSCL3), with HyperCloud's BGK flux as much as with the generic Rusanov flux of the test transport, and hardly less on a finer cloud. In 1-D the normal motion is the motion, and the pistons close as before; the weights of the handing back changed their mass by about $10^{-4}$.

*Why not the particle's density.* Closing the balance $a + \lambda b = (c\cdot\nu)(w\cdot\nu)\,n_i$ with the run's flux carries the swept flux with the density of the particle instead of that of the gas at the wall. It is as conservative, but a piston that compresses the gas sweeps the wrong amount at first order: HyperCloud's piston into a gas at rest (150 particles, $t = 1$) changed its mass by $-1.1\cdot10^{-3}$ instead of $+5\cdot10^{-4}$.

### The emission and the passes

The wall's emission is made per particle where it depends on the wall's velocity or on the gas ([`wall_local_face`](@ref HyperCloudCore.wall_local_face); a condition says that its face depends on the gas with [`wall_face_local`](@ref HyperCloudCore.wall_face_local), the tags of moving pieces always have such faces): once per layer particle and pass, at the velocity $w$ of the wall's piece between the particle and its nearest ghost of such a wall. The pass of the half fluxes stores, per such particle, the half fluxes of its state and of its emission in the frame of that ghost's $w_n$ and those of its emission with the run's flux. They serve every pair whose ghost has the same wall, the same velocity at the pair and the same $w_n$ (a flat face that translates, a wall at rest); a pair with another ghost (the other wall at a corner, the other face of a body, a rotating or curved moving wall) has its own local face, at the point between the particle and its ghost, and its own half fluxes, which a launch over the (layer particle, slot) pairs after the pass of the layer stores per neighbour slot (with moving walls only: 3H numbers and a local face per slot) for the passes of the wall pairs and of the emission to read. (One work-item per pair: in the work-item of its particle the pairs of a rotating body ran one after the other, up to 13 local faces and half fluxes, each summed over all blocks; on a V100 that launch took 10 to 15 times as long as with the nearest ghost alone.) The velocity of the piece is refreshed before every pass (a free body's changes from step to step).

The stepper runs its moving-grid path for moving pieces, with the frame velocity zero for the interior particles: the faces see the equation itself there.

What stays first order is the bookkeeping of the region: the sweep's volumes follow the region in steps (a quadrature point is covered at some instant), so $\sum V U$ of a snapshot carries the content of up to a quarter spacing along the moving faces, and the content of what a wall covers or uncovers is interpolated, not transported.

## Results

With the wall faces the vessel of the orifice keeps its content to about $10^{-4}$ ($10^{-3}$ without a limiter) where the mirrored ghosts lose or gain percents, the mass error of a hot-wall tube becomes second order instead of first, and the content no longer depends on where the cloud puts its particles relative to the walls. The tables (a hot-wall tube, the orifice vessel of the mixture study, a piston, a free body in a lid-driven cavity) are on the [Verification](@ref "Wall faces: mass budgets") page, the cost on the [Benchmarks](@ref "Cost of the wall faces") page.

## Scope

A static interior cloud (a grid mover is refused); the walls may be at rest or move, as prescribed pieces or free bodies. MUSCL schemes, the standard and the block pipeline on one device (not yet on a state split over devices). The physics package decides which conditions close their pairs and what a wall emits.

Two assumptions of the closure, met by the kinetic models it was written for:

- **A flux linear in the states.** The closure evaluates the scheme's numerical flux with one side set to zero, `F*(U_i, 0)` and `F*(0, E)`, and the emission pass `F*(0, μ λ E)` on top of the right-hand side of the flux pass. That splits a pair's flux exactly only for a flux that is linear in the states (the upwind transport of a discrete-velocity model). For a nonlinear equation (Euler, Burgers) the split is wrong, and `F*(0, ·)` may not be defined (the wave speed of a zero density); use the ordinary ghost conditions there. [`wall_faces`](@ref) checks the flux on the emission of every wall at rest (and on the emission of a zero state's local face) and refuses a flux that is not linear there.
- **Symmetric neighbour lists.** The residual of an interior particle is handed to the layer particles in its stencil, and each layer particle collects what is handed to it over its own stencil. The sums agree only if every particle in a stencil also has the other in its own: the case for one interaction radius for all particles, not for per-particle radii.

Two more are met on a lattice whose walls lie on lattice lines, and not exactly elsewhere: the residual counts every interior pair with the flux its band particle computed, which is the partner's only where the pass sorts the pair's states the same way from both sides (a pair with a zero component of its distance is sorted the other way round from the other side, and that component's flux differs where the weights are not mirror symmetric), and it counts the defects of the band only (a wall off the lattice, a moving piece whose ghosts sit half a spacing outside, ghosts that slid along the wall change which particles see a ghost, while the volumes vary deeper into the cloud). On the lid of the tests: a gas with a pulse under a lid at rest whose ghosts sit half a spacing outside keeps its content to 5e-7 per unit time, and a wall a little off the lattice (0.6 spacings above the last row) to 3e-3.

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

In the block pipeline (`wall_faces(…; blocks = true)`, the default for an equation of several blocks) `wall_species` and `wall_face` of a block equation default to those of its [`parent_equation`](@ref), `wall_local_face(face, eq, Y, N, nb, p, w)` reduces over the blocks of a particle (e.g. with the summed [`block_moments`](@ref)), `wall_emission(face, BlockOf(eq, b), loc)` gives one block of the emission, `wall_mass(::BlockOf, U)` is the scalar of the block's species and `wall_block_species(eq, b)` names it.

The closure of one pair can be checked on the host with `HyperCloudCore._wall_pair_ghost(flux, eq, face, U_i, c, dir[, loc, w])`, which gives the ghost side, the densities and what the particle sends (HyperCloud's tests do).

## API

```@docs
WallFaces
wall_faces
closes_wall_pairs
wall_face
wall_species
wall_mass
wall_emission
HyperCloudCore.wall_scale
HyperCloudCore.wall_block_species
HyperCloudCore.wall_face_local
HyperCloudCore.wall_local_face
```
