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

   $a$ what the particle sends, $b$ what the wall sends, and for a flux that is linear in the states the mass flux $a + \lambda b$ of the pair is zero by construction, whatever the direction of the pair and wherever the ghost sits. A pair with $a \le 0$ or $b \ge 0$ cannot be closed (the weights of a one-sided stencil can point that way) and keeps $U_i$ on both sides. Both numbers are sums over the axes of the half mass fluxes $\mathrm{mass}[F^*_d(U, 0)]$ and $\mathrm{mass}[F^*_d(0, U)]$ of the two states (per conserved quantity), which a pass before the flux pass evaluates once per layer particle; the flux pass gets $\lambda$ of a pair from $2D$ numbers per side and quantity. The ghost's state enters the fluxes no more; it still enters the gradients of its neighbours and the stencils of the limiter and of MOOD.
2. **The pair defects next to the wall are handed back through the wall's emission.** With the residual of a band particle $q$ (an interior particle with a layer particle in its stencil; a layer particle has a ghost of a closing wall in its stencil) and what a layer particle $p$ receives from the wall,

   ```math
   r_q = \mathrm{mass}\Big[\sum_j \sigma_{qj}\,(S_{qj} + S_{jq})\cdot F^*_{qj}\Big], \qquad e_p = 2 V_p \sum_g a_{pg},
   ```

   ($\sigma = \tfrac12$ inside the band, 1 at its edge; $a_{pg}$ what $p$ sends through its pair with $g$), the emission into $p$ is scaled by $1 + \mu_p$,

   ```math
   \mu_p = \sum_{q \in \{p\}\cup\,\text{stencil}(p),\ \text{layer}} \frac{\tilde r_q}{Z_q}, \qquad Z_q = \sum_{p' \in \{q\}\cup\,\text{stencil}(q),\ \text{layer}} e_{p'},
   ```

   where $\tilde r$ are the residuals after the band particles outside the layer have handed theirs to the layer particles of their stencil. So $\sum_p \mu_p e_p = \sum_q r_q$: the layer gets back what the band lost. The pieces of the budget do not vanish particle by particle for a consistent solution (they cancel over the depth of the layer), which is why the factor is spread over the stencil; $\mu$ is kept in $[-1, \text{cap}]$ (a wall emits no less than nothing).

The scaled emission is the scheme's own divergence of the emitted parts, computed by the same flux pass in an emission mode, so it takes the weights the pass took (the cached fit, the dynamic fit of a particle MOOD lowered, the buffered fit). MOOD's partial passes recompute the fluxes of some particles of a stage: the residuals of those are recomputed, the factors of all, and the others get the difference to the factor their right-hand side holds.

**The volumes have to be a quadrature up to the wall.** What is conserved is $\sum V U$ with the grid's volumes. The default [`ShepardVolumes`](@ref) give a particle on a wall a whole cell, and their content is not the mass: in a 1-D tube next to a hot wall it is conserved to round-off while the mass by the trapezoid rule changes by $4.6\cdot10^{-3}$ at 50 particles (and by $6.9\cdot10^{-5}$ with MLS volumes). Use [`MLSVolumes`](@ref) (`:volumes => :mls` in the `Grid` namespace).

## Moving walls

The walls may move ([Moving Boundaries](@ref), [Free bodies](@ref)); the interior cloud stays where it is. Three things change for a wall that moves with the velocity $w$:

1. **The pair is closed in the frame of the wall.** $a$ and $b$ are the half mass fluxes of the flux of `ALEFrame(eq, w)`, so what the particle sends *relative to the wall* returns. For a discrete-velocity transport that is the impermeability of a diffuse wall in its own frame: the velocities that hit the wall are those with $(v - w)\cdot n > 0$, and the wall emits the others. The pair then carries, in the frame of the cloud, the flux of the wall's motion: the gas in front of an advancing wall is compressed by it. The content $\sum V U$ of the cloud changes by this flux between the sweeps of the region, which take the swept volume away (`sweep_boundaries!`: the volumes follow the region, the states of the particles that stay do not change). A pair that cannot be closed puts its flux relative to the wall, $c\cdot(F(U_i) - w\,n_i)$, into the residual of its particle. (Up to 0.9 the physics package closed the pair with the velocities split at 0 and the flux of the wall's motion subtracted; the two differ only for velocity nodes between 0 and $w_d$. None lie there in the pistons below, which give the same runs; at 0.5 on the same grid of 16 velocities the mass change of the piston becomes $+3.7\cdot10^{-3}$ instead of $+6.7\cdot10^{-3}$, that of the receding one $+4.7\cdot10^{-3}$ instead of $+3.8\cdot10^{-3}$.)
2. **The residual of the interior pairs is that of the flux relative to the wall**, $F^* - w\,n^*$ with the mean density $n^* = \tfrac12(n_L + n_R)$ of the two interface states and $w$ the velocity of the wall's piece at the pair. The pair defects next to a wall carry a part of the boundary term (in 1-D about 8 % of the wall's measure, the pairs with the ghosts the rest). At a wall at rest that part meets a flux that vanishes at the wall. At a moving wall it carries its share of the flux of the wall's motion, which has to stay: handed back, a piston lost 2.3 % of the gas it compressed where the mirrored ghosts lose 0.5 %. A gas that moves with the wall has no residual at all in the wall's frame.

   *Why two densities.* Both are the density that the flux in the wall's frame implies, $F^*_w = F^* - w\,n^*$. The two states of an interior pair are reconstructions of the gas at the same point, which differ by the reconstruction's jump: there the mean is that density up to $O(w\,|U_R - U_L|)$ (for the upwind flux of a discrete-velocity model the frame splits the velocities at $w$ instead of 0) and costs no second flux evaluation per pair. The two states of a wall pair are a gas and a half-range emission: the mean of their densities is wrong at first order in $w$ (for HyperCloud's diffuse wall moving with 0.2 into a gas at rest the mean is 8 % below the density of the gas at the wall, the velocities that hit the wall from the gas and the others from the wall; 8 % above it for a receding wall), so the wall pair takes the frame's flux itself.
3. **The wall's emission is made per particle** where it depends on the wall's velocity or on the gas ([`wall_local_face`](@ref HyperCloudCore.wall_local_face); a condition says that its face depends on the gas with [`wall_face_local`](@ref HyperCloudCore.wall_face_local), the tags of moving pieces always have such faces): once per layer particle and pass, at the velocity $w$ of the wall's piece between the particle and the wall's nearest ghost, which is also the frame its pairs with the ghosts of such walls are closed in. The velocity of the piece is refreshed before every pass (a free body's changes from step to step); the residual of a pair takes the velocity at the pair's midpoint.

The stepper runs its moving-grid path for moving pieces, with the frame velocity zero for the interior particles: the faces see the equation itself there. A pair that cannot be closed (the weights of a one-sided stencil can point the wrong way) puts what it carries relative to the wall into the residual of its particle, at walls at rest too (that changed nothing measurable: such pairs carry little).

What stays first order is the bookkeeping of the region: the sweep's volumes follow the region in steps (a quadrature point is covered at some instant), so $\sum V U$ of a snapshot carries the content of up to a quarter spacing along the moving faces, and the content of what a wall covers or uncovers is interpolated, not transported.

## What was measured

With HyperCloud's BGK models and `diffuse_wall(…; conservative = true)`; MLS volumes.

**A tube between a cold and a hot diffuse wall** (1-D, MUSCL2, ARS222, no limiter; the mass by the trapezoid rule, the temperature at the hot wall, which tends to about 1.905):

| particles | 50 | 100 | 200 | 400 |
|:--|:--|:--|:--|:--|
| mass change, mirrored ghosts | $+6.97\cdot10^{-3}$ | $+3.60\cdot10^{-3}$ | $+1.89\cdot10^{-3}$ | $+9.8\cdot10^{-4}$ |
| mass change, wall faces | $-6.9\cdot10^{-5}$ | $-2.1\cdot10^{-5}$ | $-6.4\cdot10^{-6}$ | $-1.9\cdot10^{-6}$ |
| wall temperature, mirrored ghosts | 1.823 | 1.850 | 1.869 | 1.881 |
| wall temperature, wall faces | 1.861 | 1.874 | 1.883 | 1.889 |

First order becomes second, in the standard and in the block pipeline alike ($\sum V U$ itself is constant to round-off), and the wall temperature is closer to its limit at every resolution.

**The orifice vessel of the mixture study** (2-D, a chamber emptying through an opening into a chamber at $10^{-4}$ of its density, jittered cloud, $\Delta x = 1/55$; the content of the vessel, and what is left in the chamber, whose reference value from a conservative semi-Lagrangian scheme is 0.979 for helium):

| run | walls | content | chamber | error of the argon velocity |
|:--|:--|:--|:--|:--|
| single gas, limiter, 83 × 55 particles | mirrored ghosts | −2.01 % | 0.928 | |
| | wall faces | −0.013 % | 0.959 | |
| the same on 82 × 55 | mirrored ghosts | +2.82 % | 0.951 | |
| | wall faces | +0.016 % | 0.956 | |
| He–Ar mixture (helium), limiter | mirrored ghosts | −2.07 % | 0.931 | 20.2 % |
| | wall faces | −0.012 % | 0.961 | 20.3 % |
| mixture, `MOODk`, `EPD1` | mirrored ghosts | −1.36 % | 0.935 | 31.2 % |
| | wall faces | −0.005 % | 0.959 | 31.3 % |
| mixture, admissibility alone (`MOODPAD`) | mirrored ghosts | **+4.18 %** | 0.993 | 7.4 % |
| | wall faces | +0.10 % | 0.963 | 11.1 % |

- The content of the vessel no longer depends on where the cloud puts its particles relative to the walls (one column of particles changed its sign before), and the chamber drains at nearly the same rate on both clouds.
- The unlimited scheme gained 4 % of helium at the mirrored ghosts, with densities above the initial one; with the wall faces it gains 0.1 %. What a criterion that leaves the wall layer alone is worth can only be measured on such a wall.
- Runs without a limiter keep the content to $10^{-3}$ rather than $10^{-4}$, and their temperature still undershoots at trace densities next to a wall that faces the vacuum: that is the scheme's, not the wall's.
- Cost: the limiter run of the mixture took 35 % longer at this resolution, where a quarter of the particles are layer particles (the wall's Maxwellian is evaluated for every pair with a ghost and block, and the emission pass is a second flux pass over the layer). The share of the layer falls with the resolution.

**A piston closing a tube** (1-D, the wall at the gas temperature moves with 0.2 into a gas at rest until the shock has come back from the end wall, $t = 1$; MUSCL2, ARS222, no limiter; the mass by the trapezoid rule up to the faces):

| particles per unit length | 50 | 100 | 200 | 400 |
|:--|:--|:--|:--|:--|
| mass change, mirrored ghosts | $-9.2\cdot10^{-3}$ | $-5.0\cdot10^{-3}$ | $-2.6\cdot10^{-3}$ | |
| mass change, wall faces | $+1.3\cdot10^{-3}$ | $+4.3\cdot10^{-4}$ | $+1.9\cdot10^{-4}$ | $+8.6\cdot10^{-5}$ |

The rest is first order and bounded: it appears while the wall starts to move and does not grow (the same with half the time step and with a smooth start; an offset of 0.03 spacings in where the wall is for the gas). At 100 particles a receding piston: $+4.3\cdot10^{-3}$ before, $+1.1\cdot10^{-3}$ with the faces; a piston at twice the gas temperature: $-2.6\cdot10^{-3}$ and $+7\cdot10^{-5}$; a piston at the temperature of the gas (`diffuse_wall(:gas; conservative = true)`): $-4.5\cdot10^{-3}$ and $+4.1\cdot10^{-4}$; a nearly collisionless gas: $-3.4\cdot10^{-3}$ and $+8.5\cdot10^{-4}$.

**A free body in a lid-driven cavity** (2-D, the L-shaped body of Tiwari, Klar and Russo's Example 6 with ten times the density of the gas, its wall at the temperature of the gas; diffuse walls, the lid sliding at 1; $\Delta x = 1/40$, jittered cloud, 20² velocities, block pipeline, limiter; the mass of the gas in the closed cavity):

| time | 0.5 | 1 | 2 | 3 | 4 | 5 |
|:--|:--|:--|:--|:--|:--|:--|
| mirrored ghosts | +0.16 % | +0.47 % | +1.10 % | +1.81 % | +2.70 % | +3.73 % |
| wall faces on every wall | −0.018 % | −0.025 % | −0.036 % | −0.19 % | −0.34 % | −0.51 % |

- The gain is gone. Until $t = 2$, while the body moves slowly, the content stays within ±0.04 % (it moves with the sweep's volumes).
- **A loss of about 0.15 % per unit time is left once the body travels** (it crosses a third of the cavity between $t = 2$ and 5): a seventh of the rate of the gain before, and not zero. A fifth of it is the scheme's pair defects in the bulk of the jittered cloud (the cavity without the body loses 0.03 % per unit time, and nothing on a lattice). The rest is not attributed; the candidate is the sweep, which drops the state of a particle the body covers and gives its remaining volume to neighbours a little less dense.
- The body's path changes with the walls: it is slower. At $t = 2$ its centre is at (0.406, 0.483) with −0.14 rad, against (0.378, 0.491) and −0.17 rad with the mirrored ghosts; at $t = 5$ at (0.193, 0.728) with −0.53 rad, against (0.208, 0.828) and −0.86 rad: the same path about half a time unit later. The gas below the lid is slower as well (0.53 against 0.56 at $t = 2$).
- The run takes a third longer (37 % to $t = 2$, 34 % to $t = 5$).

## Scope

A static interior cloud (a grid mover is refused); the walls may be at rest or move, as prescribed pieces or free bodies. MUSCL schemes, the standard and the block pipeline on one device (not yet on a state split over devices). The physics package decides which conditions close their pairs and what a wall emits.

Two assumptions of the closure, met by the kinetic models it was written for:

- **A flux linear in the states.** The closure evaluates the scheme's numerical flux with one side set to zero, `F*(U_i, 0)` and `F*(0, E)`, and the emission pass `F*(0, μ λ E)` on top of the right-hand side of the flux pass. That splits a pair's flux exactly only for a flux that is linear in the states (the upwind transport of a discrete-velocity model). For a nonlinear equation (Euler, Burgers) the split is wrong, and `F*(0, ·)` may not be defined (the wave speed of a zero density); use the ordinary ghost conditions there. [`wall_faces`](@ref) checks the flux on the emission of every wall at rest (and on the emission of a zero state's local face) and refuses a flux that is not linear there.
- **Symmetric neighbour lists.** The residual of an interior particle is handed to the layer particles in its stencil, and each layer particle collects what is handed to it over its own stencil. The sums agree only if every particle in a stencil also has the other in its own: the case for one interaction radius for all particles, not for per-particle radii.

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

In the block pipeline (`wall_faces(…; blocks = true)`, the default for an equation of several blocks) `wall_local_face(face, eq, Y, N, nb, p, w)` reduces over the blocks of a particle, `wall_emission(face, BlockOf(eq, b), loc)` gives one block of the emission, `wall_mass(::BlockOf, U)` is the scalar of the block's species and `wall_block_species(eq, b)` names it.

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
