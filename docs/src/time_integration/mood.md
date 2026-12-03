# Multi-Dimensional Optimal Order Detection (MOOD)

MOOD is an *a posteriori* order reduction. A stage is first computed at the highest order. Every particle whose result is inadmissible then has its order lowered, and only the affected part of the stage is recomputed. Smooth regions keep full order, and discontinuities fall back towards first order, without the blanket dissipation of an *a priori* limiter.

```julia
MOOD()                          # disabled
MOOD(criterion)                 # strategy EPD1()
MOOD(strategy, criterion)
```

## Orders

Each particle carries a **consistency order** $k_i \in \{1, \dots, k_{\max}\}$ in `pg.core.particle_orders`, where $k_{\max}$ is `_extract_order(interp)`. All schemes read it with the same meaning (Central/WENO: fit degree $k$; MUSCL: reconstruction degree $k - 1$). Orders are reset to $k_{\max}$ at the start of every time step. They can also be lowered outside MOOD: MUSCL sets a particle with too few neighbours for its reconstruction to order 1.

## Admissibility criteria (`MOODCriterion`)

Every criterion compares the candidate value $U_i^\ast$ with the neighbourhood of the previous stage, $\{U_j\}_{j \in \nu(i) \cup \{i\}}$.

**`MOODu1(δ)`: relaxed discrete maximum principle.** For each component $m$, a particle fails if

```math
\max_j U_{j,m} - \min_j U_{j,m} \ge \delta^3
\quad\text{and}\quad
U^\ast_{i,m} \notin \left[\min_j U_{j,m} - \delta,\; \max_j U_{j,m} + \delta\right].
```

The first condition ignores flat regions, where round-off would otherwise trigger. The relaxation $\delta$ absorbs small, harmless overshoots. Scale $\delta$ with the resolution (e.g. $\delta = 10^{-4} \cdot \Delta x^D$).

**`MOODu2(δ; plateau = 1e-3, ratio = 1/2)`: DMP with plateau and smooth-extremum overrides.** First the `MOODu1` test. A component that violates it is then accepted if

- it is a **plateau**: it varies across the stencil by less than `plateau` times its global range ($\max_j U_{j,m} - \min_j U_{j,m}$ over the whole cloud at the previous stage). Such a component carries no structure the DMP could protect at the scale of the stencil; what violates it there is the truncation error of the update. The typical case is the density in the tail of a vortex, which is nearly constant but is updated with the divergence of the momentum, which is not. (The guard $\max - \min \ge \delta^3$ of the DMP is meant for exactly constant states; with $\delta \propto \Delta x^D$ it is far below any such variation.) This test needs no curvature, so it also applies at order ≤ 2; or
- it is a **smooth extremum**: the scheme exposes cached reconstruction coefficients (`has_cached_gradients`, true for MUSCL) of degree ≥ 2 (both $k_{\max} \ge 3$ and $k_i \ge 3$), and in every direction $d$ the pure second derivatives $c_j = \partial_{dd} U_j$ of $i$ and its neighbours
  - do not change sign: $(\min_j c_j\,h^2)(\max_j c_j\,h^2) > -\delta^2$, and
  - have comparable magnitudes among the nearest neighbours (distance ≤ $1.5h$): $\min_j |c_j| \ge \texttt{ratio}\,\max_j |c_j|$ (Diot's test; `ratio = 0` disables it),

  or are negligible, $\max_j |c_j|\,h^2 < \delta$. Here $h$ is the particle spacing, so curvatures are compared as the variation they cause over one spacing, in the units of $\delta$.

Only the components that violate the DMP are tested; a particle is flagged if one of them is neither a plateau nor a smooth extremum.

The magnitude test compares the nearest neighbours only. Over a whole meshfree stencil (radius $2.5h$ and more), the curvature of a smooth solution changes by more than a factor 2 wherever it decays on a few spacings. Next to a jump, the curvature collapses from large to zero between neighbours. That collapse is what the magnitude test is for; the sign test does not see it, because the product with zero passes. Without it, a box advected on a 1-D lattice rings by 10 %.

The design comes from the isentropic vortex ($\beta = 5$, jittered clouds, $\kappa = 2.5$, $\delta = 10^{-4}\Delta x^2$, MUSCL3). The former criterion tested the curvature of every component, had no effective flat-region test, compared curvatures with $\delta$ in mismatched units, and applied the magnitude test to the whole stencil. It flagged the vortex's far field and dropped the flow to first order: density error $1.2$ instead of $4.6\cdot 10^{-2}$ at $200^2$. With the defaults the vortex runs as without MOOD from about $200^2$ on; at $100^2$ it takes `plateau = 1e-2`. Discontinuities stay bounded to about $10^{-3}$ of the jump (box advection in 1-D and 2-D, Sod) instead of $10^{-7}$. `plateau = 0` drops the plateau test.

Next to a wall the neighbours include ghosts, whose gradients and curvatures are gathered like every particle's ([ghost gradients](@ref "Boundary Conditions")). Up to 0.8 the ghosts' curvatures were zero, so the smooth-extremum test always failed on the wall rows and `MOODu2` acted as `MOODu1` there: with a mirrored wall and `MOODu2(1e-4)` a Gaussian on the wall dropped orders 4–6 times per step on the wall rows (N = 40/80), now never.

Without cached coefficients, or at order ≤ 2, the smooth-extremum test is not available: there `MOODu2` accepts plateaus only, and a smooth peak is clipped, which costs some accuracy at extrema.

**`MOODu3(δ; tolerance = 0.3, gate = 8, ratio = 1/2, smooth = 0.05, jump = 0.1, noise = 1e-3)`: the DMP up to what the equation does besides transport, with a smooth-extremum test from second differences.** The discrete maximum principle is a property of transport: a state that is only carried along cannot leave the range of the states it comes from. A system does more to its states. Along a particle path

```math
\frac{DU}{Dt} = -N(U, \nabla U), \qquad
\text{Euler:}\quad N_\rho = \rho\,\nabla\!\cdot u,\quad N_m = m\,\nabla\!\cdot u + \nabla p,\quad N_E = (E + p)\,\nabla\!\cdot u + u\cdot\nabla p,
```

so an exact solution leaves the range of its neighbourhood by up to $\Delta t\,|N|$ per step: the density of a compressed gas rises above its neighbours', a pressure gradient accelerates a fluid element beyond them. `MOODu1` and `MOODu2` flag that. On the Gresho vortex (density exactly constant, a steady rotation) they flag the truncation error of $\nabla\!\cdot u$ in the density and the energy on about 5 % of the particles in every step, spread over the whole box, and with `EPD2` every such particle lowers all edges within two hops: the scheme runs at first order everywhere (see the numbers below). `MOODu3` takes the `MOODu1` violation $v = \max(U^\ast - \max_j U_j,\ \min_j U_j - U^\ast,\ 0)$ of a component (beyond $\delta$ and beyond round-off, $8\,\varepsilon_{\text{mach}}$ times the scale of the state) and accepts it if

1. it is **within the tolerance** $v \le \tau$,

   ```math
   \tau = \begin{cases}
   \texttt{gate}\cdot\Delta t\,|N(U_i, \nabla U_i)| & \text{where the component is smooth,}\\[2pt]
   \min\big(\texttt{gate}\cdot\Delta t\,|N(U_i, \nabla U_i)|,\ \ \texttt{tolerance}\cdot N_p^{-3/(2D)}\, S\big) & \text{where it is rough,}\\[2pt]
   0 & \text{next to a jump of any component,}
   \end{cases}
   ```

   with $|N|$ from [`nonadvective_rate`](@ref)`(eq, U, G)` (term by term, evaluated with the gradient the scheme cached for the reference state), $S$ from [`state_scale`](@ref)`(eq, U)`, $N_p$ the number of interior particles and $\Delta t$ the step the candidate lies ahead of its reference (the Euler substep of an SSP tableau).

   - The **rate** $\Delta t\,|N|$ is the size of the truncation error of $\nabla\!\cdot u$ in smooth incompressible flow, and it lets a smooth extremum grow as fast as the pressure drives it (the mode of a Kelvin–Helmholtz layer) or the flow compresses it (the cold gas ahead of the Noh shock gains 0.1 to 1 % of density per step). It is **zero to round-off at a contact discontinuity**: velocity and pressure are uniform there, and the gradient operator of the scheme is linear in the state, so $\nabla\!\cdot u$ and $\nabla p$ computed from the gradients of the conserved state vanish whatever the density does. A plain tolerance $\varepsilon\,|U|$ instead lets the overshoot of an advected contact creep in proportion to $\varepsilon$ (1 % after 2 periods and 7 % after 10 for $\varepsilon = 10^{-4}$).
   - A component is **rough** where the largest second difference over the stencil ($L_j$ below) exceeds both `smooth` times the range of the component over the stencil and `noise` times its scale $S$. A jump of any strength has second differences of a third of its height, the slope of a profile resolved by more than a few particles has not. The second bound keeps the grid noise of a nearly constant component from counting as rough. At an extremum both the second differences and the range are $\propto h^2$, so an extremum is rough at every resolution; it is accepted by the second test instead.
   - The **cap** bounds the tolerance at weak shocks and kinks, where the gradients are the jump over the spacing and $\Delta t\,|N|$ is a fraction of the jump. Relative to the state it shrinks like $h^{3/2}$ (the relaxation of the bounds in the convex limiting of Guermond, Nazarov, Popov and Tomas): faster than the number of steps grows, so what it lets through in a run vanishes under refinement, and more slowly than the $h^2$ by which a change of order of a neighbour perturbs a smooth state, so the drops of the criterion do not trigger further drops. With a fixed cap of $10^{-4}$ the Gresho vortex ran at full order at $100^2$ and $200^2$ and collapsed to first order at $50^2$: the kinks of its profile violate by about $4\cdot10^{-4}$ there, the particles next to them drop, and the grid noise of the flickering first-order patches trips the next ones.
   - The stencil is **next to a jump** if some component is rough, is no smooth extremum (the second test) and varies by more than `jump` times its scale over the stencil of $i$ or of one of its neighbours. Every component is then held to the strict principle. At a strong shock, a contact or a slip line the gradients behind $|N|$ are the jump over the spacing times the irregularity of the cloud, also in the components that do not jump: the discrete $\nabla\!\cdot u$ across a slip line on a jittered cloud is not small, and the tolerance it would give the density and the energy is what the velocity then overshoots by.

   The default [`nonadvective_rate`](@ref) is zero: for a scalar conservation law and for the transport of a kinetic model the maximum principle holds as it is, and `MOODu3` is strict. So it is in the block pipeline, which hands the criterion neither the equation nor the step (the second differences take the block's own gradients, gathered before the flag pass).

2. or it is a **smooth extremum**: the second differences of the previous stage against the linear reconstruction,

   ```math
   L_j = \frac{\sum_{k \in \nu(j)} w_{jk}\,(U_k - U_j - \nabla U_j\cdot x_{jk})}{\sum_{k \in \nu(j)} w_{jk}} \;\approx\; \frac{\langle r^2\rangle}{2D}\,\Delta U_j ,
   ```

   have one sign over $\nu(i) \cup \{i\}$ and comparable magnitudes among the neighbours within $1.5h$ ($\min_j |L_j| \ge \texttt{ratio}\,\max_j |L_j|$). Next to a jump they change sign across it or collapse beside it, and on a grid-scale oscillation they alternate. The gradient is the cached one (without a gradient cache the term is left out, which leaves a first-order term on an irregular cloud). The test needs no curvature coefficients, so it also works at order 2, and there is no bound on $v$: a smooth extremum may move and grow.

Otherwise the particle is flagged. There is no plateau test: a component that barely varies is covered by the tolerance where the equation acts on it, and is held to the strict principle where it is only transported.

Measured with HyperCloud's Euler equations (Float64, jittered clouds, $R = 2.5\,\Delta x$, `AlignedRusanovFlux`, MLS 2, CFL 0.4; MOOD with `EPD2`), `MOODu2` against `MOODu3` and the scheme without a criterion (admissibility only):

| case | measure | `MOODu2` | `MOODu3` | no criterion | VK limiter |
|:--|:--|:--|:--|:--|:--|
| Gresho vortex, $t = 1$, K2, $50^2$ | $L^1(\rho u)$ | 0.153 | 0.054 | 0.054 | 0.075 |
| Gresho, K2, $100^2$ | $L^1(\rho u)$ | 0.135 | 0.0158 | 0.0160 | 0.0283 |
| Gresho, K2, $200^2$ | $L^1(\rho u)$ | 0.1075 | 0.0074 | 0.0074 | |
| Gresho, K4 (MLS 4), $100^2$ | $L^1(\rho u)$ | 0.121 | 0.00262 | 0.00265 | |
| isentropic vortex, $t = 1$, K2, $50^2$ / $100^2$ | $L^1(\rho)$ | 0.0075 / 0.0043 | 0.0032 / 0.00067 | 0.0030 / 0.00067 | |
| Kelvin–Helmholtz, $256^2$, $t = 1.5$, K2 | mode amplitude | $9.2\cdot10^{-4}$ | $6.8\cdot10^{-2}$ | $6.8\cdot10^{-2}$ | $5.6\cdot10^{-2}$ |
| Noh, $200^2$, $t = 0.6$, K2 | $L^1(\rho)$ | 0.164 | 0.156 | 0.086 | |
| advected density box (1-D, 200 particles, 2 periods), K2 | overshoot | $2.3\cdot10^{-3}$ | $4\cdot10^{-5}$ | 0.105 | $10^{-5}$ |
| the same after 10 periods, K2 | overshoot | $1.4\cdot10^{-2}$ | $1.3\cdot10^{-4}$ | | |
| the same, K4, 2 / 10 periods | overshoot | $5\cdot10^{-4}$ / $1.8\cdot10^{-3}$ | $10^{-5}$ / $4\cdot10^{-5}$ | $7\cdot10^{-2}$ | |
| advected sine, 25 particles per wavelength, K2 | $L^1(\rho)$ | 0.231 | 0.091 | 0.091 | |
| Sod tube, 400 particles ($R = 5.5\,\Delta x$), K2 | $L^1(\rho)$, overshoot, TV excess | 0.0125, $9\cdot10^{-5}$, 0.45 % | 0.0128, $3\cdot10^{-5}$, 0.36 % | 0.0088, $1.3\cdot10^{-2}$, 13 % | 0.0086, 0, 1.9 % |
| Sod tube, K4 (MLS 4) | $L^1(\rho)$, overshoot, TV excess | 0.0068, $5\cdot10^{-4}$, 0.5 % | 0.0069, $1.5\cdot10^{-3}$, 0.9 % | 0.0041, $7\cdot10^{-3}$, 18 % | |
| weak pressure jump (ratio 1.02) in a periodic box, 1-D, K2 | total variation of $\rho$ | 0.0567 | 0.0584 | 0.0708 | |
| sharp slip line ($u = \pm 0.5$), $64^2$, $t = 0.2$, K2 | velocity excess anywhere / within 2 spacings of the layer | 0 / 0 | 0.027 / 0 | 0.062 / 0 | 0.010 / 0 |
| the same, K4 (MLS 4) | velocity excess anywhere / within 2 spacings of the layer | 0.006 / ≤ 0.006 | 0.037 / 0 | 0.118 / – | |

The mode of the Kelvin–Helmholtz layer and the Gresho vortex are what `MOODu2` loses (it suppresses the first and dissipates the second at every resolution); at the contact `MOODu3` is stricter than `MOODu2`, whose plateau test lets small overshoots through at every step. At shocks the two are close, and at a strong one both are more dissipative than the admissibility check alone (Noh: 0.156 and 0.164 against 0.086): the drops at the front lower the density plateau behind it (13.5 and 13.4 against 14.7, exact 16).

**The slip line rows measure a start-up wave, not an overshoot at the layer.** On a jittered cloud the sharp initial jump is no discrete steady state: in the first steps it emits acoustic waves (the pressure deviates by about 1 %) that travel into the plateaus at the speed of sound, and their velocity is the excess in the first number. It sits 7 to 16 spacings from the layer (`MOODu3`: 0.007 at 8 spacings at $t = 0.05$, 0.027 at 10 to 12 spacings at $t = 0.2$, 0.055 midway between the two layers at $t = 1$), while at the layer itself neither `MOODu3`, the VK limiter nor the scheme without a criterion overshoots (0 within two spacings; the scheme without a criterion 0.010 within five). The waves are resolved, so `MOODu3` leaves them alone, as it leaves the mode of a Kelvin–Helmholtz layer. What scores lower here is dissipative: at the source (`MOODu2`, which smears the layer, and the VK limiter) or on the waves themselves (`MOODsmin` drops about a third of the particles in this case). Their amplitude does not shrink under refinement (2.4 to 2.7 % at $64^2$, $128^2$ and $256^2$), as for a start-up transient of a sharp jump; a slightly smoothed initial layer is the way to keep it out of a measurement. A slip line that the first-order scheme has smeared is a resolved shear layer to the criterion, which is what lets a shear layer roll up. Positivity does not depend on the criterion (see PAD below). With a gradient limiter the cached gradients are the limited ones, so the cancellation of the rate at a weak contact (one below `jump`) is lost; MOOD schemes run without a limiter.

**`MOODk(δ; relative = 0.02, relax = 1, flat = 1e-5, ratio = 1/2, smooth = 0.05, rough = 4)`: the DMP for kinetic models.** The state of a kinetic model (a discrete-velocity BGK model, a relaxation system) is one distribution sampled at discrete velocities: every component obeys a transport equation of its own, and the components are coupled only through a relaxation term. Three things make the criteria above strict on it wherever a component varies, also in smooth flow:

- there are no non-advective terms to take a tolerance from ([`nonadvective_rate`](@ref) is zero), so `MOODu3` is the strict principle with its smooth-extremum test;
- the scale of a component is not its own magnitude. The tails of a distribution are orders of magnitude below its bulk, and what is noise in one component is set by the whole distribution. A jump test relative to $|f_k|$ (`MOODu3`) calls the smooth variation of a tail across a vortex a jump;
- one rejected particle is expensive: the first-order kinetic scheme dissipates with the particle speeds (the thermal speed), not with the flow speed, so drops that an Euler scheme absorbs cost a kinetic scheme its smooth flow (below: the Gresho vortex and the Kelvin–Helmholtz mode of a BGK model in the Euler limit).

`MOODk` judges every component against itself. With $r_m = \max_j U_{j,m} - \min_j U_{j,m}$ the range of component $m$ over the stencil, $S_i = \max_m |U_{i,m}|$ the scale of the particle's distribution (over all components; in the [block pipeline](@ref "Block States") over all blocks) and $v$ the violation as for `MOODu1`, a violating component is accepted if $v \le \tau$ with

```math
\tau = \begin{cases}
\texttt{relative}\; r_m + \texttt{relax}\; |c\,K_m| + r_m\,[\,r_m \le \texttt{flat}\; S_i\,] & \text{where the component is smooth,} \\
0 & \text{where it is rough,}
\end{cases}
```

or if it is a smooth extremum (the second-difference test of `MOODu3`, `ratio`).

- **A share of the range.** A high-order update of a resolved profile leaves the range of its stencil by a small share of that range (on the vortex and the shear layer below: 0.2 to 2 %), where a first-order update does not. It needs no scale: the same test for the bulk and for a tail $10^{-3}$ below it.
- **The implicit increment** $c\,K$ of the candidate ($K$ the implicit source of the stage, $c$ its coefficient times the step) is no transport: the relaxation moves a component towards its equilibrium whatever its neighbours are. The stepper hands it to the criterion; it is zero for an explicit tableau. On the vortex it only saves rejections; on the shear layer with `EPD2` it is half of the mode and more (second table below).
- **Flat components.** Where $r_m \le \texttt{flat}\; S_i$ the component is constant up to the noise of the distribution and may leave its range by that range (a gas at rest, the far tails). A larger level is not safe: with $10^{-4}$ a transported jump overshoots by 1.4 % on a jittered cloud.
- **A component is rough** where the largest second difference over the stencil exceeds both $\texttt{smooth}\; r_m$ and the level $\max(\texttt{rough}\,(h/\ell)^{3/2}, \texttt{flat})\; S_i$, with $h$ the particle spacing and $\ell$ the largest extent of the domain. A violation sits where the range of the component is small, so in practice the level decides. It shrinks like $h^{3/2}$: the second differences of a kink shrink like $h$, those of a smooth profile like $h^2$, so a kink that is rough stays rough under refinement and a resolved profile ends up smooth. With a level fixed relative to $S_i$ the head of a rarefaction stops being rough at some resolution, and with the particle count for $h/\ell$ an elongated domain is ten times too tolerant.
- **No tolerance where rough.** At a jump or a kink the high-order scheme produces its over- and undershoots systematically, and the bounds of the next check include what the last one let through: any tolerance there accumulates over the steps. Measured on the Sod tube (330 particles, K2, `EPD1`): the share of the range alone, applied to rough components as well, lets 0.2 % of density through at the head of the rarefaction.

The components are judged one by one: a rough component does not make the others strict. The result therefore does not depend on how the distribution is cut into blocks (the standard stepper, the block pipeline at every width and a state split over devices give the same run to round-off).

Measured with HyperCloud's BGK model in the Euler limit ($\tau = 10^{-5}$, IMEX ARS, `AlignedRusanovFlux`; 2-D: $8^2$ velocities, jittered clouds, $R = 2.5\,\Delta x$; K2 = `MUSCL` 2 with ARS(2,2,2), K3 = `MUSCL` 3 with ARS(2,3,3); $\delta = 10^{-4}\,\Delta x^D$), against `MOODu3` and the scheme without a criterion (admissibility only):

| case | measure | `MOODu3` | `MOODk` | no criterion |
|:--|:--|:--|:--|:--|
| Gresho vortex, $t = 1$, K2, `EPD2`, $50^2$ | $L^1(\rho u)$, kinetic energy left | 0.0468, 67.7 % | 0.0511, 71.5 % | 0.0511, 71.7 % |
| the same, $100^2$ | | 0.0368, 72.2 % | 0.0159, 92.4 % | 0.0159, 92.5 % |
| the same, $200^2$ | | 0.0291, 78.7 % | 0.0073, 97.5 % | 0.0073, 97.5 % |
| the same, $400^2$ | | | 0.0030, 98.5 % | 0.0030, 98.5 % |
| Gresho, K2, `EPD1`, $100^2$ | | 0.0154, 88.0 % | 0.0159, 92.4 % | 0.0159, 92.5 % |
| Gresho, K3, `EPD1`, $70^2$ | | 0.0284, 74.6 % | 0.0144, 93.5 % | 0.0144, 93.5 % |
| the same, $100^2$ | | 0.0352, 70.4 % | 0.0097, 96.8 % | 0.0098, 96.8 % |
| the same, $200^2$ | | | 0.0042, 98.5 % | 0.0042, 98.5 % |
| Kelvin–Helmholtz, $256^2$, $t = 2$, K2, `EPD1` | amplitude of the seeded mode | 0.0086 | 0.145 | 0.1395 |
| the same, `EPD2` | | | 0.068 (`rough = 16`: 0.145) | 0.1395 |
| Sod tube, 330 particles ($R = 5.5\,\Delta x$, 24 velocities), K2, `EPD1` | $L^1(\rho)$, overshoot of $\rho$ | 0.0111, $2.8\cdot10^{-5}$ | 0.0108, $1.4\cdot10^{-5}$ | 0.0084, $1.2\cdot10^{-2}$ |
| the same, K3 | | 0.0108, $5\cdot10^{-6}$ | 0.0101, $8\cdot10^{-6}$ | 0.0084, $1.9\cdot10^{-3}$ |
| the same, 2640 particles, K2 / K3, `EPD1` | overshoot of $\rho$ | $4.8\cdot10^{-5}$ / $1.5\cdot10^{-5}$ | $1.5\cdot10^{-4}$ / $2.6\cdot10^{-5}$ | |
| planar Sod tube in 2-D ($200 \times 10$, $R = 3.5\,\Delta x$), K2 / K3, `EPD1` | overshoot of $\rho$ | $6\cdot10^{-6}$ / $2\cdot10^{-6}$ | $3\cdot10^{-5}$ / $5\cdot10^{-4}$ | $1.6\cdot10^{-2}$ / $3.8\cdot10^{-3}$ |
| the same, K2, `EPD2` | | $1\cdot10^{-6}$ | $5\cdot10^{-4}$ | |
| transported box (8 velocities, no collisions, 1-D, jitter 0.05), third order, `EPD1` | over- / undershoot, relative to the jump | $2\cdot10^{-7}$ / $9\cdot10^{-4}$ | $7\cdot10^{-4}$ / $2\cdot10^{-5}$ | diverges |

On the vortex `MOODk` is the scheme without a criterion at every resolution and order, with `EPD1` and with `EPD2`; at the shock tubes the density stays within $5\cdot10^{-4}$ of its bounds in every case (second order with `EPD1`: within $3\cdot10^{-5}$ up to 1320 particles, as with `MOODu3`), with a lower error (fewer drops in the smooth fan).

**The level of roughness is a trade-off.** At a given resolution a layer a few spacings thick and a weak kink have the same second differences (the Kelvin–Helmholtz layer below: 6 spacings at $256^2$, with extrema of most components inside); only refinement separates them. `rough` decides which side is favoured:

| `rough` | 1 | 4 (default) | 8 | 16 |
|:--|:--|:--|:--|:--|
| Kelvin–Helmholtz $256^2$, K2, `EPD1`: mode at $t = 2$ (no criterion: 0.1395) | 0.105 | 0.145 | 0.137 | 0.140 |
| the same, `EPD2` | 0.016 | 0.068 | 0.098 | 0.145 |
| the same, `EPD2`, without the implicit increment (`relax = 0`) | | | 0.055 | 0.053 |
| Sod tube, 330 particles, K2, `EPD1`: overshoot of $\rho$ | $2.0\cdot10^{-5}$ | $1.4\cdot10^{-5}$ | $1.3\cdot10^{-5}$ | $1.6\cdot10^{-5}$ |
| the same, K3 | $1\cdot10^{-6}$ | $8\cdot10^{-6}$ | $2.5\cdot10^{-4}$ | $4.2\cdot10^{-4}$ |
| planar Sod tube in 2-D, K2, `EPD1` | $1.3\cdot10^{-5}$ | $3.2\cdot10^{-5}$ | $5.2\cdot10^{-5}$ | $3.2\cdot10^{-3}$ |
| the same, K3, `EPD1` | $1.9\cdot10^{-5}$ | $4.9\cdot10^{-4}$ | $1.0\cdot10^{-3}$ | |
| the same, K2, `EPD2` | $1.1\cdot10^{-5}$ | $4.6\cdot10^{-4}$ | $3.7\cdot10^{-3}$ | |

The default keeps the shock tubes bounded and the shear layer at full order with `EPD1`. With `EPD2` every drop lowers the edges two hops away, and the layer needs `rough = 16` at this resolution, which costs the bound at the head of a rarefaction. For kinetic models `EPD1` is the better strategy: the two-hop reach of `EPD2` buys nothing at the shock tubes above and is what turns a few drops into a first-order layer.

**What `MOODk` does not do.** Where the stencil is smooth it gives up the maximum principle as a stabiliser: a tolerance proportional to the range of the stencil cannot hold a scheme that is unstable on smooth data, which the strict principle does by dropping to first order. On a 1-D cloud with a support of 4 to 5 neighbours the unlimited third-order transport diverges on a jittered cloud; `MOODk` with the default share of 2 % bounds a transported box to 0.1 % of its jump there (as `MOODu1` and `MOODu3`), with `relative = 0.05` to 1.4 %. Keep `relative` at a few percent, and use the strict form (`relative = 0`, `flat = 0`: `MOODu3` without a rate, bit for bit) where the scheme needs MOOD for its stability. The criterion is made for states whose components are one quantity at different velocities: for a system of conservation laws the largest component is no scale of the others, use `MOODu3` there. Positivity does not depend on the criterion (see PAD below).

**Criteria of other a posteriori limiters**, for comparisons: [MOOD criteria from the literature](@ref).

**`OnlyMOOD()`** flags every particle (useful for testing: one step drives everything to order 1). **`NoMOOD`** (via `MOOD()`) never flags, and switches the checks off altogether. **`MOODPAD()`** never flags on the solution either, but keeps the admissibility check below active: the choice for schemes with an a priori limiter (e.g. `VenkatakrishnanLimiter`, which is not positivity preserving) that only need the positivity safeguard.

## Physical admissibility detection (PAD)

Independently of the criterion, a candidate state that is not physically admissible is always flagged: the stepper tests every candidate with [`is_admissible`](@ref)`(eq, U)`. The default only rejects non-finite states (NaN or Inf), which catches a blow-up that the DMP test would let through (a NaN compares false against every bound). Equations with an admissible set add a method; HyperCloud's [`EulerEquation`](@extref HyperCloud HyperCloud.EulerEquation), for example, requires positive density and pressure. The check runs on the PDE itself, also on moving grids, inside the same kernel as the criterion, so it has to follow the [rules for kernel bodies](@ref "Rules for kernel bodies"). PAD is part of MOOD: with `MOOD()` (criterion `NoMOOD`) nothing is checked.

## Strategies (`MOODStrategy`)

A strategy answers two questions:

1. **Interface degrees** (`_get_interface_orders`): which degrees the two reconstructions use on an edge $(i, j)$. Only interface-based schemes (MUSCL) ask this question.
2. **Forcing** (`trigger_halo!`): whether a drop at $p$ also lowers its neighbours.

| Strategy | Interface degrees | Forcing |
|---|---|---|
| `EPD0` | $(k_i, k_j)$ | – |
| `StrictEPD0` | $(k_i, k_j)$ | neighbours of $p$ lowered to $k_p$ (one hop, no cascade) |
| `EPD1` | $\min(k_i, k_j)$ on both sides | – |
| `EPD2` | $\min$ over $\nu(i) \cup \nu(j) \cup \{i, j\}$ on both sides | – |

`Halo{Force_N}` is the abstract parent; `Force_N` is the forcing depth (0 or 1). See [MUSCL Reconstruction and Limiting](@ref) for what the interface rules mean geometrically.

## The stage-wise fixed point

The stepper runs MOOD once per stage. What it checks at checkpoint $k$ (stage $k \ge 2$, or the final combination as $k = s + 1$) depends on the tableau:

- **Explicit SSP tableaus** (SSP coefficient $C > 0$, [`ssp_coefficient`](@ref)): the forward Euler substep $W_{k-1} = Y_{k-1} + (\Delta t / C)\,K_{E,k-1}$ of the canonical Shu–Osher form, against the neighbourhood of $Y_{k-1}$. In that form every stage and the final update are convex combinations $Y_k = v_k U^n + \sum_j \alpha_{kj} W_j$ with $v, \alpha \ge 0$, so if every substep is admissible (and within the local bounds), so is every stage and the result, for any SSP method.
- **Other tableaus** (classical RK4, the IMEX pairs): the stage candidate $Y_k$ itself, which has no such backing.

Checking the candidates $Y_k$ of an SSP tableau, as the stepper did before, is only equivalent when every substep enters a single stage (Euler, SSP-RK2, SSP-RK3). The final update of SSPRK(5,4) reuses the substeps of stages 2 and 4 ($U^{n+1} = 0.238\,U^n + 0.287\,W_2 + 0.134\,W_4 + 0.341\,W_5$), which are only checked through $Y_3 = 0.444\,U^n + 0.556\,W_2$ and $Y_5 = 0.178\,U^n + 0.822\,W_4$; an admissible $Y_3$ does not make $W_2$ admissible. Also for SSP-RK3 the substep is the more natural object of a DMP check against $Y_{k-1}$: $Y_3 = \tfrac34 U^n + \tfrac14 W_2$ mixes in the old state. `GeneralRKTimeStepper(…; mood_substeps = false)` (builder key `:Time_mood_substeps`) restores the candidate check.

```
form Y_k                                             # predictor, implicit solve, BCs
loop
    form W_{k-1} (SSP tableaus)                      # the state that is checked
    C ← particles failing the criterion              # first pass: all interior particles
                                                     # later passes: only the dirty set
    if C is empty: done
    lower k_p by one for p ∈ C (particles at order 1 are skipped)
    apply forcing from a snapshot of the lowered orders; add forced particles to C
    dirty ← C ⊕ _order_reach(interp, strategy)       # hops
    recompute gradients of Y_{k-1} on C,
              K_E[k-1] on dirty
    re-form Y_k
end
```

Some properties of this loop:

- **Termination.** Every pass lowers at least one order, and orders are bounded below by 1.
- **Exact locality.** Within a checkpoint the stage state $Y_{k-1}$ is fixed, so an order change can only alter the reconstruction of the dropped particle itself and the fluxes up to `_order_reach` hops away (0 for Central, WENO and Upwind; 1 for MUSCL; 2 for MUSCL with `EPD2`). Outside that set $K_{E,k-1}$ is unchanged and the candidate would pass again, so only the dirty set is re-checked.
- **No cascades.** Forcing reads a snapshot of the orders after the decrements, so a forced particle never forces its own neighbours in the same pass, and a particle is never lowered twice in one pass.
- **Orders persist.** Lowered orders stay lowered for the remaining stages of the step, unless the stepper is built with `reset_orders_per_stage = true`.

After the step, `mood_flags(ts)[i]` is `true` for every particle whose order MOOD lowered at some point during the step (for plotting and diagnostics).

A particle that is flagged at order 1 cannot drop further: its candidate is accepted. If it is not admissible (`is_admissible`, a negative pressure or a NaN), the run continues with that state; the stepper warns the first time and `mood_inadmissible(ts)` counts such candidates per step (with an SSP tableau the checked candidates are the Euler substeps). Causes: a time step above the positivity limit of the first-order scheme, or a first-order scheme that is not positive on the cloud at all (the geometric Rusanov dissipation on an irregular cloud; [`AlignedRusanovFlux`](@ref) is local-extremum-diminishing).

## Diagnostics: what MOOD rejected, and why

The particle orders of a snapshot say where MOOD ended up, not what made it drop: which test rejected a candidate, in
which component, by how much, and which edges ran at reduced order because of it. A `MOOD` object built with
`diagnostics = true` makes the stepper record that while it runs:

```julia
mood = MOOD(EPD2(), MOODu3(1e-4 * dx^2); diagnostics = true)        # config key: `:diagnostics => true` in the MOOD namespace
ts   = GeneralRKTimeStepper(eq, interp, mood, tableau)
for k in 1:100
    ts(eq, pg, t, dt); t += dt
end
d = mood_diagnostics(ts)                    # a MOODDiagnostics (nothing without `diagnostics = true`)
f = mood_diagnostic_fields(d)               # per particle, on the host
f.rejections, f.drops                       # rejected candidates, order decrements over the 100 steps
mood_reason_names(reduce(|, f.reasons))     # e.g. [:dmp, :near_jump, :extremum_sign]
mood_component_rejections(d)                # rejections per component
reset_mood_diagnostics!(ts)                 # the next read covers the steps from here on
```

The record is an accumulation since the last reset: a run that resets at every snapshot gets, per snapshot, what
happened in the interval before it. It is off by default and costs nothing then: the stepper holds `nothing` in the
place of the container and the kernels are compiled without the recording. Switched on, the criteria go through all
components of a candidate instead of leaving at the first rejected one, and one pass over the neighbour lists is added
per step; the results of the run are the same bit for bit. The storage is per particle and block (2 `Int32`, a `UInt16`
and 5 floats) plus an `Int32` per component, on the storage of the stepper (it is part of `memory_estimate` and
`reserve!`).

What is recorded, by pass ([`MOODDiagnostics`](@ref), fields of [`mood_diagnostic_fields`](@ref)):

| field | from | meaning |
|:--|:--|:--|
| `rejections` | flag pass | rejected candidates (in the block pipeline: summed over the blocks of the particle) |
| `reasons` | flag pass | OR of the reasons of all rejections ([`mood_reasons`](@ref)): inadmissible, DMP violated, how `MOODu3` or `MOODk` classed the stencil (`near_jump`, `rough`, `smooth`), whether there was a tolerance at all, why the smooth-extremum test failed (`extremum_sign`, `extremum_ratio`, `extremum_off`), whether the transport or the implicit part made the violation |
| `component`, `violation`, `range`, `scale`, `tolerance` | flag pass | the worst rejection: the component with the largest violation relative to its range over the stencil, the violation `v`, the range, the scale and the tolerance the criterion applied (compare `v` with the criterion's `d` and with `range`: a violation of the size of the range is a new extremum in noise) |
| `relative_violation` | flag pass | `violation / range` |
| `transport` | flag pass | the violation of the same component of the candidate without the implicit increment of its stage (IMEX): 0 if the transport alone stayed within the bounds and the implicit source made the violation, `NaN` where the candidate has no implicit part |
| `drops`, `floor_rejections` | drop pass | order decrements, and rejections at order 1 (accepted: nothing left to drop) |
| `dropped_steps` | end of step | steps the particle ended below the order of the scheme |
| `lowered_steps`, `lowered_edges` | end of step | steps in which any of its edges ran below that order, and the share of its edges that did (summed over the steps). With `EPD1` these are the edges of the dropped particles; with `EPD2` every edge within two hops, which the particle orders do not show |

[`mood_component_rejections`](@ref) gives the rejections per component (summed over the particles),
[`mood_component_field`](@ref) those of one component per particle. In the block pipeline the components count through
the blocks, and `MOODu3` classes a stencil by the components of the block it checks (a jump of a component of another
block does not make it strict; `MOODk` judges every component on its own). `BlockDevices` refuses the diagnostics.

The counters belong to particle indices: a change of the particle count resets them, and a run with adaptivity or
reordering should reset after every change of the cloud.

## Writing your own

A criterion is a subtype of `MOODCriterion` plus a functor on the `MOOD` wrapper:

```julia
struct Positivity <: MOODCriterion end

function (m::MOOD{<:MOODStrategy, Positivity})(interp, p, U_prev_p, nb_slice, U_cand_p, pg, f_neighbours)
    return any(<(0), U_cand_p)          # true = inadmissible
end
```

`f_neighbours[k]` for `k ∈ nb_slice` are the neighbour states of the previous stage.

A strategy subtypes `MOODStrategy` (or `Halo{0}` / `Halo{1}`) and may specialise

```julia
_get_interface_orders(::MyStrategy, pg, i, j) -> (d_ij, d_ji)
trigger_halo!(::MyStrategy, p, pg, orders, snapshot, changed)   # mark every lowered particle in `changed`
_order_reach(::MyScheme, ::MyStrategy) -> Int                   # if the strategy widens the dependency
```

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["MOOD.jl", "MOODDiagnostics.jl"]
Private = false
```
