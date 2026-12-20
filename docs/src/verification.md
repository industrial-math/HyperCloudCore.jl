# Verification

What the methods of this package were measured to do: CFL limits, quadrature errors, the stability and convergence of
the boundary treatment, conservation, and the comparisons behind the MOOD criteria. The pages that describe the methods
state the conclusions and link to the sections here; run times are on the [Benchmarks](@ref) page. Each result names the
case it was measured on; a result on one case at one resolution says what a method does there, not how it converges in
general. Most cases use HyperCloud.jl's equations and example problems.

## CFL limits

The [CFL number](@ref "What the CFL number means on a point cloud") at which runs stay stable, RK2 (SSP) and RK4,
Float32/Float64, from the HyperCloud.jl example problems (2026-10):

RK2 (SSP) and RK4, Float32/Float64, from the HyperCloud.jl example problems (2026-10):

| Problem | Schemes | Runs at | Fails at |
|---|---|---|---|
| 2-D Euler quadrant problem, 400², radius 2.5 Δx | RK2 Upwind1, MUSCL2 (VK, MOOD EPD1/EPD2) | 3.0 | 4.0 |
| 2-D double Mach reflection, 960×300 | same | 2.0 (highest tried) | – |
| 2-D forward-facing step, 600×200 | RK2 MUSCL2 (VK, MOOD EPD1) | 0.8 (highest tried) | – |
| 1-D Sod, 330 particles, radius 5.5 Δx | RK2 Upwind1, MUSCL2 (MOOD, VK, minmod); RK4 MUSCL4 MOOD | 1.2 | 1.5 (VK and minmod still run) |
| 1-D linear advection, smooth | RK4 MUSCL2 … MUSCL5 | 1.5 (MUSCL2) … 3.0 (MUSCL5) | 2.0 … 4.0 |

On the 2-D shock problems, the solutions at CFL 1 differ from those at CFL 0.2 by 1e-5 (limiters, first order) to a few 1e-3 (MOOD, whose order decisions shift) in relative L1 norm of the density, far below the discretisation error. For a limited MUSCL3 with RK3 on a radius of 2.5 Δx in 1-D the limit is about 0.6: there the neighbour-count safeguard lowers the divergence fit to degree 2, whose weights are smaller than those of the degree-3 fit, so the CFL step is 2.3 times longer than up to 0.7.9 (the CFL estimate then used the unused degree-3 weights). Limited MUSCL3 with Venkatakrishnan and RK3 overshoots a square wave by 0.08 % at CFL 0.6, 0.5 % at 0.8 and 1.4 % at 1.0; MUSCL2, RK2 or MOOD keep it bounded (MOOD at some cost in accuracy).

## Particle volumes

The [quadrature orders](@ref "Volume estimators") of $\sum_i V_i f(x_i) \to \int_\Omega f$ over the interior particles were measured with $R = 2.5\Delta x$ and a smooth, non-harmonic $f$ (1-D: $N = 40 \dots 320$; 2-D: $N = 20 \dots 160$; for a harmonic $f$ such as $e^x \cos y$ the leading term of the midpoint rule, proportional to $\int \Delta f$, vanishes and the errors look one to two orders smaller). On a periodic cloud there are no ghosts. On a bounded region only the interior particles carry volume: the final renormalisation makes them sum to $\lvert\Omega\rvert$ exactly, the ghosts get $V = 0$, and MLS forms its partition of unity from the interior particles only, so its reproduction holds up to the wall; what is left is the lattice's midpoint rule, second order for every $P$. Shepard's particle-based density gives a particle on the wall a whole cell, hence its first order there (relative errors of about $0.1$–$1\,h$, depending on $f$ and the domain: $1.1\,h$ for $x^2$ on $[-1, 1]$).

Relative errors on the unit interval / square ($R = 2.5\Delta x$, $N = 40$ in 1-D, $N = 20 \to 40 \to 80$ in 2-D):

| | Shepard | MLS0 | MLS1 | MLS2 |
|---|---|---|---|---|
| 1-D, $x^2$ / $e^x$ | $1.4\cdot 10^{-2}$ / $2.2\cdot 10^{-3}$ | – | – | $3.9\cdot 10^{-5}$ / $6.5\cdot 10^{-6}$ |
| 2-D, $e^{x + y}$ | $8.7 \to 4.4 \to 2.2 \cdot 10^{-3}$ | $6.3 \to 1.6 \to 0.38 \cdot 10^{-4}$ | $3.0 \to 0.79 \to 0.20 \cdot 10^{-3}$ | $5.1 \to 1.3 \to 0.33 \cdot 10^{-5}$ |

(1-D MLS0/MLS1 not measured.) (Up to 0.8 the ghosts got volumes too and the renormalisation ran over all particles, so the interior volumes summed to less than $\lvert\Omega\rvert$ by the ghosts' share: 4 % in 1-D at $h = 1/160$, 30–40 % on a 2-D box at $N = 20$, and the discrete mass included the ghost content.) Shepard on a jittered periodic cloud: error about $2\cdot 10^{-3}$ at 30 % jitter for every $N$; MLS$(P \ge 1)$ converges there at order 2–4.

On a moving (stretched) cloud the Shepard quadrature has a bias that does not shrink with the resolution: for a smooth
profile on a 1-D grid moved by a sinusoidal velocity of amplitude 0.5, $\sum_i V_i u(x_i)$ of the *exact* solution is
off by $-2\cdot 10^{-3}$ at every $N$ from 200 to 1600, while MLS volumes of degree 2 converge
($-2\cdot 10^{-5} \to 5\cdot 10^{-9}$).

## Fit-based boundary conditions

The [stability measures](@ref "Stability") of `ExtrapolationBC` and `MirrorBC` were found on a 2-D channel (periodic in
x, walls at y = 0 and 1, jittered cloud, R = 2.5Δx) with a Gaussian centred on the wall advected along it for two periods
at half the scheme's own time step, with unlimited MUSCL3 and MUSCL5 (the worst case: no limiter, no MOOD). Errors are
maximum errors at N = 20/40/80.

- **Ghosts close to the wall (measure 1).** With those ghosts `MirrorBC` did not converge: on this channel
  0.32/0.32/0.35 at N = 20/40/80 (t = 0.5, MUSCL3), on the same channel with the wall 0.1Δx off the lattice row and no
  jitter 0.41/0.67/0.63 at t = 1; the unbounded mirror grew with MUSCL5, and `OutflowBC` lost accuracy. Now the mirror
  converges with about the error of exact ghost values (with the ghost gradients below, jitter 0.3Δx:
  0.27/0.063/0.010, exact ghosts 0.15/0.043/0.0084; off the lattice 0.38/0.12/0.020 at t = 1, exact 0.23/0.074/0.016;
  before the ghost gradients the mirror gave 0.28/0.062/0.023 and 0.36/0.095/0.025), and MUSCL5 with degree 1 or 2
  stays bounded over two periods with and without the bound of measure 4.
- **The bound of `MirrorBC` (measure 4).** On clouds that still had ghosts on the wall it was what kept every tested case
  below the initial maximum (MUSCL5 grew by ×2, ×7 and ×180 for degrees 1–3 without it); on the current clouds the
  bounded and the unbounded mirror give the same result in this test. `OutflowBC` itself was not safe in that setting
  (MUSCL5 at N = 20 grew by ×3.7).
- **Ghost gradients (found through the mirror).** With ghosts left out of the gather pass (gradient zero), long runs
  along a wall lost convergence with `MirrorBC` at fine resolution (N = 80 → 160, t = 1: 3.8e-2 → 2.9e-2, order 0.4, the
  error growing linearly in time) while exact ghost values converged (1.5e-2 → 7.8e-3), and a condition that only copies
  the numerical value of the exact mirror particle behaved like the fit, so the fit was not the cause: every wall pair
  was reconstructed piecewise constant on the ghost side, which made the wall rows first order, and a condition that
  mirrors the numerical solution feeds that error back. With the ghosts in the gather pass exact ghosts give
  1.6e-2 → 2.4e-3 and the mirror 2.0e-2 → 2.6e-3 (order 2.9), on and off the lattice rows. `OutflowBC` along a wall gains
  as well (5.7e-2 → 8.9e-3 at N = 160), and the 2-D `ExtrapolationBC(2)` box that grew before stays bounded.
- **`MOODu2` next to a wall.** With the ghosts' curvatures zero its smooth-extremum test always failed on the wall rows
  (a Gaussian on a mirrored channel wall, MUSCL3, `MOODu2(1e-4)`, N = 80: 5.8 order drops per step on the wall rows and
  error 7.4e-2 before, no drops and 1.0e-2 now; at N = 40/80 the wall rows dropped orders 4–6 times per step).
- **`ExtrapolationBC`.** On a 2-D outflow (velocity (1, 0.3) leaving through two faces, bump gone by t ≈ 1, run to
  t = 2; measured before measure 1) degree 1 is as stable as `OutflowBC` with MUSCL3 and MUSCL5, degree 2 and 3 grow
  with MUSCL5 (to 10⁹ and 10¹⁸) and degree 2 mildly with MUSCL3 at N = 40. In 1-D (a bump leaving through the right
  wall, t = 0.6, MUSCL5) degree 3 converged at 4th order and reduced the error by 10–10⁴× against `OutflowBC` at
  R = 3.5Δx, and degree 4 at R ≥ 4.5Δx at 5th order.

## Moving boundary pieces

Scalar advection with velocity $(1, 0)$ in a channel periodic in $x$ and a plate $0.4 \times 0.1$ translating at $(1, 0)$: the fluid is at rest relative to the plate and the exact solution translates.

- With `MirrorBC(degree = 1)` on the plate and the walls the maximum error at $t = 0.5$ is 0.26 / 0.065 / 0.010 for $N = 20 / 40 / 80$ (a pulse that is constant at the plate), the solution stays within the initial range, the interior volumes sum to the region's volume (1.96) to six digits, the content changes by −0.0015 / −0.0009 / −0.0003, and the plate's ghosts sit on the exactly translated lattice.
- With data that vary at the plate ($1 + \tfrac12 \cos 5\pi(x - t)$, zero normal derivative on the plate's faces, so that the mirror condition is consistent) the error away from the plate (beyond 12 spacings) is 0.33 / 0.10 / 0.027, next to the plate 0.35 / 0.18 / 0.065 (with the sweep rewriting the states of the particles that stay, as a conservative remap does: 0.34 / 0.20 / 0.15; all events of a sweep at once: 0.36 / 0.46 / 1.48, diverging).
- A plane piston advancing into a fluid at rest with smooth data leaves the data untouched (the removals do not write the particles that stay; the conservative remap kept them within 0.031 / 0.027 / 0.014), a ball moving through a 3-D box keeps it within $[0.9953, 2.0047]$ for data in $[1, 2]$ (at once: $[0.875, 2.125]$), and a piston receding in a channel periodic across its face inserts every lattice point once (the seam used to be inserted twice).
- The same in 1-D (a piston receding at the flow speed, the fluid at rest relative to it): 0.19 / 0.060 / 0.014 for $N = 50 / 100 / 200$, the interior volumes sum to the tube's length exactly, and the content grows by the inflow (0.504 / 0.5005 / 0.5002 against 0.5). A piston advancing into a fluid at rest removes the covered particles with their content, keeps the first particle between a quarter and one spacing from the face and the volumes at the tube's length.
- A plate rotating in a fluid at rest keeps the scalar within its initial range and the volumes constant (the sweep only interpolates; the peak the plate sweeps through erodes). Ghost positions after 200 steps of a rotation agree with the exact rotation to $2 \cdot 10^{-15}$.

At a face that [moves with the flow](@ref "Limits") the error next to the face is first order (a degree-2 mirror fit
changes nothing: 0.092 / 0.055 / 0.039 against 0.088 / 0.053 / 0.038 below). A 2-D piston receding at the flow speed
along walls with data consistent with every condition (`MirrorBC(degree = 1)` on the face): 0.088 / 0.053 / 0.038 for
$N = 40 / 80 / 160$ next to the face and 0.030 / 0.018 / 0.018 three to six spacings behind it, where the sweep that
rewrote the states of the particles that stay gave 0.055 / 0.061 / 0.070
(non-convergent). Data with a normal derivative at the mirror face: 0.14 / 0.11 / 0.081 / 0.052 for
$N = 20 / 40 / 80 / 160$ (before 0.12 / 0.15 / 0.14 / 0.081). In 1-D with a sine, a mirror face gives
0.14 / 0.087 / 0.053 / 0.032 and an `ExtrapolationBC(1)` face 0.12 / 0.089 / 0.053 / 0.033 for $N = 50 / 100 / 200 / 400$
(before 0.24 / 0.19 / 0.12 / 0.079, and 0.12 / 0.29 / 0.44 / 0.93, diverging).

The [sweep](@ref "How the cloud follows"): the interior volumes of a channel with a translating plate stay at the region's
volume to 6 digits over 200 steps. With all removals of a sweep at once, on the old topology, a row of removals changed
volumes by factors 0.5–2.8 up to 12 spacings from a 2-D face; with all insertions at once the volumes swung between 0.2
and 2.7 h².

### Free bodies: checks

Measured with the test transport gas: a free piston closing a tube takes the momentum flux of the gas at rest as its first
load exactly (``\sum v^2 f = 15``) and the first step's velocity ``\Delta t F / M``; the standard and the block pipeline
give the same trajectory to round-off over 80 steps, the KernelAbstractions backend to ``10^{-11}``; a plate with an
initial velocity in a fluid without a load moves like the plate with the prescribed motion (positions to ``10^{-12}``).

The load is the traction of the body's ghosts, the states the wall's condition gives at the step's start. A slab held
in a drifting transport gas (periodic tube, a wall that emits what it receives, ``h = 1/40``): the first load is that of
the uniform gas against the wall exactly (11.875), and the load's impulse up to ``t = 0.1`` is between 0.97 and 1.01 of
the momentum the gas loses. Fitted from the interior particles the load started at 0 (a uniform gas has the same
momentum flux on every side of a closed surface; the wall's emission makes the force) and grew as the gas next to the
wall took the emission up: 1.78 at the second step, an impulse of 0.76 of what the gas lost. Under a uniform pressure a
slab thinner than the spacing and an L-shaped body have force and torque at round-off in Float32 and Float64 (the
ghosts of the thin slab form one collinear column: the fit is the mean across it); a step of length zero leaves every
particle unchanged, and every step's load is that of the conditions applied afresh to the state, also after a sweep and
with MOOD (`test/bugs_body_load.jl`).

With HyperCloud's BGK model (2-D, 8² velocities, a disc of radius 0.15 in the periodic unit square, the gas drifting with
(0.3, 0.2), a diffuse wall at the temperature of the gas, block pipeline, ARS222, MUSCL with a limiter, jittered cloud,
fixed step, ``t = 0.1``), the impulse of the load over the momentum the gas loses, and the first load against the exact
one of the uniform gas on the velocity grid, (0.258, 0.172):

| ``N`` across | 12 | 24 | 48 |
|:--|:--|:--|:--|
| body held at rest: ghosts (interior fit) | 0.86 (0.28) | 0.91 (0.61) | 0.95 (0.82) |
| free body: ghosts (interior fit) | 0.93 (0.31) | 0.89 (0.64) | 0.92 (0.83) |
| first load, ``x`` component: ghosts (interior fit) | 0.268 (0) | 0.257 (0) | 0.257 (0) |

These are ratios of impulses over the whole run. The load of the body at rest converges (mean 0.271, 0.264, 0.267 in
``x``); the gas's mean loss rate at the ghost-state wall of a piece held at rest is 0.308, 0.294, 0.281, at a static wall
in the same place 0.155, 0.254, 0.263: the two differ through their initial clouds (at 12, with the cloud of the moving piece
the static wall loses exactly as much), and the load lies between them at 24 and 48. That the remaining 5–14 % are on
the gas's side is established only in 1-D: the slab above, held at rest in the transport gas, loses 0.982, 0.990,
0.995, 0.997 of the exact load at ``h = 1/40`` to ``1/320`` (first order), while its load is the exact one to round-off.
With `conservative = true` the gas of the moving piece loses more (0.404, 0.366 at 12 and 24), the load is about the
same (0.261, 0.251): the ghosts' load does not balance the wall-pair fluxes (see the limits on
[Moving boundaries](@ref "Limits")).

## Wall faces: mass budgets

With HyperCloud's BGK models and `diffuse_wall(…; conservative = true)`; MLS volumes. See [Wall Faces](@ref) for the
method.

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

**A closed 2-D vessel** (a Riemann problem of densities 1 and 0.5 in a disc of radius 0.4 and in polygons and boxes of the
same size, diffuse walls at rest; 10² velocities, block pipeline, MUSCL2 with the Venkatakrishnan limiter, ARS222, CFL
0.3, exponential weights of range 2.5, a lattice of 18² particles over $[0.05, 0.95]^2$, MLS volumes; the relative
change of $\sum V U$ to $t = 0.5$). Before this release the band held two rings and a pair along a tied axis was upwinded
differently in its two slots:

| run | before | now |
|:--|:--|:--|
| disc, 12² / 18² / 26² / 36² particles | $-5.7\cdot10^{-5}$ / $-1.1\cdot10^{-5}$ / $+7.5\cdot10^{-5}$ / $-8.5\cdot10^{-6}$ | all below $3\cdot10^{-13}$ |
| disc off the lattice's centre | $-6.7\cdot10^{-5}$ | $-8\cdot10^{-14}$ |
| octagon / 16-gon / 128-gon (`PolylineShape`) | $+2.8\cdot10^{-5}$ / $-1.9\cdot10^{-5}$ / $-1.2\cdot10^{-5}$ | below $2\cdot10^{-13}$ |
| box aligned with the lattice / rotated by 45° | $1.7\cdot10^{-13}$ / $-1.4\cdot10^{-13}$ | the same |
| box of the disc's area, not on the lattice's faces | $+6.7\cdot10^{-7}$ | $-5\cdot10^{-14}$ |
| disc, `MOODk` with `EPD1` / MUSCL3 with `MOODk` | $-1.2\cdot10^{-5}$ / $+4.6\cdot10^{-5}$ | $-1.6\cdot10^{-13}$ / $+2.8\cdot10^{-13}$ |
| disc, cubic fits / first order / range 3.5 | $+3.0\cdot10^{-5}$ / $-2.1\cdot10^{-5}$ / $+1.5\cdot10^{-5}$ | below $3\cdot10^{-13}$ |
| disc, wall at 1.2 / nearly collisionless | $+2.6\cdot10^{-6}$ / $+8.3\cdot10^{-7}$ | $-1.6\cdot10^{-13}$ / $2\cdot10^{-16}$ |
| disc, Float32, nearly collisionless | $+1.7\cdot10^{-5}$ | $-3.9\cdot10^{-8}$ |
| box with walls at the gas temperature / with a lid at 0.3 (`velocity`) | $1.7\cdot10^{-13}$ | the same |
| disc, mirrored ghosts (no wall faces) | $+6.2\cdot10^{-3}$ | bit for bit the same |

- The defects of the face vectors next to a curved wall reach three rings (a ring further than the box's): on the disc of
  18² particles the largest $|S_{ij} + S_{ji}|$ is $4.6\cdot10^{-3}$, $1.4\cdot10^{-3}$ and $5.3\cdot10^{-5}$ on the first
  three rings and $2\cdot10^{-17}$ on the fourth. The third ring alone left $10^{-6}$ to $10^{-5}$; the tied axes the rest.
- The density moves with the change: by $1.2\cdot10^{-4}$ on average and at most $8\cdot10^{-4}$ at $t = 0.5$ on the disc
  (the relative change of the energy content is $-0.230089$ before and $-0.230095$ now). On the aligned box, which was conserved before, the sorting
  of the tied axes changes the density by up to $5\cdot10^{-4}$.
- Float32 runs with collisions lose $8\cdot10^{-5}$ before and now, on the box as on the disc: that is HyperCloud's BGK
  source in single precision, not the walls.
- A lid that slides along itself as a moving piece and a piston change the content by the flux of their motion
  ($5\cdot10^{-3}$ and $1\cdot10^{-3}$ to $t = 0.5$ on the box); these are not budgets of a closed vessel.

For the discrete-transport regression, the table gives the relative mass change after ten SSPRK3 steps on
MLS volumes. The MUSCL3 runs use `MOODu1` with `EPD1`. Mass sums use Float64 in both precisions.
The round-off conservation conditions are stationary closing walls, conservative pairs beyond the outer ring,
positive receiving sums, unclipped factors and no MOOD order drops on plain interior particles. When plain
particles drop order, correcting the near-wall defects can remove cancellation with the remaining residual.
The measured 32² discs and 16² periodic channel improved. At other resolutions the aligned disc finished
with greater drift than on `main` in both precisions. At 28² the peak magnitude still fell from `2.68e-4` to
`2.34e-4` in both precisions (rounded). At 40² both the final and peak magnitudes grew by about 66%.

| run | Float64 before → now | Float32 before → now |
|:--|:--|:--|
| 12² disc, aligned flux | `-5.71e-3 → +6.7e-16` | `-5.39e-3 → -8.1e-9` |
| 28² disc, aligned flux, plain order drops | `+6.61654e-5 → +2.32109e-4` | `+6.61368e-5 → +2.32108e-4` |
| 32² disc, aligned flux, plain order drops | `+4.878e-4 → +4.871e-4` | `+4.906e-4 → +4.871e-4` |
| 32² disc, Rusanov, plain order drops | `-9.24e-4 → -7.08e-4` | `-9.24e-4 → -7.08e-4` |
| 36² disc, aligned flux, plain order drops | `+7.53843e-4 → +7.92739e-4` | `+7.53861e-4 → +7.92739e-4` |
| 38² disc, aligned flux, plain order drops | `+3.60163e-4 → +4.84772e-4` | `+3.60140e-4 → +4.84764e-4` |
| 40² disc, aligned flux, plain order drops | `+1.968873e-4 → +3.260851e-4` | `+1.968672e-4 → +3.260824e-4` |
| 16² periodic channel, Rusanov, plain order drops | `+4.49e-4 → -2.49e-4` | `+3.47e-4 → -2.49e-4` |
| 12² disc, first-order Rusanov with moment correction | `+7.46e-4 → 0` | `+7.46e-4 → +4.9e-9` |

With [conservative plain-pair weights](@ref "Conservative plain-pair weights") on fixed clouds, streamed MUSCL2
keeps one linear divergence fit through MOOD reconstruction drops. The plain-pair limitation recorded in D30 and
D33 is removed for these projected weights. The additional wall-budget conditions on receiving sums and emission
factors still apply. In the 40² aligned disc the MUSCL2 run retained 132 flags and the relative Float64 drift
was $4.4\cdot10^{-16}$ with either weight set. Across seven closed-vessel cases, with and without MOOD, the
projected runs stayed within $2.3\cdot10^{-15}$ in Float64 and $5.9\cdot10^{-9}$ in Float32.
On a jittered 32² BGK cavity with the pairwise wall rule, the relative drift over 100 MOODk steps went from
$+2.29\cdot10^{-6}$ to $-1.39\cdot10^{-13}$.

In a 16×64 Couette channel with 20 % jitter at $t=60$, the projection reduced the relative mass drift while
preserving the gas speed in the layer closest to the lid. Both setups used streamed MUSCL2 and stationary wall geometry.

| Wall density | Relative mass drift, off → on | Near-lid speed divided by lid speed, off → on |
|:--|:--|:--|
| Pairwise | `-2.59e-2 → -1.56e-11` | `0.70421 → 0.70442` |
| Shared | `-3.62e-2 → -1.79e-11` | `0.98347 → 0.98382` |

For four warm repetitions on one CPU thread, median projected geometry setup took 1.2, 2.8, 12.2 and 36.9 ms
on jittered 24², 32², 48² and 64² cavity clouds, respectively.

The closure of a moving wall's pair in the frame of the wall replaced, in 0.9, a closure in the physics package with the
velocities split at 0 and the flux of the wall's motion subtracted. The two differ only for velocity nodes between 0 and
$w_d$. None lie there in the pistons above, which give the same runs; at 0.5 on the same grid of 16 velocities the mass
change of the piston becomes $+3.7\cdot10^{-3}$ instead of $+6.7\cdot10^{-3}$, that of the receding one
$+4.7\cdot10^{-3}$ instead of $+3.8\cdot10^{-3}$.

## MLS divergence fits

The [constant term](@ref "Divergence fits: weights that sum to zero") of the divergence fits, measured on periodic Burgers
with 20 % jitter (mass drift after the shock, before → after): 1-D MUSCL1 $6.6\cdot10^{-5} \to 4.7\cdot10^{-6}$, 1-D
MUSCL2 with Venkatakrishnan limiter $1.0\cdot10^{-3} \to 1.1\cdot10^{-4}$ ($R = 2.5\Delta x$) and
$3.4\cdot10^{-4} \to 7.5\cdot10^{-5}$ ($R = 5.5\Delta x$), 2-D MUSCL2 $1.7\cdot10^{-4} \to 7.0\cdot10^{-5}$
($R = 2.5\Delta x$); smooth accuracy unchanged.

## MUSCL schemes

On one-dimensional grids with 20 % jitter, the conservative plain-pair projection preserved the measured accuracy
of streamed MUSCL2. The tests integrated a Sod shock tube with the hard Venkatakrishnan limiter and a periodic
smooth Euler contact to $t=0.2$. The table gives volume-weighted density errors at 200 particles and the order
measured between 100 and 200 particles. The smooth contact had zero MOOD flags.

| Profile | MOOD | Density $L^1$, off → on | Observed order, off → on |
|:--|:--|:--|:--|
| Sod | off | `1.676e-2 → 1.673e-2` | `0.840 → 0.841` |
| Sod | on | `2.153e-2 → 2.146e-2` | `0.572 → 0.578` |
| Smooth Euler contact | off or on | `4.962e-5 → 4.496e-5` | `2.165 → 2.225` |

**Divergence degree of odd orders** ([Divergence degree](@ref)): smooth advection on 20 % jittered grids, MUSCL3 EOC
2.0 → 3.0, errors 7× smaller.

**Cached weights and the neighbour-count safeguard.** Up to 0.7.9 the cache was built for the full degree only: it was
never hit by the particles whose stencil carries a lower degree (every RHS assembled and factorised the lower-degree fit),
and the time step came from weights the scheme does not use, $\sum |c_{ij}|\,\Delta x$ = 1.500 against 0.644 for the fit
in use (1-D MUSCL3, $R = 2.5\Delta x$), i.e. a step 2.3 times smaller than the CFL number implies (MUSCL5 with
$R = 3.5\Delta x$: 1.6 times smaller). Errors and EOC of the 1-D convergence runs are unchanged (relative $L^2$ errors
agree to $4\cdot 10^{-4}$ of their value); the time per step is on the [Benchmarks](@ref "Cost of the cached MUSCL weights")
page.

**[Aligned dissipation and a uniform divergence degree](@ref).** Measured on a 2-D cloud (`R = 5.5 Δx`, jitter 0.2, MUSCL5 with MOOD EPD1/u2, `div_order = 5`), relative mass
drift at 50² / 100² / 200²: box advection to `t = 1` goes from `+8.0e-3 / +6.2e-3 / +2.0e-3` with the adaptive
degree to `−1.1e-3 / −5.8e-4 / +5.9e-5` (lattice: `1e-14`), with the same extrema; 2-D Burgers to `t = 3`
(shock) from `−6.1e-2 / −5.4e-2 / −5.0e-2` to `+7e-5 / −2.4e-4 / −2.2e-4` with no overshoot. The fixed
degree with the geometric dissipation keeps the mass but overshoots by 11–13 % (box) and 6 % (Burgers).

**[Moment-corrected first-order dissipation](@ref).** Measured (1-D periodic sine, linear advection, MUSCL1/RK2, AlignedRusanov, CFL 0.4, `t = 10`), L1 error for
`N = 400 / 1600 / 6400 / 25600` at jitter 0.4: `0.375 / 0.203 / 0.181 / 0.180` without and
`0.386 / 0.133 / 0.036 / 0.0092` with the correction (first order); the phase lag drops from `0.046` periods to
`1.2e-3 / 7.7e-5 / 4.9e-6 / 3.0e-7`. The gain needs the diffusion error to fall below the lag: at
`N = 400`, and in 2-D up to `200²` (sine, `t = 2`, jitter 0.2), the first-order diffusion dominates and the
added dissipation raises the error by 1–4 %. On a lattice the weights vanish to round-off and the scheme is
unchanged.

## The MOODu2 criterion

The design comes from the isentropic vortex ($\beta = 5$, jittered clouds, $\kappa = 2.5$, $\delta = 10^{-4}\Delta x^2$, MUSCL3). The former criterion tested the curvature of every component, had no effective flat-region test, compared curvatures with $\delta$ in mismatched units, and applied the magnitude test to the whole stencil. It flagged the vortex's far field and dropped the flow to first order: density error $1.2$ instead of $4.6\cdot 10^{-2}$ at $200^2$. With the defaults the vortex runs as without MOOD from about $200^2$ on; at $100^2$ it takes `plateau = 1e-2`. Discontinuities stay bounded to about $10^{-3}$ of the jump (box advection in 1-D and 2-D, Sod) instead of $10^{-7}$. `plateau = 0` drops the plateau test.

## MOODu3 against MOODu2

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

**The slip line rows measure a start-up wave, not an overshoot at the layer.** On a jittered cloud the sharp initial jump is no discrete steady state: in the first steps it emits acoustic waves (the pressure deviates by about 1 %) that travel into the plateaus at the speed of sound, and their velocity is the excess in the first number. It sits 7 to 16 spacings from the layer (`MOODu3`: 0.007 at 8 spacings at $t = 0.05$, 0.027 at 10 to 12 spacings at $t = 0.2$, 0.055 midway between the two layers at $t = 1$), while at the layer itself neither `MOODu3`, the VK limiter nor the scheme without a criterion overshoots (0 within two spacings; the scheme without a criterion 0.010 within five). The waves are resolved, so `MOODu3` leaves them alone, as it leaves the mode of a Kelvin–Helmholtz layer. What scores lower here is dissipative: at the source (`MOODu2`, which smears the layer, and the VK limiter) or on the waves themselves (`MOODsmin` drops about a third of the particles in this case). Their amplitude does not shrink under refinement (2.4 to 2.7 % at $64^2$, $128^2$ and $256^2$), as for a start-up transient of a sharp jump; a slightly smoothed initial layer is the way to keep it out of a measurement.

## The MOODk criterion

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

The level of roughness `rough` (see [`MOODk`](@ref) on the MOOD page for the trade-off):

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

## MOOD at boundaries: measurements

The cases behind [MOOD at boundaries](@ref).

**A gas next to a wall, without any jump in the flow** (a He–Ar mixture in a closed box of 30² particles with diffuse walls of mirrored ghost states, 12² velocities per species, ARS222, MUSCL2, `MOODk` with `EPD2`, 98 steps; rejections per particle and step in the first layer, within one spacing of a wall):

| case | the term of the candidate's stage (before) | every implicit term in the tolerance | on the transport part (`BeforeImplicit`) |
|:--|:--|:--|:--|
| gas at rest at the wall temperature | 0 (the state is kept to round-off) | 0 | 0 |
| a smooth density bump of 20 % reflected by the walls | 0 | 0 | 0 |
| a uniform flow at Mach 0.2 along and against the walls | 2.8 | 0.025 | 0.001 |
| walls 10 % hotter than the gas | 1.3 | 0 | 0 |

**The orifice** (the He–Ar flow of Tiwari, Klar and Russo: a chamber at rest emptying through an opening into a chamber at $10^{-4}$ of its density, diffuse walls at the gas temperature, $\varepsilon = \kappa = 10^{-3}$, $t = 0.012$; HyperCloud's mixture BGK on a jittered cloud of 83 × 55 particles, $\Delta x = 1/55$, 12² velocities per species, block width 8, ARS222, MUSCL2, `MLSVolumes`). The error is the relative $L^1$ difference of the argon velocity on the centre line from the collaborators' semi-Lagrangian reference ($h = 1/150$, 61² velocities). The content is the change of the helium in the whole vessel, $\sum_i V_i n_i$ with the cloud's volumes; nothing leaves the vessel, and the reference keeps it to $5\cdot10^{-6}$. "Chamber" is the share of the helium left in the emptying chamber (the reference: 0.979), "rejections" the rejected candidates of the run (540 steps, 4483 particles).

| method | walls | error | helium content | chamber | rejections |
|:--|:--|:--|:--|:--|:--|
| Venkatakrishnan limiter | mirrored ghosts | 20.2 % | −2.07 % | 0.931 | |
| | wall faces | 20.3 % | −0.012 % | 0.961 | |
| `MOODk`, `EPD1`, the term of the candidate's stage (before) | mirrored ghosts | 31.2 % | −1.36 % | 0.935 | 277 349 |
| | wall faces | 31.3 % | −0.005 % | 0.959 | 113 590 |
| `MOODk`, `EPD1` | mirrored ghosts | 31.6 % | −1.35 % | 0.935 | 279 339 |
| | wall faces | 31.3 % | −0.005 % | 0.959 | 114 176 |
| `MOODk`, `EPD1`, `relative_wall = 0.02` | mirrored ghosts | 8.4 % | **+4.16 %** | 0.993 | 52 125 |
| | wall faces | **10.6 %** | +0.10 % | 0.962 | 20 040 |
| `MOODk`, `EPD2`, `relative_wall = 0.02` | wall faces | 36.4 % | −0.009 % | 0.958 | 35 261 |

Read as:

- **MOOD lost on this flow because it was strict at the walls.** Without a share the criterion rejects the wall layer all the time and is 11 points behind the limiter, on either wall.
- **The implicit terms of all stages do not move this flow** (31.2 → 31.6 % and 31.3 → 31.3 %, the rejections within 1 %): its rejections are those of the rough components, which have no tolerance at all. They are what the first table shows, a wall out of equilibrium with a gas that is smooth.
- **With the share at boundaries on wall faces the criterion is ahead of the limiter**: half the error of the argon velocity (10.6 % against 20.3 %; the argon temperature on the line 3.1 % against 7.1 %, the helium velocity 4.3 % against 4.5 %), with the content of the vessel kept to 0.1 %.
- **On mirrored ghosts the share is not usable.** The error is the smallest of the table, and the vessel gains 4 % of helium for it: the chamber that should have emptied to 0.979 is at 0.993 because the wall feeds it.
- **`EPD2` does not profit from the share**: a pair takes the lowest order within the stencils of both particles, and the rejections that are left keep the layer at first order.
- **What is left open.** Without a limiter the argon temperature undershoots at trace densities next to the wall that faces the vacuum: where the argon density is above $10^{-3} n_0$ its temperature stays within 174 to 310 K with the limiter, and falls to a few kelvin or less in single particles with `MOODk` on wall faces (26 of the 4483 particles outside 150 to 650 K without the share, 120 with it; the reference's coldest argon is 121 K, and on the centre line the run with the share has 117 K). The runs without a limiter also keep the content to $10^{-3}$ rather than $10^{-4}$.

One case, one resolution: the numbers say what the share does on this flow, not how it converges.

## The Lagrangian frame: mass and shocks

The [Lagrangian frame](@ref "The Lagrangian frame (conservative form)") of the moving grids. With the frozen-velocity
form, Sod on Lagrangian particles with Euler and BGK, VK and EPD2 gained +0.1 to 0.5 % of the mass by $t = 0.2$, and the
shock was 0.011 to 0.017 too far at every $N$ (`study/bgk-lagrangian-contact` of the simulations).

Versions 0.9.6 to 0.9.8 put the content onto the re-estimated volumes every step instead, $U_i \leftarrow U_i\, V_i^{\mathrm{scheme}} / V_i^{\mathrm{est}}$. That made $\sum V_i^{\mathrm{est}} \rho_i$ exact but fed the estimate's per-particle noise into the density (MLS volumes of degree 2 on a jittered 1-D cloud differ from the trapezoid cell by 3–5 % in the median, by factors where the cloud is compressed below the lattice spacing): on the Lagrangian BGK Sod ($N = 800$, VK) the density error grew from 3.96e-3 to 7.26e-3, the mass measured with the geometric cells got worse (2.5e-5 to 2.5e-4), and with small stencils ($R = 2.5\,\Delta x$, or $3.5\,\Delta x$ at $N \geq 1600$) a pair at the shock collapsed and the run blew up where the point-value form completed. Putting a fraction of the ratio on (an exponent $\beta$ on the volume ratio) degrades the accuracy monotonically in $\beta$ (4.19e-3 at 0.1, 4.99e-3 at 0.3), so the remap is gone.

Measured on the Euler Sod of HyperCloud (`euler_1d_sod`, jitter 0.2, $R = 5.5$, ARS222 MUSCL2 with the VK limiter, MLS volumes of degree 2, $t = 0.2$; the shock is at 0.3504):

| cloud | shock, $N = 800 / 3200$ | mass change $\Sigma h_i \rho_i$, $N = 800 / 3200$ |
|---|---|---|
| static | 0.3523 / 0.3509 | +1.3e-4 / +1.5e-5 |
| Lagrangian, frozen velocity (`ALEFrame`) | 0.3628 / 0.3616 | +1.0e-3 / +1.0e-3 (linear in time) |
| Lagrangian, `LagrangianFrame` without the pair term | 0.3602 / 0.3591 | +7.7e-4 / +7.2e-4 |
| Lagrangian, `LagrangianFrame`, point-value form | 0.3538 / 0.3522 | +1.7e-4 / −4.2e-5 |
| Lagrangian, `LagrangianFrame`, content form | 0.3524 / 0.3511 | +2.5e-4 / +1.7e-4 (an open tube: inflow and outflow ghosts) |
| static, EPD2 with the aligned flux | 0.3519 / 0.3508 | +1.2e-4 / +1.4e-5 |
| Lagrangian, `LagrangianFrame`, EPD2 with the aligned flux | 0.3515 / 0.3504 | +6.6e-5 / −2.0e-4 |

The stress case is the Woodward–Colella blast (`lag_blast_1d` of the simulations: pressures 1000 / 0.01 / 100, density ratios of 6 behind the shocks, slip walls, $N = 400$, RK2 MUSCL2 VK with the aligned flux, $R = 3.5$, MLS volumes, $t = 0.038$), where a Lagrangian cloud without particle management reported +78 % of mass: within 300 steps pairs had collapsed to 0.004 spacings and crossed (the MLS weight of a nearly coincident neighbour vanishes with the distance, so the pair feels no dissipation), the rarefaction had opened gaps of 70 spacings, and the MLS volumes ranged from 0.1 to 27 spacings (the stepper now warns once about such a cloud, `_check_cloud_quality`). With the adaptivity keeping the cloud regular (spacing 0.5–1.6, no crossings):

| blast, Lagrangian + adaptivity, $N = 400$ | mass change | energy change |
|---|---|---|
| static reference | −7.7e-4 | −5.7e-4 |
| point-value form (`LagrangianFrame`, items 1 and 2) | +6.4e-2 (+9.0e-2 at $N = 1600$) | +4.0e-2 |
| content form (item 3), slip walls, mass by the geometric cells $\sum h_i \rho_i$ / by the volumes $\sum V_i \rho_i$ | −1.3e-3 / −6e-5 | −7.0e-3 / +7e-4 |
| content form with the remap of 0.9.6–0.9.8, slip walls | +2.7e-4 | +8.8e-3 |
| content form with the remap, periodic domain (pressure 1000 in the middle, same shocks) | +6e-15 | +1.5e-2 |

(The adaptivity's events change $\sum V_i \rho_i$ by their residuals; without particle management the cloud collapses (pairs at 0.007 spacings, holes of 70) and $\sum V_i$ ends at 0.61: the geometric mass is then +12 % in both forms, the content exact.)

With a scaled motion ($\alpha = 0.5$) the mass flux of the frame is $\tfrac12\rho u \neq 0$ and its central part leaks through the pair defect: +3.2 % on the periodic blast (6.2 % before item 3); the fix is complete only for $\alpha = 1$.

With both parts the Lagrangian Sod shock converges like the static one and the mass drift shrinks with $N$ (what is left at $N = 800$ is mostly the start-up transient of the discontinuous data that the static run shows as well). The scalar Burgers test of the suite (a cloud moving at $0.2 u$ through the shock of $\tfrac12 + \tfrac12\sin\pi x$, MLS volumes) goes from +1.0e-2 / +8.8e-3 to +3.1e-3 / +2.8e-3 at $N = 100 / 200$ by $t = 1.2$; in the smooth phase the drift converges (3.7e-4 / 1.4e-6 at $t = 0.6$). The remaining defect is the asymmetry of the central part and of the pairs the aligned flux orients.

## Block pipeline against the standard pipeline

How the [block pipeline](@ref "Block States") was checked.

Checked with host parts: two and three parts of a four-block transport with the implicit mean relaxation, with
inflow and outflow, with MOOD u1 and the cross-block admissibility (the same flags and orders on every part), with
a Lagrangian mover and with reflecting walls whose operator reads the mirror partner's block from another part,
all within 1e-12 of the single stepper.

The walls from sums over the blocks (`test/unit_block_wall_sums.jl`) were checked on two, three and four host parts with
the Polyester and the KernelAbstractions CPU backends. With an operator whose contributions are integers, every
association of the sum has the same bits: the sums, the rows and the single stepper agree bit for bit. Diffuse walls of a
discrete-velocity gas (a fixed temperature, the temperature of the gas, two species, a box with a sliding lid) agree with
the single stepper with maximum absolute error below `100 * eps(T) * maximum(abs, state)` after 10 to 20 steps,
where the maximum is over all components of the whole state's reference solution. Repeating the same partition gives
the same bits in these tests.
With moving pieces on two and four host parts (`test/bugs_devices_moving.jl`), the prescribed pistons without
sources and the bar rotating in a 2-D cavity give the states, positions and volumes of the single block stepper
bit for bit through particle removals and insertions. A prescribed piston with MOOD, cross-block admissibility and
implicit mean relaxation gives identical positions and volumes, with states agreeing to within 1e-12 on two host
parts. With a free piston and a ball falling off the cavity's symmetry line the states agree to 1e-12 and the
positions and the body's centre to 1e-13. A free piston with MOOD, cross-block admissibility and mean relaxation
flags the same particles.

Checked against the standard pipeline: the number of launches
of a step does not depend on the number of blocks, every chunking of the passes with scratch gives the standard run
bit for bit, a one-block Burgers run is bit-identical, a discrete transport with four blocks of two velocities reproduces the eight-component run
to round-off (bit for bit with `MinmodLimiter`; the Venkatakrishnan limiter's tolerance depends on the
state vector as a whole) and converges to the exact solution at second order, in 1-D and 2-D, with inflow
and outflow conditions, on the Polyester and the KernelAbstractions CPU backends. With a source that needs
the reduction (every component relaxing towards the particle's mean, the structure of the BGK collision)
the block run agrees with the standard stepper and the equivalent `AbstractImplicitSourceTerm` to round-off
(the stage states and implicit right-hand sides bit for bit, the flux pass to an ulp), with ARS222 (also in the
stiff limit) and with an explicit tableau and source. With MOOD (`MOODu1` on a box per component with the unlimited
third-order scheme, the Euler substeps of RK3, the forcing halo, ARS222 with a source, `OnlyMOOD`, and the
cross-block admissibility of a guarded equation) the same particles drop their orders as in the standard run
and the states agree to round-off.

Checked: a prescribed mover gives the standard run bit for bit (positions and volumes included); a Lagrangian
mover with one common velocity transports every state exactly; a reflecting wall operator that reads the mirror
partner's block reproduces the permutation operator of the standard run to round-off.
