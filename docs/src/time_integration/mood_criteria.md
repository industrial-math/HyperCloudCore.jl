# MOOD criteria from the literature

Detectors of other a posteriori limiters, as criteria of [MOOD](@ref "Multi-Dimensional Optimal Order Detection (MOOD)"),
to compare [`MOODu3`](@ref) and [`MOODk`](@ref) against in the same scheme, with the same strategies, diagnostics and
configuration keys. They are baselines: each follows the formula and the parameters of its source, which
[the published setups](@ref "The published setups") list together with what this framework does differently.

| criterion | key (`MOOD` namespace) | source | what it tests | pipelines |
|:--|:--|:--|:--|:--|
| [`MOODNAD`](@ref) | `:criterion => :NAD`; `:delta0`, `:epsilon`, `:epsilon2`, `:primitive` | Dumbser, Zanotti, Loubère, Diot (arXiv:1406.7416); Tavelli, Dumbser (arXiv:1612.08866); Macca, Boscarino (arXiv:2309.13954); the reference detector of eMOOD | the maximum principle relaxed by ``\delta = \max(\delta_0, \varepsilon\,(\max - \min))`` | standard, block, split (`:primitive`: standard) |
| [`OnComponents`](@ref) | `:components => (1, 4)` (around any criterion) | GP-MOOD tests the density, eMOOD's reference detector density and pressure | the criterion's verdict on some variables only | standard |
| [`BeforeImplicit`](@ref) | `:before_implicit => true` (around any criterion) | Willems, Klar, Russo, Samaey, Tiwari (arXiv:2512.11598) | the criterion on the transport part of the candidate (without the implicit terms of its stage) | standard, block, split |
| [`ShockOnly`](@ref) | `:shock_only => true` (around any criterion); `:sigma_v`, `:sigma_p` | Bourgeois, Lee, GP-MOOD (arXiv:2110.08683) | the criterion only where ``\nabla\cdot\mathbf{V} < -\sigma_v`` or ``\tilde\nabla p > \sigma_p`` | standard |
| [`MOODsprod`](@ref) | `:criterion => :SPROD`; `:beta`, `:beta2_factor`, `:entropy_scaling` | Umiński, Tsoutsanis, Sheikh Al-Shabab, Dawes, eMOOD (arXiv:2610.20133) | the change of the entropy density of a particle, ``\Delta s\,\bar h > \beta`` | standard |
| [`MOODsmin`](@ref) | `:criterion => :SMIN`; `:entropy_tolerance` | Tadmor (1986); Guermond et al. (2018); not one of the MOOD papers | the minimum principle of the specific entropy | standard |

The strict maximum principle with an absolute tolerance is [`MOODu1`](@ref), the u2 detection of Diot, Loubère and Clain
[`MOODu2`](@ref) (`plateau = 0` switches its global plateau test off).

```julia
MOOD(EPD1(), MOODNAD(0.0; epsilon = 1e-3))                                   # Dumbser et al. 2014
MOOD(EPD1(), OnComponents(MOODNAD(1e-4; epsilon2 = 0.1, primitive = true), (1, 3)))   # eMOOD's reference NAD: ρ and p (1-D Euler)
MOOD(EPD1(), MOODsprod(β))                                                   # eMOOD: Δs · h̄ > β, then 5β
MOOD(EPD1(), ShockOnly(OnComponents(MOODu2(d; plateau = 0), 1)))             # GP-MOOD: DMP + u2 on ρ behind the CSD
MOOD(EPD1(), BeforeImplicit(MOODu2(d; plateau = 0)))                         # Willems et al.: DMP + u2 before the collision
MOOD(EPD1(), BeforeImplicit(MOODk(d)))                                       # MOODk on the transport part
```

The wrappers nest in this order (the builder's): `BeforeImplicit(ShockOnly(OnComponents(criterion)))`.

## The published setups

What each source states, so that a comparison can quote it. "Here" is the closest configuration of this package;
"differs" is what the framework cannot reproduce with its present pieces.

### Relaxed maximum principle (NAD)

The candidate is accepted if every tested variable stays within ``[\min - \delta, \max + \delta]`` of its neighbourhood
at the old state.

| source | ``\delta`` | variables | neighbourhood |
|:--|:--|:--|:--|
| Dumbser, Zanotti, Loubère, Diot, a posteriori subcell limiting of DG (arXiv:1406.7416, eq. 24) | ``\varepsilon\,(\max - \min)``, ``\varepsilon = 10^{-3}``, no floor | all conserved variables | the cell and its Voronoi neighbours (subcell values) |
| Tavelli, Dumbser (arXiv:1612.08866) | ``\max(\delta_0, \varepsilon\,(\max - \min))``, ``\delta_0 = 2\cdot 10^{-3}``, ``\varepsilon = 10^{-3}`` | all conserved variables | as above |
| Macca, Boscarino, CAT-MOOD (arXiv:2309.13954) | ``\max(\varepsilon_1, \varepsilon_2\,(\max - \min))`` with ``(\varepsilon_1, \varepsilon_2) = (10^{-3}, 10^{-2})``, ``(10^{-2}, 10^{-1})`` or ``(10^{-4}, 10^{-3})``, per test | the variable the test controls (the density) | the stencil |
| eMOOD's reference detector (arXiv:2610.20133, eq. 11) | ``\max(10^{-4}, \alpha\,(\max - \min))``, ``\alpha = 10^{-3}`` in the first pass, ``10^{-1}`` in the second | density and pressure | the stencil |

Here: `:criterion => :NAD` with `:delta0`, `:epsilon`; `:epsilon2` is the share of the second pass (a particle that has
already dropped an order in the step), `:primitive => true` tests `cons2prim(eq, U)`, `:components` selects the
variables. Differs: the neighbourhood is the whole stencil of the particle (radius of the weight function), not the face
neighbours of a cell.

### eMOOD: entropy production (arXiv:2610.20133)

| | |
|:--|:--|
| indicator | ``\Delta s = \lvert S(U^{t+\Delta t,*}_i) - S(U^t_i)\rvert`` with ``S = -\rho \log\bigl(p / ((\gamma - 1)\rho^\gamma)\bigr)`` (eq. 13), the entropy per volume |
| condition | stated as ``\Delta s / \bar h > \beta`` (eq. 12), ``\bar h = \tfrac1N \sum_i \sqrt{\lvert V_i\rvert}``; section 2.5.3 compares the scalings and uses ``\Delta s\,\bar h > \beta`` "in all subsequent tests which involve mesh refinement"; no scaling with the local cell size |
| thresholds | ``\beta_1`` in the first pass, ``\beta_2 = 5\beta_1`` in the second; no values: "selected for each test case based on characteristic velocity, density, and pressure" |
| replaces | both the admissibility check (PAD) and the NAD above |
| cascade | high-order linear scheme → second-order MUSCL → first order (or the CWENO scheme of the same order in the hybrid variant) |
| time stepping | SSP-RK3, ``\Delta t = \tfrac{\mathrm{CFL}}{2D + 1} \min_i h_i / s_i`` with CFL = 0.75 unless stated |

Here: `:criterion => :SPROD`, `:beta` (mandatory: calibrate it on the coarsest run, as the paper does), `:beta2_factor`
(5), `:entropy_scaling` (`:times_h`, or `:none`, `:over_h`). Differs: the reference is that of the check (the previous
stage for the Euler substeps of an SSP tableau, else ``U^n``; the paper: the previous time step), the cascade drops one
order per rejection, and the admissibility check stays on.

### GP-MOOD: compressibility–shock detection (arXiv:2110.08683)

| | |
|:--|:--|
| detection (CSD, section 3.4) | a candidate is accepted without the maximum principle if ``\nabla\cdot\mathbf{V} \ge -\sigma_v`` **and** ``\tilde\nabla p = \sum_d \frac{\lvert p_{+d} - p_{-d}\rvert}{2\Delta x_d \min(p_{+d}, p_{-d})} \le \sigma_p``, central differences of the stage state; ``\sigma_v = \sigma_p = 5`` ("heuristically set"), both dimensional |
| behind it (section 3.3.2) | on the **density**: the plateau test ``\max - \min < \min(\Delta x^3, \Delta y^3)`` (accept), the strict maximum principle against the face neighbours at the stage state (eq. 23), and for a rejected candidate the u2 detection (eqs. 26, 27): ``C^{\min} C^{\max} > -\delta`` and (``\max\lvert C\rvert < \delta`` or ``\lvert C^{\min}\rvert / \lvert C^{\max}\rvert \ge 1/2``) in every direction, ``\delta = \min(\Delta x, \Delta y)``, ``C`` the second derivatives of the density |
| cascade, strategy | GP-R3 → GP-R1 → first-order Godunov (GP-MOOD7; R2 → R1 → FOG for order 5, R1 → FOG for order 3) |
| time stepping | SSP-RK3 or SSP-RK4, each stage checked; CFL 0.8 in the tests |

Here: `:criterion => :U2`, `:plateau => 0`, `:components => 1`, `:shock_only => true` (`:sigma_v`, `:sigma_p` default to
5), with [`shock_sensor`](@ref) of the equation. Differs: the two quantities are computed from the gradient the scheme cached for the
reference state (the paper: central differences, the smaller neighbouring pressure in the denominator); the maximum
principle looks at the whole stencil instead of the face neighbours; `MOODu2` relaxes the principle by its `d` and
skips a stencil whose range is below `d³`, and compares curvatures as the variation ``C h^2`` over a spacing (negligible
below `d`, sign test with `d²`). With `d = h³` (in 2-D `:delta_relax => h`, which the builder multiplies by the cell
volume) the negligible-curvature test is the paper's ``\lvert C\rvert < h`` and the relaxation of the principle has the
size of its plateau test.

### Willems, Klar, Russo, Samaey, Tiwari: meshless MUSCL for the BGK equation (arXiv:2512.11598)

| | |
|:--|:--|
| checked state | the distribution after the transport of the stage, ``\tilde g^{(s)} = g^n - \Delta t \sum_{p<s} \tilde a_{sp}\, \mathrm{transp}(g^{(p)})`` (eq. 50): no collision term in it |
| criterion | the strict maximum principle (55) per velocity node, against the stencil at the **previous stage** ``g^{(s-1)}`` |
| u2 detection | a rejected value is accepted if the range of the stencil is below ``\delta`` (58), the curvatures of the transported candidate have one sign over the stencil, ``X^{\min} X^{\max} > -\delta`` (59), and ``\tilde X^{\min} / \tilde X^{\max} \ge 1/2`` or ``\tilde X^{\max} < \delta`` (60); in 2-D (59) and (60) in both directions |
| ``\delta`` | absolute: ``10^{-7}`` in 1-D, ``10^{-8}`` in 2-D (table 1) |
| on an event | first order at once; the stage is recomputed by a forward Euler step from the previous stage (61) |
| time stepping | ARS(2,2,2) and IMEX-SSP2(3,3,2) |
| shock tube (section 4.3) | ``[0, 1]``, 100 points, 80 velocities in ``[-20, 20]``, argon ``R_s = 208``, ``\rho_l = 10^{-3}``, ``T_l = 8.012\cdot 10^{-3}``, ``\rho_r = \rho_l / 8``, ``T_r = 6.41\cdot 10^{-3}``, ``\tau = 10^{-6}``, CFL 0.5, ``t_f = 0.17``; the shear layer of the paper runs without MOOD |

Here: `:before_implicit => true` around `:U1` (the criterion (55)) or `:U2` with `:plateau => 0`. Differs: the stage
candidates of an IMEX tableau are checked against the stencil at ``U^n``, not at the previous stage; a rejected
particle drops one order (the same at second order) and the stage is formed again with the tableau, not with a forward
Euler step; `MOODu1`/`MOODu2` relax the principle by `d` and skip a stencil with a range below `d³`; the curvatures of
the u2 detection are those cached for the reference state, compared as ``C h^2`` among the nearest neighbours.

The earlier scheme for scalar laws (Willems, Klar, Samaey, arXiv:2504.05942) uses the strict principle, the plateau test
``\max - \min \le \delta^3`` and the relaxed u2 detection with ``\delta`` the cell size, and drops to first order at
once: `MOODu1`'s plateau rule has this form.

## What each one needs

- **`MOODNAD`** reads nothing but the states, per component. Its floor ``\delta_0`` is absolute, in the units of the
  state: that is what accepts the noise of a nearly constant component, and it has no natural value for a distribution
  function, whose components differ by orders of magnitude (with ``\delta_0 = 0`` the criterion rejects that noise).
  With `primitive = true` it needs `cons2prim` of the equation and the whole state.
- **`OnComponents`** needs a criterion that says which components it rejects (`MOODu1`, `MOODu2`, `MOODu3`, `MOODk`,
  `MOODNAD`), and the whole state of a particle.
- **`BeforeImplicit`** needs every implicit term of the candidate, which the stepper hands to it (the implicit sources
  `K_j` of the stages and their coefficients): the check is on ``U^* - \Delta t \sum_j a_{ij} K_j``. For an explicit
  tableau or without implicit sources it is the wrapped criterion. Around `MOODk` the tolerance for the implicit
  increment is off.
- **`ShockOnly`** needs [`shock_sensor`](@ref)`(eq, U, ∇U) = (div u, Σ_d |∂_d p| / p)` of the equation and a scheme with
  cached gradients.
- **`MOODsmin`** needs [`specific_entropy`](@ref), the quantity of the minimum principle of the Euler equations;
  **`MOODsprod`** needs [`entropy_density`](@ref), any convex entropy of the equation (`u² / 2` serves for a scalar
  conservation law). For a kinetic model the entropy is that of its moments, a quantity of the whole distribution.

The criteria that read the whole state of a particle run on the standard form (one state per particle) and are refused
on the [block pipeline](@ref "Block States"). An equation says that it has the hooks with [`has_specific_entropy`](@ref),
[`has_entropy_density`](@ref) and [`has_shock_sensor`](@ref); the stepper refuses a criterion whose hook is missing when it is built. The diagnostics
report the entropy criteria with the reason `entropy` (no component), the others with those of the criterion they wrap
or `dmp`.

## What was left out

- The entropy-preserving MOOD of Berthon and Desveaux (e-MOOD) and numerical entropy production in the sense of Puppo:
  discrete entropy inequalities with numerical entropy fluxes need the entropy flux through every pair, a quantity of
  the flux pass, not of the candidate. `MOODsmin` is an entropy test of the candidate in their spirit, not their test.
- The detections of each paper in every detail: the u2 variants with their own ``\delta``, checks against the previous
  stage of an IMEX tableau, a drop to first order at once with a forward Euler step.
- Fallbacks instead of criteria (the more dissipative collision of LBMOOD, a Maxwellian-preserving limiter that damps
  only the non-equilibrium part, the CWENO second pass of eMOOD's hybrid): they change what a dropped particle runs,
  not when it drops.
- The a priori limiters (convex limiting with bounds from bar states, bounds from the kinetic representation):
  not a posteriori tests of a candidate. Their relaxation of the bounds by ``h^{3/2}`` is the cap of `MOODu3` and the
  level of `MOODk`.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["MOODCriteria.jl"]
Private = false
```
