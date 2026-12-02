# MOOD criteria from the literature

Detectors of other a posteriori limiters, as criteria of [MOOD](@ref "Multi-Dimensional Optimal Order Detection (MOOD)"),
to compare [`MOODu3`](@ref) and [`MOODk`](@ref) against in the same scheme, with the same strategies, diagnostics and
configuration keys. They are baselines: each is implemented as its source states it, and where a source was not at hand
in detail the docstring says what is this implementation's reading.

| criterion | key (`MOOD` namespace) | source | what it tests | pipelines |
|:--|:--|:--|:--|:--|
| [`MOODNAD`](@ref) | `:criterion => :NAD`; `:delta0`, `:epsilon` | Dumbser, Zanotti, Loubère, Diot, JCP 278 (2014); Boscheri–Dumbser; Macca–Boscarino | the maximum principle relaxed by $\delta = \max(\delta_0, \varepsilon\,(\max - \min))$ | standard, block, split |
| [`BeforeImplicit`](@ref) | `:before_implicit => true` (around any criterion) | Willems, Klar, Russo, Samaey, Tiwari, arXiv:2512.11598 | the criterion on the candidate without the implicit increment of its stage | standard, block, split |
| [`ShockOnly`](@ref) | `:shock_only => true` (around any criterion); `:sigma_v`, `:sigma_p` | Bourgeois, Lee, GP-MOOD, JCP 471 (2022) | the criterion only where the flow is compressed across a pressure jump | standard |
| [`MOODsmin`](@ref) | `:criterion => :SMIN`; `:entropy_tolerance` | Tadmor (1986); Guermond et al. (2018); in the spirit of Berthon–Desveaux' e-MOOD | the minimum principle of the specific entropy | standard |
| [`MOODsprod`](@ref) | `:criterion => :SPROD`; `:beta` | Umiński, Tsoutsanis, Sheikh Al-Shabab, Dawes, eMOOD, arXiv:2610.20133 | the change of the specific entropy of a particle per spacing | standard |

The strict maximum principle with an absolute tolerance is [`MOODu1`](@ref), Diot's u2 detection [`MOODu2`](@ref)
(`plateau = 0` switches its global plateau test off, which leaves a test close to the u2 of Willems, Klar and Samaey).

```julia
MOOD(EPD1(), MOODNAD(1e-4; epsilon = 1e-3))                     # the relaxed DMP of the subcell limiters
MOOD(EPD1(), BeforeImplicit(MOODu2(δ; plateau = 0)))            # Willems et al.: DMP + u2 before the collision
MOOD(EPD1(), ShockOnly(MOODu2(δ); sigma_v = 0.05, sigma_p = 0.1))   # GP-MOOD: the DMP only inside a shock
MOOD(EPD1(), MOODsmin())                                        # minimum entropy principle
MOOD(EPD1(), BeforeImplicit(MOODk(δ)))                          # MOODk on the transported state
```

## What each one needs

- **`MOODNAD`** reads nothing but the states, per component. Its floor $\delta_0$ is absolute, in the units of the state:
  that is what accepts the noise of a nearly constant component, and it has no natural value for a distribution function,
  whose components differ by orders of magnitude (with $\delta_0 = 0$ the criterion rejects that noise).
- **`BeforeImplicit`** needs the implicit increment of the candidate, which the stepper hands to it (`K`, the implicit
  source of the stage, and its coefficient): the check is on `U* − c K`. For an explicit tableau or without implicit
  sources it is the wrapped criterion. Around `MOODk` the tolerance for the increment is off. `MOODk` with `relax = 1`
  accepts whatever `BeforeImplicit(MOODk)` accepts, and more: a candidate inside the range of its stencil whose
  transported state was outside it.
- **`ShockOnly`** needs a sensor of the equation, [`shock_sensor`](@ref)`(eq, U, ∇U) = (−div u / c, |∇p| / p)`, and a
  scheme with cached gradients. The criterion is asked where both, times the particle spacing, exceed `sigma_v` and
  `sigma_p`. The dimensionless form and the default thresholds are this implementation's; calibrate them against the
  paper before quoting a comparison.
- **`MOODsmin`** and **`MOODsprod`** need [`specific_entropy`](@ref)`(eq, U)`. For a kinetic model the entropy is that
  of its moments, a quantity of the whole distribution: the criteria run on the standard form (one state per particle)
  and are refused on the [block pipeline](@ref "Block States"), as is `ShockOnly`. `MOODsprod` is the indicator of eMOOD
  as its summary states it; which entropy the paper takes, its length scale and its threshold were not at hand, so
  `beta` has no default.

An equation says that it has the hooks with [`has_specific_entropy`](@ref) and [`has_shock_sensor`](@ref); the stepper
refuses a criterion whose hook is missing when it is built. The diagnostics report the entropy criteria with the reason
`entropy` (no component), the others with those of the criterion they wrap or `dmp`.

## What was left out

- The discrete entropy inequality with numerical entropy fluxes (the a posteriori test of e-MOOD in detail, numerical
  entropy production in the sense of Puppo): it needs the entropy flux through every pair, i.e. a quantity of the flux
  pass, not of the candidate.
- Fallbacks instead of criteria (the more dissipative collision of LBMOOD, a Maxwellian-preserving limiter that damps
  only the non-equilibrium part): they change what a dropped particle runs, not when it drops.
- The a priori limiters (convex limiting with bounds from bar states, bounds from the kinetic representation):
  not a posteriori tests of a candidate. Their relaxation of the bounds by $h^{3/2}$ is the cap of `MOODu3` and the
  level of `MOODk`.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["MOODCriteria.jl"]
Private = false
```
