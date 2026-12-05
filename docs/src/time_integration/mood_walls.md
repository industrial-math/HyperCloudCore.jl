# MOOD at boundaries

Next to a boundary the stencil of a particle holds boundary particles, whose states are set by the condition and not by the scheme. For most conditions that changes nothing for [MOOD](@ref "Multi-Dimensional Optimal Order Detection (MOOD)"): the mirror image behind a slip wall continues the solution, a `FixedDirichlet` state is data. A diffuse wall of a kinetic model is different, and two things matter there for [`MOODk`](@ref). They were found on a rarefied flow through an orifice (a He–Ar mixture, Knudsen number about 0.1, diffuse walls), on which MOOD lost against a limiter; the measurements are below.

## What happens at a diffuse kinetic wall

The ghost state of a diffuse wall holds, for the velocities that leave the wall, the wall's Maxwellian, and for those that fly into it the mirrored values of the gas. Wherever gas and wall are not in equilibrium (a flow along the wall, a wall at another temperature, a wave arriving) the emitted values jump against the gas and the mirrored ones kink at the wall: seen over a stencil, almost every component of the distribution is rough there. The collision term is large in the same layer, because the distribution is far from its equilibrium. For the criterion this means:

1. **The collision terms of all stages belong to the candidate.** `MOODk` accepts what the implicit source did to a candidate (`relax`), and counted only the term of the candidate's own stage: the last stage of an IMEX tableau carries those of the earlier stages too (ARS222: `(1 − γ) Δt K₂ + γ Δt K₃`). In a gas at rest that does not matter; in front of a diffuse wall out of equilibrium with the gas the first layer of particles was rejected in every step. The tolerance and the diagnostics' split into transport and relaxation take every implicit term of the candidate (as [`BeforeImplicit`](@ref) does). This needs no key.
2. **A rough component next to a boundary can have a tolerance.** `MOODk` has none for rough components (at a jump that travels through the cloud any tolerance accumulates). Next to a diffuse wall that means a drop in nearly every stage, for violations of a fraction of a percent of the range of a single component, and with it the first-order scheme for all components of the particle. `relative_wall` is the share of its range a rough component may leave it by where the stencil holds a boundary particle; it is off by default, and the value of `relative` (0.02) is the natural one.

```julia
MOOD(EPD1(), MOODk(d; relative_wall = 0.02))          # config key: `:relative_wall => 0.02` in the MOOD namespace
```

**The share needs a wall that holds the gas by itself.** The constant lowering of the wall layer is also what limits the mass defect of a wall whose pairs take the mirrored ghost states: a criterion that leaves the layer alone lets the gas gain mass along such a wall (below: 4 % of the helium in the vessel). With [Wall Faces](@ref) every pair with a ghost of the wall is closed by itself, and the share costs a tenth of a percent. Use `relative_wall` with such walls only (HyperCloud: `diffuse_wall(…; conservative = true)`), and with the strategy `EPD1`: `EPD2` gives a pair the lowest order within the stencils of both particles, so every rejection that is left lowers the layer around it.

## What was measured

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

## Reference

The key of the `MOOD` namespace is `:relative_wall` (see [`MOODk`](@ref) and [`build_mood_criterion`](@ref)); the diagnostics mark a rejection that was judged with it (`at_boundary` of [`mood_reasons`](@ref)).
