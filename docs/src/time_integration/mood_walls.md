# MOOD at boundaries

Next to a boundary the stencil of a particle holds boundary particles, whose states are set by the condition and not by the scheme. For most conditions that changes nothing for [MOOD](@ref "Multi-Dimensional Optimal Order Detection (MOOD)"): the mirror image behind a slip wall continues the solution, a `FixedDirichlet` state is data. A diffuse wall of a kinetic model is different, and three things matter there. They were found on a rarefied flow through an orifice (a He–Ar mixture, Knudsen number about 0.1, diffuse walls), on which MOOD lost against a limiter; the measurements are below, and they also show what these three things do not repair.

## What happens at a diffuse kinetic wall

The ghost state of a diffuse wall holds, for the velocities that leave the wall, the wall's Maxwellian, and for those that fly into it the mirrored values of the gas. Wherever gas and wall are not in equilibrium (a flow along the wall, a wall at another temperature, a wave arriving) the emitted values jump against the gas and the mirrored ones kink at the wall: seen over a stencil, almost every component of the distribution is rough there. The collision term is large in the same layer, because the distribution is far from its equilibrium. For the criteria this means:

1. **The collision terms of all stages belong to the candidate.** [`MOODk`](@ref) accepts what the implicit source did to a candidate (`relax`), and counted only the term of the candidate's own stage: the last stage of an IMEX tableau carries those of the earlier stages too (ARS222: `(1 − γ) Δt K₂ + γ Δt K₃`). In a gas at rest that does not matter; in front of a diffuse wall the first layer of particles was rejected in every step. The tolerance and the diagnostics' split into transport and relaxation now take every implicit term of the candidate (as [`BeforeImplicit`](@ref) does).
2. **A rough component next to a boundary has no tolerance.** `MOODk` has none for rough components (at a jump that travels through the cloud any tolerance accumulates). Next to a diffuse wall that means a drop in nearly every stage, for violations of a fraction of a percent of the range of a single component, and with it the first-order scheme for all components of the particle. `relative_wall` is the share of its range a rough component may leave it by where the stencil holds a boundary particle; `relative_rough` the same share everywhere.
3. **With such a tolerance the pairs with the wall's ghosts must be first order.** The scheme's flux through the wall is the reconstruction of the wall pairs, and across the jump of the emitted values its second-order form is neither bounded nor conservative. A limiter or a strict criterion hides this, because the particles next to the wall are lowered all the time; a criterion that leaves them alone does not, and the gas gains mass along the wall (below: 4 to 5 % of the helium in the vessel, densities 10 to 15 % above the initial one). A condition can say that its boundary particles take part at first order ([`boundary_order`](@ref); HyperCloud's `diffuse_wall(…; first_order = true)`): with the strategy `EPD1`, which gives a pair the smaller order of its two particles, the wall pairs are then first order whatever MOOD decides for the interior.

`relative_wall` and `relative_rough` are off by default, and 3. is a property of the condition: a run that sets neither behaves as before, except for 1. Never set a share without first-order wall pairs.

```julia
MOOD(EPD1(), MOODk(d; relative_wall = 0.02))                      # with walls whose boundary_order is 1
```

`EPD2` resolves the order of a pair from the lowest order within the stencils of both particles, so with boundary particles at first order the whole layer within the stencil radius of the wall is first order: use `EPD1` (or `EPD0`) with such walls.

## What was measured

**A gas next to a wall, without any jump in the flow** (a He–Ar mixture in a closed box of 30² particles with diffuse walls, 12² velocities per species, ARS222, MUSCL2, `MOODk` with `EPD2`, 98 steps; rejections per particle and step in the first layer, within one spacing of a wall):

| case | before | every implicit term in the tolerance | on the transport part (`BeforeImplicit`) |
|:--|:--|:--|:--|
| gas at rest at the wall temperature | 0 (the state is kept to round-off) | 0 | 0 |
| a smooth density bump of 20 % reflected by the walls | 0 | 0 | 0 |
| a uniform flow at Mach 0.2 along and against the walls | 2.8 | 0.025 | 0.001 |
| walls 10 % hotter than the gas | 1.3 | 0 | 0 |

**The orifice** (the He–Ar flow of Tiwari, Klar and Russo: a chamber at rest emptying through an opening into a chamber at $10^{-4}$ of its density, diffuse walls at the gas temperature, $\varepsilon = \kappa = 10^{-3}$, $t = 0.012$; HyperCloud's mixture BGK on a jittered cloud of 83 × 55 particles, $\Delta x = 1/55$, 12² velocities per species, ARS222, MUSCL2). The error is the relative $L^1$ difference of the argon velocity on the centre line from the collaborators' semi-Lagrangian reference ($h = 1/150$, 61² velocities). The content is the change of the helium in the whole vessel, $\sum_i V_i n_i$ with the cloud's volumes; nothing leaves the vessel, and the reference keeps it to $5\cdot10^{-6}$. The last columns are the largest helium density (the initial one, $n_0$, is the largest a solution can have) and the lowest argon temperature where the argon density is above $10^{-3} n_0$ (the reference: 121 K, from the expansion).

| method | wall pairs | error | helium content | largest $n_{\mathrm{He}}/n_0$ | coldest argon |
|:--|:--|:--|:--|:--|:--|
| MUSCL2 with the Venkatakrishnan limiter | scheme's order | 20.2 % | −0.95 % | 0.980 | 172 K |
| `MOODk`, `EPD2` | scheme's order | 36.4 % | −1.87 % | 0.972 | 175 K |
| `MOODk`, `EPD1` | scheme's order | 31.6 % | −0.21 % | 0.980 | 160 K |
| `MOODk`, `EPD2`, `relative_wall = 0.02` | scheme's order | 27.4 % | +0.45 % | **1.054** | 31 K |
| `MOODk`, `EPD2`, `relative_wall = relative_rough = 0.02` | scheme's order | 10.0 % | **+4.03 %** | **1.104** | 81 K |
| `MOODk`, `EPD1`, `relative_wall = 0.02` | scheme's order | 8.4 % | **+5.45 %** | **1.150** | below zero |
| MUSCL2 with the Venkatakrishnan limiter | first order | 23.6 % | −1.39 % | 0.973 | 178 K |
| `MOODk`, `EPD1` | first order | 32.8 % | −2.03 % | 0.974 | 141 K |
| `MOODk`, `EPD1`, `relative_wall = 0.02` | first order | 17.5 % | −2.07 % | 0.976 | 117 K |
| `MOODk`, `EPD1`, `relative_wall = relative_rough = 0.02` | first order | 15.7 % | −2.05 % | 0.977 | 84 K |
| `MOODPAD`, `EPD1` (the admissibility alone) | first order | 15.7 % | −2.05 % | 0.977 | 84 K |

Read as:

- **MOOD lost on this flow because it was strict at the walls.** Without a share the criterion rejects the wall layer all the time (131 000 rejections with `EPD2`, 279 000 with `EPD1`, in 540 steps of 4483 particles) and is 11 to 16 points behind the limiter.
- **A share on wall pairs of the scheme's order gives the smallest errors and is not usable.** The vessel gains 4 to 5 % of helium, the density rises 10 to 15 % above the initial one, which no solution does, and with `EPD1` the argon temperature turns negative.
- **With first-order wall pairs and the share at boundaries the criterion is ahead of the limiter** in the line error (17.5 % against 20.2 %, against 23.6 % for the limiter on the same walls), with the density inside its initial range and the coldest argon at 117 K (the limiter: 172 K, the reference: 121 K). It is not a large step: the share is what moves the error (32.8 % without it), and the wall layer itself is first order.
- **`relative_rough` switches the criterion off on this flow.** The run is the one with the admissibility check alone to the digits shown (2659 rejections are left): the line error is two points better than with `relative_wall` alone, and the argon undershoots the reference's coldest temperature (84 K against 121 K). The key is there for rarefied flows whose distributions jump in the interior; on this flow it is no recommendation.
- **The content is the walls', not MOOD's.** The diffuse wall is not conservative on a cloud (its net flux is first order in the spacing wherever the gas is out of equilibrium with it, see HyperCloud's page on the walls): −0.95 % with the limiter at this resolution, where the opening holds 5.5 particles. First-order wall pairs enlarge it (−1.4 % with the limiter, −2.1 % with MOOD, for every criterion). It also depends on where the cloud puts its particles relative to the walls: with one column less (82 × 55) every method *gains* 3 to 4 % (the limiter +3.2 %, with first-order wall pairs +3.0 %). And the chamber drains too fast with every method that does not gain: its helium falls by 6 to 8 %, the reference's by 2.1 %. A wall flux that conserves is the place to win the rest; that the errors of 8 to 10 % in the table come with wall pairs of second order suggests what it could be worth (not shown here).

The order of the methods is the same at 30² velocities per species, measured on the cloud of 82 × 55: the limiter 21.2 %, `MOODk` without a share 37.2 % (`EPD2`), with first-order wall pairs 34.7 % (`EPD1`, no share), 19.6 % (`relative_wall = 0.02`), 17.3 % (both shares, and the admissibility alone), 24.3 % (the limiter), and 8.8 % for `EPD1` with `relative_wall` on wall pairs of the scheme's order, whose closed chamber ends 6 % fuller than the limiter's. With `EPD2` on first-order walls the criterion is as far off as without a share (36.9 %): the whole layer within the stencil radius is first order then.

## Reference

The keys of the `MOOD` namespace: `:relative_wall`, `:relative_rough` (see [`MOODk`](@ref) and [`build_mood_criterion`](@ref)); the condition's side is [`boundary_order`](@ref) and [`reset_orders!`](@ref).
