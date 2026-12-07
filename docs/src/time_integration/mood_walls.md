# MOOD at boundaries

Next to a boundary the stencil of a particle holds boundary particles, whose states are set by the condition and not by the scheme. For most conditions that changes nothing for [MOOD](@ref "Multi-Dimensional Optimal Order Detection (MOOD)"): the mirror image behind a slip wall continues the solution, a `FixedDirichlet` state is data. A diffuse wall of a kinetic model is different, and two things matter there for [`MOODk`](@ref). They were found on a rarefied flow through an orifice (a He–Ar mixture, Knudsen number about 0.1, diffuse walls), on which MOOD lost against a limiter; the measurements are on the [Verification](@ref "MOOD at boundaries: measurements") page.

## What happens at a diffuse kinetic wall

The ghost state of a diffuse wall holds, for the velocities that leave the wall, the wall's Maxwellian, and for those that fly into it the mirrored values of the gas. Wherever gas and wall are not in equilibrium (a flow along the wall, a wall at another temperature, a wave arriving) the emitted values jump against the gas and the mirrored ones kink at the wall: seen over a stencil, almost every component of the distribution is rough there. The collision term is large in the same layer, because the distribution is far from its equilibrium. For the criterion this means:

1. **The collision terms of all stages belong to the candidate.** `MOODk` accepts what the implicit source did to a candidate (`relax`), and counted only the term of the candidate's own stage: the last stage of an IMEX tableau carries those of the earlier stages too (ARS222: `(1 − γ) Δt K₂ + γ Δt K₃`). In a gas at rest that does not matter; in front of a diffuse wall out of equilibrium with the gas the first layer of particles was rejected in every step. The tolerance and the diagnostics' split into transport and relaxation take every implicit term of the candidate (as [`BeforeImplicit`](@ref) does). This needs no key.
2. **A rough component next to a boundary can have a tolerance.** `MOODk` has none for rough components (at a jump that travels through the cloud any tolerance accumulates). Next to a diffuse wall that means a drop in nearly every stage, for violations of a fraction of a percent of the range of a single component, and with it the first-order scheme for all components of the particle. `relative_wall` is the share of its range a rough component may leave it by where the stencil holds a boundary particle; it is off by default, and the value of `relative` (0.02) is the natural one.

```julia
MOOD(EPD1(), MOODk(d; relative_wall = 0.02))          # config key: `:relative_wall => 0.02` in the MOOD namespace
```

**The share needs a wall that holds the gas by itself.** The constant lowering of the wall layer is also what limits the mass defect of a wall whose pairs take the mirrored ghost states: a criterion that leaves the layer alone lets the gas gain mass along such a wall (4 % of the helium in the vessel of the orifice). With [Wall Faces](@ref) every pair with a ghost of the wall is closed by itself, and the share costs a tenth of a percent. Use `relative_wall` with such walls only (HyperCloud: `diffuse_wall(…; conservative = true)`), and with the strategy `EPD1`: `EPD2` gives a pair the lowest order within the stencils of both particles, so every rejection that is left lowers the layer around it.

## Results

On the orifice flow, with the share at boundaries and wall faces, `MOODk` with `EPD1` has half the error of the argon velocity of the Venkatakrishnan limiter and keeps the content of the vessel to 0.1 %; without the share MOOD is 11 points behind the limiter on either wall, and on mirrored ghosts the share lets the vessel gain 4 % of helium. The two tables (a gas next to a wall without any jump in the flow, the orifice) and what is left open are on the [Verification](@ref "MOOD at boundaries: measurements") page.

## Reference

The key of the `MOOD` namespace is `:relative_wall` (see [`MOODk`](@ref) and [`build_mood_criterion`](@ref)); the diagnostics mark a rejection that was judged with it (`at_boundary` of [`mood_reasons`](@ref)).
