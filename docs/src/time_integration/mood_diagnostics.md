# Diagnostics: what MOOD rejected, and why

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
and 5 floats) plus an `Int32` per component, and per particle 4 `Int32` and a float (the counters of the drop pass
and of the end of the step), on the storage of the stepper (it is part of `memory_estimate` and `reserve!`).

What is recorded, by pass ([`MOODDiagnostics`](@ref), fields of [`mood_diagnostic_fields`](@ref)):

| field | from | meaning |
|:--|:--|:--|
| `rejections` | flag pass | rejected candidates (in the block pipeline: summed over the blocks of the particle) |
| `reasons` | flag pass | OR of the reasons of all rejections ([`mood_reasons`](@ref)): inadmissible, DMP violated, how `MOODu3` or `MOODk` classed the stencil (`near_jump`, `rough`, `smooth`), whether there was a tolerance at all, why the smooth-extremum test failed (`extremum_sign`, `extremum_ratio`, `extremum_off`), whether the transport or the implicit part made the violation |
| `component`, `violation`, `range`, `scale`, `tolerance` | flag pass | the worst rejection: the component with the largest violation relative to its range over the stencil, the violation `v`, the range, the scale and the tolerance the criterion applied (compare `v` with the criterion's `d` and with `range`: a violation of the size of the range is a new extremum in noise) |
| `relative_violation` | flag pass | `violation / range` |
| `transport` | flag pass | the violation of the same component of the candidate without its implicit terms (IMEX): 0 if the transport alone stayed within the bounds and the implicit source made the violation, `NaN` where the candidate has no implicit part, or where the state without them is not admissible and the criterion checks primitive variables (`MOODNAD(…; primitive = true)`: it has none; no `transport` or `relaxation` reason then) |
| `drops`, `floor_rejections` | drop pass | order decrements, and rejections at order 1 (accepted: nothing left to drop) |
| `dropped_steps` | end of step | steps the particle ended below the order of the scheme |
| `lowered_steps`, `lowered_edges` | end of step | steps in which any of its edges ran below that order, and the share of its edges that did (summed over the steps). With `EPD1` these are the edges of the dropped particles; with `EPD2` every edge within two hops, which the particle orders do not show |

[`mood_component_rejections`](@ref) gives the rejections per component (summed over the particles),
[`mood_component_field`](@ref) those of one component per particle. In the block pipeline the components count through
the blocks, and `MOODu3` classes a stencil by the components of the block it checks (a jump of a component of another
block does not make it strict; `MOODk` judges every component on its own). `BlockDevices` refuses the diagnostics.

The counters belong to particle indices: a change of the particle count (or of the number of blocks) resets them, and
a run with adaptivity or reordering should reset after every change of the cloud. The container also counts the steps
and the flag passes since the reset (`d.steps[]`, `d.checks[]`).

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["MOODDiagnostics.jl"]
Private = false
```
