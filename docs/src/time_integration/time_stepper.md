# Time Stepper

`GeneralRKTimeStepper` is the only time integrator. Explicit Runge–Kutta methods and implicit–explicit (IMEX) methods share it, because an explicit tableau is an IMEX tableau with a zero implicit part.

## Semi-discrete system

For every interior particle $i$ the stepper integrates

```math
\frac{\mathrm d U_i}{\mathrm d t} = K_E(U)_i + K_I(U_i), \qquad
K_E = -\nabla\cdot F + S_E, \qquad K_I = S_I ,
```

where $\nabla\cdot F$ comes from the divergence interpolator, $S_E$ from the explicit source terms (non-stiff, evaluated at stage states), and $S_I$ from the implicit source terms (stiff, local to each particle). On a moving grid the positions are integrated as well, and $\nabla\cdot F$ is replaced by the divergence of the relative flux; see [Moving Grids (ALE)](@ref).

With an IMEX tableau $(\tilde A, \tilde b, \tilde c)$ (explicit) and $(A, b, c)$ (implicit, lower triangular), stage $k$ is

```math
Y_k = U^n + \Delta t \sum_{j<k} \tilde a_{kj}\, K_E(Y_j) + \Delta t \sum_{j<k} a_{kj}\, K_I(Y_j) + \Delta t\, a_{kk}\, K_I(Y_k),
```

and the new state is

```math
U^{n+1} = U^n + \Delta t \sum_{j} \tilde b_j\, K_E(Y_j) + \Delta t \sum_{j} b_j\, K_I(Y_j).
```

The implicit relation in $Y_k$ is local to each particle. The stepper calls the source term's `implicit_solve`
when `abs(a[k, k]) > sqrt(eps(T))`, with `T` the tableau's scalar type ($1.5\cdot 10^{-8}$ for `Float64`,
$3.5\cdot 10^{-4}$ for `Float32`). Other stages evaluate the source explicitly when its RHS is needed, like a zero
diagonal. The threshold is set by the RHS of a single implicit source, which the stepper recovers from the solve,
$K_{I,k} = (Y_k - Y_k^{\text{pred}}) / (\Delta t\, a_{kk})$: the rounding of $Y_k$ (relative $\varepsilon$) costs the stage
$\varepsilon / |a_{kk}|$ of the state, below half the digits for $|a_{kk}| > \sqrt{\varepsilon}$. Up to 0.11 the threshold was
`T(1e-14)`: a `Float32` tableau with the sole diagonal $10^{-12}$ and $b = 1$ left a decay with rate $10^4$ at its
initial value (the recovered RHS was zero), and a `Float64` tableau with the first diagonal `nextfloat(1e-14)` before
the row $(1/2, 1/2)$ converged at order $-2.3$ instead of 2; both now behave as with a zero diagonal (orders 0.87 and
2.0). The smallest nonzero diagonal of the built-in tableaus is $1/4$ (SSP2332; ARS222 and PRSSP3: $1 - 1/\sqrt 2 \approx 0.29$). The coefficients in the tableau retain their values. With $A = 0$ and $b = 0$ and only
explicit sources, the method is classical explicit RK.

## Construction

```julia
GeneralRKTimeStepper(pde, interp, mood, tableau; kwargs...)                    # no sources
GeneralRKTimeStepper(pde, interp, mood, sources::Tuple, tableau; kwargs...)    # mixed tuple, sorted automatically
GeneralRKTimeStepper(pde, interp, mood, explicit::Tuple, implicit::Tuple, tableau; kwargs...)
```

- `interp` is a `DivergenceInterpolator`, and `mood` a `MOOD` object; `MOOD()` disables order reduction.
- `tableau` is an `IMEXButcherTableau`; every built-in explicit tableau already returns one (see [Butcher Tableaus](@ref)).
- A mixed `sources` tuple is split into `AbstractExplicitSourceTerm`s and `AbstractImplicitSourceTerm`s. Implicit sources with a purely explicit tableau ($A = 0$, $b = 0$) are applied explicitly: the stepper copies the explicit weights into the implicit part, so $K_I^{(k)} = S(Y_k)$ is evaluated without a solve and weighted like the flux divergence (the explicit method applied to $F + S$; the MOOD substeps of an SSP tableau include it). The constructor warns, since a stiff source then restricts the time step; with an active MOOD criterion the Euler substeps of a stiff source ($\lambda \Delta t / C \gtrsim 1$) fail everywhere and drop the whole cloud to order 1, which lowering spatial orders cannot fix. A tableau with $A = 0$ but $b \ne 0$ is used as given. The constructor also warns for a custom tableau whose diagonals all fall at or below the solve threshold in magnitude. The block stepper requires a solve stage for implicit sources. See [the table below](@ref "One step driver for both pipelines").

Keyword options:

| Keyword | Default | Effect |
|---|---|---|
| `full_search_per_stage` | `false` | On moving grids, rebuild the neighbour topology at every stage position instead of only refreshing distances and weights. |
| `volume_estimator` | `ShepardVolumes()` | How `pg.core.volumes` is recomputed after each step of a moving grid; `nothing` disables it. Not run in the content form of the Lagrangian movers with MUSCL, which keeps the scheme's own volumes (see [Moving Grids (ALE)](@ref)). |
| `storage` | `Array` | Array type of the stepper's buffers, e.g. `ROCArray` for a grid built with `device_grid` (the interpolator needs the same `storage`). |
| `mood_substeps` | `true` | MOOD checks the forward Euler substeps of an explicit SSP tableau; `false` checks the stage candidates for every tableau (see the [MOOD page](@ref "The stage-wise fixed point")). |

All buffers (per-stage states $Y_k$ and right-hand sides $K_{E,k}$, $K_{I,k}$, position stages, neighbour gather buffer, MOOD scratch) are owned by the stepper and grown on demand, so one stepper can be reused for any number of steps and grid sizes.

## One time step

`ts(eq, pg, t, dt::T)` performs:

1. Copy $U^n$ (and the positions $x^n$ on a moving grid). Reset every particle's order to the scheme's maximum.
2. For each stage $k = 1, \dots, s$:
   1. **Form $Y_k$** from the explicit predictor, then solve the diagonal implicit relation when there are implicit sources and `abs(a[k, k]) > sqrt(eps(T))`. Compute $K_{I,k}$ when it is needed, then apply boundary conditions. A solve with a single implicit source gives $K_{I,k} = (Y_k - Y_k^{\text{pred}}) / (\Delta t\, a_{kk})$. With several implicit sources or a diagonal at or below the solve threshold in magnitude, evaluate $S_I(Y_k)$ directly (with several stiff implicit sources this does not reach the stiff limit, see [Several implicit sources](@ref)). Without implicit sources the predictor and stage omit $K_I$. On a moving grid, also form $X_k = x^n + \Delta t \sum_{j<k} \tilde a_{kj} K_{X,j}$.
   2. **MOOD checkpoint** ($k \ge 2$): with an explicit SSP tableau, test the forward Euler substep $W_{k-1} = Y_{k-1} + (\Delta t / C)\,K_{E,k-1}$ against the neighbourhood of $Y_{k-1}$; with any other tableau (or with `mood_substeps = false`), test $Y_k$ against the neighbourhood of $U^n$. Wherever it fails, lower orders, recompute $K_{E,k-1}$ only where it changed, re-form $Y_k$, and repeat until nothing fails. Details are on the [MOOD page](@ref "Multi-Dimensional Optimal Order Detection (MOOD)").
   3. **Move** the grid to $X_k$ (moving grids only).
   4. **Explicit RHS:** pre-gather pass (`update_content!`, every particle, boundary particles included so that both sides of a wall pair carry a reconstruction; up to about 20 % of a step in 3-D, where the ghost band is half the cloud), then flux pass (interior particles; on a domain with [moving pieces](@ref "Moving Boundaries") the moving-grid path runs with grid velocity zero, the pieces' ghosts are placed at every stage time and the cloud is swept after the step), giving $K_{E,k}$ and, on a moving grid, the grid velocities $K_{X,k}$.
3. **Final checkpoint:** form $U^{n+1}$ (and $x^{n+1}$), apply boundary conditions, and run the MOOD fixed point in the same way: the substep $W_s$ against $Y_s$ with an explicit SSP tableau, $U^{n+1}$ against $U^n$ otherwise.
4. Write $U^{n+1}$ to `pg.rhos`. On a moving grid, write $x^{n+1}$ and run a full neighbour search; with a grid mover, recompute the particle volumes with the `volume_estimator` (in the content form of the Lagrangian movers with MUSCL the volumes the scheme integrated during the step are written instead, and no estimator runs).

Stage 1 has no MOOD check: $Y_1$ contains no explicit flux contribution yet, so no order could change it.

The element type of `dt` must be the grid's `T`.

## One step driver for both pipelines

The step above is written once, for this stepper and for the [`BlockTimeStepper`](@ref) (and a block state split over
devices, [`BlockDevices`](@ref)): one driver runs the stage loop, the MOOD fixed point with its recomputation on the
expanded set of changed orders, the candidate (the stage or the Euler substep) and the count of inadmissible candidates
over *parts*. This stepper is the one-part case: its part is the grid and its state, its launches run over the particles
(`foreach_particle`); a block stepper's part runs its launches over the (particle, block) pairs of its blocks
(`foreach_block`), and the parts of a split state exchange their partial sums where a phase reduces over all blocks of a
particle. A part type gives the phases that differ (the start of the step, the implicit sources, the boundary
conditions, the right-hand side, the flag pass, the cross-block admissibility); the predictor, the substep, the stage
geometry and the end of the step are shared. The features of the two pipelines are decided in that one place:

| Feature | `GeneralRKTimeStepper` | `BlockTimeStepper` | Rule |
|:--|:--|:--|:--|
| Sources | point sources (`AbstractSourceTerm`: `evaluate_source`, `implicit_solve` of the whole state of a particle); the explicit ones are added inside the flux pass | block sources (`BlockSourceTerm`: a reduction over the blocks, then the update per block); the explicit ones in a pass after the flux pass | the sources of a pipeline are those that see its state: a block holds a part of the state |
| Implicit sources, tableau without a solve stage | applied explicitly with a warning. A purely explicit tableau gets its explicit weights as the implicit part | refused (an `ArgumentError`) | block sources are stiff collision operators |
| Implicit terms without implicit sources | none | none | no $K_I$ pass and no $K_I$ terms in the predictor (the standard stepper used to write zeros) |
| Content form (Lagrangian movers with MUSCL) | yes | no | decided by the mover the flux pass sees: the conservative Lagrangian frame needs the frame velocity of every interface state, which a block cannot give (it sees the reduced frame velocity of each particle) |
| MOOD cross-block admissibility | none (the PAD sees the whole state) | [`block_admissible`](@ref) | the PAD of the whole state, assembled from the blocks |

## Source term API

| Method | For | Purpose |
|---|---|---|
| `evaluate_source(st, U, i, pg, t)` | explicit and implicit | $S(U)$ at particle `i` |
| `implicit_solve(st, U_in, γ, i, pg, t)` | implicit | Solve $U - \gamma\, S(U) = U_{\text{in}}$, with $\gamma = \Delta t\, a_{kk}$ |

### Several implicit sources

Several implicit sources are applied one after another in `implicit_solve` (a splitting within the stage), not solved
jointly. The consequences were measured with a 1-D transport of 8 velocities, ARS222 and two mean relaxations against
the same pipeline's run with the one combined source `τ₁τ₂/(τ₁+τ₂)` (`t = 0.2`, error against that run):

| regime | `Δt` | standard stepper: two vs one source | block stepper: two vs one source |
|:--|:--|:--|:--|
| `τ = (0.5, 1.0)` | `0.02 → 0.0025` | 2.1e-5 → 3.2e-7, ratios 4.00 (second order) | 3.2e-4 → 3.9e-5, ratios 2.0 (first order) |
| `τ = (1e-6, 2e-6)` | `0.02 → 0.0025` | 0.34 → 0.14; the state is 0.27 → 0.11 off equilibrium (one source: 9e-7) | 3.9e-6 at every `Δt`; 5e-10 off equilibrium |

- **Standard stepper:** with two or more stiff implicit sources the stiff limit is **not reached** (the stepper is not
  asymptotic preserving): the state stays 0.27 off equilibrium where one combined source gives 9e-7. In the non-stiff
  regime it keeps second order.
- **Block stepper:** the stiff limit is kept, but the splitting is **first order** in the non-stiff regime
  (see [Source terms in two passes](@ref "Source terms in two passes")).
- With one source the two pipelines agree to 1e-15 in both regimes.

**Advice:** combine the implicit sources into one source term. Building a stepper with more than one implicit
source logs a warning once per session (per pipeline). HyperCloud builds one implicit source per run, so only
sources written against this package directly are affected.

## Running a simulation

The package does not prescribe a driver loop. A minimal one:

```julia
t = zero(T)
while t < tmax
    dt = min(cfl * get_time_step(pg, eq, ts.divergence_interpolator), tmax - t)
    ts(eq, pg, t, dt)
    t += dt
end
```

At the top level of a script the loop has to be inside a function (or write `global t += dt`): a loop there cannot assign to the global `t`. `get_time_step` uses the grid geometry of the current step. On a moving grid, call it every step, since the geometry changes. To keep a Lagrangian cloud well-spaced, call `adapt_particles!(pg, adaptivity, scheme_order(interp))` after each step; see [Particle Volumes and Adaptivity](@ref).

## Reference

```@docs
GeneralRKTimeStepper
mood_flags
mood_inadmissible
mood_diagnostics
keeps_own_volumes
```
