# Moving Grids (ALE)

Particles can move with an arbitrary grid velocity $w(x, U, t)$: fixed (Eulerian), with the flow (Lagrangian), or anything in between. The motion is part of the same Runge–Kutta step as the state, so no operator splitting is involved, and the coupled scheme has the order of the tableau.

## Formulation

For a particle moving with velocity $w_i$, the rate of change of $U$ along its path is

```math
\frac{\mathrm d U_i}{\mathrm d t} = \partial_t U + w_i \cdot \nabla U = -\nabla\cdot F(U) + w_i\cdot\nabla U + S .
```

With $w_i$ frozen at the particle (a constant within the stencil), $w_i\cdot\nabla U = \nabla\cdot(w_i U)$, so

```math
\frac{\mathrm d x_i}{\mathrm d t} = w_i, \qquad
\frac{\mathrm d U_i}{\mathrm d t} = -\nabla\cdot\big(F(U) - w_i\, U\big)\Big|_{x_i} + S(U_i).
```

The second equation is the original PDE seen from a frame moving with $w_i$. HyperCloudCore implements it by wrapping the PDE in an **`ALEFrame(eq, w_i)`** before calling the divergence interpolator:

| Method | `ALEFrame(eq, w)` |
|---|---|
| `flux(a, U)` | $F_d(U) - w_d\, U$ |
| `wave_speed(a, U, d)` | $\partial F_d/\partial U - w_d$ (scalar equations) |
| `max_eigenvalue(a, U, d)` | `max_eigenvalue(eq, U, d, w_d)` = $\max \lvert\lambda_d - w_d\rvert$ (a shift of the frame adds to `w_d`) |
| `cons2prim` | forwarded to `eq` |

Every scheme therefore reconstructs, upwinds and dissipates with respect to the *relative* velocity, without knowing that the grid moves. For $w = u$ in linear advection the relative flux vanishes identically and the state is carried exactly; the test suite checks this for every scheme. This frame is used for the `PrescribedMover` (a smooth velocity) and for every scheme other than MUSCL.

### The Lagrangian frame (conservative form)

Where $w$ jumps, as at a shock on a Lagrangian cloud, $w_i\cdot\nabla U$ is a non-conservative product: the frozen-velocity form gained mass at the shock at a rate independent of the resolution, and the shock did not converge to its position ([Verification](@ref "The Lagrangian frame: mass and shocks")). For the `LagrangianMover` and the `ScaledLagrangianMover` with the MUSCL scheme the stepper therefore uses the **`LagrangianFrame(eq, α)`**, whose velocity is a function of the state, $w(U) = \alpha\,$`fluid_velocity(eq, U)`, with two additions to the scheme:

1. **The volume term.** The particle's update is the conservative form in point values,
   ```math
   \frac{\mathrm d U_i}{\mathrm d t} = -\nabla\cdot\big(F(U) - w(U)\, U\big)\Big|_{x_i} - U_i\, \nabla\cdot w\big|_{x_i} ,
   ```
   which is $\mathrm d(V U)/\mathrm dt = -V \nabla\cdot(F - wU)$ with $\mathrm dV/\mathrm dt = V\nabla\cdot w$ through one and the same discrete divergence. MUSCL adds the term $(w_{ij} - w_i)\otimes U_i$ to every pair's flux difference ([`ale_volume_term`](@ref HyperCloudCore.ale_volume_term)), with the interface velocity $w_{ij} = \tfrac12(w(U_{ij}) + w(U_{ji}))$ of the reconstructed states.
2. **Pair-antisymmetric dissipation.** Through a shock the Lagrangian particles compress by the density ratio, and the MLS divergence weights of the pairs across it are systematically non-antisymmetric ($V_i c_{ij} + V_j c_{ji} \neq 0$; on a jittered static cloud the asymmetry is random and averages out). In the Lagrangian frame the mass flux $\rho(u - w)$ vanishes, so the Rusanov dissipation of the density is the only pair term of the mass equation, and its asymmetry was the mass source. MUSCL therefore contracts the dissipative part $F^*_{ij} - \tfrac12(F_L + F_R)$ of every pair with the antisymmetrised face vector $\tfrac12(V_i c_{ij} - V_j c_{ji})$ (the partner's weight is its cached full-order one, found through the reverse neighbour slot; the central part keeps the consistent weight, so the order is unchanged). Pairs the aligned flux orients (either particle below full order) keep their LED weights, wall pairs and one-sided pairs their plain ones.

3. **Content form.** The stages of the Runge–Kutta step carry the content $V_i U_i$ of an interior particle, with the stage volumes $V_i$ integrated from the scheme's own volume rate $K_V = V\,\nabla\cdot w$ (the pair loop writes it beside the divergence; the volume term of item 1 then drops out of the right-hand side). At the end of the step the scheme's volumes become the grid's volumes (the stepper's `volume_estimator` is not run in this form). The mass equation's right-hand side sums to exactly $-\sum_i U_i K_{V,i}$ against these volumes (its only pair term, the dissipation, is antisymmetric, and the Lagrangian mass flux $\rho(u - w)$ vanishes), so $\sum_i V_i \rho_i$ is conserved to round-off on a periodic domain and up to the wall pairs' dissipation on a closed one. This holds for a density equation, whose Lagrangian flux $\rho(u - w)$ vanishes; momentum and energy, and a scalar equation whose flux is not $u\,U$ (Burgers), keep the pair defect of their central flux parts. The point value $U_i = (V_i U_i)/V_i$ evolves as in the point-value form (the same accuracy), and $\sum_i V_i$ drifts from $\lvert\Omega\rvert$ by the discretisation error of $\nabla\cdot w$: a measure of the cloud's quality (0.61 on a collapsed blast cloud, 0.99999 with particle management, whose events re-estimate the volumes they touch). A stage volume below a tenth of the step's start (a collapsing pair) is floored.

   Versions 0.9.6 to 0.9.8 put the content onto the re-estimated volumes every step instead, $U_i \leftarrow U_i\, V_i^{\mathrm{scheme}} / V_i^{\mathrm{est}}$. That made $\sum V_i^{\mathrm{est}} \rho_i$ exact but fed the estimate's per-particle noise into the density, and the remap is gone.

With items 1 and 2 the Lagrangian Sod shock converges like the static one and the mass drift shrinks with $N$; with item 3 the mass is conserved to round-off on a periodic domain. With a scaled motion ($\alpha < 1$) the mass flux of the frame, $(1 - \alpha)\rho u$, is not zero and its central part leaks through the pair defect: the fix is complete only for $\alpha = 1$. The remaining defect is the asymmetry of the central part and of the pairs the aligned flux orients. The measurements (the Euler Sod, the Woodward–Colella blast with and without particle management, a Burgers shock) are on the [Verification](@ref "The Lagrangian frame: mass and shocks") page.

Positions use only the explicit part of the tableau: $X_k = x^n + \Delta t \sum_{j<k} \tilde a_{kj} K_{X,j}$ with $K_{X,j} = w(X_j, Y_j)$.

## Movers

| Mover | Grid velocity | Requires |
|---|---|---|
| `NoGridMover()` | $0$ (static grid; the moving-grid code paths are compiled away) | – |
| `LagrangianMover()` | `fluid_velocity(eq, U)` | `fluid_velocity` for the PDE |
| `ScaledLagrangianMover(α)` | $\alpha\,$`fluid_velocity(eq, U)` | `fluid_velocity` |
| `PrescribedMover(f)` | `f(x::Space, t)` | – |

Pass the mover when building the grid: `ParticleGrid(geom, dx, wf, M; mover = LagrangianMover())`. Boundary (ghost) particles do not move.

A custom mover subtypes `GridMover` and implements

```julia
grid_velocity(::MyMover, eq, U, p, pg, t) -> Space{D, T}
```

Custom `GridMover` subtypes work with the standard stepper. The block pipeline accepts the four
built-in movers listed above.

evaluated at the current stage positions (`pg.core.positions`) and stage state `U`. Mesh-quality corrections, such as a repulsion term that keeps Lagrangian particles from clustering, belong here.

## Geometry during a step

Within a step the neighbour **topology is frozen**: each particle keeps the neighbour list from the start of the step. At every stage, `set_positions!` writes the stage positions and `refresh_geometry!` recomputes distances (minimum image) and weights. Pairs that move beyond the cutoff get weight zero; pairs that come within the cutoff during the step are picked up by the full neighbour search at the end of the step. This is the usual neighbour-skin assumption, and it holds when particles move only a fraction of the cutoff per step. With `full_search_per_stage = true` the stepper instead runs a full search at every stage.

The MOOD checkpoint for stage $k$ recomputes $K_{E,k-1}$, so the geometry is switched to $X_k$ only after that checkpoint has finished.

## PDE API for moving grids

```julia
fluid_velocity(eq, U) -> Space{D, T}                       # Lagrangian movers only
max_eigenvalue(eq, U, d, shift) -> T                       # the wave speed bound (always required)
```

The wave speed bound is one hook for every frame: `max_eigenvalue(eq, U, d, shift)` is $\max_k |\lambda_{d,k} - \mathrm{shift}|$, the grid at rest calls it with `shift = 0` (the three-argument form) and the frames with the frame velocity $w_d$. With the exact relative bound a Lagrangian frame gets its full reduction of the dissipation; this matters for Rusanov fluxes in particular. A scalar equation gets the exact $|\text{wave\_speed}(U) - w_d|$ by default, an equation with linear diagonal transport ([`transport_speeds`](@ref)) the exact $\max_k |a_{k,d} - w_d|$, and its Rusanov flux dissipates every component with its own relative speed $|a_{k,d} - w_d|$ in both frames. An equation that still implements only the three-argument form of 0.9 runs on moving grids with the safe bound $\max|\lambda_d| + |w_d|$ (a system without transport speeds; deprecated, the stepper warns).

## Limitations

- **Time step.** `get_time_step` uses the absolute wave speeds $|\lambda|$, not $|\lambda - w|$. For co-moving grids this is conservative. If the grid moves *against* the waves, the relative speed is larger, and the CFL number has to be reduced accordingly. The particle displacement $|w|\,\Delta t$ should also stay well below the cutoff radius.
- **Volumes** in `pg.core.volumes` are recomputed after every step from the new geometry with the stepper's `volume_estimator`, except in the content form (the Lagrangian movers with MUSCL, item 3 above), which keeps the volumes the scheme integrated; see [Particle Volumes and Adaptivity](@ref).
- **Conservation.** Like the static collocation scheme, the ALE scheme is not exactly conservative in general; mass errors converge with the scheme's order. On Lagrangian clouds (`LagrangianMover` with MUSCL, see above) the mass is conserved to round-off on closed or periodic domains and to the wall pairs' dissipation otherwise; momentum and energy, and the mass of a `ScaledLagrangianMover`, keep the pair defect of the central flux parts; the other schemes keep the frozen-velocity frame and its resolution-independent gain at shocks. Pure Lagrangian motion through strong shocks needs particle management (`ParticleAdaptivity`): without it the particles collapse and cross, and the stepper warns. Particle insertion and merging between steps (`adapt_particles!`) *are* exactly conservative with respect to `total_mass`, also for calls with several events and, with the adaptivity's `volume_estimator` set to the stepper's (the builders do this), across the following volume re-estimation. Mass on a moving grid is only a convergent quantity with `MLSVolumes`; `ShepardVolumes` have a resolution-independent bias on stretched clouds.
- **Particle distribution.** Lagrangian motion clusters particles in compressions. Use `ParticleAdaptivity` between steps, and/or a mover that adds a smoothing velocity.
- **Reordering** has to happen between steps, as for static grids.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["GridMovers.jl"]
Private = false
```

The hooks of the Lagrangian frame that a scheme uses (not exported):

```@docs
HyperCloudCore.ale_volume_term
HyperCloudCore.frame_velocity
```
