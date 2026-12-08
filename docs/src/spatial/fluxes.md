# Numerical Flux Functions

Riemann-based schemes (Upwind Classic and MUSCL) treat the midpoint between particle $i$ and neighbour $j$ as an interface. They resolve the jump between the left and right states there with a numerical flux.

## Interface fluxes and the factor 2

For each neighbour, the scheme stores the difference $F_{\text{num},ij} - F(U_i)$, and the MLS kernel differentiates it with respect to the neighbour offset. The interface sits at $x_i + x_{ij}/2$, so to first order

```math
F_{\text{num},ij} - F(U_i) \approx \tfrac12\, x_{ij} \cdot \nabla F ,
```

and the scheme multiplies the fitted derivative by 2. The central scheme differentiates $F(U_j) - F(U_i)$ directly and has no such factor.

Left and right are assigned per direction $d$ by the sign of the offset: if $x_{ij,d} > 0$, then $i$ is the left state and $j$ the right one for direction $d$ (`sort_flux`).

## Rusanov (local Lax–Friedrichs)

```math
F_{\text{num},d} = \tfrac12 \left( F_d(U_L) + F_d(U_R) - s_d\, (U_R - U_L) \right),
\qquad s_d = \max\big(\lambda_d(U_L), \lambda_d(U_R)\big),
```

with $\lambda_d$ from `max_eigenvalue(eq, U, d)` (the wave speed bound at `shift = 0`). It needs no eigen-decomposition and works for any system.

### Linear diagonal transport

An equation whose flux is $F_d(U) = a_d \odot U$ with per-component speeds $a_d$ that do not depend on the state (a
discrete-velocity model: component $k$ is the distribution at the velocity $v_k$, $a_{k,d} = v_{k,d}$) declares them
with [`transport_speeds`](@ref)`(eq, d)`. The Rusanov flux then dissipates every component with its own speed,

```math
F_{\text{num},d} = \tfrac12 \left( F_d(U_L) + F_d(U_R) - |a_d| \odot (U_R - U_L) \right),
```

which is the exact upwind flux of every component, $\max(a_{k,d}, 0)\, U_{L,k} + \min(a_{k,d}, 0)\, U_{R,k}$. The
largest speed for all components would smear the slow ones, and near equilibrium that dominates the error. `UpwindFlux` and
`AlignedRusanovFlux` fall back to it (for $M = 1$ `UpwindFlux` takes $|a_{1,d}|$ instead of the secant). In an `ALEFrame`
the speeds are the relative ones, $a_d - w_d$; in a `LagrangianFrame` the frame velocity $w_d$ is that of the mean
interface state $\tfrac12 (U_L + U_R)$ of the pair. For a block equation the speeds of block $b$ come from
[`block_transport_speeds`](@ref)`(eq, d, b)`.

## Upwind

For scalar equations ($M = 1$) the dissipation coefficient is the Rankine–Hugoniot speed

```math
s_d = \left| \frac{F_d(U_R) - F_d(U_L)}{U_R - U_L} \right| ,
```

falling back to $|{\tt wave\_speed}(eq, U_L, d)|$ when $|U_R - U_L| \le \sqrt{\varepsilon}\,\max(|U_L|, |U_R|)$ with $\varepsilon$ = `eps(T)` (the secant loses its digits as the states approach each other). For systems ($M > 1$) a proper upwind flux would need a characteristic decomposition, so `UpwindFlux` dispatches to `RusanovFlux` instead.

## On moving grids

On a moving grid the stepper passes the PDE wrapped in an `ALEFrame`, whose flux is $F - wU$, whose `max_eigenvalue` is the shifted spectrum and whose [`wave_speed`](@ref) is the shifted speed. Both fluxes therefore dissipate with the *relative* wave speed without any change to the flux code. The frame calls the equation's wave speed bound `max_eigenvalue(eq, U, d, shift)` with its velocity as the shift (see [Moving Grids (ALE)](@ref)); the defaults of a scalar equation (`|wave_speed − shift|`) and of [`transport_speeds`](@ref) (`maximum(|a_d − shift|)`) are exact.

## Writing your own

Subtype `NumericalFluxFunction` and implement

```julia
(::MyFlux)(f_L::Flux{D,M,T}, f_R::Flux{D,M,T}, F_L::Flux{D,M,T}, F_R::Flux{D,M,T}, eq::HyperbolicPDE{D,M,T}) -> Flux{D,M,T}
```

The arguments hold one left/right state and flux per direction `d`. Call only the PDE API on `eq` (no field access), so the flux keeps working inside an `ALEFrame`.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["FluxFunctions.jl"]
Private = false
```
