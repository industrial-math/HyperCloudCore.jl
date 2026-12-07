# Meshfree WENO

A weighted essentially non-oscillatory scheme for **scalar** equations. In each direction it blends a central MLS gradient with an upwind-biased one; the weights favour whichever stencil is smoother.

## From finite volumes to particles

Grid-based WENO combines several candidate stencils with non-linear weights that vanish for stencils crossing a discontinuity. On a particle cloud the candidates are subsets of the neighbourhood:

- **Central stencil $C$:** all neighbours.
- **Directional stencil $S_d$:** for each direction $d$, only the neighbours on the upwind side, i.e. $x_{ij,d} < 0$ if $v_d > 0$ and $x_{ij,d} \ge 0$ otherwise.

Each stencil gets an MLS fit of the state differences, and the first derivatives of that fit serve as smoothness indicators.

## Formulation

For a stencil whose fit (of degree up to `order`) has the first derivatives $\partial_d u$, the smoothness indicator is

```math
IS = \sum_{d=1}^{D} \big(\partial_d u\big)^2 \Delta x^2 ,
```

with $\Delta x = \min_d \Delta x_d$. Only the first derivatives enter: the fit's higher-degree coefficients are computed (they make the first derivatives more accurate) but not used in $IS$, so a smooth extremum and a kink with the same gradient magnitude get the same weights. (The code contains a $\Delta x^4$ weight for higher-order coefficients, but the indicator loop only sees the $D$ first derivatives, so that branch is never taken.) The weights are

```math
\beta = \frac{1/2}{(IS + \epsilon)^2}, \qquad
w_S = \frac{\beta_S}{\beta_S + \beta_C}, \quad w_C = \frac{\beta_C}{\beta_S + \beta_C},
```

with $\epsilon = 10^{-12} s^2$, $s^2 = \max(u_i^2, IS_C)$ ($s = 1$ for a locally zero field), applied per state component. The offset is relative to the local data, so the weights do not depend on the scale of $u$: a profile of height $10^{-13}$ is blended like one of height 1 (an absolute $10^{-12}$ blended it half and half). The code evaluates $w_S = 1/(1 + q^2)$ with $q = (IS_S/s^2 + 10^{-12})/(IS_C/s^2 + 10^{-12})$, the same weights from normalised indicators, so neither the offset (which would underflow in Float32 below $|u| \approx 10^{-13}$) nor squared offsets leave the floating-point range; scaling $u$ by a power of two scales the result exactly, in Float64 and Float32, as long as $u_i^2$ and the indicators stay normal numbers (in Float32 roughly $|u| \gtrsim 10^{-19}$; where they underflow, e.g. in the far tails of a Gaussian, the weights agree to about $10^{-7}$). The divergence is

```math
\nabla\cdot F_i \approx \sum_d v_d \left( w_S\, (\partial_d u)_{S_d} + w_C\, (\partial_d u)_C \right),
\qquad v_d = {\tt wave\_speed}(eq, U_i, d).
```

This is the advective form $v\cdot\nabla u$ with the speed frozen at $U_i$. It is exact for linear advection; for non-linear scalar laws it is a quasi-linear approximation and not conservative.

## Construction

```julia
WENO(T, D, M, order; div_order = 0)
```

- `order ≥ 2` is required (asserted). It sets the degree of the fits, i.e. the accuracy of the gradients; the smoothness indicators use only their first derivatives.
- `M == 1` is asserted. The upwind side of a stencil needs a single wave speed per direction; systems would need a characteristic decomposition first.
- `div_order > 0` caps the fit degree at `min(div_order, current order)`.

## Behaviour

- **Stateless:** no pre-gather pass; the masked fits run inside the flux call and use `ib.mask`.
- **Starved stencils.** The central degree is lowered locally until the neighbourhood suffices. A directional stencil that is too small for degree 1 is skipped, and that direction uses the central gradient alone.
- **MOOD.** The scheme reads `particle_orders[i]`; `order_reach = 0`.
- **Moving grids.** With an `ALEFrame`, [`wave_speed`](@ref) returns $v_d - w_d$, so both the upwind side and the transport speed are relative to the moving particle.

## Reference

```@docs
WENO
```
