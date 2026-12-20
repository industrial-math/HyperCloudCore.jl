<div align="center">

<img alt="HyperCloudCore.jl" src="logos/svg/logo.svg#gh-light-mode-only" width="480">
<img alt="HyperCloudCore.jl" src="logos/svg/logo-dark.svg#gh-dark-mode-only" width="480">

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23124663.svg)](https://doi.org/10.5281/zenodo.23124663)
[![Build Status](https://github.com/industrial-math/HyperCloudCore.jl/actions/workflows/julia-ci.yml/badge.svg)](https://github.com/industrial-math/HyperCloudCore.jl/actions/workflows/julia-ci.yml)
[![Coverage](https://codecov.io/gh/industrial-math/HyperCloudCore.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/industrial-math/HyperCloudCore.jl)
[![Dev Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/)
[![Stable Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://www.industrial-mathematics.org/HyperCloudCore.jl/stable/)

[![AI generation](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/industrial-math/HyperCloudCore.jl/badges/aisignoff-generation.json)](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/aisignoff/)
[![Human review](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/industrial-math/HyperCloudCore.jl/badges/aisignoff-human-review.json)](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/aisignoff/)
[![AI review](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/industrial-math/HyperCloudCore.jl/badges/aisignoff-ai-review.json)](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/aisignoff/)
[![AI review findings](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/industrial-math/HyperCloudCore.jl/badges/aisignoff-findings.json)](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/aisignoff/)

</div>

**HyperCloudCore.jl** is a high-performance, physics-agnostic meshless solver backend designed for the numerical integration of hyperbolic Partial Differential Equations (PDEs) in Julia.

By operating entirely on unstructured point clouds, the framework completely bypasses traditional mesh-generation bottlenecks. It achieves this using **Generalized Finite Differences (GFD)** driven by **Moving Least Squares (MLS)** approximations to construct highly accurate spatial operators directly on arbitrary node distributions.

Built with a zero-overhead, trait-based API, `HyperCloudCore` provides a strict but flexible mathematical engine. Users simply define their governing physical equations, fluxes, and source terms, while the backend autonomously handles the complex spatial reconstruction, stabilization, and time integration.

> HyperCloudCore.jl started as a fork of meshfree4hypeq by Klaas Willems, the code accompanying Willems, Klar and Samaey, J. Sci. Comput. 105 (2025) 90. It has since been largely rewritten and extended.

## Core Capabilities
* **Meshless Spatial Discretization:** High-order spatial gradients via MLS, supporting advanced reconstruction schemes like **MUSCL** (stabilized by Multi-Dimensional Optimal Order Detection, or **MOOD**) and meshless **WENO**.
* **Advanced Time Integration:** A robust suite of time-steppers including explicit Strong Stability Preserving Runge-Kutta (**SSP-RK**) methods and **IMEX** (Implicit-Explicit) tableaus for resolving stiff operator interactions.
* **Unified Source Term API:** Zero-cost tuple unrolling for stacking multiple explicit (e.g., gravity, body forces) and implicit (e.g., stiff kinetic relaxation) source terms natively into the sub-stages of the RK/IMEX tableaus.
* **Dimensional & Physical Generality:** A completely decoupled architecture allowing it to solve anything from simple 1D scalar advection to 3D non-linear gas dynamics (Euler) and kinetic relaxation systems without altering the core solver logic.

## Quick Start Guide: Step-by-Step Implementation
This guide details the complete configuration and execution of a numerical simulation using the HyperCloudCore framework. Because HyperCloudCore is a physics-agnostic mathematical engine, we will demonstrate how to define a custom governing equation from scratch, discretize it on a two-dimensional rectangular domain, and march the solution forward in time.

### 1. Define the Governing Equation
The mathematical system must be defined by creating a custom structure that subtypes the abstract `HyperbolicPDE` type. To satisfy the core engine's API contract, we explicitly extend two fundamental methods: `flux` and `wave_speed` (the signed speed of a scalar equation, which the upwind schemes and `UpwindFlux` use; the wave speed bound `max_eigenvalue(eq, U, d, shift) = |wave_speed − shift|` of the Rusanov flux and the CFL step follows from it, a system implements `max_eigenvalue(eq, U, d, shift)` itself). In this example, we formulate a simple 2D linear advection equation for a scalar variable (M=1) with a constant advection velocity of $(1.0, 1.0)$ along the domain diagonal.

### 2. Formulate the Computational Domain
We instantiate a standard rectangular geometry and map discrete boundary tags to appropriate physical boundary conditions.

### 3. Initialize the Particle Grid and State
The continuous geometry is seamlessly discretized into a meshfree point cloud based on a nominal spatial resolution, entirely eliminating the need for unstructured mesh generation.

### 4. Configure Spatial and Temporal Discretizations
We define a spatial divergence interpolator and pass it to an explicit Runge-Kutta time integrator to advance the system.

### 5. Create Time Loop
We create a simple time loop to integrate our linear advection equation up to time $t_{max}=.5$ using the functor of our Runge-Kutta time integrator.

### 6. Visualize Results
Finally, we plot the integrated results compared to the initial condition as a simple scatter.

---

## Complete Example Code

```julia
using HyperCloudCore
using StaticArrays
using Plots

# =========================================================================
# 1. DEFINE THE PHYSICS (CUSTOM PDE)
# =========================================================================
struct SimpleAdvection{D, M, T} <: HyperbolicPDE{D, M, T,}
    vel::SVector{D, T}
end

@inline HyperCloudCore.flux(eq::SimpleAdvection{D, M, T}, U::State{M, T}) where {D, M, T} = 
    Flux{D, M, T}(ntuple(d -> eq.vel[d] * U, Val(D)))

@inline HyperCloudCore.wave_speed(eq::SimpleAdvection, U::State, d::Int) = 
    eq.vel[d]

eq = SimpleAdvection{2, 1, Float64}(SVector(1.0, 1.0))

# =========================================================================
# 2. DEFINE THE GEOMETRY & BOUNDARIES
# =========================================================================
bc_map = Dict{Int, AbstractBoundaryCondition}(
    1 => FixedDirichlet(), # Left boundary
    2 => OutflowBC(),      # Right boundary
    3 => FixedDirichlet(), # Bottom boundary
    4 => OutflowBC()       # Top boundary
)

domain = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); bc_map=bc_map)

# =========================================================================
# 3. GENERATE THE PARTICLE GRID & INITIALIZE
# =========================================================================
nominal_dx = (0.025, 0.025)

# The weight function carries the absolute cutoff radius (here 2.5 spacings),
# which is also the neighbour radius of the grid
interp_range_factor = 2.5
cutoff_radius = interp_range_factor * maximum(nominal_dx)
weight_func = ExponentialWeightFunction(1.0, cutoff_radius) # alpha = 1.0

# Build grid (Domain, nominal_dx, weight_func, Number of Equations M)
pg = ParticleGrid(domain, nominal_dx, weight_func, 1)

positions = HyperCloudCore.get_positions(pg)
x_coords = [pos[1] for pos in positions]
y_coords = [pos[2] for pos in positions]

# Initialize with Gaussian pulse centered at (0.25, 0.25)
for i in 1:pg.meta.N
    pos = positions[i]
    r2 = (pos[1] - 0.25)^2 + (pos[2] - 0.25)^2
    pg.rhos[i] = State{1, Float64}((exp(-100.0 * r2),))
end

# Cache initial state for plotting
rho_initial = [pg.rhos[i][1] for i in 1:pg.meta.N]

# =========================================================================
# 4. CONFIGURE NUMERICS
# =========================================================================
# UpwindDivergence(T, D, M, order, algorithm, flux)
main_grad = UpwindDivergence(Float64, 2, 1, 1, :Classic, UpwindFlux())

# MOOD() switches the a posteriori order reduction off
mood = MOOD()

# Utilizing a simple Forward Euler explicit tableau
tableau = RK1_Euler_Tableau(Float64)
time_stepper = GeneralRKTimeStepper(eq, main_grad, mood, tableau)

# =========================================================================
# 5. EXECUTE MAIN INTEGRATION LOOP
# =========================================================================
t = 0.0
t_end = 0.5
cfl = 0.4 # Stability factor for explicit Euler

println("Starting simulation...")
while t < t_end
    dt = cfl * get_time_step(pg, eq, main_grad)
    dt = min(dt, t_end - t)
    
    time_stepper(eq, pg, t, dt)
    global t += dt
end
println("Simulation complete.")

# Extract final state
rho_final = [pg.rhos[i][1] for i in 1:pg.meta.N]

# =========================================================================
# 6. PLOT INITIAL VS FINAL STATE
# =========================================================================
# Plot t = 0.0
p1 = scatter(
    x_coords, y_coords,
    zcolor=rho_initial,
    markersize=3.5,
    markerstrokewidth=0,
    aspect_ratio=:equal,
    xlims=(0, 1), ylims=(0, 1),
    title="Initial Condition (t = 0.0)",
    xlabel="x", ylabel="y",
    colorbar=true,
    color=:viridis
)

# Plot t = 0.5
p2 = scatter(
    x_coords, y_coords,
    zcolor=rho_final,
    markersize=3.5,
    markerstrokewidth=0,
    aspect_ratio=:equal,
    xlims=(0, 1), ylims=(0, 1),
    title="Solution at t = $(t_end)",
    xlabel="x", ylabel="y",
    colorbar=true,
    color=:viridis
)

# Combine into a side-by-side comparison and save
fig = plot(p1, p2, layout=(1, 2), size=(900, 400))
savefig(fig, "advection_comparison.png")
display(fig)
```

The [documentation](https://www.industrial-mathematics.org/HyperCloudCore.jl/dev/) describes every part of the engine; its home page has a shorter quick start without plotting, and [HyperCloud.jl](https://github.com/industrial-math/HyperCloud.jl) runs whole simulations from parameter dictionaries.

## License
The code is licensed under the MIT License (see `LICENSE`).
The logos in `logos/` are licensed under CC BY 4.0 (see `logos/LICENSE`).
"HyperCloud" and the HyperCloud logos identify this project; please don't use them in a way that suggests endorsement.

## AI Declaration

Portions of this codebase and documentation were drafted by Claude Opus 5.5 and Fable 5.1 using Claude Code. All code has been human-reviewed, verified, and tested. If you notice any inaccuracies or unexpected behavior, please open an issue.
