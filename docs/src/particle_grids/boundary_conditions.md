# Boundary Conditions

Boundary conditions act on the boundary (ghost) particles of the narrow band around the physical region. They are registered per boundary tag in the domain's `bc_map` and applied by `apply_boundary_conditions!`, which iterates over the map and calls each condition's functor.

The time stepper applies them to **every state it builds**: each stage state $Y_i$ (after the implicit solve) and the final state. MOOD re-forms a candidate after an order drop, and the boundary conditions are re-applied to that candidate as well. Interior particles are never touched by a boundary condition, and boundary particles are never updated by the spatial scheme; their right-hand side is zero. They do take part in the scheme's gather pass, so a boundary particle carries a reconstruction gradient like every other particle and both sides of a wall pair are reconstructed (up to 0.8 the ghost side was piecewise constant, which made the wall rows first order whatever the condition).

On moving grids, boundary particles keep their positions (their grid velocity is zero).

## Built-in conditions

On a domain with [moving pieces](@ref "Moving Boundaries") the ghost particles of a piece follow it; the fit-based conditions below evaluate them at the time of the state they build and hand the wall velocity to their operator.

- **`FixedDirichlet`** sets every boundary particle with the given tag back to its value in `pg.rhos`. Because boundary particles are never advanced, this is their initial state.
- **`OutflowBC`** is a zero-gradient (transmissive) condition using a nearest-donor sweep. Interior particles act as donors; in up to five passes, each unresolved boundary particle with the tag copies the state of its nearest already-resolved neighbour. A boundary particle that finds no donor keeps its initial state.
- **`ExtrapolationBC(degree)`** is the transmissive condition of polynomial degree `degree` (0–5): the boundary particle takes the value *at its own position* of a one-sided MLS fit through the interior (see below). Degree 0 is the weighted average of the data (the donor and its interior neighbours), close to the donor copy of `OutflowBC`; degree `q` keeps the first `q` derivatives of the interior solution continuous across the boundary. It needs no wall geometry.
- **`MirrorBC(op; degree, bounded)`** is the wall condition built from the mirror image: the one-sided fit is evaluated at the mirror point $x - 2\varphi n$ behind the wall ($\varphi$ the wall distance, $n$ the outward normal of the particle, from the domain's [shape](@ref Shapes)), and the boundary particle stores `op(eq, U, wall::WallPoint)` of the value `U` found there. Without `op` the mirrored value itself is stored, an even reflection of every component (a symmetry plane, zero normal derivative). Physics packages supply the operators of their walls: a slip wall reflects the normal velocity, `op(eq, U, w) = reflect_velocity(eq, U, w.normal)`; a diffuse kinetic wall builds a Maxwellian from the wall state. `op` must be a bits-type callable (a plain function or struct without captured arrays). With `bounded` (the default) the mirrored value is clamped to the range of the data of its fit before `op` is applied, see the stability notes. On a planar wall the mirror image is exact and the condition as accurate as the fit; on a curved wall it is second-order accurate. Requires a shape-based domain.

### The fit

`ExtrapolationBC` and `MirrorBC` share one kernel. For a boundary particle it

1. finds the **donor**: the interior particle nearest to the target point (the particle itself, or its mirror image), searched in the particle's neighbour list, then in its neighbours' lists (the outermost ghosts of the $R + \Delta x$ band have no interior neighbour), and refined by walking the neighbour graph towards the target;
2. chooses the **degree** $q$: starting from the requested one, it is lowered one step at a time until the donor and its interior neighbours number at least $1.5\times$ its unknowns, or, failing that, an interior neighbour of the donor does (the one nearest to the target, which then becomes the donor: a corner particle has 3–4 interior neighbours for the 6 unknowns of a 2-D quadratic, its neighbours further inside more, and a well-supported fit a little farther away is still exact for polynomials while a lowered degree is not); then at most the MOOD order of that donor minus one; in 3-D at most 3;
3. fits a polynomial of degree $q$ **centred at the target point** through the donor and its **interior** neighbours only (ghost states are being built and must not enter), weighted by their distance to the target with the grid's weight function, with the basis scaled by the largest data distance (which balances the moment matrix, important in Float32) and with the conditional regularisation of every MLS fit; the constant term is the value at the target. The degree is lowered further if the moment matrix does not factorise; degree 0 is the weighted average of the data.

The fit is linear in the data, so the kernel evaluates it as weights of the stencil's states: with the moment matrix
$C$ and the basis $p_t$ and weight $w_t$ of a data point, the value at the target is $\sum_t w_t\,(z \cdot p_t)\,U_t$ with
$z = C^{-1} e_1$ (at the wall point $z = C^{-1} p_w$). The block pipeline stores these weights once per ghost and sums
them for every block ([One launch per pass](@ref)), so both pipelines give the same ghost states.

An operator that declares `uses_wall_state` gets the same fit's polynomial evaluated at the wall point as a second
argument, `op(eq, U, wall, U_wall)`: a balance imposed at the wall (the returning flux of a diffuse kinetic wall) must
not be taken at the mirror point, whose depth differs from ghost to ghost (a first-order error of the scheme's flux
through the wall out of equilibrium). A boundary particle without any interior particle within two hops keeps its state. The cost is one small fit per boundary particle per stage, a few percent of a flux evaluation (timings on the [Benchmarks](@ref "Cost of the fit-based boundary conditions") page).

### Stability

The ghost states feed back into the interior scheme through the stencils of the near-wall particles, so a condition that amplifies perturbations of the interior data grows without bound. Four measures keep the fit-based conditions stable (the test cases and errors behind them are on the [Verification](@ref "Fit-based boundary conditions") page):

1. **No ghosts close to the wall.** A ghost much less than Δx outside the wall, with the first interior particle up to Δx inside, has its mirror point in the gap between them, so the fit extrapolates, and the ghost is slaved to the interior next to it every stage. Such ghosts arise from a jittered wall row (about half of it crosses the wall) and from every wall off the lattice (curved walls, obstacles, box extents that are not a multiple of Δx). The point generator therefore reflects jittered interior points back inside and snaps points less than Δx/2 outside a wall onto it, as interior particles ([Point generation](@ref)). With these clouds the mirror converges with about the error of exact ghost values.
2. **The fit is centred at the target point** and weighted from it. A Taylor fit centred at the donor and evaluated at the target amplified perturbations on jittered clouds (the mirror point often lies between the donor and the wall, outside the one-sided data cloud) and grew without bound for every degree ≥ 1.
3. **The degree margin** (1.5× the unknowns): an exactly determined one-sided fit has large coefficients.
4. **The bound of `MirrorBC`**: the mirrored value is clamped to the range of its data. On the current clouds it changes nothing in the tests, and it stays the default as a safeguard. (Under MUSCL3 the donor-order cap runs a requested degree 3 as degree 2.)

**Ghost gradients.** The ghosts take part in the gather pass, so both sides of every wall pair are reconstructed. With the ghost side piecewise constant (up to 0.8) the wall rows were first order, and a condition that mirrors the numerical solution fed that error back. Since the ghosts are gathered they carry what every particle carries: a reconstruction gradient, the curvatures MOOD's `MOODu2` reads, and possibly a lowered order (a starved ghost keeps the highest order its neighbours support; under `EPD1` an edge to it runs at that order). `MOODu2` compares a particle's curvature with its neighbours'; with the ghosts' curvatures zero its smooth-extremum test always failed on the wall rows, which made it `MOODu1` there. The gather of the ghosts costs up to about 20 % of a step where they are many (3-D, a few percent in 2-D). Leaving out the ghosts that no interior particle reads (13–37 % of the band, depending on the stencil) saves nothing measurable: those are the outer rows, with few neighbours and cheap fits.

**`ExtrapolationBC`** has no bound (an extrapolation legitimately leaves the range of its data) and is an **outflow** condition. Use degree 1 (the default) unless a run shows otherwise, and never use it at a wall with tangential flow (there even degree 1 grows: use `MirrorBC`). Higher degrees are worth having where the flow is genuinely outgoing; a degree `q` needs `R ≳ (q + 0.5)Δx` in 1-D. In Float32 use degree ≤ 2 (degree 3 extrapolation amplifies the round-off to 10⁻¹), and in 3-D at most degree 3 is used.

A stationary tagged wall can prescribe a velocity field. [`RigidWallRotation`](@ref) supplies rigid rotation about a
point in 2-D or an axis in 3-D. The wall model samples the field at the ghost foot $x - \varphi n$ and uses its
tangential component. [`patch_load`](@ref) projects the field with each quadrature normal. The field describes
sliding along the surface. Ghost operators still receive the geometry's velocity, acceleration and spin in their
`WallPoint`. Fields on moving pieces and free bodies raise an error.

```@docs
RigidWallRotation
wall_velocity_field
HyperCloudCore.wall_velocity_valid
```

## Writing your own

Subtype `AbstractBoundaryCondition` and implement the functor:

```julia
struct MyBC <: AbstractBoundaryCondition end

function (::MyBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t, reference)
    foreach_particle(_my_bc_body!, get_backend(), pg.meta.N,
                     (rhos_buffer, pg.core.is_boundary, pg.core.tags, pg.core.positions, tag, t))
    return nothing
end

# Kernel body: called for every particle, writes only the entry of its own particle
@inline function _my_bc_body!(i, buf, is_boundary, tags, positions, tag, t)
    (is_boundary[i] && tags[i] == tag) || return nothing
    buf[i] = ...   # write in place, e.g. a state from positions[i] and t
    return nothing
end
```

The loop over the particles is a kernel launch, as in the conditions of the package: it runs on the active backend and follows the [rules for kernel bodies](@ref "Rules for kernel bodies"). A plain `for` loop in the functor works on a host grid only (on a device grid it would index a device array element by element).

| Argument | Meaning |
|---|---|
| `pg` | The grid; positions, tags, flags, neighbour lists and the wall geometry (`pg.core.normals`, `pg.core.wall_distances`) are available |
| `rhos_buffer` | The state vector being built (a stage buffer, the MOOD candidate, or the final state). **Modify this one**, not `pg.rhos`. |
| `tag` | The boundary tag this call is responsible for |
| `ts` | The time stepper (useful for type-based dispatch) |
| `eq` | The PDE |
| `t` | Time of the state being built (stage time, or `t + dt`) |
| `reference` | The state of the step start (as `FixedDirichlet` reads it); a condition that does not need it ignores it |

Register the condition with `get_rectangular_domain(...; bc_map = Dict{Int, AbstractBoundaryCondition}(1 => MyBC()))`; the map has to be of that type (a plain `Dict(1 => MyBC())` is a `Dict{Int, MyBC}`, which the constructors do not accept). Use `pg.shared` buffers for scratch space (as `OutflowBC` does with `pg.shared.int_buffer`) rather than allocating. A condition that reads the wall normals should return `true` from [`requires_shape`](@ref), so that a domain without a shape is refused when the grid is built instead of feeding `NaN`s to the kernel. Most wall conditions need no functor of their own: a `MirrorBC` with an operator on the mirrored state and the [`WallPoint`](@ref) covers reflections of any kind.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["BoundaryConditions.jl"]
Private = false
```
