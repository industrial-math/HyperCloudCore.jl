export BlockState, BlockTimeStepper, BlockOf, num_blocks, block_flux, block_max_eigenvalue, block_admissible, block_view, set_block_states!,
       block_wave_speed, block_is_admissible, block_transport_speeds, block_moments, parent_equation
export AbstractBlockSource, AbstractExplicitBlockSource, AbstractImplicitBlockSource, BlockSourceTerm
export reduction_type, block_reduce, block_source, block_implicit_solve, block_partial, finalize_reduction
export block_fluid_velocity, wall_reduction_type, block_wall_reduce, block_wall_apply
export finalize_fluid_velocity, finalize_admissible
export reorder!

# =========================================================================
# BLOCK EQUATIONS
# =========================================================================
"""
    num_blocks(eq::HyperbolicPDE) -> Int
    block_flux(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) -> Flux{D, W, T}
    block_max_eigenvalue(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, d::Int, b::Int, shift::Real) -> T

The contract of a **block equation**: a system of `nb · W` components whose transport is block diagonal, so
that block `b` (components `(b − 1) W + 1 … b W`, a `State{W, T}`) has a flux and wave speeds of its own that
depend on that block only. The components couple through source terms and through per-particle reductions
only (discrete-velocity models: every velocity is transported on its own, the collision couples them through
the moments). Such an equation is a `HyperbolicPDE{D, W, T}` (its state type is the block) that implements
`num_blocks`, `block_flux` and `block_max_eigenvalue`; the [`BlockTimeStepper`](@ref) runs the schemes of the
package on every block with the same grid, stencils and weights.

Every `HyperbolicPDE` is a block equation with one block: the defaults are `num_blocks = 1`,
`block_flux = flux` and `block_max_eigenvalue = max_eigenvalue` (with the shift), so the block pipeline reproduces the
standard one for any equation, with a prescribed mover as well. A block equation whose blocks are linear diagonal
transports (a discrete-velocity model) gives their speeds ([`block_transport_speeds`](@ref)) instead of `block_flux`, which then defaults to `a_{b,d} .* U`: the
per-component upwind dissipation of the numerical fluxes. The rest of the block contract (per block: the signed speed,
the admissibility, the shifted bound, the contribution of the block to the per-particle moments ([`block_moments`](@ref))
and stress moments; across the blocks: the finalizers of the moments into the admissibility and the fluid velocity; the
whole equation it is a block form of, [`parent_equation`](@ref)) is optional, see the API page.
"""
num_blocks(::HyperbolicPDE) = 1

"""
    block_flux(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) -> Flux{D, W, T}

Physical flux of block `b` of a block equation (see [`num_blocks`](@ref)). The default is the linear diagonal transport
`a_{b,d} .* U` of a block equation that gives its [`block_transport_speeds`](@ref) `a_{b,d}` (a discrete-velocity model
implements those instead), else `flux(eq, U)` (an ordinary equation run as one block).
"""
@inline block_flux(eq::HyperbolicPDE, U::State, b::Int) = _block_flux_default(block_transport_speeds(eq, 1, b), eq, U, b)
@inline _block_flux_default(::Nothing, eq, U, b::Int) = flux(eq, U)
@inline _block_flux_default(::StaticVector, eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) where {D, W, T} =
    Flux{D, W, T}(ntuple(@inline(d -> block_transport_speeds(eq, d, b) .* U), Val(D)))

"""
    block_max_eigenvalue(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, d::Int, b::Int, shift::Real) -> T
    block_max_eigenvalue(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, d::Int, b::Int) -> T

The wave speed bound of block `b` (see [`num_blocks`](@ref)): the largest `|λ − shift|` of the block along axis `d`, the
[`max_eigenvalue`](@ref) of the block, in the frame moving at `shift` (a moving grid: the frames pass the velocity of
the frame). The five-argument form is the hook; the four-argument form is `shift = 0`. The default is the equation's own
`max_eigenvalue(eq, U, d, shift)`: an ordinary equation run as one block keeps its exact shifted bound. A block equation
implements it (a discrete-velocity model: the largest relative node speed over the velocities, so that the dissipation of
a Lagrangian frame vanishes where it should). Up to 0.9 the four-argument form was the hook, with the default
`block_max_eigenvalue(eq, U, d, b) + |shift|` on moving grids; a block equation that still implements only that form is
refused when the stepper is built.
"""
@inline block_max_eigenvalue(eq::HyperbolicPDE{D, W, T}, U::State, d::Int, b::Int) where {D, W, T} =
    block_max_eigenvalue(eq, U, d, b, zero(T))
@inline block_max_eigenvalue(eq::HyperbolicPDE, U::State, d::Int, b::Int, shift::Real) = max_eigenvalue(eq, U, d, shift)

"""
    block_transport_speeds(eq::HyperbolicPDE{D, W, T}, d::Int, b::Int) -> State{W, T} or nothing

The [`transport_speeds`](@ref) of block `b` of a block equation (see [`num_blocks`](@ref)): the per-component speeds
along axis `d` of a block whose flux is the linear diagonal transport `block_flux(eq, U, b)[d] = a_{b,d} .* U` (a
discrete-velocity model: the velocities of the block's components); the default is `transport_speeds(eq, d)`, the
speeds of an ordinary equation run as one block, `nothing` for an equation without them. The schemes see them as
`transport_speeds(BlockOf(eq, b), d)`, so the numerical fluxes dissipate every component of the block with its own
speed, in the moving frames with the relative one.

The [`BlockTimeStepper`](@ref) tabulates them once for every block (an array of `SVector{D, State{W, T}}` on its
storage); the flux pass gets `BlockOf(eq, b, speeds)` with the row of the table and reads the speeds, and the flux
`speeds[d] .* U`, from it instead of computing them from the equation: on a GPU a run-time index into tables inside the
equation copied the whole equation (a kernel argument) to local memory in every thread. The other passes get
`BlockOf(eq, b)` and call this function (inside kernels).
"""
@inline block_transport_speeds(eq::HyperbolicPDE, d::Int, b::Int) = transport_speeds(eq, d)

"""
    block_wave_speed(eq::HyperbolicPDE{D, 1, T}, U::State{1, T}, d::Int, b::Int) -> T
    block_is_admissible(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) -> Bool

The rest of the equation contract per block, which the schemes, numerical fluxes and MOOD call on the
[`BlockOf`](@ref) wrapper: the signed speed of a block of one component ([`wave_speed`](@ref); `UpwindFlux`, the
upwind divergences, WENO), the physical admissibility of the block's candidate (MOOD's PAD per block;
[`block_admissible`](@ref) adds the check across the blocks). The defaults are the speed of a block of one component
that gives its [`block_transport_speeds`](@ref) (a discrete-velocity block of one velocity), else the equation's own
`wave_speed(eq, U, d)`, and `is_admissible(eq, U)`: exact for an ordinary equation run as one block (the block is the
whole state), and `is_admissible` defaults to "every component finite" for any equation. A block equation with
several blocks implements them per block where its schemes need them.
"""
@inline block_wave_speed(eq::HyperbolicPDE, U::State, d::Int, b::Int) = _block_wave_speed(block_transport_speeds(eq, d, b), eq, U, d, b)
@inline _block_wave_speed(a::StaticVector{1}, eq, U, d::Int, b::Int) = @inbounds a[1]
@inline _block_wave_speed(a, eq, U, d::Int, b::Int) = wave_speed(eq, U, d)

"""
    block_is_admissible(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) -> Bool

Physical admissibility of the candidate state of block `b` (MOOD PAD per block, see [`block_wave_speed`](@ref) for
the family); the default is `is_admissible(eq, U)`.
"""
@inline block_is_admissible(eq::HyperbolicPDE, U::State, b::Int) = is_admissible(eq, U)

"""
    block_moments(eq::HyperbolicPDE{D, W, T}, U::State{W, T}, b::Int) -> SVector{K, T} or nothing

The per-particle moments of a block equation as the contribution of **one block**: `U` is block `b` of a particle (its
components `(b − 1) W + 1 … b W`), and the moments of the particle are the sum of the contributions of its blocks, which
HyperCloudCore forms itself ([`block_moments`](@ref)`(eq, Y, N, nb, p)`; on a state split over devices
([`BlockDevices`](@ref)) over every part's blocks, then over the parts). A discrete-velocity model gives the quadrature
of density, momentum and energy over the velocities of the block, every component what it holds (an `f` value its
mass, momentum and kinetic energy, a Chu `h` value its internal energy, whatever block its `f` lies in). The moments must
be linear in the state, so that they add up over blocks; their type is that of the contribution of the zero state.

What reduces over the blocks of a particle finalizes the summed moments: the cross-block admissibility of MOOD
([`finalize_admissible`](@ref), see [`block_admissible`](@ref)), the fluid velocity of a Lagrangian mover
([`finalize_fluid_velocity`](@ref), see [`block_fluid_velocity`](@ref)) and, by default, the parameters of a block
source ([`block_partial`](@ref), [`finalize_reduction`](@ref)). The default `nothing` is an equation without moments
(`block_admissible` is then `true`, and a source must give its own `block_partial`). Runs inside kernels.
"""
@inline block_moments(eq::HyperbolicPDE, U::State, b::Int) = nothing

"""
    block_moments(eq, Y, N, nb, p) -> SVector{K, T} or nothing
    block_moments(eq, bs::BlockState, p) -> SVector{K, T} or nothing

The moments of particle `p` of a block equation: the sum of the per-block [`block_moments`](@ref)`(eq, U, b)` over the
blocks of a block-major state array `Y` (block `b` at `Y[(b − 1) N + p]`, `nb` blocks), in block order. What a physics
package's own reductions over all blocks call (the walls, the snapshots of a run); not a hook. The second form reads a
`BlockState` on the host: the blocks it holds, with their global indices (for the part of a split state the
contribution of its blocks). Runs inside kernels (the first form).
"""
@inline block_moments(eq::HyperbolicPDE, Y, N::Int, nb::Int, p::Int) = _sum_blocks(block_moments, (eq,), Y, N, nb, 0, p)

# The sum over the blocks `1:nb` of the block-major array `Y` (global block index `off + b`) of the per-block contribution
# `f(args..., U, b)` of particle `p`, in block order; `nothing` for a contribution that is `nothing`. HyperCloudCore owns
# this indexing for every per-block reduction (the moments, a source's partial, the stress moments). Runs inside kernels.
@inline function _sum_blocks(f::F, args::Tuple, Y, N::Int, nb::Int, off::Int, p::Int) where {F}
    m = f(args..., (@inbounds Y[p]), off + 1)
    m === nothing && return nothing
    for b in 2:nb
        m += f(args..., (@inbounds Y[(b - 1) * N + p]), off + b)
    end
    return m
end
# The type of the per-block contribution `f(args..., U, b)` of an equation (at the zero state of block 1), `nothing` for an
# equation without it. Host-only.
function _contribution_type(f, args::Tuple, ::HyperbolicPDE{D, W, T}) where {D, W, T}
    P = typeof(f(args..., zero(State{W, T}), 1))
    return P === Nothing ? nothing : P
end

"""
    block_admissible(eq::HyperbolicPDE, Y, N, nb, p) -> Bool

Physical admissibility of particle `p` of a block equation across its blocks (the PAD of MOOD in the block pipeline;
block `b` of the particle is `Y[(b - 1) N + p]`): [`finalize_admissible`](@ref) of its summed [`block_moments`](@ref)
(for a discrete-velocity model the positivity of the moments). Not a hook: an equation gives its moments and
`finalize_admissible`; for one without moments it is `true`, which leaves the per-block check (every block finite,
`is_admissible` of the `BlockOf` wrapper) as the only one. Runs inside kernels.
"""
@inline block_admissible(eq::HyperbolicPDE, Y, N::Int, nb::Int, p::Int) = finalize_admissible(eq, block_moments(eq, Y, N, nb, p))

"""
    finalize_admissible(eq::HyperbolicPDE, m) -> Bool

The admissibility of a particle of a block equation across its blocks from its summed moments `m`
([`block_moments`](@ref)): a discrete-velocity model checks positive density and temperature. The default `true` (also
for an equation without moments, `m === nothing`): no check across the blocks. Runs inside kernels.
"""
@inline finalize_admissible(eq::HyperbolicPDE, m) = true

"""
    block_fluid_velocity(eq::HyperbolicPDE{D, W, T}, Y, N, nb, p) -> Space{D, T}

The fluid velocity of particle `p` of a block equation across its blocks (block `b` at `Y[(b - 1) N + p]`): what a
`LagrangianMover` or `ScaledLagrangianMover` moves the particle with in the block pipeline,
[`finalize_fluid_velocity`](@ref) of its summed [`block_moments`](@ref). Not a hook. Runs inside kernels.
"""
@inline block_fluid_velocity(eq::HyperbolicPDE, Y, N::Int, nb::Int, p::Int) = finalize_fluid_velocity(eq, block_moments(eq, Y, N, nb, p))

"""
    finalize_fluid_velocity(eq::HyperbolicPDE{D, W, T}, m) -> Space{D, T}

The fluid velocity of a particle of a block equation from its summed moments `m` ([`block_moments`](@ref); a
discrete-velocity model: the momentum over the density), for the Lagrangian movers in the block pipeline. The default
is an error. Runs inside kernels.
"""
finalize_fluid_velocity(eq::HyperbolicPDE, m) =
    error("`finalize_fluid_velocity` not implemented for $(typeof(eq)) (needed by a Lagrangian mover in the block pipeline)")

"""
    parent_equation(eq) -> HyperbolicPDE or nothing

The whole equation a block equation is the block form of (a discrete-velocity model in blocks: the model with its
state in one `SVector`), `nothing` (the default) for an equation that is not one. HyperCloudCore's defaults of the
host-side hooks that do not depend on the layout of the state forward to it: [`wall_species`](@ref),
[`wall_face`](@ref) and [`wall_traction`](@ref), so that a block form implements them only where they differ.
Host-only.
"""
parent_equation(eq) = nothing

"""
    wall_reduction_type(op, eq) -> Type or nothing
    block_wall_reduce(op, eq, Y, N, nb, g, wall::WallPoint[, Yw]) -> params
    block_wall_apply(op, eq, U::State{W}, b, params, wall::WallPoint, Y, N, nb, g) -> State{W}

The operator of a `MirrorBC` in the block pipeline, in the two passes of the pipeline: the mirrored interior state
of every block is fitted into a scratch array first (the even reflection); `block_wall_reduce` then turns the
mirrored blocks of ghost `g` (block `b` at `Y[(b - 1) N + g]`) into a bits value of parameters (a kinetic wall: the
density that returns the incident flux, summed over all velocities), and `block_wall_apply` gives the ghost state
of block `b` from its mirrored value `U`, the parameters and, if it needs other blocks of the ghost (a velocity
reflected into another block), the scratch array. `wall_reduction_type(op, eq)` is the parameter type; its default
`nothing` means that the operator acts block by block, `op(BlockOf(eq, b), U, wall)`, like a per-component
reflection. Kernel functions, as the operators themselves.
"""
wall_reduction_type(op, eq) = nothing
"The reduction of a wall operator over the mirrored blocks of ghost `g` (see [`wall_reduction_type`](@ref)); on a state split over devices it runs on every part over the gathered ghost rows of all blocks."
block_wall_reduce(op, eq, Y, N, nb, g, wall) = error("`block_wall_reduce` not implemented for $(typeof(op)) on $(typeof(eq))")
"The reduction of an operator that takes the wall-point states too (`uses_wall_state`): `Yw` holds them, block-major like `Y`."
block_wall_reduce(op, eq, Y, N, nb, g, wall, Yw) = error("`block_wall_reduce` with the wall-point states not implemented for $(typeof(op)) on $(typeof(eq))")
@inline _wall_reduce(op, eq, S, N, nb, g, wall, ::Nothing) = block_wall_reduce(op, eq, S, N, nb, g, wall)
@inline _wall_reduce(op, eq, S, N, nb, g, wall, Sw) = block_wall_reduce(op, eq, S, N, nb, g, wall, Sw)
"The ghost state of block `b` from its mirrored value and the wall parameters (see [`wall_reduction_type`](@ref))."
block_wall_apply(op, eq, U, b, params, wall, Y, N, nb, g) = error("`block_wall_apply` not implemented for $(typeof(op)) on $(typeof(eq))")

"""
    BlockOf(eq, b[, speeds]) <: HyperbolicPDE{D, W, T}

Block `b` of a block equation as an ordinary PDE of `W` components: `flux` is `block_flux(eq, ·, b)`,
`max_eigenvalue` is `block_max_eigenvalue(eq, ·, d, b, shift)` and `transport_speeds` is
`block_transport_speeds(eq, d, b)`, so the schemes and numerical fluxes run on the block unchanged. The block index
is a field (a run-time value): one compiled kernel serves every block. `speeds`: the block's transport speeds along
every axis (an `SVector{D, State{W, T}}`, the row of the stepper's table, see [`block_transport_speeds`](@ref)), from
which `transport_speeds` and `flux` read; `nothing` (the default): computed from the equation.
"""
struct BlockOf{D, W, T, EQ <: HyperbolicPDE{D, W, T}, C} <: HyperbolicPDE{D, W, T}
    eq::EQ
    b::Int
    speeds::C                       # the block's transport speeds, tabulated by the stepper; `nothing`: not given
end
BlockOf(eq::HyperbolicPDE, b::Int) = BlockOf(eq, b, nothing)

@inline flux(w::BlockOf, U::State) = _block_flux(w.speeds, w, U)
@inline _block_flux(::Nothing, w::BlockOf, U::State) = block_flux(w.eq, U, w.b)
@inline _block_flux(a::SVector{D}, w::BlockOf{D, W, T}, U::State{W, T}) where {D, W, T} =
    Flux{D, W, T}(ntuple(@inline(d -> (@inbounds a[d]) .* U), Val(D)))
@inline transport_speeds(w::BlockOf, d::Int) = _block_speeds(w.speeds, w, d)
@inline _block_speeds(::Nothing, w::BlockOf, d::Int) = block_transport_speeds(w.eq, d, w.b)
@inline _block_speeds(a::SVector, w::BlockOf, d::Int) = @inbounds a[d]
@inline max_eigenvalue(w::BlockOf, U::State, d::Int, shift::Real) = block_max_eigenvalue(w.eq, U, d, w.b, shift)
# (a missing forward silently fell back on the generic defaults: an admissibility of the equation was ignored on the
# block form, a velocity-based scheme failed)
@inline wave_speed(w::BlockOf, U::State, d::Int) = block_wave_speed(w.eq, U, d, w.b)
@inline is_admissible(w::BlockOf, U::State) = block_is_admissible(w.eq, U, w.b)
# The quantities of MOODu3's tolerance: the equation's own for a one-block equation (its block is the whole state); a block
# of several holds a part of the state, which has no rate of its own beyond transport (the defaults)
@inline nonadvective_rate(w::BlockOf, U::State, G) = num_blocks(w.eq) == 1 ? nonadvective_rate(w.eq, U, G) : zero(U)
@inline state_scale(w::BlockOf, U::State) = num_blocks(w.eq) == 1 ? state_scale(w.eq, U) : abs.(U)

# The wave speed bound of a block equation, checked when the stepper is built (host-only; see `_check_max_eigenvalue`):
# `block_max_eigenvalue(eq, U, d, b, shift)` is the hook. The four-argument form, the hook up to 0.9, is refused: its
# default is now the shift-0 call of the hook, so an equation that implements only it would not be called on moving grids
# and, without a bound of the whole equation, would recurse. Without either, the defaults take the equation's own bound.
function _check_max_eigenvalue(w::BlockOf{D, W, T}) where {D, W, T}
    E = typeof(w.eq)
    _overrides(block_max_eigenvalue, Tuple{E, State{W, T}, Int, Int, T}, Tuple{HyperbolicPDE, State, Int, Int, Real}) &&
        return nothing
    if _overrides(block_max_eigenvalue, Tuple{E, State{W, T}, Int, Int}, Tuple{HyperbolicPDE, State, Int, Int})
        throw(ArgumentError("$E implements `block_max_eigenvalue(eq, U, d, b)`: the hook of the wave speed bound of a " *
                            "block is now `block_max_eigenvalue(eq, U, d, b, shift)` (the largest |λ − shift| of block " *
                            "`b`), whose value at `shift = 0` is the four-argument form"))
    end
    num_blocks(w.eq) > 1 && !any(_max_eigenvalue_forms(w.eq)) && transport_speeds(w.eq, 1) === nothing &&
        throw(ArgumentError("`block_max_eigenvalue(eq, U, d, b, shift)` (the wave speed bound of a block) is not " *
                            "implemented for $E"))
    return _check_max_eigenvalue(w.eq)
end

# =========================================================================
# BLOCK SOURCE TERMS: a reduction over the blocks, then the update per block
# =========================================================================
"""
    AbstractBlockSource
    AbstractExplicitBlockSource <: AbstractBlockSource
    AbstractImplicitBlockSource <: AbstractBlockSource

A source term of a block equation acts in **two passes**: a reduction over all blocks of a particle into a
small bits value of per-particle parameters (for a discrete-velocity model the moments and what follows from
them, e.g. the exponential parameters of the Maxwellians and the stiffness), then the update of every block
from those parameters. The reduction is additive over the blocks: every block contributes a bits value
([`block_partial`](@ref), by default the equation's [`block_moments`](@ref)), HyperCloudCore sums the contributions
of the blocks of a particle (on a state split over devices over every part's blocks, then over the parts) and the
source turns the sum into the parameters. The contract, all kernel functions:

- `reduction_type(st) -> Type{P}`: the (bits) type of the parameters.
- `block_partial(st, eq, U::State{W}, b) -> partial`: the contribution of block `b` (optional: the default is
  `block_moments(eq, U, b)`).
- `finalize_reduction(st, m, dt_coeff, p, pg, t) -> P`: the parameters of particle `p` from the summed
  contributions `m`. For an implicit term `dt_coeff` is `Δt a_ii` of the stage (the parameters of the solved stage,
  e.g. the Maxwellian of the moments after the collision); it is `0` when the term is evaluated explicitly (the
  parameters of the current state).
- `block_source(st, U::State{W}, b, params::P, p, pg, t) -> State{W}`: the source of block `b` (explicit
  terms; implicit terms implement it too, for the stages of an IMEX tableau without an implicit diagonal).
- `block_implicit_solve(st, U::State{W}, b, params::P, dt_coeff, p, pg, t) -> State{W}`: the solution of the
  implicit stage equation `U_out = U + dt_coeff S(U_out)` for block `b` (implicit terms).

The particle's context `(p, pg, t)` comes last in every hook, after the state and the stage coefficient `dt_coeff`
(as in `evaluate_source` and `implicit_solve` of the standard sources). A term is wrapped in a
[`BlockSourceTerm`](@ref), which owns the parameter array, and handed to the [`BlockTimeStepper`](@ref). Boundary
particles get no source and no parameters.
"""
abstract type AbstractBlockSource end
"An explicit block source: `finalize_reduction` and `block_source` (see [`AbstractBlockSource`](@ref))."
abstract type AbstractExplicitBlockSource <: AbstractBlockSource end
"An implicit block source: `finalize_reduction`, `block_implicit_solve` and `block_source` (see [`AbstractBlockSource`](@ref))."
abstract type AbstractImplicitBlockSource <: AbstractBlockSource end

"The parameter type of a block source's reduction (see [`AbstractBlockSource`](@ref))."
reduction_type(st::AbstractBlockSource) = error("`reduction_type` not implemented for $(typeof(st))")
"The source of block `b` from the reduced parameters (see [`AbstractBlockSource`](@ref))."
block_source(st::AbstractBlockSource, U, b, params, p, pg, t) = error("`block_source` not implemented for $(typeof(st))")
"The implicit stage solution of block `b` from the reduced parameters (see [`AbstractBlockSource`](@ref))."
block_implicit_solve(st::AbstractImplicitBlockSource, U, b, params, dt_coeff, p, pg, t) =
    error("`block_implicit_solve` not implemented for $(typeof(st))")

"""
    block_partial(st::AbstractBlockSource, eq, U::State{W}, b::Int) -> partial

The contribution of block `b` (state `U`) of a particle to the reduction of the block source `st` of the block
equation `eq`: a bits value that adds up over the blocks (`+`), whose sum over the blocks of the particle
[`finalize_reduction`](@ref) turns into the parameters. The default is the equation's [`block_moments`](@ref)
`(eq, U, b)`; a source that reduces something else gives its own. Its type is that of the contribution of the zero
state. Runs inside kernels.
"""
@inline block_partial(st::AbstractBlockSource, eq, U::State, b::Int) = block_moments(eq, U, b)

"""
    finalize_reduction(st::AbstractBlockSource, m, dt_coeff, p, pg, t) -> params

The parameters of the block source `st` for particle `p` from the sum `m` of the contributions of its blocks
([`block_partial`](@ref)); `dt_coeff` as for [`block_implicit_solve`](@ref) (`0` for an explicit evaluation). Runs
inside kernels.
"""
finalize_reduction(st::AbstractBlockSource, m, dt_coeff, p, pg, t) = error("`finalize_reduction` not implemented for $(typeof(st))")

"""
    block_reduce(st::AbstractBlockSource, eq, Y, N, nb, dt_coeff, p, pg, t) -> params

The reduction of a block source over the blocks of particle `p` of the block-major array `Y` (block `b` at
`Y[(b - 1) N + p]`, `nb` blocks): [`finalize_reduction`](@ref) of the sum of the blocks' [`block_partial`](@ref).
Not a hook (see [`AbstractBlockSource`](@ref)). Runs inside kernels.
"""
@inline block_reduce(st::AbstractBlockSource, eq, Y, N::Int, nb::Int, dt_coeff, p::Int, pg, t) =
    finalize_reduction(st, _sum_blocks(block_partial, (st, eq), Y, N, nb, 0, p), dt_coeff, p, pg, t)

"""
    BlockSourceTerm(st::AbstractBlockSource; storage = Array)

A block source with its per-particle parameter array (a `Growable` of `reduction_type(st)` with arrays of type
`storage`), what the [`BlockTimeStepper`](@ref) takes.
"""
struct BlockSourceTerm{S <: AbstractBlockSource, P, G <: Growable{P}}
    term::S
    params::G
end
function BlockSourceTerm(st::AbstractBlockSource; storage::Type{AT} = Array) where {AT <: AbstractArray}
    P = reduction_type(st)
    isbitstype(P) || throw(ArgumentError("the reduction type of $(nameof(typeof(st))) must be a bits type, got $P"))
    g = Growable{P}(AT)
    return BlockSourceTerm{typeof(st), P, typeof(g)}(st, g)
end

_is_implicit(::BlockSourceTerm{<:AbstractImplicitBlockSource}) = true
_is_implicit(::BlockSourceTerm) = false

# The reduction pass of a source over the full stage array (block-major, stride N)
function reduce_blocks!(bst::BlockSourceTerm, eq, Y::AbstractVector, N::Int, nb::Int, pg, t, dt_coeff)
    ensure_capacity!(bst.params, N)
    foreach_particle(_block_reduce_body!, get_backend(), N, (bst.params, bst.term, eq, Y, N, nb, pg, pg.core.is_boundary, t, dt_coeff))
    return nothing
end
@inline function _block_reduce_body!(p, params, st, eq, Y, N, nb, pg, is_boundary, t, dt_coeff)
    is_boundary[p] && return nothing
    params[p] = block_reduce(st, eq, Y, N, nb, dt_coeff, p, pg, t)
    return nothing
end

# Kernel bodies of the per-block passes (see Backend.jl): the explicit source added to the right-hand side, the
# implicit stage solve with its right-hand side `(U_out − U_in) / (Δt a_ii)` (the increments of several implicit
# sources, applied one after another, add up), and the explicit evaluation of an implicit source where the stage has
# no implicit diagonal
@inline function _block_explicit_source!(p, K_E, Y, params, st, b, is_boundary, pg, t, full, dirty)
    (is_boundary[p] || !(full || dirty[p])) && return nothing
    K_E[p] += block_source(st, Y[p], b, params[p], p, pg, t)
    return nothing
end

# The cross-block admissibility check of MOOD (flags into `triggered`) and the count of inadmissible candidates
@inline function _block_admissible_flag!(p, triggered, is_boundary, dirty, full, eq, Y, N, nb, cross)
    (is_boundary[p] || !(full || dirty[p])) && return nothing
    if !block_admissible(eq, Y, N, nb, p)
        triggered[p] = true
        _note_cross!(cross, p)
    end
    return nothing
end
# (`cross`: `Val(true)` when the blocks `Y` holds are all of them, so that the cross-block check runs here; a part of a
# split state gets `Val(false)` and the check from the exchanged partials, see `_parts_count_inadmissible`)
@inline function _block_inadmissible_body!(p, flags, is_boundary, eq, Y, N, nb, off, cross)
    if is_boundary[p]
        flags[p] = false
        return nothing
    end
    ok = true
    for b in 1:nb                                    # (the check of the flag pass, not only finiteness)
        ok &= block_is_admissible(eq, Y[(b - 1) * N + p], b + off)
    end
    flags[p] = !(ok && _cross_admissible(cross, eq, Y, N, nb, p))
    return nothing
end
@inline _cross_admissible(::Val{true}, eq, Y, N, nb, p) = block_admissible(eq, Y, N, nb, p)
@inline _cross_admissible(::Val{false}, eq, Y, N, nb, p) = true
@inline function _block_implicit_step!(p, Y, K_I, params, st, b, is_boundary, dt_ii, inv_dt_ii, pg, t, first)
    if is_boundary[p]
        first && (K_I[p] = zero(Y[p]))
        return nothing
    end
    U_in  = Y[p]
    U_out = block_implicit_solve(st, U_in, b, params[p], dt_ii, p, pg, t)
    Y[p]  = U_out
    inc   = (U_out - U_in) * inv_dt_ii
    K_I[p] = first ? inc : K_I[p] + inc
    return nothing
end
@inline function _block_implicit_rhs!(p, K_I, Y, params, st, b, is_boundary, pg, t, first)
    val = is_boundary[p] ? zero(Y[p]) : block_source(st, Y[p], b, params[p], p, pg, t)
    K_I[p] = first ? val : K_I[p] + val
    return nothing
end

# =========================================================================
# MOVING GRIDS: the frame velocity of every particle from a reduction, the flux pass in the ALE frame
# =========================================================================
# The mover the flux pass sees: the velocities reduced before the pass (one per particle), whatever the mover. The
# kernels then use the frozen-velocity ALE frame of the particle (`ALEFrame(eq, w_i)`); the conservative Lagrangian frame
# of the standard stepper evaluates the frame velocity of every interface state, which a block cannot provide.
struct _BlockMover{GM <: GridMover, V} <: GridMover
    mover::GM
    w::V
end
@inline grid_velocity(bm::_BlockMover, eq, U, p_idx, pg, t) = @inbounds bm.w[p_idx]
@inline _lagrangian_type(::_BlockMover) = false

# The frame velocity of particle `p` from the full state array: state-independent movers as in the standard stepper,
# the Lagrangian ones through `block_fluid_velocity`
@inline _block_grid_velocity(mover::GridMover, eq, Y, N, nb, p, pg, t) = grid_velocity(mover, eq, Y[p], p, pg, t)
@inline _block_grid_velocity(::LagrangianMover, eq, Y, N, nb, p, pg, t) = block_fluid_velocity(eq, Y, N, nb, p)
@inline _block_grid_velocity(m::ScaledLagrangianMover, eq, Y, N, nb, p, pg, t) = m.alpha * block_fluid_velocity(eq, Y, N, nb, p)

@inline function _block_velocity_body!(p, w, mover, eq, Y, N, nb, pg, is_boundary, t, zero_space)
    w[p] = is_boundary[p] ? zero_space : _block_grid_velocity(mover, eq, Y, N, nb, p, pg, t)
    return nothing
end

# Kernel bodies of the block wall (see Backend.jl): the reduction over the mirrored blocks of a ghost and the application
@inline function _block_wall_reduce_body!(g, params, op, eq, S, N, nb, pos, is_boundary, tags, normals, wdist, curvs, gm, tag, Sw)
    (is_boundary[g] && (tag == 0 || tags[g] == tag)) || return nothing      # (tag 0: a group of walls, every listed ghost)
    params[g] = _wall_reduce(op, eq, S, N, nb, g, _ghost_wall_point(g, pos, normals, wdist, curvs, gm), Sw)
    return nothing
end
@inline function _block_wall_apply_body!(g, Y_b, S_b, params, op, eq, b, S, N, nb, pos, is_boundary, tags, normals, wdist, curvs, gm, tag)
    (is_boundary[g] && (tag == 0 || tags[g] == tag)) || return nothing
    Y_b[g] = block_wall_apply(op, eq, S_b[g], b, params[g], _ghost_wall_point(g, pos, normals, wdist, curvs, gm), S, N, nb, g)
    return nothing
end

# =========================================================================
# LAUNCHES OVER THE PAIRS (see `foreach_block`, Backend.jl): the block equation and the scratch of a launch slot
# =========================================================================
@inline _block_arg(x::PerBlockEq{<:Any, Nothing}, b, c, N, off) = BlockOf(x.eq, b + off)
@inline _block_arg(x::PerBlockEq, b, c, N, off) = BlockOf(x.eq, b + off, (@inbounds x.table[b + off]))   # (the block's transport speeds)
# `foreach_block` once per pass of a split, with the pass in place of the scheme of the launch slot
# `args[K] = PerSlot((interp, scratch), stride)` (see `_foreach_particle_paths`)
function _foreach_block_paths(body::F, backend, N::Int, blocks::UnitRange{Int}, args::Tuple, ::Val{K}; kw...) where {F, K}
    slot = args[K]
    interp, scratch = slot.x
    foreach_block(body, backend, N, blocks, _replace_at(args, Val(K), PerSlot((_CommonPath(interp), scratch), slot.stride)); kw...)
    foreach_block(body, backend, N, blocks, _replace_at(args, Val(K), PerSlot((_RarePath(interp), scratch), slot.stride)); kw...)
    return nothing
end
# The interaction buffer of a launch slot: the slots `off + 1 … off + len` (the neighbour slots of the grid, once per block
# of the launch; `len == 0` when the scheme does not use them)
@inline _slot_view(ib::InteractionBuffer{D, M, T}, off::Int, len::Int) where {D, M, T} =
    InteractionBuffer{D, M, T}((@inbounds view(ib.df_flux, (off + 1):(off + len))), (@inbounds view(ib.df_scratch, (off + 1):(off + len))),
                               (@inbounds view(ib.mask, (off + 1):(off + len))))
# The scheme of a launch slot, given as `(interp, scratch)`: a MUSCL scheme with the stepper's replicated gradient cache
# (per particle, the one state-dependent cache of the scheme) shifted by the slot; the geometry caches (the MLS weights,
# the slot weights) are shared by the blocks. Any other scheme has no per-particle scratch and is passed as it is.
@inline _slot_view(x::Tuple{<:DivergenceInterpolator, Nothing}, off::Int, len::Int) = x[1]
@inline function _slot_view(x::Tuple{<:MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}, <:AbstractVector}, off::Int, len::Int) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}
    m, scratch = x
    # (the flux of the slot: wall faces keep a per-particle array per slot, see `WallFaces`; any other flux is passed as it is)
    return MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}(m.interpolators, m.limiter, _slot_view(m.flux, off, len),
                                                      (@inbounds view(scratch, (off + 1):(off + len))),
                                                      m.grad_weights, m.div_weights, m.dweights, m.mweights, m.streamed, m.moment)
end
# The replicated per-particle scratch of a scheme for the blocks of one launch (`blocks_per_launch` copies, on the
# stepper's storage): the gradient cache of a MUSCL scheme; `nothing` for a scheme without one
_launch_scratch(::DivergenceInterpolator, AT) = nothing
_launch_scratch(m::MUSCL, AT) = Growable{eltype(m.gradients)}(AT)
_launch_scratch_size!(::Nothing, n::Int) = nothing
function _launch_scratch_size!(g::Growable, n::Int)
    ensure_capacity!(g, n)
    fill!(view(parent(g), 1:n), zero(eltype(g)))      # (as `update_size!` of the scheme does for its own cache)
    return nothing
end

# =========================================================================
# THE BLOCK STATE
# =========================================================================
"""
    BlockState(eq, pg; storage = Array)
    block_view(bs, b) -> AbstractVector{State{W, T}}

The state of a block equation over a particle grid: `nb = num_blocks(eq)` blocks of `State{W, T}`, one array of
length `nb · N` in block-major order (block `b` of particle `i` at index `(b − 1) N + i`), so that every block is
a contiguous vector over the particles. `block_view(bs, b)` is that vector (a view); [`set_block_states!`](@ref)
fills it from a function of the position. The array is a `Growable` with arrays of type `storage`.
"""
struct BlockState{W, T, G <: Growable{State{W, T}}, GT <: Growable{T}}
    data::G
    nb::Int                         # the blocks held (all blocks of the equation, or the range of a part)
    N::Base.RefValue{Int}
    cfl::GT                         # the CFL estimate per (particle, block) (`get_time_step`)
    blocks::UnitRange{Int}          # the global indices of the blocks held
end

function BlockState(eq::HyperbolicPDE{D, W, T}, pg::ParticleGrid{D, W, T}; storage::Type{AT} = Array,
                    blocks::UnitRange{Int} = 1:num_blocks(eq)) where {D, W, T, AT <: AbstractArray}
    nb = num_blocks(eq)
    nb >= 1 || throw(ArgumentError("num_blocks($(nameof(typeof(eq)))) = $nb"))
    (first(blocks) >= 1 && last(blocks) <= nb) || throw(ArgumentError("BlockState: the blocks $blocks are not within 1:$nb"))
    data = Growable{State{W, T}}(AT)
    ensure_capacity!(data, length(blocks) * pg.meta.N)
    cfl  = Growable{T}(AT)
    return BlockState{W, T, typeof(data), typeof(cfl)}(data, length(blocks), Ref(pg.meta.N), cfl, blocks)
end

"""
    block_view(bs::BlockState, b::Int) -> AbstractVector{State{W, T}}

The states of block `b` over the particles (a view of the block state's array, see [`BlockState`](@ref)).
"""
@inline function block_view(bs::BlockState, b::Int)
    N = bs.N[]
    1 <= b <= bs.nb || throw(BoundsError(bs, b))
    return view(parent(bs.data), ((b - 1) * N + 1):(b * N))
end

# (the host form of `block_moments`, see there: the blocks the state holds, with their global indices)
block_moments(eq::HyperbolicPDE, bs::BlockState, p::Int) =
    _sum_blocks(block_moments, (eq,), parent(bs.data), bs.N[], bs.nb, first(bs.blocks) - 1, p)

# The host routines that change the particle set (adaptivity, the sweep of moving pieces) work on state arrays that
# can grow; the block-major array cannot (its layout depends on N). They get per-block copies and the blocks are put
# back for the particle count the call leaves.
function _block_vectors(bs::BlockState{W, T}) where {W, T}
    return [Vector{State{W, T}}(Array(block_view(bs, b))) for b in 1:bs.nb]  # a device array is copied to the host
end
function _set_block_vectors!(bs::BlockState{W, T}, vecs, N::Int) where {W, T}
    bs.N[] = N
    ensure_capacity!(bs.data, bs.nb * N)
    for b in 1:bs.nb
        copyto!(parent(bs.data), (b - 1) * N + 1, vecs[b], 1, N)
    end
    return nothing
end
# The copies are made on first use (`_LazyStates`): a sweep or an adaptivity call without events copies nothing (on a
# device every copy is a transfer of the whole state)
function _with_block_vectors(f, bs::BlockState, pg::ParticleGrid)
    lazy = _LazyStates(() -> _block_vectors(bs))
    out  = f(lazy)
    if lazy.vecs !== nothing
        _set_block_vectors!(bs, lazy.vecs, pg.meta.N)
    else
        bs.N[] == pg.meta.N || error("internal: the particle set changed without the block states being remapped")
    end
    return out
end

"""
    adapt_particles!(pg, ad::ParticleAdaptivity, max_order, bs::BlockState) -> (; inserted, removed, mass_residual, …)

The particle adaptivity of the block pipeline: every block of `bs` is remapped, compacted and extended like the
state of the standard pipeline (`adapt_particles!` with the blocks as extra state arrays), and the block state is
laid out again for the new particle count. Nothing is copied when no pair of particles violates the spacing rules.
`mass_residual` refers to the grid's own (unused) state; compare `block_moments` before and after instead.
"""
function adapt_particles!(pg::ParticleGrid{D, W, T}, ad::ParticleAdaptivity{T}, max_order::Int, bs::BlockState{W, T}) where {D, W, T}
    bs.N[] == pg.meta.N || throw(ArgumentError("adapt_particles!: the block state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    (pg.meta.N > 0 && (!isempty(_escaped_particles(pg)) || _has_adapt_candidates(pg, ad))) || return _adapt_result(State{W, T})
    return _with_block_vectors(lazy -> adapt_particles!(pg, ad, max_order; states = lazy), bs, pg)
end

"""
    reorder!(pg::ParticleGrid, bs::BlockState)

The spatial reordering of the grid (`pg.reorder`) with the blocks of `bs` permuted along. The neighbour lists are
stale afterwards: run `pg.neighbor(pg)` before the next step.
"""
function reorder!(pg::ParticleGrid{D, W, T}, bs::BlockState{W, T}) where {D, W, T}
    bs.N[] == pg.meta.N || throw(ArgumentError("reorder!: the block state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    pg.reorder(pg; extra = [block_view(bs, b) for b in 1:bs.nb])
    return nothing
end

"""
    set_block_states!(f, bs::BlockState, pg::ParticleGrid)

Sets the state of every particle and block to `f(x, b)::State{W, T}` with the particle's position `x` (a host loop
through a host copy of the positions).
"""
function set_block_states!(f, bs::BlockState{W, T}, pg::ParticleGrid{D, W, T}) where {D, W, T}
    N = pg.meta.N
    bs.N[] = N
    ensure_capacity!(bs.data, bs.nb * N)
    xs  = Array(view(pg.core.positions, 1:N))
    buf = Vector{State{W, T}}(undef, bs.nb * N)
    off = first(bs.blocks) - 1
    for b in 1:bs.nb, i in 1:N
        buf[(b - 1) * N + i] = f(xs[i], b + off)
    end
    copyto!(parent(bs.data), 1, buf, 1, bs.nb * N)
    return nothing
end

# =========================================================================
# THE BLOCK TIME STEPPER
# =========================================================================
"""
    BlockTimeStepper(eq, div_interp, mood, sources::Tuple, tableau; storage = Array, kwargs...)
    BlockTimeStepper(eq, div_interp, sources::Tuple, tableau; kwargs...)
    BlockTimeStepper(eq, div_interp, tableau; kwargs...)
    (ts::BlockTimeStepper)(eq, pg, bs::BlockState, time, dt)

The time integrator of the block pipeline: the stage kernels of [`GeneralRKTimeStepper`](@ref) run block by
block on the views of a [`BlockState`](@ref), with the equation wrapped as [`BlockOf`](@ref)`(eq, b)`, so the
grid, the neighbour search, the MLS weights, the scheme and its pre-pass are shared by all blocks and the
state length `nb · W` is a run-time number. The stepper holds the stage buffers of the standard stepper for `W`
components (`stages`, a `StageBuffers`: the interpolator, MOOD and its scratch, the tableau, the options and the
buffers, the state buffers sized to `nb · N`), and the `kwargs` are their options
(`mood_substeps`, `full_search_per_stage`, `storage`, …).

Every pass runs in **one launch over all blocks** (`foreach_block`: `nb · N` work-items, the stage kernels of
the standard stepper on the views of the blocks), except the passes that use per-particle scratch of the scheme (the
pre-pass and the flux pass with the interaction buffer and the gradient cache, the `MOODu2` pre-pass), which run over
`blocks_per_launch` blocks at a time with the scratch replicated that many times (`:auto`, the default: `256 ÷ W` blocks,
at least one, so that a launch covers about 256 components whatever the width and the scratch stays about 256/W times
the scheme's slot and gradient buffers of one block, see `memory_estimate`; `0`: all blocks at once; a width of 60 with
32 blocks per launch ran out of memory on a 16 GB GPU where 8 with 32 did not). A launch of `N` work-items per block
never filled a GPU and paid the launch latency `nb` times per pass.

`blocks` is the range of blocks the stepper runs (all of the equation by default; a range for the part of a state
split over devices, see [`BlockDevices`](@ref): such a stepper steps through the devices object only).

`sources` are [`BlockSourceTerm`](@ref)s. Explicit ones enter the right-hand side of every stage after a
reduction over the blocks at the stage state; implicit ones are solved at the stages with an implicit diagonal
(`a_ii ≠ 0`: the reduction with `dt_coeff = Δt a_ii`, then the solve per block, the right-hand side
`K_I = (U_out − U_in) / (Δt a_ii)`; several implicit terms one after another, as in the standard stepper) and
evaluated explicitly at the others; they need an IMEX tableau. The explicit part of the tableau may be
any explicit RK method.

`mood` works as in the standard stepper (the stage-wise fixed point, the Euler substeps of SSP tableaus, the
forcing halos), with the particle's order shared by all its blocks: the criterion (`MOODu1`, `MOODu2`, `OnlyMOOD`,
`MOODPAD`) checks every block's components, the per-block admissibility is [`block_is_admissible`](@ref), and
[`block_admissible`](@ref) adds the cross-block check (e.g. positive moments); a flagged particle drops one
order, and the previous stage's right-hand side is recomputed on the affected particles for all blocks.
`MOODu2`'s curvature test reads the scheme's gradient cache, so the block's gradients at the previous stage are
gathered before its flag pass (one pre-pass per block and checkpoint).

On a moving grid (`pg.mover`) the frame velocity of every particle is reduced before each flux pass
([`block_fluid_velocity`](@ref) for the Lagrangian movers, the mover's velocity otherwise) and the pass runs in the
frozen-velocity ALE frame of the particle; the positions are stage variables as in the standard stepper, the
volumes are re-estimated at the end of the step. (The conservative Lagrangian frame of the standard stepper needs
the frame velocity of every interface state, which a block cannot give.) Moving boundary pieces are placed and
swept as in the standard stepper, the sweep remapping every block (`sweep_boundaries!` with the blocks as state
arrays); [`adapt_particles!`](@ref)`(pg, ad, order, bs)` is the particle adaptivity between steps and
[`reorder!`](@ref)`(pg, bs)` the spatial reordering. The boundary conditions of the grid apply per block with the
block's state of the step start as the reference: the package's conditions (`FixedDirichlet`, `OutflowBC`,
`ExtrapolationBC`, `MirrorBC`) in one launch over the blocks (the outflow's donor search once per tag; the ghost fits
with the geometry of the fit, the donor, the degree and the Cholesky factor, once per ghost and the fit per (ghost,
block)), any other condition block by block through its functor; the CFL step of the state likewise; a `MirrorBC` whose operator reduces over the blocks
([`block_wall_reduce`](@ref)) runs in the pipeline's passes. For one block (`num_blocks(eq) == 1`) the
result is bit-identical to `GeneralRKTimeStepper` without sources, and agrees to round-off with the equivalent
sources (a separately compiled flux pass).
"""
struct BlockTimeStepper{D, W, T, EQ <: HyperbolicPDE{D, W, T}, SB <: StageBuffers{D, W, T},
                        EST <: Tuple{Vararg{BlockSourceTerm}}, IST <: Tuple{Vararg{BlockSourceTerm}},
                        GW <: Growable{Space{D, T}}, GS <: Growable{State{W, T}}, GI <: Growable{Int}, GG, BT} <: TimeStepper
    pde::EQ
    stages::SB                      # the scheme, MOOD, the tableau, the options and the stage buffers (`nb N` entries, block-major)
    explicit_sources::EST
    implicit_sources::IST
    grid_w::GW                      # the frame velocities of a moving grid (per particle)
    ghost_scratch::GS               # the mirrored blocks of the wall ghosts (block-major)
    ghost_scratch_w::GS             # the wall-point blocks of the ghosts, for an operator with `uses_wall_state` (block-major)
    wall_params::Dict{Int, Any}     # the wall parameters per boundary tag (a Growable of `wall_reduction_type`)
    blocks_per_launch::Int          # blocks per launch of the passes with per-particle scratch (0: all)
    donors::GI                      # the donor of every outflow target (per particle)
    u2_ranges::GS                   # the global range per block of a launch (the plateau test of MOODu2)
    grad_scratch::GG                # the scheme's gradient cache for the blocks of a launch (`nothing`: none)
    ghost_geom::Dict{Int, Any}      # the per-ghost geometry of the ghost fits per basis size (a `GhostFitScratch`)
    blocks::UnitRange{Int}          # the blocks the stepper runs (all of the equation, or the range of a part)
    ghost_lists::Dict{Any, Any}     # per boundary tag (or group of tags): its ghosts as a list of particle indices (`_tag_list!`)
    block_table::BT                 # the transport speeds of every block on the stepper's storage (`nothing`: the equation has none)
end

"""
    BlockTimeStepper(eq, stages::StageBuffers, sources::Tuple; blocks_per_launch = :auto, blocks = 1:num_blocks(eq))

The block stepper with the scheme, MOOD, tableau, options and stage buffers `stages` for `W` components (built for
`BlockOf(eq, 1)`; [`build_block_timestepper`](@ref) builds them from a configuration).
`blocks_per_launch`: how many blocks a launch of the passes with per-particle scratch covers (see the type): `:auto`
(`256 ÷ W`, at least 1), `0` (all) or a positive number.
"""
function BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, sb::StageBuffers{D, W, T}, sources::Tuple{Vararg{BlockSourceTerm}};
                          blocks_per_launch::Union{Int, Symbol} = :auto, blocks::UnitRange{Int} = 1:num_blocks(eq)) where {D, W, T}
    blocks_per_launch = _blocks_per_launch(blocks_per_launch, W)
    (first(blocks) >= 1 && last(blocks) <= num_blocks(eq)) ||
        throw(ArgumentError("BlockTimeStepper: the blocks $blocks are not within 1:$(num_blocks(eq))"))
    # (a reservation of the stage buffers for one block (a reserved standard stepper) is too small for all blocks: the first
    # step failed with a CapacityError)
    sb.rho_n.fixed && throw(ArgumentError("BlockTimeStepper: the stages stepper has a memory reservation (`reserve!`); build " *
                                          "it without one and reserve with the block stepper (`reserve!(pg, ts, …; limit)`)"))
    for st in sources
        _contribution_type(block_partial, (st.term, eq), eq) === nothing &&
            throw(ArgumentError("BlockTimeStepper: the block source $(nameof(typeof(st.term))) reduces nothing: the equation gives no " *
                                "`block_moments` and the source no `block_partial`"))
    end
    explicit_sts = filter(st -> !_is_implicit(st), sources)
    implicit_sts = filter(_is_implicit, sources)
    s = sb.num_stages
    if !isempty(implicit_sts) && all(i -> iszero(sb.tableau.a[i, i]), 1:s)
        throw(ArgumentError("BlockTimeStepper: implicit block sources need an IMEX tableau with an implicit diagonal " *
                            "(e.g. IMEX_ARS222_Tableau); explicit sources work with any tableau"))
    end
    AT = typeof(parent(sb.rho_n)).name.wrapper
    gw  = Growable{Space{D, T}}(AT)
    gs  = Growable{State{W, T}}(AT)
    gsw = Growable{State{W, T}}(AT)
    gi  = Growable{Int}(AT)
    gr  = Growable{State{W, T}}(AT)
    gg  = _launch_scratch(sb.divergence_interpolator, AT)
    # the parameter arrays of the sources live where the stage arrays live (a `BlockSourceTerm` built with the default
    # `storage = Array` for a device stepper failed at the first launch: a host array as a kernel argument)
    explicit_sts = map(st -> _on_storage(st, AT), explicit_sts)
    implicit_sts = map(st -> _on_storage(st, AT), implicit_sts)
    bt = _block_table(eq, AT)
    return BlockTimeStepper{D, W, T, typeof(eq), typeof(sb), typeof(explicit_sts), typeof(implicit_sts), typeof(gw), typeof(gs), typeof(gi), typeof(gg), typeof(bt)}(
        eq, sb, explicit_sts, implicit_sts, gw, gs, gsw, Dict{Int, Any}(), blocks_per_launch, gi, gr, gg, Dict{Int, Any}(), blocks,
        Dict{Any, Any}(), bt)
end

# The transport speeds of every block along every axis (`block_transport_speeds`) as an array of `SVector{D, State{W, T}}` on
# the storage `AT` (indexed by the global block index), or `nothing` when the equation has none
function _block_table(eq::HyperbolicPDE{D, W, T}, ::Type{AT}) where {D, W, T, AT}
    block_transport_speeds(eq, 1, 1) === nothing && return nothing
    data = map(1:num_blocks(eq)) do b
        a = ntuple(d -> block_transport_speeds(eq, d, b), Val(D))
        all(x -> x isa StaticVector{W}, a) ||
            throw(ArgumentError("block_transport_speeds($(nameof(typeof(eq))), d, b) must give a static vector of $W speeds for every axis and block (or nothing), got $(typeof(a))"))
        SVector{D, State{W, T}}(a)
    end
    return adapt(AT, data)
end

# The blocks per launch from the keyword: `:auto` covers about 256 components per launch
function _blocks_per_launch(n::Symbol, W::Int)
    n === :auto || throw(ArgumentError("BlockTimeStepper: blocks_per_launch must be :auto, 0 (all blocks in one launch) or a positive number, got $(repr(n))"))
    return max(1, 256 ÷ W)
end
function _blocks_per_launch(n::Int, W::Int)
    n >= 0 || throw(ArgumentError("BlockTimeStepper: blocks_per_launch must be :auto, 0 (all blocks in one launch) or a positive number, got $n"))
    return n
end

function BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, div_interp::DivergenceInterpolator, mood::MOOD,
                          sources::Tuple{Vararg{BlockSourceTerm}}, tableau::IMEXButcherTableau{T}; blocks_per_launch::Union{Int, Symbol} = :auto,
                          blocks::UnitRange{Int} = 1:num_blocks(eq), kwargs...) where {D, W, T}
    return BlockTimeStepper(eq, StageBuffers(BlockOf(eq, 1), div_interp, mood, tableau; kwargs...), sources; blocks_per_launch, blocks)
end

# The blocks of one launch of the passes with per-particle scratch
_launch_width(ts::BlockTimeStepper, nb::Int) = ts.blocks_per_launch == 0 ? nb : min(ts.blocks_per_launch, nb)
# The chunks of blocks those passes run over
_launch_chunks(ts::BlockTimeStepper, nb::Int) = (nc = _launch_width(ts, nb); (b0:min(b0 + nc - 1, nb) for b0 in 1:nc:nb))
# The per-ghost scratch of the ghost fits of degree `Q` (one per basis size, on the stepper's storage), made on first use
function _ghost_geom!(ts::BlockTimeStepper{D, W, T}, valQ::Val) where {D, W, T}
    rows = _ghost_scratch_rows(Val(D), _ghost_degree(valQ, Val(D)))
    return get!(ts.ghost_geom, rows) do
        _ghost_scratch(Val(rows), T, Val(D), typeof(parent(ts.ghost_scratch)).name.wrapper)
    end
end
# The ghosts of boundary tag `tag` as a list of particle indices on the stepper's storage, `(indices, n)`: the passes of
# the ghost fits and the walls run over them only (`foreach_listed`, `foreach_block(…; list)`). A launch over all
# particles left most work-items idle, and a warp with one ghost of the tag cost as much as a full one: on the 2-D orifice
# (four wall tags, a quarter of the particles ghosts) the wall passes took a third of the step on a V100. The list is
# rebuilt from host copies of the flags and tags when the geometry changes (`geometry_version`: a neighbour search, the
# particle set changed); the order is the particles' order, so every ghost computes exactly what it computed before.
function _tag_list!(ts::BlockTimeStepper, pg::ParticleGrid, tag::Union{Int, Tuple})
    N = pg.meta.N
    v = pg.meta.geometry_version
    ent = get(ts.ghost_lists, tag, nothing)
    ent !== nothing && ent[1] == v && ent[4] == N && return (ent[2], ent[3])
    isb = Array(view(parent(pg.core.is_boundary), 1:N))
    tgs = Array(view(parent(pg.core.tags), 1:N))
    # (tag 0: every interior particle, tag −1: every boundary particle, the flux pass (`_launch_flux!`); a tuple of tags:
    # the ghosts of all of them, a group of walls with the same condition (`_block_apply_bcs!`))
    sel = tag isa Tuple ? (i -> isb[i] && tgs[i] in tag) : tag == 0 ? (i -> !isb[i]) : tag == -1 ? (i -> isb[i]) : (i -> isb[i] && tgs[i] == tag)
    idx = Int[i for i in 1:N if sel(i)]
    g = ent === nothing ? Growable{Int}(typeof(parent(ts.ghost_scratch)).name.wrapper) : ent[2]
    n = length(idx)
    ensure_capacity!(g, max(n, 1))
    n > 0 && copyto!(g, 1, idx, 1, n)
    ts.ghost_lists[tag] = (v, g, n, N)
    return (g, n)
end
# The flux pass of a block launch over the listed particles (`list = (indices, n)`)
function _flux_listed!(backend, N::Int, blocks, args::Tuple, off::Int, list, split::Bool)
    list[2] > 0 || return nothing
    split ? _foreach_block_paths(_rhs_flux!, backend, N, blocks, args, Val(10); block_offset = off, list) :
            foreach_block(_rhs_flux!, backend, N, blocks, args; block_offset = off, list)
    return nothing
end
# The slot-fastest layout for the pre-pass of a streamed scheme (`_launch_flux!`; a switch for tests and benchmarks)
const _SLOTS_GATHER = Ref(true)
# The slot stride of the interaction buffer in a launch (0: the scheme does not use it)
_slot_stride(sb::StageBuffers, pg) = uses_slot_buffers(sb.divergence_interpolator) ? length(pg.neighbor.indices) : 0
BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, div_interp::DivergenceInterpolator, sources::Tuple{Vararg{BlockSourceTerm}},
                 tableau::IMEXButcherTableau{T}; kwargs...) where {D, W, T} =
    BlockTimeStepper(eq, div_interp, MOOD(NoMOOD()), sources, tableau; kwargs...)
BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, div_interp::DivergenceInterpolator, tableau::IMEXButcherTableau{T}; kwargs...) where {D, W, T} =
    BlockTimeStepper(eq, div_interp, MOOD(NoMOOD()), (), tableau; kwargs...)

_on_storage(bst::BlockSourceTerm, AT) = typeof(parent(bst.params)).name.wrapper === AT ? bst : BlockSourceTerm(bst.term; storage = AT)

@inline _blk(g::Growable, b::Int, N::Int) = view(parent(g), ((b - 1) * N + 1):(b * N))

# A `MirrorBC` operator without a block reduction runs on one block's state with the block equation `BlockOf(eq, b)`;
# one written for the equation itself (`op(eq::MyEq, U, wall)`) failed inside the kernel (a MethodError, under
# Polyester a crash of the process)
function _check_block_bcs(pg::ParticleGrid{D, W, T}, eq) where {D, W, T}
    for (tag, bc) in pg.geometry.bc_map
        (bc isa MirrorBC && bc.op !== nothing && wall_reduction_type(bc.op, eq) === nothing) || continue
        # (an operator that takes the fit's value at the wall point is called with it, `op(eq, U, wall, U_wall)`)
        args = uses_wall_state(bc.op) ? Tuple{typeof(BlockOf(eq, 1)), State{W, T}, WallPoint{D, T, D * D}, State{W, T}} :
                                        Tuple{typeof(BlockOf(eq, 1)), State{W, T}, WallPoint{D, T, D * D}}
        hasmethod(bc.op, args) && continue
        sig = uses_wall_state(bc.op) ? "op(::BlockOf{…}, ::State{$W}, ::WallPoint, ::State{$W})" : "op(::BlockOf{…}, ::State{$W}, ::WallPoint)"
        throw(ArgumentError("BlockTimeStepper: the MirrorBC operator of tag $tag has no method for the block equation " *
                            "($sig): on blocks it gets one block's state and " *
                            "`BlockOf(eq, b)` (`w.eq`, `w.b`), or it reduces over the blocks (`wall_reduction_type`, " *
                            "`block_wall_reduce`, `block_wall_apply`)"))
    end
    return nothing
end

"""
    mood_flags(ts::BlockTimeStepper), mood_inadmissible(ts::BlockTimeStepper)

The per-step MOOD diagnostics of the block pipeline (those of its stage buffers, per particle).
"""
mood_flags(ts::BlockTimeStepper) = mood_flags(ts.stages)
mood_inadmissible(ts::BlockTimeStepper) = mood_inadmissible(ts.stages)
"The MOOD diagnostics of the block pipeline: recorded per particle and block, read per particle (see [`MOODDiagnostics`](@ref))."
mood_diagnostics(ts::BlockTimeStepper) = mood_diagnostics(ts.stages)

function (ts::BlockTimeStepper{D, W, T})(eq::HyperbolicPDE{D, W, T}, pg::ParticleGrid{D, W, T}, bs::BlockState{W, T},
                                         time::Real, dt::T) where {D, W, T}
    nb = bs.nb
    (nb == num_blocks(eq) && nb == num_blocks(ts.pde) && ts.blocks == 1:nb) ||
        throw(ArgumentError("BlockTimeStepper: the state has $nb blocks, the equation $(num_blocks(eq)), the stepper's equation $(num_blocks(ts.pde)) " *
                            "(a stepper of a block range steps through `BlockDevices`)"))
    max_order = scheme_order(ts.stages.divergence_interpolator)
    # (before the sync of moving pieces, which remaps the state: a state of another particle count is refused untouched)
    bs.N[] == pg.meta.N || throw(ArgumentError("BlockTimeStepper: the state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    # moving pieces: the ghosts and the region at the step's time first (the sweep may change the particle set)
    has_moving_pieces(pg.geometry) &&
        _with_block_vectors(v -> _sync_boundaries!(pg, T(time), max_order; states = v), bs, pg)
    # free bodies: the velocities of this step from the load of the fluid at its start (the moments of every particle
    # over its blocks)
    has_free_bodies(pg.geometry) &&
        advance_bodies!(eq, pg, time, dt, out -> foreach_particle(_block_stress_moments_body!, get_backend(), pg.meta.N,
                                                                  (out, parent(bs.data), eq, pg.meta.N, nb)))
    # the step of the one part that holds the whole state, without exchanges
    _step_parts!(_NoExchange(), (_OnePart(pg, ts, bs),), eq, time, dt)
    has_moving_pieces(pg.geometry) &&
        _with_block_vectors(v -> sweep_boundaries!(pg, time, time + dt, max_order; states = v), bs, pg)
    return nothing
end

# =========================================================================
# THE PHASES OF A STEP, as launches over the stepper's block range (`ts.blocks`: all blocks of the equation for the
# stepper of a whole state, a range of them for the part of a state split over devices, see `BlockDevices.jl`). The
# block index of a launch is global (`block_offset = first(ts.blocks) − 1`), the views and the state arrays local.
# =========================================================================
@inline _block_offset(ts::BlockTimeStepper) = first(ts.blocks) - 1
@inline _num_local(ts::BlockTimeStepper) = length(ts.blocks)

# A tag or a group of tags (a tuple) of the wall passes: the tag the kernel bodies check (0 for a group: every ghost of the
# list), the tag of the wall parameters and of the ghosts' motion (a group's first, static walls only)
@inline _body_tag(tag::Int) = tag
@inline _body_tag(::Tuple) = 0
@inline _first_tag(tag::Int) = tag
@inline _first_tag(tags::Tuple) = first(tags)
# (function barriers: `bc` comes untyped out of the map)
function _block_bc!(::FixedDirichlet, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int)
    foreach_block(_dirichlet_body!, get_backend(), N, 1:nb, (PerBlock(stage), PerBlock(ts.stages.rho_n), pg.core.tags, pg.core.is_boundary, tag))
    return nothing
end
function _block_bc!(::OutflowBC, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int)
    _outflow_blocks!(pg, stage, ts.stages.rho_n, tag, N, 1:nb, ts.donors)
    return nothing
end
function _block_bc!(::ExtrapolationBC{Q}, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int) where {Q}
    _launch_ghost_fit_blocks!(pg, stage, stage, tag, eq, t, Val(Q), nothing, Val(false), Val(false), 1:nb, _ghost_geom!(ts, Val(Q));
                              block_offset = _block_offset(ts), list = _tag_list!(ts, pg, tag))
    return nothing
end
function _block_bc!(bc::MirrorBC{Q, F, B}, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int) where {Q, F, B}
    # (an operator without a reduction, applied to every block's mirrored state with `BlockOf(eq, b)`)
    _launch_ghost_fit_blocks!(pg, stage, stage, tag, eq, t, Val(Q), _WallOp(bc.op), Val(true), Val(B), 1:nb, _ghost_geom!(ts, Val(Q));
                              block_offset = _block_offset(ts), list = _tag_list!(ts, pg, tag))
    return nothing
end
function _block_bc!(bc, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int)
    stages = ts.stages
    off   = _block_offset(ts)
    for b in 1:nb
        bc(pg, _blk(stage, b, N), tag, ts, BlockOf(eq, b + off), t, _blk(stages.rho_n, b, N))
    end
    return nothing
end

# The mirrored fit of the blocks of the stepper into its scratch (block-major, the blocks of the range); for an operator
# that takes the wall-point states, those into the second scratch
function _launch_wall_fit!(ts::BlockTimeStepper, bc::MirrorBC{Q, F, B}, pg, stage::Growable, tag, eq, t, nb::Int) where {Q, F, B}
    ensure_capacity!(ts.ghost_scratch, nb * pg.meta.N)
    out_w = nothing
    if uses_wall_state(bc.op)
        ensure_capacity!(ts.ghost_scratch_w, nb * pg.meta.N)
        out_w = ts.ghost_scratch_w
    end
    _launch_ghost_fit_blocks!(pg, stage, ts.ghost_scratch, _body_tag(tag), eq, t, Val(Q), _WallOp(nothing), Val(true), Val(B), 1:nb,
                              _ghost_geom!(ts, Val(Q)); block_offset = _block_offset(ts), out_w, list = _tag_list!(ts, pg, tag))
    return nothing
end
# The wall-point scratch an operator's reduction reads (`nothing` for one that does not take it)
_wall_scratch_w(ts::BlockTimeStepper, bc::MirrorBC) = uses_wall_state(bc.op) ? parent(ts.ghost_scratch_w) : nothing
# The application per (ghost, block) from the reduced parameters; `S_all` is what the operator reads the other blocks
# of the ghost from (the scratch of a whole state, or the gathered ghost rows of a split one)
function _launch_wall_apply!(ts::BlockTimeStepper{D, W, T}, bc::MirrorBC, pg, stage::Growable, tag, eq, t, N::Int, nb::Int,
                             params::Growable, S_all) where {D, W, T}
    gm = _wall_motion(pg, _first_tag(tag), t)
    c  = pg.core
    foreach_block(_block_wall_apply_body!, get_backend(), N, 1:nb,
        (PerBlock(stage), PerBlock(ts.ghost_scratch), params, bc.op, eq, PerBlockIndex(), S_all, N, num_blocks(ts.pde), c.positions,
         c.is_boundary, c.tags, c.normals, c.wall_distances, c.wall_curvatures, gm, _body_tag(tag)); block_offset = _block_offset(ts),
        list = _tag_list!(ts, pg, tag))
    return nothing
end
# The wall parameter array of a tag (a `Growable` of `wall_reduction_type`, on the stepper's storage), made on first use
_wall_params!(ts::BlockTimeStepper, bc::MirrorBC, tag::Int, eq) = get!(ts.wall_params, tag) do
    Growable{wall_reduction_type(bc.op, eq)}(typeof(parent(ts.ghost_scratch)).name.wrapper)
end
# Whether a condition runs in the pipeline's wall passes (a `MirrorBC` whose operator reduces over the blocks)
_is_block_wall(bc, eq) = bc isa MirrorBC && bc.op !== nothing && wall_reduction_type(bc.op, eq) !== nothing

# The implicit stage solve and its right-hand side, and the explicit evaluation of an implicit source, from the
# source's reduced parameters (`src.params`), over the (particle, block) pairs
function _launch_implicit_step!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, stage, K_I, N::Int, nb::Int, dt_ii, t_i, first::Bool)
    foreach_block(_block_implicit_step!, get_backend(), N, 1:nb,
        (PerBlock(stage), PerBlock(K_I), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, dt_ii, inv(dt_ii), pg, t_i, first);
        block_offset = _block_offset(ts))
    return nothing
end
function _launch_implicit_rhs!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, stage, K_I, N::Int, nb::Int, t_i, first::Bool)
    foreach_block(_block_implicit_rhs!, get_backend(), N, 1:nb,
        (PerBlock(K_I), PerBlock(stage), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, pg, t_i, first);
        block_offset = _block_offset(ts))
    return nothing
end

# The pre-pass and the flux pass of `compute_explicit_rhs!` over the chunks of blocks (the frame velocities of a
# moving grid in `ts.grid_w`)
function _launch_flux!(ts::BlockTimeStepper{D, W, T}, eq, pg, i::Int, t_i, full::Bool, N::Int, nb::Int) where {D, W, T}
    stages  = ts.stages
    backend = get_backend()
    moving  = _is_moving(pg)
    interp  = stages.divergence_interpolator
    isb     = pg.core.is_boundary
    mover   = _BlockMover(pg.mover, ts.grid_w)
    stride  = _slot_stride(stages, pg)
    off     = _block_offset(ts)
    prepare_geometry!(interp, pg)                           # (refreshes the geometry caches only if the grid changed)
    # The flux pass over the interior particles only (a boundary particle's work-item returns at once, and a warp of
    # interior particles with ghosts among them idled those lanes: a quarter of the particles of the 2-D orifice are
    # ghosts); the boundary rows of the right-hand side are zeroed over the boundary particles (a full pass)
    interior = _tag_list!(ts, pg, 0)
    full && foreach_block(_boundary_rhs_body!, backend, N, 1:nb,
        (PerBlock(stages.K_E_stages[i]), stages.K_X_stages[i], stages.K_V_stages[i], moving, zero(State{W, T}), zero(Space{D, T}));
        list = _tag_list!(ts, pg, -1))
    # (on a device the passes of MUSCL run split: the particles with the cached fit, then the others, see `_CommonPath`)
    split = _split_paths(interp, backend)
    # walls that close their pairs (`WallFaces`): the half fluxes of the particles next to them before the pass, the
    # residuals of the blocks after every launch, the closure at the end
    walls = _scheme_flux(interp)
    walls isa WallFaces && _wall_before_flux!(walls, eq, pg, parent(stages.Y_stages[i]), nb, _launch_width(ts, nb), stages.work.dirty, full)
    for blocks in _launch_chunks(ts, nb)
        args = (PerBlock(stages.Y_stages[i]), isb, pg.neighbor.ranges, PerSlot(stages.int_buffer, stride), PerSlot((interp, ts.grad_scratch), N), pg,
                stages.work.changed, true)
        # (the pre-pass of a scheme without per-slot buffers with the blocks of a particle along the warp, see `foreach_pairs`)
        sf = _SLOTS_GATHER[] && stride == 0
        split ? _foreach_block_paths(_rhs_gather!, backend, N, blocks, args, Val(5); block_offset = off, slots_fastest = sf) :
                foreach_block(_rhs_gather!, backend, N, blocks, args; block_offset = off, slots_fastest = sf)
        args = (PerBlockEq(eq, ts.block_table), PerBlock(stages.Y_stages[i]), PerBlock(stages.K_E_stages[i]), stages.K_X_stages[i], stages.K_V_stages[i],
                stages.V_stages[i], isb, pg.neighbor.ranges, PerSlot(stages.int_buffer, stride), PerSlot((interp, ts.grad_scratch), N), stages.mood.strategy,
                mover, pg, (), stages.work.dirty, full, moving, t_i, zero(State{W, T}), zero(Space{D, T}))
        if walls isa WallFaces
            # (the particles away from the walls with the plain flux, those of the band with the faces: `_wall_flux_pass!`)
            lists = _wall_split_lists!(walls, pg)
            plain = _replace_at(args, Val(10), PerSlot((_with_flux(interp, walls.inner), ts.grad_scratch), N))
            band  = _replace_at(args, Val(10), PerSlot((_with_flux(interp, _BandFaces(walls)), ts.grad_scratch), N))
            _flux_listed!(backend, N, blocks, plain, off, lists.plain_interior, split)
            _flux_listed!(backend, N, blocks, band, off, lists.band, split)
            _flux_listed!(backend, N, blocks, args, off, lists.layer, split)
        else
            split ? _foreach_block_paths(_rhs_flux!, backend, N, blocks, args, Val(10); block_offset = off, list = interior) :
                    foreach_block(_rhs_flux!, backend, N, blocks, args; block_offset = off, list = interior)
        end
        walls isa WallFaces && foreach_particle(_wall_gather_body!, backend, N,
            (walls.resid, walls.slot, walls.role, eq, N, first(blocks), length(blocks), off, stages.work.dirty, full))
    end
    if walls isa WallFaces
        _wall_factors!(walls, pg, UInt(i), stages.work.dirty, full)
        layer = _wall_layer_list!(walls, pg)
        emit = _with_flux(interp, _emission(walls))
        for blocks in _launch_chunks(ts, nb)
            # (the pre-pass is not repeated: the emission pass replaces both interface states of every pair)
            args = (PerBlockEq(eq, ts.block_table), PerBlock(stages.Y_stages[i]), PerBlock(stages.K_E_stages[i]), walls.role, pg.neighbor.ranges,
                    PerSlot(stages.int_buffer, stride), PerSlot((emit, ts.grad_scratch), N), stages.mood.strategy, pg, zero(State{W, T}))
            foreach_block(_wall_emit_body!, backend, N, blocks, args; block_offset = off, list = layer)
        end
    end
    return nothing
end
# Kernel body: the right-hand side of a boundary particle, zero (what `_rhs_flux!` writes for it on a full pass)
@inline function _boundary_rhs_body!(p, K_E, K_X, K_V, moving, zero_state, zero_space)
    @inbounds begin
        K_E[p] = zero_state
        moving && (K_X[p] = zero_space; K_V[p] = zero(eltype(K_V)))
    end
    return nothing
end
# An explicit source added to the right-hand side of stage `i` from its reduced parameters
function _launch_explicit_source!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, i::Int, N::Int, nb::Int, t_i, full::Bool)
    stages = ts.stages
    foreach_block(_block_explicit_source!, get_backend(), N, 1:nb,
        (PerBlock(stages.K_E_stages[i]), PerBlock(stages.Y_stages[i]), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, pg, t_i,
         full, parent(stages.work.dirty)); block_offset = _block_offset(ts))
    return nothing
end

# The Euler substep W_{i-1} = Y_{i-1} + (Δt/C) K_E[i-1] of every block (what MOOD checks with an SSP tableau)
function _block_form_substep!(ts::BlockTimeStepper{D, W, T}, pg, i::Int, dt::T) where {D, W, T}
    stages = ts.stages
    N     = pg.meta.N
    nb    = _num_local(ts)
    with_KI = !isempty(ts.implicit_sources)
    foreach_block(_substep_body!, get_backend(), N, 1:nb,
        (PerBlock(stages.rho_sub), PerBlock(stages.Y_stages[i - 1]), PerBlock(stages.K_E_stages[i - 1]), PerBlock(stages.K_I_stages[i - 1]),
         (stages.K_V_stages[i - 1], stages.V_stages[i - 1]), pg.core.is_boundary, stages.substep_ratio * dt, with_KI, false))
    return nothing
end

# The candidate MOOD checks at checkpoint `i` (the substep or the stage state / final combination), all blocks
@inline _block_candidate(ts::BlockTimeStepper, i::Int, cand_sub::Bool) = cand_sub ? ts.stages.rho_sub : _stage_array(ts.stages, i)
@inline _block_candidate_array(ts::BlockTimeStepper, i::Int, cand_sub::Bool) = parent(_block_candidate(ts, i, cand_sub))

# The reference of the checks of checkpoint `i` (`_mood_reference`)
@inline _block_reference(ts::BlockTimeStepper, i::Int, cand_sub::Bool) = cand_sub ? ts.stages.Y_stages[i - 1] : ts.stages.rho_n

# The flag pass of the criterion over the blocks of the stepper (into `work.triggered`, which is only ever set);
# `parts`: every implicit term of the candidate, for the diagnostics, `MOODk` and `BeforeImplicit` (`_mood_implicit_parts`);
# `work.scale` holds the scale of every particle's state over all blocks for a criterion that reads it (`_state_scales!`)
function _launch_flag_pass!(ts::BlockTimeStepper, eq, pg, i::Int, cand_sub::Bool, full::Bool, N::Int, nb::Int, parts = nothing;
                            dt = nothing)
    stages  = ts.stages
    work    = stages.work
    crit    = stages.mood.criterion
    interp  = stages.divergence_interpolator
    backend = get_backend()
    isb     = pg.core.is_boundary
    Y_prev  = stages.Y_stages[i - 1]
    ref     = _block_reference(ts, i, cand_sub)
    cand    = _block_candidate(ts, i, cand_sub)
    off     = _block_offset(ts)
    # MOODu2, MOODu3 and MOODk read the scheme's gradient cache (the curvature test, the second differences), which
    # holds another block's gradients or none: the block's own gradients at the previous stage are gathered first, into
    # the cache of its launch slot (the chunks of the flux pass). A criterion says so with `_reads_gradients`
    regather = _reads_gradients(crit) && cached_gradients(interp) !== nothing
    stride   = _slot_stride(stages, pg)
    rec      = _mood_record(work.diagnostics, parts)       # (cut per block by the launch: every pair writes its own entries)
    for blocks in (regather ? _launch_chunks(ts, nb) : (1:nb,))
        regather && foreach_block(_rhs_gather!, backend, N, blocks,
            (PerBlock(Y_prev), isb, pg.neighbor.ranges, PerSlot(stages.int_buffer, stride), PerSlot((interp, ts.grad_scratch), N), pg,
             parent(work.changed), true); block_offset = off)
        # (the scheme with the slot's gradient cache only when the pass reads it: the launch over all blocks at once would
        # otherwise view the scratch beyond its `blocks_per_launch` slots, which a bounds-checked run refuses)
        foreach_block(_mood_flag!, backend, N, blocks,
            (stages.mood, regather ? PerSlot((interp, ts.grad_scratch), N) : interp, pg, PerBlock(ref), PerBlock(cand), pg.neighbor.ranges, isb,
             parent(work.dirty), parent(work.triggered), full, PerBlockEq(eq),
             _check_aux(crit, work, ref, pg, dt, parts, (ts, blocks, N)), rec);
            block_offset = off)
    end
    _count_check!(work.diagnostics)
    return nothing
end

_is_block_equation(::BlockOf) = true

# The global range per block of a launch for the plateau test of MOODu2 (`_global_range` of every block, into the
# stepper's per-slot array; `_check_aux` with the block range of the launch); `nothing` when the test is off
function _block_global_ranges!(ts::BlockTimeStepper{D, W, T}, crit::MOODu2, Y_prev, blocks::UnitRange{Int}, N::Int) where {D, W, T}
    crit.plateau > zero(crit.plateau) || return nothing
    # one reduction over the blocks of the launch (an N × nc view of the block-major array, reduced over the particles)
    A  = reshape(view(parent(Y_prev), ((first(blocks) - 1) * N + 1):(last(blocks) * N)), N, length(blocks))
    lo = mapreduce(identity, (a, b) -> min.(a, b), A; dims = 1, init = State{W, T}(ntuple(_ -> typemax(T), Val(W))))
    hi = mapreduce(identity, (a, b) -> max.(a, b), A; dims = 1, init = State{W, T}(ntuple(_ -> typemin(T), Val(W))))
    copyto!(parent(ts.u2_ranges), 1, vec(hi .- lo), 1, length(blocks))
    return PerSlotEntry(parent(ts.u2_ranges))
end

# The predictor of stage `i` (the final combination for `i == s + 1`) for the blocks of the stepper: the stage kernel of
# `GeneralRKTimeStepper` over the (particle, block) pairs on the views of the blocks (the positions and volumes of a
# moving grid are per particle: every block's work-item writes the same value)
function _launch_predictor!(ts::BlockTimeStepper{D, W, T}, pg, N::Int, nb::Int, i::Int, dt::T) where {D, W, T}
    stages   = ts.stages
    s        = stages.num_stages
    is_final = i > s
    target   = _stage_array(stages, i)
    U_n      = PerBlock(stages.rho_n)
    moving   = _is_moving(pg)
    x_target = is_final ? stages.x_cand : stages.X_stages[i]
    v_target = is_final ? stages.v_cand : stages.V_stages[i]
    # Without implicit block sources nothing writes the stage buffers `K_I` (the standard stepper writes zeros): their
    # terms are left out. Read as they were, an IMEX tableau added whatever the buffers held (zeros in fresh host memory,
    # anything in pooled device memory) to every stage.
    coef = _stage_coefficients(stages.tableau, i, is_final ? s : i - 1, is_final, Val(length(stages.K_E_stages)))
    isempty(ts.implicit_sources) && (coef = (coef[1], map(zero, coef[2])))
    foreach_block(_stage_predictor!, get_backend(), N, 1:nb,
        (PerBlock(target), (x_target, v_target), U_n, (stages.x_n, stages.v_n), map(PerBlock, stages.K_E_stages), map(PerBlock, stages.K_I_stages),
         (stages.K_X_stages, stages.K_V_stages, stages.V_stages), U_n, pg.core.is_boundary, coef, dt, moving, false, zero(T), zero(Space{D, T})))
    return nothing
end

# The stage geometry of a moving grid (`_apply_stage_geometry!`): a neighbour search per stage resizes the interaction
# buffer for one block's slots, the launches over the blocks need them once per block of a launch (sized only at the
# step's start, a cloud whose neighbourhoods grew within the step made the last slots of a launch run past the buffer)
function _block_stage_geometry!(ts::BlockTimeStepper, pg, i::Int, t_n, t_i)
    stages = ts.stages
    _apply_stage_geometry!(stages, pg, stages.X_stages[i], t_n, t_i)
    stages.full_search_per_stage && uses_slot_buffers(stages.divergence_interpolator) &&
        update_size!(stages.int_buffer, _launch_width(ts, _num_local(ts)) * length(pg.neighbor.indices))
    return nothing
end

# The beginning of a step for the blocks of the stepper (the stepper of a whole state, or a part of a split one): the
# sizes, the copy of the state into `rho_n`, the orders; and its end: the copy out, the positions of a moving grid
function _block_step_begin!(ts::BlockTimeStepper{D, W, T}, eq, pg, bs::BlockState{W, T}, time::Real, dt::T) where {D, W, T}
    stages = ts.stages
    interp = stages.divergence_interpolator
    bs.N[] == pg.meta.N || throw(ArgumentError("BlockTimeStepper: the state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    bs.blocks == ts.blocks || throw(ArgumentError("BlockTimeStepper: the state holds the blocks $(bs.blocks), the stepper runs $(ts.blocks)"))
    _check_block_bcs(pg, eq)
    N      = pg.meta.N
    nb     = _num_local(ts)
    moving = _is_moving(pg)
    nc = _launch_width(ts, nb)
    update_size!(stages, N, nb, length(pg.neighbor.indices), moving, nc)
    update_size!(interp, N)
    _launch_scratch_size!(ts.grad_scratch, nc * N)         # (the gradient cache once per block of a launch)
    moving && ensure_capacity!(ts.grid_w, N)
    ensure_capacity!(ts.donors, N)
    ensure_capacity!(ts.u2_ranges, nb)                     # (one launch over all blocks when the scheme has no gradient cache)
    _begin_step!(stages, pg, parent(bs.data), nb * N, moving)
    stages.work.diagnostics === nothing || (stages.work.diagnostics.block_offset[] = _block_offset(ts))
    return nothing
end
function _block_step_end!(ts::BlockTimeStepper{D, W, T}, eq, pg, bs::BlockState{W, T}, time::Real, dt::T) where {D, W, T}
    stages = ts.stages
    N     = pg.meta.N
    copyto!(parent(bs.data), 1, parent(stages.rho_cand), 1, _num_local(ts) * N)
    _warn_inadmissible!(stages.work, time, dt)
    _is_moving(pg) && _end_moving_step!(stages, pg, time, dt, false)     # (no content form on blocks)
    return nothing
end

# =========================================================================
# THE STEP OVER PARTS: one step for the stepper of a whole state and for a state split over devices
#
# The parts hold consecutive block ranges of the state, each with its grid, stepper and state; the phases above run on
# every part (`_foreach_part`), and an exchange object couples the parts where a phase reduces over all blocks of a
# particle: the source parameters, the frame velocity of a Lagrangian mover, the scale of MOODk, the cross-block
# admissibility, the MOOD flags, the mirrored ghost rows of a kinetic wall. The stepper of a whole state is the one
# part with `_NoExchange`: its reductions read all blocks in one kernel (`block_reduce`, `block_admissible`, …) and
# nothing goes through the host. A state split over devices exchanges through host buffers (`BlockDevices.jl`).
# =========================================================================
"The exchange of the stepper of a whole state (one part holding every block): nothing to exchange."
struct _NoExchange end
# The one part of the stepper of a whole state (a `BlockPart` without its device and exchange buffers)
struct _OnePart{PG <: ParticleGrid, TS <: BlockTimeStepper, BS <: BlockState}
    pg::PG
    ts::TS
    bs::BS
end
@inline _activate(::_OnePart) = nothing
@inline _foreach_part(f::F, parts::Tuple{_OnePart}) where {F} = (f(first(parts)); nothing)
# The stage array of checkpoint / stage `i` of a part (the final combination for `i == s + 1`)
@inline _part_stage(pt, i::Int) = _stage_array(pt.ts.stages, i)
@inline _part_work(pt) = pt.ts.stages.work
@inline _float_type(::BlockTimeStepper{D, W, T}) where {D, W, T} = T
@inline _zero_space(::BlockTimeStepper{D, W, T}) where {D, W, T} = zero(Space{D, T})

# The step of the parts from `time` to `time + dt` (see `GeneralRKTimeStepper` for the algorithm): the stages with the
# MOOD checkpoints, in lockstep over the parts
function _step_parts!(ex, parts, eq, time::Real, dt::T) where {T}
    _foreach_part(pt -> _block_step_begin!(pt.ts, eq, pt.pg, pt.bs, time, dt), parts)
    p1        = first(parts)
    stages1   = p1.ts.stages
    s         = stages1.num_stages
    bt        = stages1.tableau
    N         = p1.pg.meta.N
    moving    = _is_moving(p1.pg)
    max_order = scheme_order(stages1.divergence_interpolator)
    for i in 1:s
        if i == 1
            _parts_form_candidate!(ex, parts, eq, 1, dt, time)
        else
            _parts_checkpoint!(ex, parts, eq, i, dt, time)       # uses the geometry of stage i-1
            moving && _foreach_part(pt -> _block_stage_geometry!(pt.ts, pt.pg, i, time, time + bt.c_t[i] * dt), parts)
        end
        _parts_rhs!(ex, parts, eq, i, time + bt.c_t[i] * dt, true)
    end
    _parts_checkpoint!(ex, parts, eq, s + 1, dt, time)
    _foreach_part(pt -> _step_diagnostics!(_part_work(pt).diagnostics, pt.ts.stages.mood, _part_work(pt), pt.pg, max_order), parts)
    _foreach_part(pt -> _block_step_end!(pt.ts, eq, pt.pg, pt.bs, time, dt), parts)
    return nothing
end

# Stage `i` of the parts (the final combination for `i == s + 1`): the predictor, the implicit sources (the reduction,
# then the solve at a stage with an implicit diagonal, the explicit evaluation otherwise), the boundary conditions.
# Returns the stage time.
function _parts_form_candidate!(ex, parts, eq, i::Int, dt::T, time::Real) where {T}
    p1     = first(parts)
    stages1 = p1.ts.stages
    s      = stages1.num_stages
    bt     = stages1.tableau
    N      = p1.pg.meta.N
    is_final = i > s
    t_i = is_final ? time + dt : time + bt.c_t[i] * dt
    _foreach_part(pt -> _launch_predictor!(pt.ts, pt.pg, N, _num_local(pt.ts), i, dt), parts)
    if !is_final && !isempty(p1.ts.implicit_sources)
        a_ii     = bt.a[i, i]
        implicit = abs(a_ii) > T(1e-14)
        for n in eachindex(p1.ts.implicit_sources)
            _reduce_source!(ex, parts, eq, Val(:implicit), n, i, t_i, implicit ? dt * a_ii : zero(T))
            _foreach_part(parts) do pt
                src = pt.ts.implicit_sources[n]
                K_I = pt.ts.stages.K_I_stages[i]
                implicit ? _launch_implicit_step!(pt.ts, pt.pg, src, _part_stage(pt, i), K_I, N, _num_local(pt.ts), dt * a_ii, t_i, n == 1) :
                           _launch_implicit_rhs!(pt.ts, pt.pg, src, _part_stage(pt, i), K_I, N, _num_local(pt.ts), t_i, n == 1)
            end
        end
    end
    _parts_apply_bcs!(ex, parts, eq, i, t_i)
    return t_i
end
# The source `n` (explicit or implicit) of a part's stepper
@inline _part_source(pt, ::Val{:implicit}, n::Int) = pt.ts.implicit_sources[n]
@inline _part_source(pt, ::Val{:explicit}, n::Int) = pt.ts.explicit_sources[n]
# The reduction of source `n` at the stage array `i` over all blocks of every particle: one kernel over the blocks
# (`block_reduce`, the stepper of a whole state)
function _reduce_source!(::_NoExchange, parts, eq, which::Val, n::Int, i::Int, t_i, dt_coeff)
    pt = only(parts)
    N  = pt.pg.meta.N
    reduce_blocks!(_part_source(pt, which, n), eq, parent(_part_stage(pt, i)), N, _num_local(pt.ts), pt.pg, t_i, dt_coeff)
    return nothing
end

# The boundary conditions of the stage array `i` on every part: a `MirrorBC` whose operator reduces over the blocks runs
# in the pipeline's passes (the mirrored fit of every block into the scratch, the reduction per ghost, the application
# per block; the walls of the same condition object at once); the package's other conditions run in one launch over the
# blocks with the block's reference state, any other condition block by block through its functor
function _parts_apply_bcs!(ex, parts, eq, i::Int, t)
    pg1    = first(parts).pg
    N      = pg1.meta.N
    moving = has_moving_pieces(pg1.geometry)
    done   = Int[]
    for (tag, bc) in pg1.geometry.bc_map
        tag in done && continue
        if _is_block_wall(bc, eq)
            # the walls of the same condition object at once (the orifice's four walls are one `diffuse_wall`): one pass
            # over all their ghosts, whose reduction is a long loop per ghost (all blocks) that a few hundred ghosts of one
            # tag spread over a few warps only. A ghost's fit reads interior particles only and its reduction its own
            # mirrored states, so the order of the tags does not matter: bit-identical. (Moving pieces: per tag, the motion
            # of the ghosts is the piece's.)
            group = moving ? (tag,) : Tuple(sort!([tg for (tg, b) in pg1.geometry.bc_map if b === bc]))
            append!(done, group)
            _parts_mirror!(ex, parts, bc, length(group) == 1 ? tag : group, eq, i, t, N)
        else
            _foreach_part(pt -> _block_bc!(bc, pt.ts, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts)), parts)
        end
    end
    return nothing
end
# A kinetic wall (a tag or a group of tags): the mirrored fit of the blocks of every part, the ghost rows of all blocks
# (the part's own scratch, or gathered from the parts), the reduction per ghost and the application per block on every part
function _parts_mirror!(ex, parts, bc::MirrorBC, tag, eq, i::Int, t, N::Int)
    _foreach_part(pt -> _launch_wall_fit!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, _num_local(pt.ts)), parts)
    _gather_ghost_rows!(ex, parts, tag, N, uses_wall_state(bc.op))
    nb = num_blocks(eq)
    _foreach_part(parts) do pt
        rows, rows_w = _wall_rows(ex, pt, bc, tag, N)
        params = _wall_params!(pt.ts, bc, _first_tag(tag), eq)
        ensure_capacity!(params, N)
        gm = _wall_motion(pt.pg, _first_tag(tag), t)
        c  = pt.pg.core
        foreach_listed(_block_wall_reduce_body!, get_backend(), _tag_list!(pt.ts, pt.pg, tag)...,
            (params, bc.op, eq, rows, N, nb, c.positions, c.is_boundary, c.tags, c.normals, c.wall_distances, c.wall_curvatures, gm,
             _body_tag(tag), rows_w))
        _launch_wall_apply!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts), params, rows)
    end
    return nothing
end
# The mirrored ghost rows of a whole state are the stepper's scratch: nothing to gather
_gather_ghost_rows!(::_NoExchange, parts, tag, N::Int, wall_state::Bool) = nothing
_wall_rows(::_NoExchange, pt, bc::MirrorBC, tag, N::Int) = (parent(pt.ts.ghost_scratch), _wall_scratch_w(pt.ts, bc))

# The right-hand side of stage `i` on every part: the frame velocity of a moving grid (also on a partial pass: the stage
# may be an earlier one), the scheme's pre-pass and the flux pass (all interior particles, or the dirty ones of a MOOD
# re-form) and the explicit sources (reduced at the stage state on a full pass; a partial pass reuses the parameters)
function _parts_rhs!(ex, parts, eq, i::Int, t_i, full::Bool)
    p1 = first(parts)
    N  = p1.pg.meta.N
    _is_moving(p1.pg) && _frame_velocity!(ex, parts, eq, i, t_i)
    _foreach_part(pt -> _launch_flux!(pt.ts, eq, pt.pg, i, t_i, full, N, _num_local(pt.ts)), parts)
    for n in eachindex(p1.ts.explicit_sources)
        full && _reduce_source!(ex, parts, eq, Val(:explicit), n, i, t_i, zero(_float_type(p1.ts)))
        _foreach_part(pt -> _launch_explicit_source!(pt.ts, pt.pg, pt.ts.explicit_sources[n], i, N, _num_local(pt.ts), t_i, full), parts)
    end
    return nothing
end
# The frame velocity of every particle at the stage state `i` from the part's blocks (the stepper of a whole state; the
# movers that do not read the state); a Lagrangian mover on a split state exchanges its partials (`BlockDevices.jl`)
_frame_velocity!(::_NoExchange, parts, eq, i::Int, t_i) = _local_frame_velocity!(parts, eq, i, t_i)
function _local_frame_velocity!(parts, eq, i::Int, t_i)
    N = first(parts).pg.meta.N
    _foreach_part(parts) do pt
        foreach_particle(_block_velocity_body!, get_backend(), N,
            (pt.ts.grid_w, pt.pg.mover, eq, parent(pt.ts.stages.Y_stages[i]), N, _num_local(pt.ts), pt.pg, pt.pg.core.is_boundary, t_i,
             _zero_space(pt.ts)))
    end
    return nothing
end

# The MOOD checkpoint of the parts (see `mood_checkpoint!`): the candidate of checkpoint `i`, the stage-wise fixed point
# with the recomputation of K_E[i-1] on the affected particles of every block; the same orders on every part
function _parts_checkpoint!(ex, parts, eq, i::Int, dt::T, time::Real) where {T}
    p1       = first(parts)
    stages1  = p1.ts.stages
    N        = p1.pg.meta.N
    t_prev   = time + stages1.tableau.c_t[i - 1] * dt
    reach    = order_reach(stages1.divergence_interpolator, stages1.mood.strategy)
    cand_sub = _checks_substeps(stages1)
    full = true
    while true
        _parts_form_candidate!(ex, parts, eq, i, dt, time)
        cand_sub && _foreach_part(pt -> _block_form_substep!(pt.ts, pt.pg, i, dt), parts)
        if !_parts_detect_and_drop!(ex, parts, eq, i, cand_sub, full, dt)
            # accepted: the interior candidates still not admissible (counted on the first part)
            stages1.mood.criterion isa NoMOOD || (stages1.work.inadmissible[] += _parts_count_inadmissible(ex, parts, eq, i, cand_sub))
            return nothing
        end
        _foreach_part(parts) do pt
            work = _part_work(pt)
            copyto!(parent(work.dirty), 1, parent(work.changed), 1, N)
            expand_mask!(parent(work.dirty), parent(work.scratch), pt.pg, reach)
        end
        _parts_rhs!(ex, parts, eq, i - 1, t_prev, false)
        full = false
    end
end

# `detect_and_drop!` of the parts: the scale of MOODk over all blocks, the flag pass of every part (the criterion on the
# block's components, the per-block admissibility), the cross-block admissibility, the flags of all parts (a particle is
# flagged if any of its blocks is), one drop pass per part (the particle's order is shared by its blocks). Returns
# whether an order changed.
function _parts_detect_and_drop!(ex, parts, eq, i::Int, cand_sub::Bool, full::Bool, dt)
    stages1 = first(parts).ts.stages
    stages1.mood.criterion isa NoMOOD && return false
    N = first(parts).pg.meta.N
    if _needs_scale(stages1.mood.criterion)
        # the largest component over the blocks of every particle, before the flag passes
        _foreach_part(pt -> _state_scales!(_part_work(pt), parent(_block_reference(pt.ts, i, cand_sub)), N, _num_local(pt.ts)), parts)
        _exchange_max!(ex, pt -> parent(_part_work(pt).scale), N)
    end
    _foreach_part(parts) do pt
        stages = pt.ts.stages
        _mood_reset!(stages.work, N)
        _launch_flag_pass!(pt.ts, eq, pt.pg, i, cand_sub, full, N, _num_local(pt.ts),
                           _mood_implicit_parts(stages, i, dt, !isempty(pt.ts.implicit_sources)); dt = _mood_check_step(stages, dt))
    end
    _cross_flags!(ex, parts, eq, i, cand_sub, full, N)
    _exchange_or!(ex, pt -> parent(_part_work(pt).triggered), N)
    changed = false
    for pt in parts
        _activate(pt)
        changed = _mood_drop_pass!(pt.ts.stages.mood, _part_work(pt), pt.pg)     # (the same on every part)
    end
    return changed
end
# The cross-block admissibility of the candidates of a whole state: one pass over the particles (`block_admissible`)
function _cross_flags!(::_NoExchange, parts, eq, i::Int, cand_sub::Bool, full::Bool, N::Int)
    pt   = only(parts)
    work = _part_work(pt)
    foreach_particle(_block_admissible_flag!, get_backend(), N,
        (parent(work.triggered), pt.pg.core.is_boundary, parent(work.dirty), full, eq, _block_candidate_array(pt.ts, i, cand_sub), N,
         _num_local(pt.ts), _cross_record(work.diagnostics)))
    return nothing
end
_exchange_max!(::_NoExchange, get::F, N::Int) where {F} = nothing
_exchange_or!(::_NoExchange, get::F, N::Int) where {F} = nothing

# Interior particles whose candidate `i` is not admissible: a block of any part (the flags of every part's blocks), or
# the cross-block check (in the kernel for a whole state, from the exchanged partials on a split one)
function _parts_count_inadmissible(ex, parts, eq, i::Int, cand_sub::Bool)
    N = first(parts).pg.meta.N
    N == 0 && return 0
    cross = _cross_in_kernel(ex)
    _foreach_part(parts) do pt
        foreach_particle(_block_inadmissible_body!, get_backend(), N,
            (parent(_part_work(pt).scratch), pt.pg.core.is_boundary, eq, _block_candidate_array(pt.ts, i, cand_sub), N, _num_local(pt.ts),
             _block_offset(pt.ts), cross))
    end
    return _count_inadmissible_flags(ex, parts, eq, i, cand_sub, N)
end
# Whether the flags of the count include the cross-block check (`block_admissible` over the part's blocks, all of them)
_cross_in_kernel(::_NoExchange) = Val(true)
_count_inadmissible_flags(::_NoExchange, parts, eq, i::Int, cand_sub::Bool, N::Int) = count(view(parent(_part_work(only(parts)).scratch), 1:N))

"""
    get_time_step(pg, eq, interp, bs::BlockState; cached_weights = true) -> T

The CFL step of a block state: the smallest step over the blocks it holds (`get_time_step` of every block with its
`BlockOf` equation and its state), in one launch over the (particle, block) pairs into the state's `cfl` buffer.
"""
function get_time_step(pg::ParticleGrid{D, W, T}, eq::HyperbolicPDE{D, W, T}, main_grad, bs::BlockState{W, T};
                       cached_weights::Bool = true) where {D, W, T}
    bs.N[] == pg.meta.N || throw(ArgumentError("get_time_step: the block state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    last(bs.blocks) <= num_blocks(eq) || throw(ArgumentError("get_time_step: the state holds the blocks $(bs.blocks), the equation has $(num_blocks(eq))"))
    N   = pg.meta.N
    nb  = bs.nb
    off = first(bs.blocks) - 1
    N == 0 && return T(Inf)
    ensure_capacity!(bs.cfl, nb * N)
    buf = parent(bs.cfl)
    fill!(view(buf, 1:(nb * N)), T(Inf))
    nbr = pg.neighbor
    cached_weights && prepare_geometry!(main_grad, pg)
    sw = cached_weights ? _cfl_slot_weights(main_grad, pg) : nothing
    Y  = parent(bs.data)
    if sw === nothing
        degree = divergence_degree(main_grad)
        invL   = one(T) / minimum(pg.meta.dx)
        foreach_block(_cfl_body!, get_backend(), N, 1:nb,
            (PerBlock(buf), pg.core.is_boundary, nbr.ranges, nbr.indices, PerBlock(Y), PerBlockEq(eq), degree, _cfl_degree_of(main_grad),
             Val(D), get_distances(pg), get_weights(pg), invL, floatmin(T), one(T) / D); block_offset = off)
    else
        foreach_block(_cfl_weights_body!, get_backend(), N, 1:nb,
            (PerBlock(buf), pg.core.is_boundary, nbr.ranges, nbr.indices, PerBlock(Y), PerBlockEq(eq), sw, Val(D), floatmin(T), one(T) / D);
            block_offset = off)
    end
    return minimum(view(buf, 1:(nb * N)); init = T(Inf))
end

# -------------------------------------------------------------------------
# Wall faces on blocks (`WallFaces`): what the flux pass of a block reads and stores
# -------------------------------------------------------------------------
# The half fluxes of a particle are reduced over its blocks before the flux pass (`_wall_before_flux!`); a block's
# conserved quantity is that of its species: its mass enters the species' entry, its emission is scaled by the species'
# density
@inline function _mass_vec(eq::BlockOf, U, ::Val{L}) where {L}
    s = wall_block_species(eq.eq, eq.b)
    m = wall_mass(eq, U)
    return SVector{L, typeof(m)}(ntuple(l -> l == s ? m : zero(m), Val(L)))
end
@inline _scale(eq::BlockOf, U, s) = (@inbounds s[wall_block_species(eq.eq, eq.b)]) * U
@inline _mask(eq::BlockOf, χ) = @inbounds χ[wall_block_species(eq.eq, eq.b)]
@inline _wall_zero(w::WallFaces{F, false}, eq::BlockOf) where {F} = (zero(eltype(w.slot)), zero(eltype(w.out)))
# (a block: its residual into the slot's array, gathered per species after the launch; what the particle sends is
# the same for every block and stored by one of them)
@inline _wall_zero(b::_BandFaces, eq::BlockOf) = zero(eltype(b.w.slot))
@inline _wall_store!(b::_BandFaces, eq::BlockOf, i, r) = (@inbounds b.w.slot[i] = r; nothing)
@inline function _wall_store!(w::WallFaces{F, false}, eq::BlockOf, i, acc) where {F}
    @inbounds w.slot[i] = acc[1]
    eq.b == w.first && (@inbounds w.out[i] = acc[2])
    return nothing
end
