export BlockState, BlockTimeStepper, BlockOf, num_blocks, block_flux, block_max_eigenvalue, block_admissible, block_view, set_block_states!,
       block_wave_speed, block_is_admissible, block_transport_speeds, block_moments, parent_equation
export AbstractBlockSource, AbstractExplicitBlockSource, AbstractImplicitBlockSource, BlockSourceTerm
export reduction_type, block_reduce, block_source, block_implicit_solve, block_partial, finalize_reduction
export block_fluid_velocity, wall_reduction_type, block_wall_reduce, block_wall_apply
export wall_apply_reads_blocks, wall_partial_type, block_wall_partial, block_wall_finalize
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
# (at `shift = 0` the three-argument bound, as the standard pipeline on a grid at rest calls it: a scalar equation that
# still implements only that form, the deprecated route, has no signed speed for the shifted default and threw for a
# missing `wave_speed` on the block pipeline; the value is the same for every other equation)
@inline block_max_eigenvalue(eq::HyperbolicPDE, U::State, d::Int, b::Int, shift::Real) =
    iszero(shift) ? max_eigenvalue(eq, U, d) : max_eigenvalue(eq, U, d, shift)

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
"""
The reduction of a wall operator over the mirrored blocks of ghost `g` (see [`wall_reduction_type`](@ref)).
On a state split over devices, each part reduces its own share of ghosts using the gathered rows of all blocks.
"""
block_wall_reduce(op, eq, Y, N, nb, g, wall) = error("`block_wall_reduce` not implemented for $(typeof(op)) on $(typeof(eq))")
"The reduction of an operator that takes the wall-point states too (`uses_wall_state`): `Yw` holds them, block-major like `Y`."
block_wall_reduce(op, eq, Y, N, nb, g, wall, Yw) = error("`block_wall_reduce` with the wall-point states not implemented for $(typeof(op)) on $(typeof(eq))")
@inline _wall_reduce(op, eq, S, N, nb, g, wall, ::Nothing) = block_wall_reduce(op, eq, S, N, nb, g, wall)
@inline _wall_reduce(op, eq, S, N, nb, g, wall, Sw) = block_wall_reduce(op, eq, S, N, nb, g, wall, Sw)
"The ghost state of block `b` from its mirrored value and the wall parameters (see [`wall_reduction_type`](@ref))."
block_wall_apply(op, eq, U, b, params, wall, Y, N, nb, g) = error("`block_wall_apply` not implemented for $(typeof(op)) on $(typeof(eq))")
"""
    wall_apply_reads_blocks(op, eq) -> Bool

Whether `block_wall_apply` of the kernel form `op` reads its `Y` argument. Default `true`.
Returning `false` gives the apply hook `nothing` for `Y`. The hook can use its own mirrored block
through `U`. On a [`BlockDevices`](@ref) state this lets each part receive the mirrored rows for its
own share of ghosts, or skip the rows entirely if the operator also implements [`wall_partial_type`](@ref).
Queried on the host.
"""
wall_apply_reads_blocks(op, eq) = true

"""
    wall_partial_type(op, eq) -> Type or nothing
    block_wall_partial(op, eq, U::State{W}, b, wall::WallPoint[, Uw::State{W}]) -> s
    block_wall_finalize(op, eq, s, wall::WallPoint) -> params

The reduction of a wall operator ([`block_wall_reduce`](@ref)) written as a sum over the blocks, for a state split over
devices ([`BlockDevices`](@ref)): the parts then exchange one sum per ghost instead of the mirrored rows of all blocks.
Optional; an operator opts in with `wall_partial_type`, the type of the sum: a bits type `S` with additive identity
`zero(S)`. Both `zero(S)` and the sum of two values of type `S` must return `S`, e.g. for an `SVector`. The default `nothing` keeps the rows.

`block_wall_partial` is the contribution of block `b` (the global index) of a ghost, from the block's mirrored state `U`
and, for an operator with [`uses_wall_state`](@ref), its wall-point state `Uw`. Contributions must be deterministic and additive, with no reads of other blocks.
`block_wall_finalize` makes the parameters of [`block_wall_apply`](@ref), a value of [`wall_reduction_type`](@ref), from
the sum `s` over all blocks and the wall point, without the state. Finalization must be deterministic.
HyperCloudCore forms the sum in a fixed order, first in block order within each part, then in part order on the host.
This gives a deterministic reduction for a fixed partition.

The operator must also return `false` from [`wall_apply_reads_blocks`](@ref),
otherwise the rows are gathered anyway and the reduction reads them. `block_wall_reduce` stays required: a whole state and
a split with one part use it. The operator must make both forms compute the same mathematical reduction.
Changing the partition or using the whole-state hook can regroup the sum. The numerical agreement depends on the
conditioning of the sum and of the finalization, which can amplify round-off from regrouping.

`op` is the kernel form of the operator (`kernel_tables`). `wall_partial_type` is queried on the host, the other two are
kernel functions.
"""
wall_partial_type(op, eq) = nothing
"""
The contribution of block `b` (the global index) to the sum over the blocks of a wall operator's reduction, from the
block's mirrored state `U` (see [`wall_partial_type`](@ref)). Contributions must be deterministic and additive.
Reads no other block. Runs inside kernels.
"""
block_wall_partial(op, eq, U, b, wall) = error("`block_wall_partial` not implemented for $(typeof(op)) on $(typeof(eq))")
"The contribution for an operator that takes the wall-point states too (`uses_wall_state`): `Uw` is the block's."
block_wall_partial(op, eq, U, b, wall, Uw) = error("`block_wall_partial` with the wall-point states not implemented for $(typeof(op)) on $(typeof(eq))")
"""
The wall parameters (a value of [`wall_reduction_type`](@ref)) from the sum `s` of the contributions of all blocks (see
[`wall_partial_type`](@ref)), once per ghost with a donor and without the state. Must be deterministic. Runs inside kernels.
"""
block_wall_finalize(op, eq, s, wall) = error("`block_wall_finalize` not implemented for $(typeof(op)) on $(typeof(eq))")
@inline _wall_partial(op, eq, S, q, b, wall, ::Nothing) = block_wall_partial(op, eq, (@inbounds S[q]), b, wall)
@inline _wall_partial(op, eq, S, q, b, wall, Sw) = block_wall_partial(op, eq, (@inbounds S[q]), b, wall, (@inbounds Sw[q]))
# The sum over the `nb` blocks of a part (global block indices `off + 1 … off + nb`) of ghost `g`, in block order
@inline function _sum_wall_partial(op, eq, S, Sw, N::Int, nb::Int, off::Int, g::Int, wall)
    s = _wall_partial(op, eq, S, g, off + 1, wall, Sw)
    for b in 2:nb
        s += _wall_partial(op, eq, S, (b - 1) * N + g, off + b, wall, Sw)
    end
    return s
end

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
# (the flux loop of linear transport, `_transport_loop` in MUSCL.jl, reads the speeds from the table's row)
@inline _tabulated_transport(::BlockOf{D, W, T, EQ, C}) where {D, W, T, EQ, C} = C <: SVector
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
function reduce_blocks!(bst::BlockSourceTerm, eq, Y::AbstractVector, N::Int, nb::Int, pg, t, dt_coeff, mask = nothing)
    ensure_capacity!(bst.params, N)
    foreach_particle(_block_reduce_body!, get_backend(), N, (bst.params, bst.term, eq, Y, N, nb, pg, pg.core.is_boundary, t, dt_coeff, mask))
    return nothing
end
@inline function _block_reduce_body!(p, params, st, eq, Y, N, nb, pg, is_boundary, t, dt_coeff, mask)
    (is_boundary[p] || _masked_out(mask, p)) && return nothing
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
@inline function _block_implicit_step!(p, Y, K_I, params, st, b, is_boundary, dt_ii, inv_dt_ii, pg, t, first, mask)
    if is_boundary[p]
        first && (K_I[p] = zero(Y[p]))
        return nothing
    end
    _masked_out(mask, p) && return nothing
    U_in  = Y[p]
    U_out = block_implicit_solve(st, U_in, b, params[p], dt_ii, p, pg, t)
    Y[p]  = U_out
    inc   = (U_out - U_in) * inv_dt_ii
    K_I[p] = first ? inc : K_I[p] + inc
    return nothing
end
@inline function _block_implicit_rhs!(p, K_I, Y, params, st, b, is_boundary, pg, t, first, mask)
    (!is_boundary[p] && _masked_out(mask, p)) && return nothing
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
@inline _block_grid_velocity(mover::Union{NoGridMover, PrescribedMover}, eq, Y, N, nb, p, pg, t) =
    grid_velocity(mover, eq, nothing, p, pg, t)
@inline _block_grid_velocity(::LagrangianMover, eq, Y, N, nb, p, pg, t) = block_fluid_velocity(eq, Y, N, nb, p)
@inline _block_grid_velocity(m::ScaledLagrangianMover, eq, Y, N, nb, p, pg, t) = m.alpha * block_fluid_velocity(eq, Y, N, nb, p)

@inline function _check_block_mover(mover)
    mover isa Union{NoGridMover, PrescribedMover, LagrangianMover, ScaledLagrangianMover} ||
        throw(ArgumentError("BlockTimeStepper: mover must be NoGridMover, PrescribedMover, LagrangianMover or " *
                            "ScaledLagrangianMover, got $(typeof(mover))"))
    return nothing
end

@inline function _block_velocity_body!(p, w, mover, eq, Y, N, nb, pg, is_boundary, t, zero_space)
    w[p] = is_boundary[p] ? zero_space : _block_grid_velocity(mover, eq, Y, N, nb, p, pg, t)
    return nothing
end

# The compact mirrored or wall-point rows seen as a block-major array with the full particle stride.
struct _GhostRows{A, M}
    rows::A
    gmap::M
    N::Int
    ng::Int
end
@inline function Base.getindex(x::_GhostRows, i::Int)
    b = (i - 1) ÷ x.N + 1
    g = (i - 1) % x.N + 1
    return @inbounds x.rows[(b - 1) * x.ng + x.gmap[g]]
end
Base.eltype(::Type{_GhostRows{A, M}}) where {A, M} = eltype(A)
Adapt.adapt_structure(to, x::_GhostRows) = _GhostRows(adapt(to, x.rows), adapt(to, x.gmap), x.N, x.ng)

# The wall hooks see the original particle indices in both whole and split states.
@inline function _block_wall_reduce_body!(g, params, op, eq, S, N, nb, pos, is_boundary, tags, normals, wdist, curvs, gm, tag, Sw, donor)
    (is_boundary[g] && (tag == 0 || tags[g] == tag) && donor[g] != 0) || return nothing
    params[g] = _wall_reduce(op, eq, S, N, nb, g, _ghost_wall_point(g, pos, normals, wdist, curvs, gm), Sw)
    return nothing
end
# The two halves of the reduction of an operator with `wall_partial_type` (BlockDevices.jl): work item `j` is the position
# in the ghost list of the wall. A ghost without a donor has no mirrored state: it contributes zero (the host sums every
# entry) and gets no parameters, as in the reduction above.
@inline function _block_wall_partial_body!(j, sums, op, eq, S, Sw, N, nb, off, list, pos, normals, wdist, curvs, gm, donor)
    g = list[j]
    sums[j] = donor[g] == 0 ? zero(eltype(sums)) :
              _sum_wall_partial(op, eq, S, Sw, N, nb, off, g, _ghost_wall_point(g, pos, normals, wdist, curvs, gm))
    return nothing
end
# (`lo`: the ghosts of the list before the part's share)
@inline function _block_wall_finalize_body!(k, params, op, eq, sums, list, lo, pos, normals, wdist, curvs, gm, donor)
    g = list[lo + k]
    donor[g] != 0 || return nothing
    params[g] = block_wall_finalize(op, eq, sums[lo + k], _ghost_wall_point(g, pos, normals, wdist, curvs, gm))
    return nothing
end
@inline function _block_wall_apply_body!(g, Y_b, S_b, params, op, eq, b, S, N, nb, pos, is_boundary, tags, normals, wdist, curvs, gm, tag, donor)
    (is_boundary[g] && (tag == 0 || tags[g] == tag) && donor[g] != 0) || return nothing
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
@inline _slot_view(a::AbstractVector, off::Int, len::Int) = @inbounds view(a, (off + 1):(off + len))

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
    cfl  = Growable{T}(AT)
    # (a grid whose buffers are exact, a run that cannot grow, `_exact_sizes!`: the state too)
    data.exact = cfl.exact = _exact_run(pg)
    ensure_capacity!(data, length(blocks) * pg.meta.N)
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
function _block_vectors(bs::BlockState)
    return [Array(block_view(bs, b)) for b in 1:bs.nb]  # a device array is copied to the host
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
    _finish_block_vectors!(bs, pg, lazy)
    return out
end
function _finish_block_vectors!(bs::BlockState, pg::ParticleGrid, lazy::_LazyStates)
    if lazy.vecs !== nothing
        _set_block_vectors!(bs, lazy.vecs, pg.meta.N)
    else
        bs.N[] == pg.meta.N || error("internal: the particle set changed without the block states being remapped")
    end
    return nothing
end

"""
    adapt_particles!(pg, ad::ParticleAdaptivity, max_order, bs::BlockState) -> (; inserted, removed, mass_residual, …)

The particle adaptivity of the block pipeline: every block of `bs` is remapped, compacted and extended like the
state of the standard pipeline (`adapt_particles!` with the blocks as extra state arrays), and the block state is
laid out again for the new particle count. Nothing is copied when no pair of particles violates the spacing rules.
`mass_residual` refers to the grid's own (unused) state; compare `block_moments` before and after instead.
"""
function adapt_particles!(pg::ParticleGrid{D, W, T}, ad::ParticleAdaptivity{T}, max_order::Int, bs::BlockState{W, T}) where {D, W, T}
    _check_handback_adaptivity(pg)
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
# Host buffers shared by the particle lists of one geometry version. A moving grid can
# rebuild several lists for that version, from the same boundary flags and tags.
mutable struct _GhostListHost
    version::Int
    boundary::Vector{Bool}
    tags::Vector{Int}
    indices::Vector{Int}
end
_GhostListHost() = _GhostListHost(-1, Bool[], Int[], Int[])

# Host metadata only. Each fitted boundary list owns a disjoint span of the stepper's weight rows.
mutable struct _GhostFitCache
    pde::HyperbolicPDE                      # box once for the condition traits' dynamic dispatch on the host
    meta::Union{Nothing, GridMetadata}
    version::Int
    backend::Union{Nothing, ExecutionBackend}
    conditions::Dict{Int, Tuple{AbstractBoundaryCondition, Bool, Bool}}
    offsets::IdDict{Any, Tuple{Int, Int}}
    rows::Tuple{Int, Int}
end
_GhostFitCache(eq) = _GhostFitCache(eq, nothing, -1, nothing, Dict(), IdDict(), (0, 0))

"""
    BlockTimeStepper(eq, div_interp, mood, sources::Tuple, tableau; storage = Array, kwargs...)
    BlockTimeStepper(eq, div_interp, sources::Tuple, tableau; kwargs...)
    BlockTimeStepper(eq, div_interp, tableau; kwargs...)
    (ts::BlockTimeStepper)(eq, pg, bs::BlockState, time, dt)

The time integrator of the block pipeline: the step of [`GeneralRKTimeStepper`](@ref) (the same driver, its stage
kernels) runs over the blocks of a [`BlockState`](@ref), with the equation wrapped as [`BlockOf`](@ref)`(eq, b)`, so the
grid, the neighbour search, the MLS weights, the scheme and its pre-pass are shared by all blocks and the
state length `nb · W` is a run-time number. The stepper holds the stage buffers of the standard stepper for `W`
components (`stages`, a `StageBuffers`: the interpolator, MOOD and its scratch, the tableau, the options and the
buffers, the state buffers sized to `nb · N`), and the `kwargs` are their options
(`mood_substeps`, `full_search_per_stage`, `storage`, …).

Every pass runs in **one launch over all blocks** (`foreach_block`: `nb · N` work-items, the stage kernels of
the standard stepper on the views of the blocks), except the passes that use per-particle scratch of the scheme (the
pre-pass and the flux pass with the interaction buffer and the gradient cache, the `MOODu2` pre-pass), which run over
`blocks_per_launch` blocks at a time with the scratch replicated that many times (see `memory_estimate`).
`:auto` starts with up to `max(1, 256 ÷ W)` blocks per launch. For 2-D MUSCL of order 1 or 2 (a linear reconstruction
basis) and `W = 8`, it halves the launch width while it is at least 16 blocks and the gradient scratch is
larger than one full state.
`0` runs all available blocks at once. A launch of `N` work-items per block never filled a GPU and paid
the launch latency `nb` times per pass.

`blocks` is the range of blocks the stepper runs (all of the equation by default; a range for the part of a state
split over devices, see [`BlockDevices`](@ref): such a stepper steps through the devices object only).

`sources` are [`BlockSourceTerm`](@ref)s. Explicit ones enter the right-hand side of every stage after a
reduction over the blocks at the stage state; implicit ones are solved at stages with
`abs(a_ii) > sqrt(eps(T))` (the reduction with `dt_coeff = Δt a_ii`, then the solve per block, the right-hand side
`K_I = (U_out − U_in) / (Δt a_ii)`; several implicit terms one after another, as in the standard stepper) and
evaluated explicitly at the others. Implicit block sources require an IMEX tableau with at least one solve stage.
The explicit part of the tableau may be any explicit RK method. The standard stepper can evaluate its point
sources explicitly in every stage and warns when the tableau has no solve stage.

`mood` works as in the standard stepper (the stage-wise fixed point, the Euler substeps of SSP tableaus, the
forcing halos), with the particle's order shared by all its blocks: the criterion (`MOODu1`, `MOODu2`, `OnlyMOOD`,
`MOODPAD`) checks every block's components, the per-block admissibility is [`block_is_admissible`](@ref), and
[`block_admissible`](@ref) adds the cross-block check (e.g. positive moments); a flagged particle drops one
order, and the previous stage's right-hand side is recomputed on the affected particles for all blocks.
`MOODu2`'s curvature test reads the scheme's gradient cache, so the block's gradients at the previous stage are
gathered before its flag pass (one pre-pass per block and checkpoint).

The grid's mover must be `NoGridMover`, `PrescribedMover`, `LagrangianMover` or `ScaledLagrangianMover`.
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
                        GW <: Growable{Space{D, T}}, GS <: Growable{State{W, T}}, GI <: Growable{Int}, GG, GF <: GhostFitScratch{T}, BT,
                        KEQ <: HyperbolicPDE{D, W, T}} <: TimeStepper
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
    ghost_geom::GF                  # the per-ghost geometry of the ghost fits (sized once a tag has a fitted condition)
    ghost_fit_cache::_GhostFitCache
    blocks::UnitRange{Int}          # the blocks the stepper runs (all of the equation, or the range of a part)
    ghost_lists::Dict{Union{Int, Tuple}, Tuple{Int, GI, Int, Int}}     # per boundary tag (or group of tags): its ghosts as a list of particle indices (`_tag_list!`)
    ghost_list_host::_GhostListHost
    ghost_map::GI                   # the row of every boundary particle in the ghost scratch (`_ghost_rows!`, per particle)
    ghost_rows::Base.RefValue{NTuple{4, Int}}   # (geometry version, N, ghost count, fit stencil `max_nb + 1`) the map was made for
    ghost_fit_rows::Base.RefValue{Tuple{Int, Int}}   # target and wall-point weight rows for the memory budget
    block_table::BT                 # the transport speeds of every block on the stepper's storage (`nothing`: the equation has none)
    kernel_pde::KEQ                 # the equation as its kernels get it (`kernel_tables`: its tables on the stepper's storage)
end

"""
    BlockTimeStepper(eq, stages::StageBuffers, sources::Tuple; blocks_per_launch = :auto, blocks = 1:num_blocks(eq))

The block stepper with the scheme, MOOD, tableau, options and stage buffers `stages` for `W` components (built for
`BlockOf(eq, 1)`; [`build_block_timestepper`](@ref) builds them from a configuration).
`blocks_per_launch` sets how many blocks a launch of the passes with per-particle scratch covers. It accepts
`:auto` (see the type), `0` (all) or a positive integer. The kernels get the equation and the source terms in their form
for the stepper's storage, [`kernel_tables`](@ref) (built here, once; the equation itself unless its package gives it
tables); a call with another equation than the stepper's runs its kernels on that equation as it is.
"""
function BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, sb::StageBuffers{D, W, T}, sources::Tuple{Vararg{BlockSourceTerm}};
                          blocks_per_launch::Union{Int, Symbol} = :auto, blocks::UnitRange{Int} = 1:num_blocks(eq)) where {D, W, T}
    nb = num_blocks(eq)
    wall_flux = _scheme_flux(sb.divergence_interpolator)
    if wall_flux isa WallFaces && wall_flux.handback !== nothing
        blocks == 1:nb || _handback_error("split devices are unsupported")
        wall_flux.host.blocks || _handback_error("build the wall wrapper with blocks = true")
        eq === wall_flux.host.handback_setup.eq || _handback_error("the equation differs from the one used to build wall_faces")
    end
    linear_gradients = sb.divergence_interpolator isa MUSCL{D, W, T, D}
    blocks_per_launch = _blocks_per_launch(blocks_per_launch, D, W, nb, length(blocks), linear_gradients)
    (first(blocks) >= 1 && last(blocks) <= nb) ||
        throw(ArgumentError("BlockTimeStepper: the blocks $blocks are not within 1:$nb"))
    # (a reservation of the stage buffers for one block (a reserved standard stepper) is too small for all blocks: the first
    # step failed with a CapacityError)
    sb.rho_n.fixed && throw(ArgumentError("BlockTimeStepper: the supplied stage buffers have a memory reservation (`reserve!`); build " *
                                          "it without one and reserve with the block stepper (`reserve!(pg, ts, …; limit)`)"))
    for st in sources
        _contribution_type(block_partial, (st.term, eq), eq) === nothing &&
            throw(ArgumentError("BlockTimeStepper: the block source $(nameof(typeof(st.term))) reduces nothing: the equation gives no " *
                                "`block_moments` and the source no `block_partial`"))
    end
    explicit_sts = filter(st -> !_is_implicit(st), sources)
    implicit_sts = filter(_is_implicit, sources)
    _implicit_sources_tableau(sb.tableau, !isempty(implicit_sts), :block)     # (refuses a tableau without an implicit diagonal)
    AT = typeof(parent(sb.rho_n)).name.wrapper
    gw  = Growable{Space{D, T}}(AT)
    gs  = Growable{State{W, T}}(AT)
    gsw = Growable{State{W, T}}(AT)
    gi  = Growable{Int}(AT)
    gr  = Growable{State{W, T}}(AT)
    gg  = _launch_scratch(sb.divergence_interpolator, AT)
    # the parameter arrays of the sources live where the stage arrays live (a `BlockSourceTerm` built with the default
    # `storage = Array` for a device stepper failed at the first launch: a host array as a kernel argument)
    # (and their terms in the form for the kernels, as the equation: `kernel_tables`)
    explicit_sts = map(st -> _kernel_source(_on_storage(st, AT), AT), explicit_sts)
    implicit_sts = map(st -> _kernel_source(_on_storage(st, AT), AT), implicit_sts)
    bt = _block_table(eq, AT)
    gf = _ghost_scratch(T, AT)
    keq = kernel_tables(AT, eq)
    return BlockTimeStepper{D, W, T, typeof(eq), typeof(sb), typeof(explicit_sts), typeof(implicit_sts), typeof(gw), typeof(gs), typeof(gi),
                            typeof(gg), typeof(gf), typeof(bt), typeof(keq)}(
        eq, sb, explicit_sts, implicit_sts, gw, gs, gsw, Dict{Int, Any}(), blocks_per_launch, gi, gr, gg, gf, _GhostFitCache(eq), blocks,
        Dict{Union{Int, Tuple}, Tuple{Int, typeof(gi), Int, Int}}(), _GhostListHost(), Growable{Int}(AT), Ref((-1, -1, 0, 0)), Ref((-1, -1)), bt, keq)
end

# The equation the kernels of the stepper get: the form with its tables on the stepper's storage (`kernel_tables`, built
# once) for the stepper's own equation, any other equation as it is (correct, without the tables). Host-side hooks get
# the equation itself.
@inline _keq(ts::BlockTimeStepper, eq) = eq === ts.pde ? ts.kernel_pde : eq
# A source term with its term in the form for the kernels (its own parameter array)
function _kernel_source(bst::BlockSourceTerm{S, P, G}, ::Type{AT}) where {S, P, G, AT}
    k = kernel_tables(AT, bst.term)
    return k === bst.term ? bst : BlockSourceTerm{typeof(k), P, G}(k, bst.params)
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
# The table of the equation of a call: the stepper's own for its equation, made for another one (the stepper's table
# holds the speeds of its own equation: a call with another equation ran its flux pass with the stepper's speeds)
_call_table(ts::BlockTimeStepper, eq) = eq === ts.pde ? ts.block_table : _block_table(eq, typeof(parent(ts.ghost_scratch)).name.wrapper)

function _blocks_per_launch(n::Symbol, D::Int, W::Int, nb::Int, nlocal::Int, linear_gradients::Bool)
    n === :auto || throw(ArgumentError("BlockTimeStepper: blocks_per_launch must be :auto, 0 (all blocks in one launch) or a positive number, got $(repr(n))"))
    width = min(nlocal, max(1, 256 ÷ W))
    # Limit the adjustment to the measured 2-D MUSCL layout. The gradient scratch has D * W * width
    # scalars per particle, and the full state has W * nb, including all species and device parts.
    if D == 2 && W == 8 && linear_gradients
        while width >= 16 && D * width > nb
            width ÷= 2
        end
    end
    return width
end
function _blocks_per_launch(n::Int, args...)
    n >= 0 || throw(ArgumentError("BlockTimeStepper: blocks_per_launch must be :auto, 0 (all blocks in one launch) or a positive number, got $n"))
    return n
end

function BlockTimeStepper(eq::HyperbolicPDE{D, W, T}, div_interp::DivergenceInterpolator, mood::MOOD,
                          sources::Tuple{Vararg{BlockSourceTerm}}, tableau::IMEXButcherTableau{T}; blocks_per_launch::Union{Int, Symbol} = :auto,
                          blocks::UnitRange{Int} = 1:num_blocks(eq), kwargs...) where {D, W, T}
    return BlockTimeStepper(eq, StageBuffers(BlockOf(eq, 1), div_interp, mood, tableau; low_storage = true, kwargs...), sources; blocks_per_launch, blocks)
end

# The mover of the block stepper's flux pass: also what decides that blocks run without the content form, `_content_form`
@inline _flux_mover(ts::BlockTimeStepper, pg::ParticleGrid) = _BlockMover(pg.mover, ts.grid_w)
# The blocks of one launch of the passes with per-particle scratch
_launch_width(ts::BlockTimeStepper, nb::Int) = ts.blocks_per_launch == 0 ? nb : min(ts.blocks_per_launch, nb)
# The chunks of blocks those passes run over
_launch_chunks(ts::BlockTimeStepper, nb::Int) = (nc = _launch_width(ts, nb); (b0:min(b0 + nc - 1, nb) for b0 in 1:nc:nb))

"""
    _CHUNK_E2[]

Experimental switch for chunked E2 storage in a static, nonadaptive ARS222 block step holding all blocks.
Set it before reserving storage or taking the first step. Enabling it after full storage has been allocated
keeps that capacity until calling `reserve!` again. After disabling it on a compact reservation, call
`reserve!` for the full storage before stepping to avoid a `CapacityError`.
"""
const _CHUNK_E2 = Ref(false)
const _CHUNK_E2_POISON = Ref(false)
struct _ChunkE2Plan{G}
    width::Int
    e2::G
    acc::G
    last_state::G
end
_e2_width(::Nothing, nb) = nb
_e2_width(plan::_ChunkE2Plan, nb) = plan.width

# Exact sizing is the caller's signal that the grid is static and particle adaptivity is off.
_storage_plan(ts::BlockTimeStepper, pg::ParticleGrid) = _exact_run(pg) ? _storage_plan(ts, _is_moving(pg)) : nothing

function _storage_plan(ts::BlockTimeStepper{D, W, T}, moving::Bool) where {D, W, T}
    _CHUNK_E2[] && _STAGE_SKIP[] && !moving || return nothing
    nb = length(ts.blocks)
    width = _launch_width(ts, nb)
    width < nb && ts.blocks == 1:num_blocks(ts.pde) || return nothing
    sb = ts.stages
    sb.rho_n_state && sb.stiff_final && sb.num_stages == 3 && sb.mood.criterion isa NoMOOD &&
        sb.work.diagnostics === nothing && isempty(ts.explicit_sources) && _has_implicit(ts) || return nothing
    interp = sb.divergence_interpolator
    can_skip_stage_rhs(interp) && !(_scheme_flux(interp) isa WallFaces) || return nothing
    bt = sb.tableau
    ars = IMEX_ARS222_Tableau(T, bt.a[2, 2])
    bt.a == ars.a && bt.a_t == ars.a_t && bt.c == ars.c && bt.c_t == ars.c_t &&
        _solves_implicit(bt, 2) && _solves_implicit(bt, 3) || return nothing
    _explicit_rhs_written(sb, 2) || return nothing
    e1, e2 = sb.K_E_stages[1:2]
    y2 = sb.Y_stages[2]
    i2, i3 = sb.K_I_stages[2:3]
    # Some custom γ values change which derivatives are live. Require the four distinct roles used by this plan.
    i2 === i3 && length(_distinct((), (y2, e1, i2, e2))) == 4 || return nothing
    return _ChunkE2Plan(width, e2, e1, y2)
end

function _poison_e2_reuse!(g, n)
    _CHUNK_E2_POISON[] || return nothing
    z = map(@inline(x -> oftype(x, NaN)), zero(eltype(g)))
    fill!(view(parent(g), 1:n), z)
    return nothing
end

# The ghosts of boundary tag `tag` as a list of particle indices on the stepper's storage, `(indices, n)`: the passes of
# the ghost fits and the walls run over these indices. The fit also uses the list position as its scratch row. A launch over all
# particles left most work-items idle, and a warp with one ghost of the tag cost as much as a full one: on the 2-D orifice
# (four wall tags, a quarter of the particles ghosts) the wall passes took a third of the step on a V100. The list is
# rebuilt from host copies of the flags and tags when the geometry changes (`geometry_version`: a neighbour search, the
# particle set changed); the order is the particles' order, so every ghost computes exactly what it computed before.
function _tag_list!(ts::BlockTimeStepper, pg::ParticleGrid, tag::Union{Int, Tuple}; budgeting = false)
    N = pg.meta.N
    v = pg.meta.geometry_version
    ent = get(ts.ghost_lists, tag, nothing)
    # Budget preparation may register new lists. A fixed step may only use lists that were reserved.
    if !budgeting && ts.donors.fixed && (ent === nothing || !ent[2].fixed)
        throw(CapacityError(eltype(ts.donors), 0, 1))
    end
    ent !== nothing && ent[1] == v && ent[4] == N && return (ent[2], ent[3])
    host = ts.ghost_list_host
    isb, tgs = _tag_list_inputs!(host, pg, v, N)
    # (tag 0: every interior particle, tag −1: every boundary particle, the flux pass (`_launch_flux!`); a tuple of tags:
    # the ghosts of all of them, a group of walls with the same condition (`_parts_apply_bcs!`))
    sel = if tag isa Tuple
        i -> isb[i] && tgs[i] in tag
    elseif tag == 0
        i -> !isb[i]
    elseif tag == -1
        i -> isb[i]
    else
        i -> isb[i] && tgs[i] == tag
    end
    idx = resize!(host.indices, N)
    n = _tag_list_indices!(idx, sel, N)
    g = ent === nothing ? Growable(similar(parent(ts.donors), 0)) : ent[2]
    g.exact = _exact_run(pg)                # (a run that cannot grow: the list as long as it is)
    ensure_capacity!(g, max(n, 1))
    n > 0 && copyto!(g, 1, idx, 1, n)
    ts.ghost_lists[tag] = (v, g, n, N)
    return (g, n)
end

function _tag_list_inputs!(host::_GhostListHost, pg, version::Int, N::Int)
    isb, tags = parent(pg.core.is_boundary), parent(pg.core.tags)
    isb isa Array && tags isa Array && return isb, tags
    if host.version != version || length(host.tags) != N
        copyto!(resize!(host.boundary, N), 1, isb, 1, N)
        copyto!(resize!(host.tags, N), 1, tags, 1, N)
        host.version = version
    end
    return host.boundary, host.tags
end

function _tag_list_indices!(idx, select::F, N::Int) where {F}
    n = 0
    @inbounds for i in 1:N
        if select(i)
            n += 1
            idx[n] = i
        end
    end
    return n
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
    _check_block_mover(pg.mover)
    nb = bs.nb
    (nb == num_blocks(eq) && nb == num_blocks(ts.pde) && ts.blocks == 1:nb) ||
        throw(ArgumentError("BlockTimeStepper: the state has $nb blocks, the equation $(num_blocks(eq)), the stepper's equation $(num_blocks(ts.pde)) " *
                            "(a stepper of a block range steps through `BlockDevices`)"))
    # (before the sync of moving pieces, which remaps the state: a state of another particle count is refused untouched)
    bs.N[] == pg.meta.N || throw(ArgumentError("BlockTimeStepper: the state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    interp = ts.stages.divergence_interpolator
    _check_wall_field_step!(_scheme_flux(interp), eq, pg)
    max_order = scheme_order(interp)
    # moving pieces: the ghosts and the region at the step's time first (the sweep may change the particle set)
    has_moving_pieces(pg.geometry) &&
        _with_block_vectors(v -> _sync_boundaries!(pg, T(time), max_order; states = v), bs, pg)
    # the step of the one part that holds the whole state, without exchanges (with free bodies: their step from the load
    # at its start, the donor moments over all blocks)
    parts = (_OnePart(pg, ts, bs, _storage_plan(ts, pg)),)
    if has_free_bodies(pg.geometry)
        _step_parts!(_NoExchange(), parts, eq, time, dt,
                     (out, ids, n, Y) -> foreach_particle(_load_block_stress!, get_backend(), n,
                                                           (out, ids, Y, _keq(ts, eq), pg.meta.N, nb, 0)))
    else
        _step_parts!(_NoExchange(), parts, eq, time, dt)
    end
    has_moving_pieces(pg.geometry) &&
        _with_block_vectors(v -> sweep_boundaries!(pg, time + dt, max_order; states = v), bs, pg)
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
    _launch_ghost_fit_blocks!(pg, stage, stage, tag, _keq(ts, eq), t, Val(Q), nothing, Val(false), Val(false), 1:nb, ts.ghost_geom;
                              block_offset = _block_offset(ts), list = _tag_list!(ts, pg, tag), cache = _ghost_fit_cache(ts, pg))
    return nothing
end
function _block_bc!(bc::MirrorBC{Q, F, B}, ts::BlockTimeStepper, pg, stage, tag::Int, eq, t, N::Int, nb::Int) where {Q, F, B}
    # (an operator without a reduction, applied to every block's mirrored state with `BlockOf(eq, b)`)
    _launch_ghost_fit_blocks!(pg, stage, stage, tag, _keq(ts, eq), t, Val(Q), _WallOp(_kop(ts, bc)), Val(true), Val(B), 1:nb, ts.ghost_geom;
                              block_offset = _block_offset(ts), list = _tag_list!(ts, pg, tag), cache = _ghost_fit_cache(ts, pg))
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
# The scratches hold the rows of the boundary particles only (`nb × ghosts` states, not `nb × N`: a quarter of the
# particles of a 64³ cube are ghosts), at the rows of `_ghost_rows!`
function _launch_wall_fit!(ts::BlockTimeStepper, bc::MirrorBC{Q, F, B}, pg, stage::Growable, tag, eq, t, nb::Int) where {Q, F, B}
    gmap, ng = _ghost_rows!(ts, pg)
    ensure_capacity!(ts.ghost_scratch, max(nb * ng, 1))
    out_w = nothing
    if uses_wall_state(bc.op)
        ensure_capacity!(ts.ghost_scratch_w, max(nb * ng, 1))
        out_w = PerBlockRows(ts.ghost_scratch_w, gmap, ng)
    end
    _launch_ghost_fit_blocks!(pg, stage, PerBlockRows(ts.ghost_scratch, gmap, ng), _body_tag(tag), _keq(ts, eq), t, Val(Q), _WallOp(nothing),
                              Val(true), Val(B), 1:nb, ts.ghost_geom; block_offset = _block_offset(ts), out_w,
                              list = _tag_list!(ts, pg, tag), cache = _ghost_fit_cache(ts, pg))
    return nothing
end
# The row of every boundary particle in the ghost scratches (0 for an interior one) and the number of them, made from host
# copies of the flags when the geometry changed (as the tag lists)
function _ghost_rows!(ts::BlockTimeStepper, pg::ParticleGrid)
    N, v = pg.meta.N, pg.meta.geometry_version
    st = ts.ghost_rows[]
    st[1] == v && st[2] == N && return (ts.ghost_map, st[3])
    isb, _ = _tag_list_inputs!(ts.ghost_list_host, pg, v, N)
    rows = zeros(Int, N)
    ng = 0
    @inbounds for i in 1:N
        isb[i] && (ng += 1; rows[i] = ng)
    end
    ensure_capacity!(ts.ghost_map, max(N, 1))
    N > 0 && copyto!(ts.ghost_map, 1, rows, 1, N)
    ts.ghost_rows[] = (v, N, ng, pg.meta.max_nb + 1)
    return (ts.ghost_map, ng)
end
# The application per (ghost, block) from the reduced parameters, its own block, and optionally the gathered rows.
function _launch_wall_apply!(ts::BlockTimeStepper{D, W, T}, bc::MirrorBC, pg, stage::Growable, tag, eq, t, N::Int, nb::Int,
                             params::Growable, S) where {D, W, T}
    gm = _wall_motion(pg, _first_tag(tag), t)
    c  = pg.core
    gmap, ng = _ghost_rows!(ts, pg)
    foreach_block(_block_wall_apply_body!, get_backend(), N, 1:nb,
        (PerBlock(stage), PerBlockRows(ts.ghost_scratch, gmap, ng), params, _kop(ts, bc), _keq(ts, eq), PerBlockIndex(), S, N, num_blocks(ts.pde),
         c.positions, c.is_boundary, c.tags, c.normals, c.wall_distances, c.wall_curvatures, gm, _body_tag(tag),
         ts.ghost_geom.donor); block_offset = _block_offset(ts),
        list = _tag_list!(ts, pg, tag))
    return nothing
end
# The wall parameter array of a tag (a `Growable` of `wall_reduction_type`, on the stepper's storage), made on first use
_wall_params!(ts::BlockTimeStepper, bc::MirrorBC, tag::Int, eq) = get!(ts.wall_params, tag) do
    g = Growable{wall_reduction_type(_kop(ts, bc), eq)}(typeof(parent(ts.ghost_scratch)).name.wrapper)
    g.exact = ts.donors.exact               # (made after a run that cannot grow was marked, `_mark_exact!`: exact too)
    g
end
# The operator of a wall condition in the form for the stepper's kernels (`_kernel_op`; the parameters of its reduction
# are those of this form)
_kop(ts::BlockTimeStepper, bc::MirrorBC) = _kernel_op(typeof(parent(ts.ghost_scratch)).name.wrapper, bc.op)
# The walls that run in one pass with `tag` (`_parts_apply_bcs!`): the tags of the same condition object; a tag of a
# moving piece runs alone (its ghosts move with the piece, and a pass has one motion), the static ones stay one group
# next to moving pieces too (a cavity with a free body: its walls in one pass, not one per side; with the wall
# reduction's fixed cost per launch on a device, 20 instead of 12 reductions per step of the He–Ar lid cavity)
function _wall_group(geom, tag::Int, bc)
    _piece_of_tag(geom, tag) == 0 || return (tag,)
    return Tuple(sort!([tg for (tg, b) in geom.bc_map if b === bc && _piece_of_tag(geom, tg) == 0]))
end
# Whether a condition runs in the pipeline's wall passes (a `MirrorBC` whose operator reduces over the blocks)
_is_block_wall(bc, eq) = bc isa MirrorBC && bc.op !== nothing && wall_reduction_type(bc.op, eq) !== nothing

# MOOD can lower the fit degree between stages. In its absence the built-in schemes either leave orders alone
# or (MUSCL) cap the order by the neighbour count. A donor already has sufficient interior support for the
# chosen degree, so MUSCL's cap cannot lower it below that degree + 1. Custom conditions/schemes may change orders.
const _REUSE_GHOST_FITS = Ref(true)  # uncached reference path for verification
function _can_reuse_ghost_fits(ts::BlockTimeStepper, pg)
    _REUSE_GHOST_FITS[] && _exact_run(pg) && !_is_moving(pg) && ts.stages.mood.criterion isa NoMOOD &&
        ts.stages.divergence_interpolator isa Union{MUSCL, CentralDivergence, UpwindDivergence, WENO} &&
        pg.neighbor.weight_func isa Union{ExponentialWeightFunction, InverseWeightFunction}
end

_supported_ghost_condition(bc) = bc isa Union{FixedDirichlet, OutflowBC, ExtrapolationBC, MirrorBC}
_reuse_ghost_fits(ts::BlockTimeStepper, pg) =
    _can_reuse_ghost_fits(ts, pg) && all(_supported_ghost_condition, values(pg.geometry.bc_map))

_reads_ghost_wall_state(bc) = bc isa MirrorBC && uses_wall_state(bc.op)
_ghost_condition(bc, eq) = (bc, _is_block_wall(bc, eq), _reads_ghost_wall_state(bc))

function _same_ghost_conditions(cache::_GhostFitCache, bcs)
    conditions, eq = cache.conditions, cache.pde
    length(conditions) == length(bcs) || return false
    for (tag, bc) in bcs
        old = get(conditions, tag, nothing)
        old !== nothing && old[1] === bc && old[2] == _is_block_wall(bc, eq) &&
            old[3] == _reads_ghost_wall_state(bc) || return false
    end
    return true
end

function _prepare_ghost_fit_cache!(ts::BlockTimeStepper, pg, eq)
    cache = ts.ghost_fit_cache
    if eq !== ts.pde || !_can_reuse_ghost_fits(ts, pg)
        cache.version = -1
        return nothing
    end
    backend = get_backend()
    bcs = pg.geometry.bc_map
    if cache.meta === pg.meta && cache.version == pg.meta.geometry_version && cache.backend === backend &&
            _same_ghost_conditions(cache, bcs)
        return nothing
    end
    # Searches, remaps, adaptivity and checkpoint restores all publish a new geometry version.
    cache.version = -1
    all(_supported_ghost_condition, values(bcs)) || return nothing
    empty!(cache.offsets)
    cache.rows = (0, 0)
    empty!(cache.conditions)
    for (tag, bc) in bcs
        cache.conditions[tag] = _ghost_condition(bc, eq)
    end
    cache.meta = pg.meta
    cache.backend = backend
    cache.version = pg.meta.geometry_version
    return nothing
end

function _ghost_fit_cache(ts, pg)
    cache = ts.ghost_fit_cache
    return cache.meta === pg.meta && cache.version == pg.meta.geometry_version ? cache : nothing
end

# The implicit stage solve and its right-hand side, and the explicit evaluation of an implicit source, from the
# source's reduced parameters (`src.params`), over the (particle, block) pairs
function _launch_implicit_step!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, stage, K_I, N::Int, nb::Int, dt_ii, t_i, first::Bool,
                               mask = nothing)
    foreach_block(_block_implicit_step!, get_backend(), N, 1:nb,
        (PerBlock(stage), PerBlock(K_I), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, dt_ii, inv(dt_ii), pg, t_i, first, mask);
        block_offset = _block_offset(ts))
    return nothing
end
function _launch_implicit_rhs!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, stage, K_I, N::Int, nb::Int, t_i, first::Bool,
                               mask = nothing)
    foreach_block(_block_implicit_rhs!, get_backend(), N, 1:nb,
        (PerBlock(K_I), PerBlock(stage), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, pg, t_i, first, mask);
        block_offset = _block_offset(ts))
    return nothing
end

# The pre-pass and the flux pass of `compute_explicit_rhs!` over the chunks of blocks (the frame velocities of a
# moving grid in `ts.grid_w`)
function _launch_flux!(ts::BlockTimeStepper, eq, pg, i::Int, t_i, full::Bool, N::Int, nb::Int, chunk_part = nothing, dt = nothing)
    walls = _scheme_flux(ts.stages.divergence_interpolator)
    _check_block_handback_rhs(ts, walls, pg, full, N, nb, chunk_part)
    walls isa WallFaces && walls.handback !== nothing && _check_handback_grid!(walls.handback, walls, eq, pg)
    backend = get_backend()
    keq = _keq(ts, eq)
    table = _call_table(ts, eq)
    prepare_geometry!(ts.stages.divergence_interpolator, pg)
    return _launch_flux!(backend, ts, keq, table, pg, i, t_i, full, N, nb, chunk_part, dt)
end

# Specialize before assembling the arguments of every chunk and path. The current backend
# and the choice of equation tables are resolved on the host once per stage.
# For a direct call with wall faces, prepare the live geometry before launching any RHS writes.
function _launch_flux!(backend::B, ts::BlockTimeStepper{D, W, T}, keq::E, table::BT, pg,
                       i::Int, t_i, full::Bool, N::Int, nb::Int, chunk_part, dt,
                       ::Val{CLOSE_WALLS} = Val(true)) where {B <: ExecutionBackend, E, BT, D, W, T, CLOSE_WALLS}
    stages  = ts.stages
    moving  = _is_moving(pg)
    interp  = stages.divergence_interpolator
    walls   = _scheme_flux(interp)
    _check_block_handback_rhs(ts, walls, pg, full, N, nb, chunk_part)
    if walls isa WallFaces
        if walls.handback === nothing
            _check_wall_field_map!(walls, pg)
        else
            CLOSE_WALLS || _handback_error("split devices are unsupported")
            _check_handback_grid!(walls.handback, walls, pg)
        end
        host = walls.host
        (host.version == pg.meta.geometry_version && host.volume_version == pg.meta.volume_version &&
         host.weight_owner.value === interp.dweights) ||
            throw(ArgumentError("block flux requires prepared wall geometry. Call prepare_geometry! before launching"))
    end
    isb     = pg.core.is_boundary
    mover   = _flux_mover(ts, pg)
    stride  = _slot_stride(stages, pg)
    off     = _block_offset(ts)
    # The flux pass over the interior particles only (a boundary particle's work-item returns at once, and a warp of
    # interior particles with ghosts among them idled those lanes: a quarter of the particles of the 2-D orifice are
    # ghosts); the boundary rows of the right-hand side are zeroed over the boundary particles (a full pass)
    interior = _tag_list!(ts, pg, 0)
    # The chunk's predictor takes boundary values straight from Uⁿ, so its scratch needs only interior RHS entries.
    full && chunk_part === nothing && foreach_block(_boundary_rhs_body!, backend, N, 1:nb,
        (PerBlock(stages.K_E_stages[i]), stages.K_X_stages[i], stages.K_V_stages[i], moving, zero(State{W, T}), zero(Space{D, T}));
        list = _tag_list!(ts, pg, -1))
    # (on a device the passes of MUSCL run split: the particles with the cached fit, then the others, see `_CommonPath`)
    split = _split_paths(interp, backend)
    # walls that close their pairs (`WallFaces`): the half fluxes of the particles next to them before the pass, the
    # residuals of the blocks after every launch, the closure at the end
    if CLOSE_WALLS && walls isa WallFaces
        _wall_before_flux!(walls, keq, table, pg, parent(stages.Y_stages[i]), nb, _launch_width(ts, nb), stages.work.dirty, full)
    end
    rhs = chunk_part === nothing ? PerBlock(stages.K_E_stages[i]) : PerSlot(chunk_part.plan.e2, N)
    for blocks in _launch_chunks(ts, nb)
        chunk_part === nothing || _poison_e2_reuse!(chunk_part.plan.e2, N * length(blocks))
        gather_args = _block_gather_args(ts, pg, stages.Y_stages[i], N, stride)
        # With no per-slot buffers the pre-pass can put the blocks of a particle along the warp.
        sf = _SLOTS_GATHER[] && stride == 0
        _gather_chunk!(backend, N, blocks, gather_args, off, sf, split)
        args = (PerBlockEq(keq, table), PerBlock(stages.Y_stages[i]), rhs, stages.K_X_stages[i], stages.K_V_stages[i],
                stages.V_stages[i], isb, pg.neighbor.ranges, PerSlot(stages.int_buffer, stride), PerSlot((interp, ts.grad_scratch), N),
                _flux_strategy(stages.mood.strategy, stages.work, pg),
                mover, pg, (), stages.work.dirty, full, moving, t_i, zero(State{W, T}), zero(Space{D, T}))
        if walls isa WallFaces
            # (the particles away from the walls with the plain flux, those next to them without the wall pairs, then the
            # layer's wall pairs: `_wall_flux_pass!`)
            lists = _wall_split_lists!(walls, pg)
            plain = _replace_at(args, Val(10), PerSlot((_with_flux(interp, _PlainFaces(walls.inner)), ts.grad_scratch), N))
            near  = _replace_at(args, Val(10), PerSlot((_with_flux(interp, _BandFaces(walls)), ts.grad_scratch), N))
            _flux_listed!(backend, N, blocks, plain, off, lists.plain_interior, split)
            _flux_listed!(backend, N, blocks, near, off, lists.near, split)
            if walls.handback === nothing
                pair = (PerBlockEq(keq, table), PerBlock(stages.Y_stages[i]), PerBlock(stages.K_E_stages[i]), PerSlot(walls, N), interp, pg,
                        stages.work.dirty, full, Val(:all), zero(State{W, T}))
                _wall_block_paths(_wall_pair_body!, backend, interp, N, blocks, pair, Val(9), off, lists.layer)
            end
        else
            split ? _foreach_block_paths(_rhs_flux!, backend, N, blocks, args, Val(10); block_offset = off, list = interior) :
                    foreach_block(_rhs_flux!, backend, N, blocks, args; block_offset = off, list = interior)
        end
        chunk_part === nothing || _consume_chunk_e2!(chunk_part, backend, blocks, rhs, dt)
        walls isa WallFaces && foreach_listed(_wall_gather_body!, backend, _wall_split_lists!(walls, pg).near...,
            (walls.resid, walls.slot, walls.role, keq, N, first(blocks), length(blocks), off, stages.work.dirty, full))
    end
    if CLOSE_WALLS && walls isa WallFaces
        _wall_capacity!(walls.handback, walls, interp, keq, table, pg, parent(stages.Y_stages[i]), nb, backend)
        # (the opt-in mass trace of the pairwise closure, `wall_mass_trace!`: host reductions around the emission pass)
        trace = walls.host.trace
        K_E = stages.K_E_stages[i]
        before = trace === nothing ? nothing : _wall_trace_rate(walls, keq, pg, K_E, nb)
        track_sources = trace !== nothing && !isempty(ts.explicit_sources) && !(stages.mood.criterion isa NoMOOD)
        carry = track_sources ? _wall_trace_source_carry!(trace, pg, stages.work.dirty, i, full) : nothing
        _wall_factors!(walls, pg, UInt(i), stages.work.dirty, full)
        if walls.handback === nothing
            _launch_wall_emission!(backend, ts, keq, table, pg, i, N, nb, walls)
        else
            args = (PerBlockEq(keq, table), PerBlock(stages.K_E_stages[i]), _BandFaces(walls), pg)
            foreach_block(_handback_emit_body!, backend, N, 1:nb, args; block_offset = off, list = _wall_layer_list!(walls, pg))
            _check_handback_emission!(walls, pg, backend, UInt(i), stages.K_E_stages[i], nb)
        end
        if trace !== nothing
            track_sources && _wall_trace_source_rows!(trace, walls, pg, K_E, nb, i, false)
            _wall_trace_finish!(trace, walls, keq, pg, interp, K_E, nb, UInt(i), i, full, before, stages.Y_stages[i], table,
                                carry === nothing ? zero(before) : carry)
        end
    end
    return nothing
end
# The emission pass over the layer and all local blocks: no scratch per launch slot.
function _launch_wall_emission!(backend, ts::BlockTimeStepper{D, W, T}, keq, table, pg, i, N, nb, walls) where {D, W, T}
    stages = ts.stages
    interp = stages.divergence_interpolator
    args = (PerBlockEq(keq, table), PerBlock(stages.K_E_stages[i]), walls, interp, pg, Val(:all), zero(State{W, T}))
    _wall_block_paths(_wall_emit_body!, backend, interp, N, 1:nb, args, Val(6), _block_offset(ts), _wall_layer_list!(walls, pg))
    return nothing
end
# A pass of the wall faces over the listed particles and the blocks `blocks`, on a device in the two passes of a split
# (`args[K]` the path, see `_wall_listed_paths`)
function _wall_block_paths(body::F, backend, interp, N::Int, blocks, args::Tuple, ::Val{K}, off::Int, list) where {F, K}
    list[2] > 0 || return nothing
    if _split_paths(interp, backend)
        foreach_block(body, backend, N, blocks, _replace_at(args, Val(K), Val(:common)); block_offset = off, list)
        foreach_block(body, backend, N, blocks, _replace_at(args, Val(K), Val(:rare)); block_offset = off, list)
    else
        foreach_block(body, backend, N, blocks, args; block_offset = off, list)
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
# An explicit source added to the right-hand side of stage `i` from its reduced parameters (a partial pass: on the
# particles of `work.dirty`, or of its copy from before the flux pass in `work.scratch` with `snap`, see `_parts_rhs!`)
function _launch_explicit_source!(ts::BlockTimeStepper, pg, src::BlockSourceTerm, i::Int, N::Int, nb::Int, t_i, full::Bool,
                                  snap::Bool = false)
    stages = ts.stages
    mask = snap ? parent(stages.work.scratch) : parent(stages.work.dirty)
    foreach_block(_block_explicit_source!, get_backend(), N, 1:nb,
        (PerBlock(stages.K_E_stages[i]), PerBlock(stages.Y_stages[i]), src.params, src.term, PerBlockIndex(), pg.core.is_boundary, pg, t_i,
         full, mask); block_offset = _block_offset(ts))
    return nothing
end

# The flag pass of the criterion over the blocks of the stepper (into `work.triggered`, which is only ever set);
# `parts`: every implicit term of the candidate, for the diagnostics, `MOODk` and `BeforeImplicit` (`_mood_implicit_parts`);
# `work.scale` holds the scale of every particle's state over all blocks for a criterion that reads it (`_state_scales!`)
function _launch_flag_pass!(ts::BlockTimeStepper, eq, pg, i::Int, full::Bool, N::Int, nb::Int, parts = nothing; dt = nothing)
    stages  = ts.stages
    work    = stages.work
    crit    = stages.mood.criterion
    interp  = stages.divergence_interpolator
    backend = get_backend()
    isb     = pg.core.is_boundary
    Y_prev  = stages.Y_stages[i - 1]
    ref     = _mood_reference(stages, i)
    cand    = _mood_candidate(stages, i)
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
             parent(work.dirty), parent(work.triggered), full, PerBlockEq(_keq(ts, eq)),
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

# The beginning of a step for the blocks of a part (the stepper of a whole state, or a part of a split one): the checks,
# the sizes and the launch scratch, the copy of the state into `rho_n`, the orders (the hook `_part_begin!`; the end of
# the step is `_part_end!`, shared with the standard stepper)
function _block_step_begin!(ts::BlockTimeStepper{D, W, T}, eq, pg, bs::BlockState{W, T}, time::Real, dt::T, plan = nothing) where {D, W, T}
    stages = ts.stages
    interp = stages.divergence_interpolator
    bs.N[] == pg.meta.N || throw(ArgumentError("BlockTimeStepper: the state was set for $(bs.N[]) particles, the grid has $(pg.meta.N)"))
    bs.blocks == ts.blocks || throw(ArgumentError("BlockTimeStepper: the state holds the blocks $(bs.blocks), the stepper runs $(ts.blocks)"))
    _check_block_bcs(pg, eq)
    N      = pg.meta.N
    nb     = _num_local(ts)
    moving = _is_moving(pg)
    nc = _launch_width(ts, nb)
    # (a run that cannot grow, `_exact_sizes!` on its grid: the buffers of the stepper and the scheme are sized exactly
    # when they are first made)
    _exact_run(pg) && !ts.donors.exact && _mark_exact!(pg, ts, bs, interp)
    update_size!(stages, N, nb, length(pg.neighbor.indices), moving, nc; implicit = _has_implicit(ts), e2_width = _e2_width(plan, nb))
    update_size!(interp, N)
    _launch_scratch_size!(ts.grad_scratch, nc * N)         # (the gradient cache once per block of a launch)
    moving && ensure_capacity!(ts.grid_w, N)
    ensure_capacity!(ts.donors, N)
    ensure_capacity!(ts.u2_ranges, nb)                     # (one launch over all blocks when the scheme has no gradient cache)
    _begin_step!(stages, pg, parent(bs.data), nb * N, moving)
    _prepare_ghost_fit_cache!(ts, pg, eq)
    stages.work.diagnostics === nothing || (stages.work.diagnostics.block_offset[] = _block_offset(ts))
    return nothing
end
# =========================================================================
# THE STEP OVER PARTS: the hooks of the block parts
#
# The block stepper steps with the driver of `TimeSteppers.jl` (`_step_parts!`, see the table there). Its parts hold
# consecutive block ranges of the state, each with its grid, stepper and state; the phases above run on every part
# (`_foreach_part`), and an exchange object couples the parts where a phase reduces over all blocks of a particle: the
# source parameters, the frame velocity of a Lagrangian mover, the scale of MOODk, the cross-block admissibility, the
# MOOD flags, the mirrored ghost rows of a kinetic wall. The stepper of a whole state is the one part `_OnePart` with
# `_NoExchange`: its reductions read all blocks in one kernel (`block_reduce`, `block_admissible`, …) and nothing goes
# through the host. A state split over devices exchanges through host buffers (`BlockDevices.jl`).
# =========================================================================
"A part of a block state in the step driver: the one part of a whole state (`_OnePart`) or a device's (`BlockPart`)."
abstract type _BlockStepPart <: _StepPart end
# The one part of the stepper of a whole state (a `BlockPart` without its device and exchange buffers)
struct _OnePart{PG <: ParticleGrid, TS <: BlockTimeStepper, BS <: BlockState, P} <: _BlockStepPart
    pg::PG
    ts::TS
    bs::BS
    plan::P
end
_OnePart(pg, ts, bs) = _OnePart(pg, ts, bs, nothing)
const _ChunkE2Part = _OnePart{<:ParticleGrid, <:BlockTimeStepper, <:BlockState, <:_ChunkE2Plan}
@inline _activate(::_OnePart) = nothing
@inline _float_type(::BlockTimeStepper{D, W, T}) where {D, W, T} = T
@inline _part_state(pt::_BlockStepPart) = parent(pt.bs.data)
# The launches of a block part run over its (particle, block) pairs (see `_part_launch` in TimeSteppers.jl)
@inline _per(::_BlockStepPart, x) = PerBlock(x)
struct _FirstBlock end
@inline _block_arg(::_FirstBlock, b, c, N, off) = b == 1
@inline _geometry_writer(::_BlockStepPart) = _FirstBlock()
_part_launch(body::F, pt::_BlockStepPart, args::Tuple) where {F} =
    foreach_block(body, get_backend(), pt.pg.meta.N, 1:_num_local(pt.ts), args)

_part_begin!(pt::_BlockStepPart, eq, time, dt) = _block_step_begin!(pt.ts, eq, pt.pg, pt.bs, time, dt)
_part_begin!(pt::_ChunkE2Part, eq, time, dt) = _block_step_begin!(pt.ts, eq, pt.pg, pt.bs, time, dt, pt.plan)

@inline _part_stage(pt::_ChunkE2Part, i::Int) = i < 3 ? _part_stages(pt).Y_stages[i] : pt.plan.last_state
function _part_predictor!(pt::_ChunkE2Part, i::Int, dt, mask = nothing)
    sb = _part_stages(pt)
    plan = pt.plan
    if i < 3
        # The block launch makes a full block view even for arrays whose coefficients are zero.
        U = PerBlock(sb.rho_n)
        args = _predictor_args(pt, _part_stage(pt, i), i, dt, mask, (PerBlock(plan.acc), U, U))
        return _part_launch(_stage_predictor!, pt, args)
    end
    n = _num_local(pt.ts) * pt.pg.meta.N
    _poison_e2_reuse!(plan.last_state, n)
    i == 4 && return _part_stiff_final!(pt, dt, plan.acc)
    # The last predictor is already saved by the chunked flux pass. Solve a full copy as usual.
    copyto!(parent(plan.last_state), 1, parent(plan.acc), 1, n)
    _poison_e2_reuse!(sb.K_I_stages[3], n)
    return nothing
end

function _parts_explicit!(ex, parts::Tuple{_ChunkE2Part}, sb::_Stages, eq, i::Int, t_i, full::Bool, dt)
    pt = only(parts)
    N, nb = pt.pg.meta.N, _num_local(pt.ts)
    i == 2 && return _launch_flux!(pt.ts, eq, pt.pg, i, t_i, full, N, nb, pt, dt)
    i == 1 && _poison_e2_reuse!(pt.plan.acc, N * nb)
    return _parts_explicit!(ex, parts, sb, eq, i, t_i, full)
end

function _consume_chunk_e2!(pt::_ChunkE2Part, backend, blocks, E2, dt)
    plan = pt.plan
    args = _predictor_args(pt, plan.acc, 3, dt, nothing, (PerBlock(plan.acc), E2, PerBlock(_part_stages(pt).rho_n)))
    foreach_block(_stage_predictor!, backend, pt.pg.meta.N, blocks, args)
    return nothing
end

# Preserve the last stage's reductions even when its zero-diagonal implicit RHS is unused.
function _parts_reduce_implicit!(ex, parts, eq, i, t_i, dt_coeff, mask)
    for n in eachindex(first(parts).ts.implicit_sources)
        _reduce_source!(ex, parts, eq, Val(:implicit), n, i, t_i, dt_coeff, mask)
    end
    return nothing
end

# The implicit block sources of stage `i` of the parts: per source the reduction over all blocks of every particle (with
# `dt_coeff = Δt a_ii` at a stage with an implicit diagonal, `implicit`), then the solve per block, or else the explicit
# evaluation; several implicit sources one after another, their right-hand sides summed into `K_I[i]`
function _parts_implicit!(ex, parts, eq, i::Int, t_i, dt::T, a_ii, implicit::Bool, mask = nothing) where {T}
    p1 = first(parts)
    N  = p1.pg.meta.N
    for n in eachindex(p1.ts.implicit_sources)
        _reduce_source!(ex, parts, eq, Val(:implicit), n, i, t_i, implicit ? dt * a_ii : zero(T), mask)
        _foreach_part(parts) do pt
            src = pt.ts.implicit_sources[n]
            K_I = pt.ts.stages.K_I_stages[i]
            implicit ? _launch_implicit_step!(pt.ts, pt.pg, src, _part_stage(pt, i), K_I, N, _num_local(pt.ts), dt * a_ii, t_i, n == 1, mask) :
                       _launch_implicit_rhs!(pt.ts, pt.pg, src, _part_stage(pt, i), K_I, N, _num_local(pt.ts), t_i, n == 1, mask)
        end
    end
    return nothing
end

# The flag pass of the criterion at checkpoint `i` on the blocks of a part (the criterion on every block's components and
# the per-block admissibility; the cross-block check is `_cross_flags!`)
function _part_flag_pass!(pt::_BlockStepPart, eq, i::Int, full::Bool, dt)
    stages = pt.ts.stages
    _launch_flag_pass!(pt.ts, eq, pt.pg, i, full, pt.pg.meta.N, _num_local(pt.ts), _mood_implicit_parts(stages, i, dt, _has_implicit(pt.ts));
                       dt = _mood_check_step(stages, i, dt))
    return nothing
end

# The source `n` (explicit or implicit) of a part's stepper
@inline _part_source(pt, ::Val{:implicit}, n::Int) = pt.ts.implicit_sources[n]
@inline _part_source(pt, ::Val{:explicit}, n::Int) = pt.ts.explicit_sources[n]
# The reduction of source `n` at the stage array `i` over all blocks of every particle: one kernel over the blocks
# (`block_reduce`, the stepper of a whole state)
function _reduce_source!(::_NoExchange, parts, eq, which::Val, n::Int, i::Int, t_i, dt_coeff, mask = nothing)
    pt = only(parts)
    N  = pt.pg.meta.N
    reduce_blocks!(_part_source(pt, which, n), _keq(pt.ts, eq), parent(_part_stage(pt, i)), N, _num_local(pt.ts), pt.pg, t_i, dt_coeff, mask)
    return nothing
end

# The boundary conditions of the stage array `i` on every part: a `MirrorBC` whose operator reduces over the blocks runs
# in the pipeline's passes (the mirrored fit of every block into the scratch, the reduction per ghost, the application
# per block; the walls of the same condition object at once); the package's other conditions run in one launch over the
# blocks with the block's reference state, any other condition block by block through its functor
function _parts_apply_bcs!(ex, parts, eq, i::Int, t)
    pt1    = first(parts)
    pg1    = pt1.pg
    N      = pg1.meta.N
    done   = Int[]
    for (tag, bc) in pg1.geometry.bc_map
        tag in done && continue
        field = wall_velocity_field(bc)
        if _is_block_wall(bc, eq)
            # the walls of the same condition object at once (the orifice's four walls are one `diffuse_wall`): one pass
            # over all their ghosts, whose reduction is a long loop per ghost (all blocks) that a few hundred ghosts of one
            # tag spread over a few warps only. A ghost's fit reads interior particles only and its reduction its own
            # mirrored states, so the order of the tags does not matter: bit-identical.
            group = _wall_group(pg1.geometry, tag, bc)
            field === nothing || _validate_block_wall_velocity!(field, bc, eq, pt1, group)
            append!(done, group)
            _parts_mirror!(ex, parts, bc, length(group) == 1 ? tag : group, eq, i, t, N)
        else
            field === nothing || _validate_block_wall_velocity!(field, bc, eq, pt1, (tag,))
            _foreach_part(pt -> _block_bc!(bc, pt.ts, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts)), parts)
        end
    end
    return nothing
end

@inline function _validate_block_wall_velocity!(field, bc, eq, pt, tags)
    for tag in tags
        _wall_velocity_checked(pt.pg.meta, tag, bc, eq) && continue
        _validate_wall_velocity!(field, bc, eq, pt.pg, tag, get_backend(), () -> _activate(pt))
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
        S, S_w = _wall_rows(ex, pt, bc, tag, N)
        params = _wall_params!(pt.ts, bc, _first_tag(tag), eq)
        ensure_capacity!(params, N)
        gm = _wall_motion(pt.pg, _first_tag(tag), t)
        c  = pt.pg.core
        foreach_listed(_block_wall_reduce_body!, get_backend(), _tag_list!(pt.ts, pt.pg, tag)...,
            (params, _kop(pt.ts, bc), _keq(pt.ts, eq), S, N, nb, c.positions, c.is_boundary, c.tags, c.normals, c.wall_distances, c.wall_curvatures, gm,
             _body_tag(tag), S_w, pt.ts.ghost_geom.donor))
        apply_rows = wall_apply_reads_blocks(_kop(pt.ts, bc), eq) ? S : nothing
        _launch_wall_apply!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts), params, apply_rows)
    end
    return nothing
end
# The mirrored ghost rows of a whole state are the stepper's scratch: nothing to gather
_gather_ghost_rows!(::_NoExchange, parts, tag, N::Int, wall_state::Bool) = nothing
function _wall_rows(::_NoExchange, pt, bc::MirrorBC, tag, N::Int)
    gmap, ng = _ghost_rows!(pt.ts, pt.pg)
    S = _GhostRows(parent(pt.ts.ghost_scratch), parent(gmap), N, ng)
    S_w = uses_wall_state(bc.op) ? _GhostRows(parent(pt.ts.ghost_scratch_w), parent(gmap), N, ng) : nothing
    return (S, S_w)
end

# The right-hand side of stage `i` on every part: the frame velocity of a moving grid (also on a partial pass: the stage
# may be an earlier one), the scheme's pre-pass and the flux pass (all interior particles, or the dirty ones of a MOOD
# re-form) and the explicit sources (reduced at the stage state on a full pass; a partial pass reuses the parameters).
# On a partial pass the sources go to the particles whose fluxes were recomputed, i.e. the dirty mask as it was before
# the flux pass: conservative wall faces add the layer particles whose factor changed to the mask during the pass
# (`_wall_mu_body!`, so that MOOD checks them again), but only the emission difference goes into their right-hand side,
# which still holds the flux and the sources of the earlier pass. The mask is kept in MOOD's `work.scratch` (free
# between `expand_mask!` and the flag pass).
function _parts_rhs!(ex, parts, eq, i::Int, t_i, full::Bool)
    p1 = first(parts)
    N  = p1.pg.meta.N
    flux = _scheme_flux(p1.ts.stages.divergence_interpolator)
    _is_moving(p1.pg) && _frame_velocity!(ex, parts, eq, i, t_i)
    snap = !full && !isempty(p1.ts.explicit_sources) && flux isa WallFaces
    snap && _foreach_part(pt -> copyto!(parent(pt.ts.stages.work.scratch), 1, parent(pt.ts.stages.work.dirty), 1, N), parts)
    _parts_flux!(ex, parts, eq, i, t_i, full, N, flux)
    for n in eachindex(p1.ts.explicit_sources)
        full && _reduce_source!(ex, parts, eq, Val(:explicit), n, i, t_i, zero(_float_type(p1.ts)))
        _foreach_part(pt -> _launch_explicit_source!(pt.ts, pt.pg, pt.ts.explicit_sources[n], i, N, _num_local(pt.ts), t_i, full, snap), parts)
    end
    # (the opt-in wall mass trace, whole state only: the source increments of this pass; `_wall_trace_source_rows!`.
    # Split runs, which refuse the trace, finish with the source launches above.)
    if (ex isa _NoExchange || length(parts) == 1) && !isempty(p1.ts.explicit_sources) && !(p1.ts.stages.mood.criterion isa NoMOOD)
        trace = flux isa WallFaces ? flux.host.trace : nothing
        if trace !== nothing && haskey(trace.source_rows, i)
            _wall_trace_source_rows!(trace, flux, p1.pg, p1.ts.stages.K_E_stages[i], _num_local(p1.ts), i, true)
        end
    end
    return nothing
end
_parts_flux!(ex, parts, eq, i, t_i, full, N, flux) =
    _foreach_part(pt -> _launch_flux!(pt.ts, eq, pt.pg, i, t_i, full, N, _num_local(pt.ts)), parts)
# A stage whose right-hand side nothing reads (`_explicit_rhs_written`, where the outputs of the full evaluation are
# listed): `_parts_rhs!` without the launches whose only output is `K_E[i]` (`K_X[i]`, `K_V[i]`): the zero rows of the
# boundary particles, the flux pass and the explicit sources' launches. Everything else runs as in the full pass: the
# frame velocities of a moving grid (also on a partial pass), the reductions of the explicit sources (on a full pass), and
# the scheme's pre-pass, whose outputs are the orders a starved neighbourhood caps (the same for every block: the cap
# depends on the neighbour count only) and the gradients with the limiter extrema in the launch slots' scratch, which
# every chunk of blocks overwrites: the last chunk (and the one before it when the last is shorter) leaves the scratch as
# the full pass does. Wall faces never get here (they have outputs of their own).
function _parts_gather!(ex, parts, eq, i::Int, t_i, full::Bool)
    p1 = first(parts)
    N  = p1.pg.meta.N
    _is_moving(p1.pg) && _frame_velocity!(ex, parts, eq, i, t_i)
    _foreach_part(pt -> _launch_gather!(pt.ts, pt.pg, _part_stage(pt, i), N, _num_local(pt.ts)), parts)
    if full
        for n in eachindex(p1.ts.explicit_sources)
            _reduce_source!(ex, parts, eq, Val(:explicit), n, i, t_i, zero(_float_type(p1.ts)))
        end
    end
    return nothing
end
function _launch_gather!(ts::BlockTimeStepper, pg, Y, N::Int, nb::Int)
    nb == 0 && return nothing
    stages  = ts.stages
    interp  = stages.divergence_interpolator
    backend = get_backend()
    prepare_geometry!(interp, pg)
    nc      = _launch_width(ts, nb)
    b_last  = 1 + nc * div(nb - 1, nc)              # the first block of the last chunk of `_launch_chunks`
    stride  = _slot_stride(stages, pg)
    off     = _block_offset(ts)
    sf      = _SLOTS_GATHER[] && stride == 0
    args    = _block_gather_args(ts, pg, Y, N, stride)
    split   = _split_paths(interp, backend)
    # A short last chunk leaves the higher slots as the preceding chunk wrote them.
    nb - b_last + 1 < nc && b_last > 1 && _gather_chunk!(backend, N, (b_last - nc):(b_last - 1), args, off, sf, split)
    _gather_chunk!(backend, N, b_last:nb, args, off, sf, split)
    return nothing
end
function _block_gather_args(ts::BlockTimeStepper, pg, Y, N::Int, stride::Int)
    stages = ts.stages
    return (PerBlock(Y), pg.core.is_boundary, pg.neighbor.ranges, PerSlot(stages.int_buffer, stride),
            PerSlot((stages.divergence_interpolator, ts.grad_scratch), N), pg, stages.work.changed, true)
end
_gather_chunk!(backend, N::Int, blocks, args::Tuple, off::Int, sf::Bool, split::Bool) =
    split ?
        _foreach_block_paths(_rhs_gather!, backend, N, blocks, args, Val(5); block_offset = off, slots_fastest = sf) :
        foreach_block(_rhs_gather!, backend, N, blocks, args; block_offset = off, slots_fastest = sf)
# The frame velocity of every particle at the stage state `i` from the part's blocks (the stepper of a whole state; the
# movers that do not read the state); a Lagrangian mover on a split state exchanges its partials (`BlockDevices.jl`)
_frame_velocity!(::_NoExchange, parts, eq, i::Int, t_i) = _local_frame_velocity!(parts, eq, i, t_i)
function _local_frame_velocity!(parts, eq, i::Int, t_i)
    N = first(parts).pg.meta.N
    _foreach_part(parts) do pt
        foreach_particle(_block_velocity_body!, get_backend(), N,
            (pt.ts.grid_w, pt.pg.mover, _keq(pt.ts, eq), parent(pt.ts.stages.Y_stages[i]), N, _num_local(pt.ts), pt.pg, pt.pg.core.is_boundary, t_i,
             _zero_space(pt.ts.stages)))
    end
    return nothing
end

# The cross-block admissibility of the candidates of a whole state: one pass over the particles (`block_admissible`)
function _cross_flags!(::_NoExchange, parts, eq, i::Int, full::Bool, N::Int)
    pt   = only(parts)
    work = _part_work(pt)
    foreach_particle(_block_admissible_flag!, get_backend(), N,
        (parent(work.triggered), pt.pg.core.is_boundary, parent(work.dirty), full, _keq(pt.ts, eq), parent(_mood_candidate(pt.ts.stages, i)), N,
         _num_local(pt.ts), _cross_record(work.diagnostics)))
    return nothing
end

# Interior particles whose candidate `i` is not admissible: a block of any part (the flags of every part's blocks), or
# the cross-block check (in the kernel for a whole state, from the exchanged partials on a split one)
function _parts_count_inadmissible(ex, parts, eq, i::Int)
    N = first(parts).pg.meta.N
    N == 0 && return 0
    cross = _cross_in_kernel(ex)
    _foreach_part(parts) do pt
        foreach_particle(_block_inadmissible_body!, get_backend(), N,
            (parent(_part_work(pt).scratch), pt.pg.core.is_boundary, _keq(pt.ts, eq), parent(_mood_candidate(pt.ts.stages, i)), N, _num_local(pt.ts),
             _block_offset(pt.ts), cross))
    end
    return _count_inadmissible_flags(ex, parts, eq, i, N)
end
# Whether the flags of the count include the cross-block check (`block_admissible` over the part's blocks, all of them)
_cross_in_kernel(::_NoExchange) = Val(true)
_count_inadmissible_flags(::_NoExchange, parts, eq, i::Int, N::Int) = count(view(parent(_part_work(only(parts)).scratch), 1:N))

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
    if cached_weights
        _exact_run(pg) && _mark_exact_buffers!(main_grad, false)
        prepare_geometry!(main_grad, pg)
    end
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
    return SVector{L, typeof(m)}(ntuple(@inline(l -> l == s ? m : zero(m)), Val(L)))
end
# (in the kernels the species and the mass of a block come from the faces' table, `_mass_table`)
@inline _wsp(w::WallFaces, eq::BlockOf) = (@inbounds w.mtab[eq.b])[2]
@inline _scale(w, eq::BlockOf, U, s) = (@inbounds s[_wsp(w, eq)]) * U
@inline _mask(w, eq::BlockOf, χ) = @inbounds χ[_wsp(w, eq)]
@inline _wmass(w::WallFaces, eq::BlockOf, x) = _tab_mass((@inbounds w.mtab[eq.b])[1], x)
# The block `b` of `eq` with its row of the stepper's table of transport speeds (`nothing`: none)
@inline _blockof(eq, ::Nothing, b::Int) = BlockOf(eq, b)
@inline _blockof(eq, table, b::Int) = BlockOf(eq, b, (@inbounds table[b]))
# (a block: its residual into the launch slot's array, gathered per species after the launch, the flux pass's first and the
# wall pairs' added; what the particle sends is the same for every block and stored by one of them)
@inline _wall_resid_zero(w::WallFaces, eq::BlockOf) = zero(eltype(w.slot))
@inline _wall_store!(b::_BandFaces, eq::BlockOf, i, r) = (@inbounds b.w.slot[i] = r; nothing)
@inline function _wall_pair_store!(w::WallFaces, eq::BlockOf, p, r, out)
    @inbounds w.slot[p] += r
    eq.b == w.first && (@inbounds w.out[p] = out)
    return nothing
end

function patch_load(eq, pg::ParticleGrid, patch::PatchLoad, bs::BlockState; timestepper::Union{Nothing, BlockTimeStepper} = nothing)
    bs.N[] == pg.meta.N && length(bs.data) >= bs.nb * pg.meta.N ||
        throw(ArgumentError("patch_load: block state and grid particle counts differ"))
    bs.blocks == 1:num_blocks(eq) && bs.nb == num_blocks(eq) ||
        throw(ArgumentError("patch_load: supply all blocks, or call patch_load with BlockDevices"))
    load = _patch_quadrature(pg, patch)
    scratch = _patch_scratch(eq, pg)
    keq = if timestepper === nothing
        pg.rhos.fixed && throw(ArgumentError("patch_load: pass the block timestepper to reuse its kernel tables on a reserved grid"))
        kernel_tables(typeof(parent(bs.data)).name.wrapper, eq)
    else
        (timestepper.pde === eq || timestepper.pde == eq) && timestepper.blocks == bs.blocks ||
            throw(ArgumentError("patch_load: use the timestepper for the equation and block state"))
        timestepper.kernel_pde
    end
    return _compact_load(eq, pg, load, patch.tag, scratch) do out, ids, n
        foreach_particle(_load_block_stress!, _launch_backend(pg), n, (out, ids, bs.data, keq, bs.N[], bs.nb, 0))
    end
end
