# =========================================================================
# BLOCK TEST HELPERS: grids, the drivers of both pipelines and the test equations, sources, wall operators and
# backends of the block tests (unit_block.jl), shared with the checkpoint and wall-face tests (unit_checkpoint.jl,
# unit_wallfaces.jl). Each of these files includes it, once per process.
# =========================================================================

"Periodic (or tagged) 1-D particle grid on [-1, 1] with `W` components per particle."
function block_pg_1d(N::Int, W::Int; T = Float64, bc = nothing, range = 2.5, jitter = 0)
    dx   = T(2) / N
    geom = bc === nothing ? get_rectangular_domain(T, (-1.0,), (1.0,); is_periodic = true) :
                            get_rectangular_domain(T, (-1.0,), (1.0,); bc_map = bc)
    wf   = ExponentialWeightFunction(one(T), T(range) * dx)
    jitter == 0 && return ParticleGrid(geom, (dx,), wf, W)
    return ParticleGrid(geom, (dx,), wf, W; randomness = (T(jitter),), rng = Random.MersenneTwister(7))   # (the same cloud for every W)
end

"Periodic 2-D particle grid on [0, 1]² with `W` components per particle."
function block_pg_2d(N::Int, W::Int; T = Float64, range = 2.5)
    dx   = one(T) / N
    geom = get_rectangular_domain(T, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    return ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(one(T), T(range) * dx), W)
end

"Advances both pipelines to `tend` with the step `dt` (the last step is shortened)."
function advance!(step!, tend, dt)
    t = 0.0
    while t < tend - 1e-12
        d = min(dt, tend - t)
        step!(t, d)
        t += d
    end
    return t
end

"Largest difference between the block state and the full state vector (component `(b − 1) W + k` of particle `i`)."
function block_vs_full(bs::BlockState{W}, full) where {W}
    dev = 0.0
    for b in 1:bs.nb
        blk = block_view(bs, b)
        for i in eachindex(blk), k in 1:W
            dev = max(dev, abs(blk[i][k] - full[i][(b - 1) * W + k]))
        end
    end
    return dev
end

# A boundary condition with the six-argument signature of earlier versions: the dispatcher must still call it
struct OldStyleBC <: AbstractBoundaryCondition
    value::Float64
end
function (bc::OldStyleBC)(pg::ParticleGrid, rhos_buffer, tag::Int, ts, eq, t)
    for i in 1:pg.meta.N
        (pg.core.is_boundary[i] && pg.core.tags[i] == tag) && (rhos_buffer[i] = State{1, Float64}(bc.value))
    end
    return nothing
end

# A source that needs the reduction over the blocks: relaxation of every component towards the particle's mean over
# all nb · W components, S_k = (m − f_k) / τ, which conserves the mean (so the implicit stage has the closed form
# f_k = (f̃_k + λ m̃) / (1 + λ), λ = Δt a_ii / τ, exactly like the BGK collision). The block form and the standard form
# sum the components in the same order, so the two pipelines are compared bit for bit.
struct MeanRelaxation{T} <: AbstractImplicitBlockSource; tau::T; end
struct ExplicitMeanRelaxation{T} <: AbstractExplicitBlockSource; tau::T; end
const _MeanRelax = Union{MeanRelaxation, ExplicitMeanRelaxation}
HyperCloudCore.reduction_type(::_MeanRelax) = Float64
@inline function HyperCloudCore.block_reduce(st::_MeanRelax, p, Y, N, nb, pg, t, dt_coeff)
    s, n = 0.0, 0
    @inbounds for b in 1:nb
        U = Y[(b - 1) * N + p]
        for k in eachindex(U)
            s += U[k]
        end
        n += length(U)
    end
    return s / n
end
@inline HyperCloudCore.block_source(st::_MeanRelax, U, b, m, p, pg, t) = (m .- U) ./ st.tau
@inline function HyperCloudCore.block_implicit_solve(st::MeanRelaxation, U, b, m, dt_coeff, p, pg, t)
    λ = dt_coeff / st.tau
    return (U .+ λ * m) ./ (1 + λ)
end
struct MeanRelaxationFull{T} <: AbstractImplicitSourceTerm; tau::T; end
struct ExplicitMeanRelaxationFull{T} <: AbstractExplicitSourceTerm; tau::T; end
@inline function mean_full(U)
    s = 0.0
    @inbounds for k in eachindex(U)
        s += U[k]
    end
    return s / length(U)
end
@inline HyperCloudCore.evaluate_source(st::Union{MeanRelaxationFull, ExplicitMeanRelaxationFull}, U, p::Int, pg, t::Real) = (mean_full(U) .- U) ./ st.tau
@inline function HyperCloudCore.implicit_solve(st::MeanRelaxationFull, U, dt_coeff::Real, p::Int, pg, t::Real)
    λ = dt_coeff / st.tau
    return (U .+ λ * mean_full(U)) ./ (1 + λ)
end

"Both pipelines on the 8-velocity transport with the mean relaxation; returns (deviation, block state, grid)."
function relaxation_runs(sources_block, sources_full, tableau; N = 50, tend = 0.4, backend = PolyesterBackend())
    set_backend!(backend)
    try
        speeds = [(-1.5,), (-0.5,), (0.25,), (0.75,), (1.0,), (1.25,), (1.75,), (2.0,)]
        eq_f = DiscreteTransport(Val(8), speeds)
        eq_b = DiscreteTransport(Val(2), speeds)
        ic(x, k) = 1 + 0.3 * sin(π * x + 0.4k)
        pg_f = block_pg_1d(N, 8)
        for i in 1:N
            x = pg_f.core.positions[i][1]
            pg_f.rhos[i] = State{8, Float64}(ntuple(k -> ic(x, k), 8))
        end
        pg_b = block_pg_1d(N, 2)
        bs   = BlockState(eq_b, pg_b)
        set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg_b)
        interp_f = MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux())
        interp_b = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
        ts_f = GeneralRKTimeStepper(eq_f, interp_f, MOOD(NoMOOD()), sources_full, tableau)
        ts_b = BlockTimeStepper(eq_b, interp_b, sources_block, tableau)
        dt = 0.3 * (2 / N) / 2.0
        advance!((t, d) -> (ts_f(eq_f, pg_f, t, d); ts_b(eq_b, pg_b, bs, t, d)), tend, dt)
        return block_vs_full(bs, view(pg_f.rhos, 1:N)), bs, pg_b
    finally
        set_backend!(PolyesterBackend())
    end
end



# The discrete transport with its speeds declared (`transport_speeds`; per block `block_transport_speeds`): the numerical
# fluxes dissipate every component with its own speed (`DiscreteTransport` bounds them all by the largest), and the block
# stepper tabulates the speeds of every block for its flux pass (the other passes compute them)
struct SpeedTransport{D, W, T, EQ <: DiscreteTransport{D, W, T}} <: HyperbolicPDE{D, W, T}
    eq::EQ
end
SpeedTransport(eq::DiscreteTransport{D, W, T}) where {D, W, T} = SpeedTransport{D, W, T, typeof(eq)}(eq)
HyperCloudCore.num_blocks(g::SpeedTransport) = HyperCloudCore.num_blocks(g.eq)
@inline HyperCloudCore.block_transport_speeds(g::SpeedTransport{D, W, T}, d::Int, b::Int) where {D, W, T} =
    State{W, T}(ntuple(k -> (@inbounds g.eq.speeds[(b - 1) * W + k][d]), Val(W)))
@inline HyperCloudCore.block_flux(g::SpeedTransport, U::State, b::Int) = HyperCloudCore.block_flux(g.eq, U, b)
@inline HyperCloudCore.block_max_eigenvalue(g::SpeedTransport, U::State, d::Int, b::Int) = HyperCloudCore.block_max_eigenvalue(g.eq, U, d, b)
# one block: the standard form
const SpeedTransport1{D, W, T} = SpeedTransport{D, W, T, <:DiscreteTransport{D, W, T, 1}}
@inline HyperCloudCore.transport_speeds(g::SpeedTransport1, d::Int) = HyperCloudCore.block_transport_speeds(g, d, 1)
@inline flux(g::SpeedTransport1, U::State) = flux(g.eq, U)
@inline max_eigenvalue(g::SpeedTransport1, U::State, d::Int) = max_eigenvalue(g.eq, U, d)
@inline fluid_velocity(g::SpeedTransport1, U::State) = fluid_velocity(g.eq, U)

# A block equation with a cross-block admissibility: the mean over all components must stay above 1.5 (and the standard
# form of it), for the PAD of MOOD on blocks
struct GuardedTransport{D, W, T, EQ <: DiscreteTransport{D, W, T}} <: HyperbolicPDE{D, W, T}
    eq::EQ
end
GuardedTransport(eq::DiscreteTransport{D, W, T}) where {D, W, T} = GuardedTransport{D, W, T, typeof(eq)}(eq)
HyperCloudCore.num_blocks(g::GuardedTransport) = HyperCloudCore.num_blocks(g.eq)
@inline HyperCloudCore.block_flux(g::GuardedTransport, U::State, b::Int) = HyperCloudCore.block_flux(g.eq, U, b)
@inline HyperCloudCore.block_max_eigenvalue(g::GuardedTransport, U::State, d::Int, b::Int) = HyperCloudCore.block_max_eigenvalue(g.eq, U, d, b)
@inline flux(g::GuardedTransport, U::State) = flux(g.eq, U)
@inline max_eigenvalue(g::GuardedTransport, U::State, d::Int) = max_eigenvalue(g.eq, U, d)
@inline function HyperCloudCore.block_admissible(g::GuardedTransport{D, W, T}, Y, N::Int, nb::Int, p::Int) where {D, W, T}
    s = zero(T)
    @inbounds for b in 1:nb
        s += sum(Y[(b - 1) * N + p])
    end
    return s / (nb * W) > T(1.5)
end
@inline HyperCloudCore.is_admissible(g::GuardedTransport{D, W, T}, U::State{W, T}) where {D, W, T} = all(isfinite, U) && sum(U) / W > T(1.5)
# (the mean is over the whole state: on blocks a block alone is only checked for finiteness, the mean is the cross-block
# check above; the default `block_is_admissible` would apply `is_admissible` to the block's two components)
@inline HyperCloudCore.block_is_admissible(g::GuardedTransport, U::State, b::Int) = all(isfinite, U)

"Both pipelines on the 8-velocity transport with a box per component (a discontinuity), MUSCL3 without a limiter, with MOOD."
function mood_runs(eq_f, eq_b, mood, tableau; sources_b = (), sources_f = (), N = 80, tend = 0.3, order = 3, jitter = 0)
    box(x, k) = 1 + (abs(x) < 0.3 ? 1.0 : 0.0) * (1 + 0.1k)
    pg_f = block_pg_1d(N, 8; jitter)
    for i in 1:N
        x = pg_f.core.positions[i][1]
        pg_f.rhos[i] = State{8, Float64}(ntuple(k -> box(x, k), 8))
    end
    pg_b = block_pg_1d(N, 2; jitter)
    bs   = BlockState(eq_b, pg_b)
    set_block_states!((x, b) -> State{2, Float64}(box(x[1], 2b - 1), box(x[1], 2b)), bs, pg_b)
    interp_f = MUSCL(Float64, 1, 8, order, NoLimiter(), RusanovFlux())
    interp_b = MUSCL(Float64, 1, 2, order, NoLimiter(), RusanovFlux())
    ts_f = GeneralRKTimeStepper(eq_f, interp_f, mood, sources_f, tableau)
    ts_b = BlockTimeStepper(eq_b, interp_b, mood, sources_b, tableau)
    dt = 0.3 * (2 / N) / 2.0
    advance!((t, d) -> (ts_f(eq_f, pg_f, t, d); ts_b(eq_b, pg_b, bs, t, d)), tend, dt)
    return block_vs_full(bs, view(pg_f.rhos, 1:N)), ts_f, ts_b, bs, pg_f, pg_b
end
block_max(bs) = maximum(maximum(block_view(bs, b)[i]) for b in 1:bs.nb, i in 1:bs.N[])



# The test transport on moving grids and at kinetic-like walls: its fluid velocity is the density-weighted mean of the
# component velocities (the Lagrangian movers), and `ReflectOp` reflects every velocity into its mirror partner
# (the speeds come in ± pairs, k ↔ L + 1 − k): a permutation of the full state, a read from another block in the pipeline.
@inline function HyperCloudCore.block_fluid_velocity(eq::DiscreteTransport{D, W, T}, Y, N::Int, nb::Int, p::Int) where {D, W, T}
    s = zero(Space{D, T})
    n = zero(T)
    @inbounds for b in 1:nb
        U = Y[(b - 1) * N + p]
        for j in 1:W
            s += U[j] * eq.speeds[(b - 1) * W + j]
            n += U[j]
        end
    end
    return n > zero(T) ? s / n : zero(Space{D, T})
end
@inline function fluid_velocity(eq::DiscreteTransport{D, W, T, 1}, U::State{W, T}) where {D, W, T}
    s = zero(Space{D, T})
    @inbounds for k in 1:W
        s += U[k] * eq.speeds[k]
    end
    n = sum(U)
    return n > zero(T) ? s / n : zero(Space{D, T})
end
struct ReflectOp end
@inline (::ReflectOp)(eq::DiscreteTransport{1, M, T, 1, L}, U::State{M, T}, wall) where {M, T, L} = State{M, T}(ntuple(k -> U[L + 1 - k], Val(M)))
HyperCloudCore.wall_reduction_type(::ReflectOp, ::DiscreteTransport) = Float64
@inline function HyperCloudCore.block_wall_reduce(::ReflectOp, eq::DiscreteTransport, Y, N, nb, g, wall)
    s = 0.0
    @inbounds for b in 1:nb
        s += sum(Y[(b - 1) * N + g])
    end
    return s                                                       # (the total: unused by the reflection, the pass is exercised)
end
@inline function HyperCloudCore.block_wall_apply(::ReflectOp, eq::DiscreteTransport{1, W, T, NB, L}, U::State{W, T}, b::Int, prm, wall, Y, N, nb, g) where {W, T, NB, L}
    return State{W, T}(ntuple(Val(W)) do j
        kp = L + 1 - ((b - 1) * W + j)
        @inbounds Y[((kp - 1) ÷ W) * N + g][(kp - 1) % W + 1]
    end)
end


# The additive forms of the test equations' reductions, for a state split over devices (`BlockDevices`): the fluid velocity
# of the transport (density and momentum), the guarded equation's mean (the sum of the components), the reflecting wall's
# total; `PartialMean` is the mean relaxation in the additive form (sum and count)
HyperCloudCore.fluid_velocity_partial_type(::DiscreteTransport{D, W, T}) where {D, W, T} = SVector{D + 1, T}
@inline function HyperCloudCore.block_fluid_velocity_partial(eq::DiscreteTransport{D, W, T}, Y, N::Int, nb::Int, blocks::UnitRange, p::Int) where {D, W, T}
    s = zero(Space{D, T})
    n = zero(T)
    @inbounds for b in blocks
        U = Y[(b - 1) * N + p]
        for j in 1:W
            s += U[j] * eq.speeds[(b - 1) * W + j]
            n += U[j]
        end
    end
    return SVector{D + 1, T}(n, s...)
end
@inline function HyperCloudCore.finalize_fluid_velocity(eq::DiscreteTransport{D, W, T}, partial::SVector) where {D, W, T}
    n = partial[1]
    s = Space{D, T}(ntuple(d -> partial[d + 1], Val(D)))
    return n > zero(T) ? s / n : zero(Space{D, T})
end
HyperCloudCore.admissible_partial_type(::GuardedTransport{D, W, T}) where {D, W, T} = T
@inline function HyperCloudCore.block_admissible_partial(g::GuardedTransport{D, W, T}, Y, N::Int, nb::Int, blocks::UnitRange, p::Int) where {D, W, T}
    s = zero(T)
    @inbounds for b in blocks
        s += sum(Y[(b - 1) * N + p])
    end
    return s
end
@inline HyperCloudCore.finalize_admissible(g::GuardedTransport{D, W, T}, s) where {D, W, T} = s / (HyperCloudCore.num_blocks(g) * W) > T(1.5)
# a guarded equation without the additive form of its admissibility: refused on a split state
struct GuardedNoPartial{D, W, T, EQ <: DiscreteTransport{D, W, T}} <: HyperbolicPDE{D, W, T}
    eq::EQ
end
GuardedNoPartial(eq::DiscreteTransport{D, W, T}) where {D, W, T} = GuardedNoPartial{D, W, T, typeof(eq)}(eq)
HyperCloudCore.num_blocks(g::GuardedNoPartial) = HyperCloudCore.num_blocks(g.eq)
@inline HyperCloudCore.block_flux(g::GuardedNoPartial, U::State, b::Int) = HyperCloudCore.block_flux(g.eq, U, b)
@inline HyperCloudCore.block_max_eigenvalue(g::GuardedNoPartial, U::State, d::Int, b::Int) = HyperCloudCore.block_max_eigenvalue(g.eq, U, d, b)
@inline HyperCloudCore.block_admissible(g::GuardedNoPartial, Y, N::Int, nb::Int, p::Int) = true

# The mean relaxation in the additive form: the sum and the count of the components of a block range (adds up over ranges)
struct PartialMean <: AbstractImplicitBlockSource; tau::Float64; end
HyperCloudCore.reduction_type(::PartialMean) = Float64
HyperCloudCore.reduction_partial_type(::PartialMean) = SVector{2, Float64}
@inline function HyperCloudCore.block_partial(::PartialMean, p, Y, N, nb, blocks::UnitRange, pg, t)
    s, n = 0.0, 0.0
    @inbounds for b in blocks
        U = Y[(b - 1) * N + p]
        for k in eachindex(U)
            s += U[k]
        end
        n += length(U)
    end
    return SVector(s, n)
end
@inline HyperCloudCore.finalize_reduction(::PartialMean, p, partial, pg, t, dt_coeff) = partial[1] / partial[2]
@inline HyperCloudCore.block_source(st::PartialMean, U, b, m, p, pg, t) = (m .- U) ./ st.tau
@inline HyperCloudCore.block_implicit_solve(st::PartialMean, U, b, m, dt_coeff, p, pg, t) = (U .+ (dt_coeff / st.tau) * m) ./ (1 + dt_coeff / st.tau)

# Wall operators that take the state at the wall point (`uses_wall_state`): `WallProbe` returns it as the ghost state (the
# test of the second evaluation), `WallSumOp` reduces the wall-point states of all blocks to their sum and keeps the mirrored
# value (the two-pass form of the block pipeline with the second scratch)
struct WallProbe end
HyperCloudCore.uses_wall_state(::WallProbe) = true
@inline (::WallProbe)(eq, U::State, wall, Uw::State) = Uw
struct WallSumOp end
HyperCloudCore.uses_wall_state(::WallSumOp) = true
HyperCloudCore.wall_reduction_type(::WallSumOp, ::DiscreteTransport) = Float64
@inline function HyperCloudCore.block_wall_reduce(::WallSumOp, eq::DiscreteTransport, Y, N, nb, g, wall, Yw)
    s = 0.0
    @inbounds for b in 1:nb
        s += sum(Yw[(b - 1) * N + g])
    end
    return s
end
@inline HyperCloudCore.block_wall_apply(::WallSumOp, eq::DiscreteTransport, U::State, b::Int, prm, wall, Y, N, nb, g) = U

# A backend that counts the kernel launches (runs them on the Polyester backend)
struct CountingBackend <: HyperCloudCore.ExecutionBackend end
const LAUNCHES = Ref(0)
HyperCloudCore.foreach_particle(body, ::CountingBackend, N::Int, args::Tuple) = (LAUNCHES[] += 1; foreach_particle(body, PolyesterBackend(), N, args))
