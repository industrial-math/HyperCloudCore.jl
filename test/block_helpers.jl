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

# A source that needs the reduction over the blocks: relaxation of every component towards the particle's mean over
# all nb · W components, S_k = (m − f_k) / τ, which conserves the mean (so the implicit stage has the closed form
# f_k = (f̃_k + λ m̃) / (1 + λ), λ = Δt a_ii / τ, exactly like the BGK collision). Its own per-block contribution (the
# sum and the count of the block's components; the equation's moments are not the mean): the block form sums the
# components per block, the standard form all at once, so the two pipelines agree to round-off.
struct MeanRelaxation{T} <: AbstractImplicitBlockSource; tau::T; end
struct ExplicitMeanRelaxation{T} <: AbstractExplicitBlockSource; tau::T; end
const _MeanRelax = Union{MeanRelaxation, ExplicitMeanRelaxation}
HyperCloudCore.reduction_type(::_MeanRelax) = Float64
@inline function HyperCloudCore.block_partial(::_MeanRelax, eq, U::State, b::Int)
    s = 0.0
    @inbounds for k in eachindex(U)
        s += U[k]
    end
    return SVector(s, Float64(length(U)))
end
@inline HyperCloudCore.finalize_reduction(::_MeanRelax, m, dt_coeff, p, pg, t) = m[1] / m[2]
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
@inline HyperCloudCore.block_max_eigenvalue(g::SpeedTransport, U::State, d::Int, b::Int, shift::Real) = HyperCloudCore.block_max_eigenvalue(g.eq, U, d, b, shift)
# one block: the standard form
const SpeedTransport1{D, W, T} = SpeedTransport{D, W, T, <:DiscreteTransport{D, W, T, 1}}
@inline HyperCloudCore.transport_speeds(g::SpeedTransport1, d::Int) = HyperCloudCore.block_transport_speeds(g, d, 1)
@inline flux(g::SpeedTransport1, U::State) = flux(g.eq, U)
@inline fluid_velocity(g::SpeedTransport1, U::State) = fluid_velocity(g.eq, U)

# The discrete transport whose kernels read the speeds from an array (`KernelTables`, the way a velocity grid reaches the
# kernels of a GPU without a run-time index into the equation's static vectors): `table` is `nothing` on the host, the
# stepper's form holds the speeds (times `scale`, so that a test can tell which form a kernel saw) on its storage
struct TabledTransport{D, W, T, EQ <: DiscreteTransport{D, W, T}, S} <: HyperbolicPDE{D, W, T}
    eq::EQ
    table::S
    scale::T
end
TabledTransport(eq::DiscreteTransport{D, W, T}; scale = one(T)) where {D, W, T} = TabledTransport{D, W, T, typeof(eq), Nothing}(eq, nothing, T(scale))
_with_table(g::TabledTransport{D, W, T, EQ}, t) where {D, W, T, EQ} = TabledTransport{D, W, T, EQ, typeof(t)}(g.eq, t, g.scale)
HyperCloudCore.Adapt.adapt_structure(::KernelTables{AT}, g::TabledTransport) where {AT} =
    _with_table(g, HyperCloudCore.Adapt.adapt(AT, g.scale .* collect(g.eq.speeds)))
HyperCloudCore.Adapt.adapt_structure(to, g::TabledTransport) = _with_table(g, HyperCloudCore.Adapt.adapt(to, g.table))
@inline _tspeed(g::TabledTransport{D, W, T, EQ, Nothing}, k::Int) where {D, W, T, EQ <: DiscreteTransport{D, W, T}} = @inbounds g.eq.speeds[k]
@inline _tspeed(g::TabledTransport, k::Int) = @inbounds g.table[k]
HyperCloudCore.num_blocks(g::TabledTransport) = HyperCloudCore.num_blocks(g.eq)
@inline HyperCloudCore.block_flux(g::TabledTransport{D, W, T}, U::State{W, T}, b::Int) where {D, W, T} =
    Flux{D, W, T}(ntuple(d -> State{W, T}(ntuple(k -> _tspeed(g, (b - 1) * W + k)[d] * U[k], Val(W))), Val(D)))
# (the bound of `DiscreteTransport`, the largest |v_k,d − shift| over all velocities, from the table)
@inline function HyperCloudCore.block_max_eigenvalue(g::TabledTransport{D, W, T, EQ}, U::State, d::Int, b::Int, shift::Real) where {D, W, T, EQ}
    m = zero(T)
    for k in 1:(HyperCloudCore.num_blocks(g) * W)
        m = max(m, abs(_tspeed(g, k)[d] - T(shift)))
    end
    return m
end
# A source term that holds the equation (its kernel form holds the equation's)
struct HeldRelaxation{E} <: AbstractImplicitBlockSource
    eq::E
end
HyperCloudCore.reduction_type(::HeldRelaxation) = Float64
HyperCloudCore.Adapt.adapt_structure(to, st::HeldRelaxation) = HeldRelaxation(HyperCloudCore.Adapt.adapt(to, st.eq))

# A block equation with a cross-block admissibility: the mean over all components must stay above 1.5 (and the standard
# form of it), for the PAD of MOOD on blocks
struct GuardedTransport{D, W, T, EQ <: DiscreteTransport{D, W, T}} <: HyperbolicPDE{D, W, T}
    eq::EQ
end
GuardedTransport(eq::DiscreteTransport{D, W, T}) where {D, W, T} = GuardedTransport{D, W, T, typeof(eq)}(eq)
HyperCloudCore.num_blocks(g::GuardedTransport) = HyperCloudCore.num_blocks(g.eq)
@inline HyperCloudCore.block_flux(g::GuardedTransport, U::State, b::Int) = HyperCloudCore.block_flux(g.eq, U, b)
@inline HyperCloudCore.block_max_eigenvalue(g::GuardedTransport, U::State, d::Int, b::Int, shift::Real) = HyperCloudCore.block_max_eigenvalue(g.eq, U, d, b, shift)
@inline flux(g::GuardedTransport, U::State) = flux(g.eq, U)
@inline max_eigenvalue(g::GuardedTransport, U::State, d::Int, shift::Real) = max_eigenvalue(g.eq, U, d, shift)
# (the cross-block check from the moments of the transport, whose first is the sum of the components)
@inline HyperCloudCore.block_moments(g::GuardedTransport, U::State, b::Int) = HyperCloudCore.block_moments(g.eq, U, b)
@inline HyperCloudCore.finalize_admissible(g::GuardedTransport{D, W, T}, m::SVector) where {D, W, T} = m[1] / (HyperCloudCore.num_blocks(g) * W) > T(1.5)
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



# The test transport on moving grids and at kinetic-like walls: its moments are the density and the momentum of the
# components (per block, `block_moments`), its fluid velocity the density-weighted mean of the component velocities (the
# Lagrangian movers), and `ReflectOp` reflects every velocity into its mirror partner (the speeds come in ± pairs,
# k ↔ L + 1 − k): a permutation of the full state, a read from another block in the pipeline.
@inline function HyperCloudCore.block_moments(eq::DiscreteTransport{D, W, T}, U::State{W, T}, b::Int) where {D, W, T}
    s = zero(Space{D, T})
    n = zero(T)
    @inbounds for j in 1:W
        s += U[j] * eq.speeds[(b - 1) * W + j]
        n += U[j]
    end
    return SVector{D + 1, T}(n, s...)
end
@inline function HyperCloudCore.finalize_fluid_velocity(eq::DiscreteTransport{D, W, T}, m::SVector) where {D, W, T}
    n = m[1]
    s = Space{D, T}(ntuple(d -> m[d + 1], Val(D)))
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
# Both paths use the reduction result. The full-row path also reads the opposite block.
struct WallSumApply{ReadsBlocks} end
const WallSumLocal = WallSumApply{false}
HyperCloudCore.uses_wall_state(::WallSumApply) = true
HyperCloudCore.wall_reduction_type(::WallSumApply, ::DiscreteTransport) = Float64
@inline HyperCloudCore.block_wall_reduce(::WallSumApply, eq::DiscreteTransport, Y, N, nb, g, wall, Yw) =
    HyperCloudCore.block_wall_reduce(WallSumOp(), eq, Y, N, nb, g, wall, Yw)
@inline HyperCloudCore.block_wall_apply(::WallSumLocal, eq::DiscreteTransport, U::State, b, prm, wall, ::Nothing, N, nb, g) =
    U * 0.9 .+ prm * 0.01
@inline HyperCloudCore.block_wall_apply(::WallSumApply{true}, eq::DiscreteTransport, U::State, b, prm, wall, Y, N, nb, g) =
    (U + Y[(nb - b) * N + g]) * 0.45 .+ prm * 0.01
HyperCloudCore.wall_apply_reads_blocks(::WallSumLocal, eq) = false
# An operator that reaches its kernels only in its kernel form (`kernel_tables`): `WallSumHost` has the host-side hooks only
# (a kernel that got it failed with a MethodError), its form is `WallSumOp`; `WallProbeHost` the same for the standard
# ghost fit; `BadFormOp`'s form disagrees with it on `uses_wall_state`
struct WallSumHost end
HyperCloudCore.uses_wall_state(::WallSumHost) = true
HyperCloudCore.wall_reduction_type(::WallSumHost, ::DiscreteTransport) = Float64
HyperCloudCore.Adapt.adapt_structure(::KernelTables, ::WallSumHost) = WallSumOp()
struct WallProbeHost end
HyperCloudCore.uses_wall_state(::WallProbeHost) = true
HyperCloudCore.Adapt.adapt_structure(::KernelTables, ::WallProbeHost) = WallProbe()
struct BadFormOp end
HyperCloudCore.Adapt.adapt_structure(::KernelTables, ::BadFormOp) = WallProbe()

# A backend that counts the kernel launches (runs them on the Polyester backend)
# A backend that records the kernel instances of a computation for the host-side check of the kernel rules
# (`HyperCloudCore.kernel_ir_findings`)
struct RecordingBackend <: HyperCloudCore.ExecutionBackend
    launches::Vector{Any}
end
HyperCloudCore.foreach_particle(body::F, b::RecordingBackend, N::Int, args::Tuple) where {F} =
    (HyperCloudCore.record_launch!(b.launches, body, args); foreach_particle(body, PolyesterBackend(), N, args))
struct CountingBackend <: HyperCloudCore.ExecutionBackend end
const LAUNCHES = Ref(0)
const GHOST_GEOMETRY_LAUNCHES = Ref(0)
function HyperCloudCore.foreach_particle(body, ::CountingBackend, N::Int, args::Tuple)
    LAUNCHES[] += 1
    body === HyperCloudCore._ghost_geometry_body! && (GHOST_GEOMETRY_LAUNCHES[] += 1)
    return foreach_particle(body, PolyesterBackend(), N, args)
end
