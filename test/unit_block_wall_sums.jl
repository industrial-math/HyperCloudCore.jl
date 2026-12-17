# =========================================================================
# WALLS ON A SPLIT STATE FROM THE SUMS OVER THE BLOCKS (`wall_partial_type`, `block_wall_partial`,
# `block_wall_finalize`; BlockDevices.jl `_parts_reduce_sums!`): the plumbing with an operator whose contributions are
# integers (every association of the sum gives the same bits), and diffuse walls of a discrete-velocity gas against the
# whole state, to round-off
# =========================================================================

@isdefined(block_pg_1d) || include("block_helpers.jl")

const _WS = HyperCloudCore
const _WallBCs = Dict{Int, AbstractBoundaryCondition}

# An operator with integer contributions (exact sums in Float64) that see the state, the wall-point state (`WS`), the
# global block index and the wall point. `MODE` is the path it asks for on a split state: `:sums`, `:rows` (no
# `wall_partial_type`) or `:reads` (with one, but its application declares that it reads the rows).
struct TallyWall{MODE, WS} end
_WS.uses_wall_state(::TallyWall{MODE, WS}) where {MODE, WS} = WS
_WS.wall_reduction_type(::TallyWall, ::DiscreteTransport) = Float64
_WS.wall_apply_reads_blocks(::TallyWall{MODE}, eq) where {MODE} = MODE === :reads
_WS.wall_partial_type(::TallyWall{MODE}, eq) where {MODE} = MODE === :rows ? nothing : SVector{2, Float64}
@inline _tally(U, b, wall) = SVector(b * round(1024 * sum(U)), round(1024 * U[1]) * round(64 * wall.position[1]) + b * wall.normal[1])
@inline _tally(U, b, wall, Uw) = _tally(U, b, wall) + SVector(0.0, b * round(1024 * sum(Uw)))
@inline _WS.block_wall_partial(::TallyWall, eq::DiscreteTransport, U::State, b::Int, wall) = _tally(U, b, wall)
@inline _WS.block_wall_partial(::TallyWall, eq::DiscreteTransport, U::State, b::Int, wall, Uw::State) = _tally(U, b, wall, Uw)
@inline _WS.block_wall_finalize(::TallyWall, eq::DiscreteTransport, s::SVector, wall) = (s[1] + wall.normal[1] * s[2]) / 2^20
@inline function _WS.block_wall_reduce(op::TallyWall, eq::DiscreteTransport, Y, N, nb, g, wall, Yw...)
    s = zero(SVector{2, Float64})
    for b in 1:nb
        s += _tally(Y[(b - 1) * N + g], b, wall, map(y -> y[(b - 1) * N + g], Yw)...)
    end
    return _WS.block_wall_finalize(op, eq, s, wall)
end
@inline _WS.block_wall_apply(::TallyWall, eq::DiscreteTransport, U::State, b, prm, wall, Y, N, nb, g) = U * 0.9 .+ b * prm * 0.01

# A fully diffuse wall for `S` species, each with an equal share of the blocks and the mass `4^(s - 1)`: the ghost keeps
# the velocities that arrive at the wall and gets, for those that leave it, the wall Maxwellian with the density that
# returns the incident flux. `theta` is the wall temperature (NaN: that of the gas at the wall point, all species),
# `velocity` slides the wall.
struct DiffuseTestWall{S, D, T}
    theta::T
    velocity::Space{D, T}
end
DiffuseTestWall{S}(theta::T, velocity::NTuple{D, Real}) where {S, D, T} = DiffuseTestWall{S, D, T}(theta, Space{D, T}(velocity))
_WS.uses_wall_state(::DiffuseTestWall) = true
_WS.wall_apply_reads_blocks(::DiffuseTestWall, eq) = false
_WS.wall_reduction_type(::DiffuseTestWall{S, D, T}, ::TabledTransport) where {S, D, T} = Tuple{T, SVector{S, T}, SVector{S, T}}
_WS.wall_partial_type(::DiffuseTestWall{S, D, T}, ::TabledTransport) where {S, D, T} = SVector{S * (D + 3), T}
@inline _species(::DiffuseTestWall{S}, ::TabledTransport{D, W, T, <:DiscreteTransport{D, W, T, NB}}, b::Int) where {S, D, W, T, NB} = (b - 1) ÷ (NB ÷ S) + 1
@inline _mass(::Type{T}, s::Int) where {T} = T(1 << (2 * (s - 1)))
@inline _maxwellian(m, θ, c², shift) = exp(-m * (c² - shift) / (2θ))
# (per species: the incident flux, the density, the momentum, twice the energy; the last three only for the gas temperature)
@inline function _species_entry(op::DiffuseTestWall{S, D, T}, f, v, wall, gas_temperature = isnan(op.theta)) where {S, D, T}
    c = sum((v - wall.velocity - op.velocity) .* wall.normal)
    flux = c > zero(T) ? c * f : zero(T)
    return gas_temperature ? SVector{D + 3, T}(flux, f, (f * v)..., f * sum(abs2, v)) : SVector{D + 3, T}(flux, ntuple(@inline(_ -> zero(T)), Val(D + 2))...)
end
@inline function _WS.block_wall_partial(op::DiffuseTestWall{S, D, T}, eq::TabledTransport{D, W, T}, U::State, b::Int, wall, Uw::State) where {S, D, W, T}
    off = (b - 1) * W
    # Choose the moment set once per block so each velocity contribution can inline it.
    m = if isnan(op.theta)
        sum(ntuple(@inline(j -> _species_entry(op, Uw[j], _tspeed(eq, off + j), wall, true)), Val(W)))
    else
        sum(ntuple(@inline(j -> _species_entry(op, Uw[j], _tspeed(eq, off + j), wall, false)), Val(W)))
    end
    s = _species(op, eq, b)
    return SVector{S * (D + 3), T}(ntuple(@inline(i -> (i - 1) ÷ (D + 3) + 1 == s ? m[(i - 1) % (D + 3) + 1] : zero(T)), Val(S * (D + 3))))
end
@inline function _wall_temperature(op::DiffuseTestWall{S, D, T}, q) where {S, D, T}
    isnan(op.theta) || return op.theta
    n = sum(ntuple(@inline(s -> q(s, 2)), Val(S)))
    ρ = sum(ntuple(@inline(s -> _mass(T, s) * q(s, 2)), Val(S)))
    u = Space{D, T}(ntuple(@inline(d -> sum(ntuple(@inline(s -> _mass(T, s) * q(s, 2 + d)), Val(S))) / ρ), Val(D)))
    e = sum(ntuple(@inline(s -> _mass(T, s) * q(s, D + 3)), Val(S)))
    return (e - ρ * sum(abs2, u)) / (D * n)
end
@inline function _wall_params(op::DiffuseTestWall{S, D, T}, eq::TabledTransport{D, W, T, <:DiscreteTransport{D, W, T, NB, L}}, q, wall) where {S, D, W, T, NB, L}
    θ = _wall_temperature(op, q)
    # Scale each outgoing Maxwellian by its largest value. A cold gas can otherwise produce an overflowing
    # normalization and a zero Maxwellian, even though their product is representable.
    shifts = SVector{S, T}(ntuple(Val(S)) do s
        @inline
        shift = T(Inf)
        for k in ((s - 1) * (L ÷ S) + 1):(s * (L ÷ S))
            c = _tspeed(eq, k) - wall.velocity - op.velocity
            sum(c .* wall.normal) < zero(T) && (shift = min(shift, sum(abs2, c)))
        end
        shift
    end)
    ρ = SVector{S, T}(ntuple(Val(S)) do s
        @inline
        out = zero(T)
        for k in ((s - 1) * (L ÷ S) + 1):(s * (L ÷ S))
            c = _tspeed(eq, k) - wall.velocity - op.velocity
            cn = sum(c .* wall.normal)
            cn < zero(T) && (out -= cn * _maxwellian(_mass(T, s), θ, sum(abs2, c), shifts[s]))
        end
        iszero(out) ? zero(T) : max(q(s, 1), zero(T)) / out
    end)
    return (θ, ρ, shifts)
end
@inline _WS.block_wall_finalize(op::DiffuseTestWall{S, D}, eq::TabledTransport, m::SVector, wall) where {S, D} =
    _wall_params(op, eq, @inline((s, i) -> m[(s - 1) * (D + 3) + i]), wall)
# (the whole-state form: one sum over the velocities of a species, not over the blocks, so another rounding)
@inline function _WS.block_wall_reduce(op::DiffuseTestWall{S, D, T}, eq::TabledTransport{D, W, T, <:DiscreteTransport{D, W, T, NB, L}}, Y, N, nb, g, wall, Yw) where {S, D, W, T, NB, L}
    q = function (s, i)
        @inline
        m = zero(T)
        for k in ((s - 1) * (L ÷ S) + 1):(s * (L ÷ S))
            m += _species_entry(op, Yw[((k - 1) ÷ W) * N + g][(k - 1) % W + 1], _tspeed(eq, k), wall)[i]
        end
        return m
    end
    return _wall_params(op, eq, q, wall)
end
@inline function _WS.block_wall_apply(op::DiffuseTestWall{S, D, T}, eq::TabledTransport{D, W, T}, U::State, b::Int, prm, wall, ::Nothing, N, nb, g) where {S, D, W, T}
    s = _species(op, eq, b)
    density = sum(ntuple(@inline(k -> ifelse(k == s, prm[2][k], zero(T))), Val(S)))
    shift² = sum(ntuple(@inline(k -> ifelse(k == s, prm[3][k], zero(T))), Val(S)))
    return State{W, T}(ntuple(Val(W)) do j
        @inline
        c = _tspeed(eq, (b - 1) * W + j) - wall.velocity - op.velocity
        sum(c .* wall.normal) >= zero(T) ? U[j] : density * _maxwellian(_mass(T, s), prm[1], sum(abs2, c), shift²)
    end)
end

# Serial instrumentation for a single wall pass. Every finalizer call records its wall point and ghost depth.
struct OrderedWall end
const WALL_FINALIZATIONS = Dict{Tuple{Float64, Float64}, Int}()
_WS.wall_reduction_type(::OrderedWall, eq) = SVector{2, Float64}
_WS.wall_apply_reads_blocks(::OrderedWall, eq) = false
_WS.wall_partial_type(::OrderedWall, eq) = SVector{2, Float64}
@inline function _WS.block_wall_partial(::OrderedWall, eq, U, b, wall)
    A = 2.0^54
    return SVector((A, -A, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)[b],
                   (A, 0.0, 0.0, -A, 0.0, 0.0, 1.0, 0.0, 0.0)[b])
end
function _WS.block_wall_finalize(::OrderedWall, eq, s, wall)
    key = (wall.position[1], wall.distance)
    WALL_FINALIZATIONS[key] = get(WALL_FINALIZATIONS, key, 0) + 1
    return s
end
_WS.block_wall_apply(::OrderedWall, eq, U, b, prm, wall, Y, N, nb, g) = U
struct SerialWallBackend <: _WS.ExecutionBackend end
_WS.foreach_particle(body, ::SerialWallBackend, N::Int, args::Tuple) =
    foreach(i -> body(i, _WS.kernel_view(args)...), 1:N)

# Operators that opt in without the hooks, or with a sum that a kernel cannot hold
struct HalfWall{MISSING} end
_WS.wall_reduction_type(::HalfWall, eq) = Float64
_WS.wall_apply_reads_blocks(::HalfWall, eq) = false
_WS.wall_partial_type(::HalfWall{:bits}, eq) = Vector{Float64}
_WS.wall_partial_type(::HalfWall{:non_type}, eq) = 1
struct MissingZero end
struct WrongZero end
struct MissingAdd end
struct WrongAdd end
Base.zero(::Type{WrongZero}) = 0
Base.zero(::Type{MissingAdd}) = MissingAdd()
Base.zero(::Type{WrongAdd}) = WrongAdd()
Base.:+(::WrongAdd, ::WrongAdd) = 0
_WS.wall_partial_type(::HalfWall{S}, eq) where {S} = S isa Type ? S : Float64
@inline _WS.block_wall_partial(::HalfWall{:finalize}, eq, U::State, b::Int, wall) = sum(U)
@inline _WS.block_wall_finalize(::HalfWall{:partial}, eq, s, wall) = s
@inline _WS.block_wall_reduce(::HalfWall, eq, Y, N, nb, g, wall) = 1.0
@inline _WS.block_wall_apply(::HalfWall, eq, U, b, prm, wall, Y, N, nb, g) = U

@testset "Split walls from sums over the blocks" begin
    speeds = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    ranges(nb, P) = [(div((k - 1) * nb, P) + 1):div(k * nb, P) for k in 1:P]
    maxdiff(a, b) = maximum(maximum(abs.(u - v)) for (u, v) in zip(a, b))
    # a part of `eq` over the blocks `r` (its own cloud), a split over `P` parts (with a no-op device each: concurrent
    # parts when there are threads), and `n` steps from t = 0
    function part(eq::HyperbolicPDE{D, W, T}, r, make_grid, field; activate = () -> nothing) where {D, W, T}
        pg = make_grid()
        ts = BlockTimeStepper(eq, MUSCL(T, D, W, 2, D == 1 ? MinmodLimiter(:hard) : NoLimiter(), RusanovFlux()), RK2_SSP_Tableau(T); blocks = r)
        bs = BlockState(eq, pg; blocks = r)
        set_block_states!(field, bs, pg)
        return BlockPart(pg, ts, bs; activate)
    end
    split_state(eq, P, make_grid, field; kw...) = BlockDevices(eq, [part(eq, r, make_grid, field; kw...) for r in ranges(HyperCloudCore.num_blocks(eq), P)])
    steps!(d::BlockDevices, dt, n) = (foreach(k -> d((k - 1) * dt, dt), 1:n); host_state(d))
    steps!(p::BlockPart, eq, dt, n) = (foreach(k -> p.ts(eq, p.pg, p.bs, (k - 1) * dt, dt), 1:n); checkpoint_state(p.pg, p.bs).blocks)
    function with_backend(f, backend)
        previous = HyperCloudCore.get_backend()
        set_backend!(backend)
        try
            return f()
        finally
            set_backend!(previous)
        end
    end
    backends = (PolyesterBackend(), KABackend(HyperCloudCore.KA.CPU()))
    # whether a part took the sums (no rows, no shares) for the wall pass `tag`
    has_sums(pt) = any(k -> k isa Tuple && first(k) === :sums, keys(pt.rows))
    has_rows(pt, tag) = any(g -> !isempty(g), pt.rows[tag][[1, 4]]) || haskey(pt.rows, (:share, tag))

    eq1 = DiscreteTransport(Val(2), speeds)                                        # 4 blocks
    field1(x, b) = State{2, Float64}(1 + 0.2 * x[1] + 0.1b, 1 + 0.3 * x[1] + 0.2b)
    grid1(left, right = OutflowBC()) = () -> block_pg_1d(40, 2; bc = _WallBCs(1 => left, 2 => right))

    @testset "Integer contributions: the sums, the rows and the whole state bit for bit ($(nameof(typeof(backend))), wall state $WS)" for backend in backends, WS in (true, false)
        with_backend(backend) do
            dt = 1e-3
            wall(mode) = MirrorBC(TallyWall{mode, WS}(); bounded = false)
            ref = part(eq1, 1:4, grid1(wall(:sums)), field1)
            whole = steps!(ref, eq1, dt, 2)
            @test all(U -> all(isfinite, U), whole)
            for P in 2:4
                d = split_state(eq1, P, grid1(wall(:sums)), field1)
                @test isequal(steps!(d, dt, 2), whole)
                @test all(pt -> has_sums(pt) && !has_rows(pt, 1), d.parts)
                ng = length(d.ghosts[1][1])
                @test all(pt -> length(pt.rows[(:sums, SVector{2, Float64})]) >= ng, d.parts)
                # the parameters handed over device to device instead of through the host
                d_peer = split_state(eq1, P, grid1(wall(:sums)), field1)
                @test HyperCloudCore._WALL_PARAMS_HOST[]
                HyperCloudCore._WALL_PARAMS_HOST[] = false
                try
                    @test isequal(steps!(d_peer, dt, 2), whole)
                finally
                    HyperCloudCore._WALL_PARAMS_HOST[] = true
                end
                # P = 4 parts and two ghosts: parts without a share
                P == 4 && @test any(k -> isempty(HyperCloudCore._ghost_share(ng, P, k)), 1:P)
                # another number of parts continues from the checkpoint
                restarted = split_state(eq1, 5 - P, grid1(wall(:sums)), field1)
                restore_checkpoint!(restarted, checkpoint_state(d))
                restarted(2dt, dt)
                d(2dt, dt)
                @test isequal(host_state(restarted), host_state(d))
            end
            # the operators that do not take the sums: the rows, as without the hooks
            for mode in (:rows, :reads)
                d = split_state(eq1, 3, grid1(wall(mode)), field1)
                @test isequal(steps!(d, dt, 2), whole)
                @test all(pt -> !has_sums(pt) && has_rows(pt, 1), d.parts)
            end
            # one part: the reduction over the blocks on the stepper's scratch
            d = split_state(eq1, 1, grid1(wall(:sums)), field1)
            @test isequal(steps!(d, dt, 2), whole) && isempty(only(d.parts).rows)
            # two tags in one pass, and a second operator with the same type of sum in a pass of its own
            for right in (wall(:sums), MirrorBC(TallyWall{:sums, !WS}(); bounded = false))
                w2 = steps!(part(eq1, 1:4, grid1(wall(:sums), right), field1), eq1, dt, 2)
                d = split_state(eq1, 3, grid1(wall(:sums), right), field1)
                @test isequal(steps!(d, dt, 2), w2)
                @test haskey(d.ghosts, (1, 2)) == (right === wall(:sums))
            end
            # a part that is used again in another partition finalizes another share of the same ghosts
            both(r) = part(eq1, r, grid1(wall(:sums), wall(:sums)), field1)
            p1, p3 = both(1:2), both(3:4)
            BlockDevices(eq1, [p1, both(3:3), both(4:4)])(0.0, dt)
            reused = BlockDevices(eq1, [p1, p3])
            set_block_states!(field1, reused)
            @test isequal(steps!(reused, dt, 1), steps!(BlockDevices(eq1, [both(1:2), both(3:4)]), dt, 1))
        end
    end

    @testset "Block order, part order and one finalization per ghost" begin
        eq = DiscreteTransport(Val(2), repeat(speeds[1:2], 9))
        op = OrderedWall()
        wall = MirrorBC(op; bounded = false)
        d = split_state(eq, 3, grid1(wall, wall), field1; activate = nothing)
        with_backend(SerialWallBackend()) do
            d(0.0, 1e-3)
            empty!(WALL_FINALIZATIONS)
            tag, i = (1, 2), 1
            _WS._parts_reduce_sums!(d, d.parts, wall, tag, eq, i, 0.0, first(d.parts).pg.meta.N, SVector{2, Float64})
            list = first(d.ghosts[tag])
            pt = first(d.parts)
            c = pt.pg.core
            donor = pt.ts.ghost_geom.donor
            # The first component has ((A + -A) + 1) in part 1 and zeros elsewhere.
            # The second has one nonzero term per part, giving ((A + -A) + 1) on the host.
            expected = SVector(1.0, 1.0)
            ghosts = filter(g -> donor[g] != 0, list)
            @test length(ghosts) >= length(d.parts)
            @test all(p -> all(g -> p.ts.wall_params[1][g] === expected, ghosts), d.parts)
            gm = _WS._wall_motion(pt.pg, 1, 0.0)
            keys = map(ghosts) do g
                point = _WS._ghost_wall_point(g, c.positions, c.normals, c.wall_distances, c.wall_curvatures, gm)
                (point.position[1], point.distance)
            end
            @test length(unique(keys)) == length(ghosts)
            @test WALL_FINALIZATIONS == Dict(key => 1 for key in keys)
        end
    end

    @testset "The kernel bodies: a ghost without a donor, the offsets of a part and of a share" begin
        op = TallyWall{:sums, true}()
        N, nb, off = 5, 2, 1                                                       # the blocks 2 and 3 of a part
        S  = [State{2, Float64}(i, 2i) for i in 1:(nb * N)]
        Sw = [State{2, Float64}(3i, i) for i in 1:(nb * N)]
        S[4] = S[9] = State{2, Float64}(NaN, NaN)                                  # (never fitted: no donor)
        pos = [Space{1, Float64}(0.5i) for i in 1:N]
        normals = fill(Space{1, Float64}(1.0), N)
        gm = HyperCloudCore.GhostMotion(Val(1), Float64)
        curvs = zeros(eltype(block_pg_1d(10, 2).core.wall_curvatures), N)
        list, donor = [2, 4, 5], [0, 1, 0, 0, 1]
        geometry = (pos, normals, zeros(N), curvs, gm, donor)
        sums = fill(SVector(NaN, NaN), 3)
        foreach(j -> HyperCloudCore._block_wall_partial_body!(j, sums, op, eq1, S, Sw, N, nb, off, list, geometry...), 1:3)
        point(g) = HyperCloudCore._ghost_wall_point(g, pos, normals, zeros(N), curvs, gm)
        @test sums[2] == zero(SVector{2, Float64})
        @test all(((j, g),) -> sums[j] == _tally(S[g], 2, point(g), Sw[g]) + _tally(S[N + g], 3, point(g), Sw[N + g]), ((1, 2), (3, 5)))
        params = fill(-1.0, N)
        foreach(k -> HyperCloudCore._block_wall_finalize_body!(k, params, op, eq1, sums, list, 1, geometry...), 1:2)   # the share 2:3
        @test params == [-1, -1, -1, -1, _WS.block_wall_finalize(op, eq1, sums[3], point(5))]
        # both bodies follow the kernel rules that the host can check
        for (eq, wall_op) in ((eq1, op), (TabledTransport(eq1), DiffuseTestWall{1}(NaN, (0,))))
            rb = RecordingBackend(Any[])
            with_backend(() -> split_state(eq, 2, grid1(MirrorBC(wall_op; bounded = false)), field1; activate = nothing)(0.0, 1e-3), rb)
            launches = filter(((body, _),) -> body in (_WS._block_wall_partial_body!, _WS._block_wall_finalize_body!), rb.launches)
            found = _WS.kernel_ir_findings(launches)
            @test length(found) == 2
            # The scalar exponential is supported on the device and takes no argument by reference.
            @test all(f -> isempty(f.dynamic) && all(c -> wall_op isa DiffuseTestWall && startswith(c, "exp at "), f.calls), found)
        end
    end

    @testset "What the exchange holds: the rows of the ghosts, or one sum per ghost" begin
        P, U, S = 3, sizeof(State{2, Float64}), sizeof(SVector{2, Float64})
        function exchange_bytes(mode)
            parts = map(ranges(4, P)) do r
                pt = part(eq1, r, grid1(MirrorBC(TallyWall{mode, true}(); bounded = false)), field1)
                HyperCloudCore._exact_sizes!(pt.pg, pt.ts, pt.bs)                   # (no growth headroom)
                pt
            end
            d = BlockDevices(eq1, parts)
            @test HyperCloudCore._exchange_bytes(d) == (; parts = zeros(Int, P), host = 0)
            d(0.0, 1e-3)
            return HyperCloudCore._exchange_bytes(d), first(d.parts).pg.meta.N, length(d.ghosts[1][1]), last(d.ghosts[1][1])
        end
        share(ng, k) = length(HyperCloudCore._ghost_share(ng, P, k))
        held, N, ng, last_ghost = exchange_bytes(:sums)
        @test held == (; parts = fill(8 * (N + ng) + ng * S, P), host = 8 * ng + (P + 1) * ng * S + 8 * last_ghost)   # (the parameters: a Float64 each)
        held, N, ng = exchange_bytes(:rows)                                        # (two slots: the mirrored and the wall-point rows)
        @test held.parts == [8 * (2N + ng + share(ng, k)) + 2 * (length(r) * ng + 4 * share(ng, k)) * U for (k, r) in enumerate(ranges(4, P))]
        held, N, ng = exchange_bytes(:reads)
        @test held.parts == [8 * (2N + ng + share(ng, k)) + 2 * 4 * ng * U for k in 1:P]
    end

    two(v) = vcat(v, v)
    speeds2 = [(vx, vy) for vx in (-1.5, -0.5, 0.5, 1.5) for vy in (-1.5, -0.5, 0.5, 1.5)]
    equation(T) = TabledTransport(DiscreteTransport(Val(2), speeds; T))
    mixture(T) = TabledTransport(DiscreteTransport(Val(2), two(speeds); T))                         # 8 blocks, the species change at 4 | 5
    planar(T) = TabledTransport(DiscreteTransport(Val(2), speeds2; T))

    @testset "Finalized sums against the reduction ($T)" for T in (Float64, Float32)
        # the hooks of the sum over the parts (part order) of the sums over their blocks (block order)
        function reduced(op, eq, Y, Yw, wall, P)
            S = _WS.wall_partial_type(op, eq)
            s = mapreduce(+, ranges(length(Y), P); init = zero(S)) do r
                _WS._sum_wall_partial(op, eq, view(Y, r), view(Yw, r), 1, length(r), first(r) - 1, 1, wall)
            end
            return _WS.block_wall_finalize(op, eq, s, wall), s
        end
        close_to(a, b) = all(isapprox.(a, b; rtol = 16 * eps(T)))
        rng = Random.MersenneTwister(3)
        moving(D) = WallPoint(zero(Space{D, T}), normalize(Space{D, T}(ntuple(d -> T(d == 1 ? 0.6 : 0.8), D))), T(0.02), Space{D, T}(ntuple(d -> T(0.1 / d), D)))
        at_rest(D) = WallPoint(zero(Space{D, T}), Space{D, T}(ntuple(d -> T(d == 1), D)), T(0.02), zero(Space{D, T}))
        cases = [(equation(T), DiffuseTestWall{1}(T(1), (0,))), (equation(T), DiffuseTestWall{1}(T(NaN), (0,))),
                 (mixture(T), DiffuseTestWall{2}(T(1.2), (0,))), (mixture(T), DiffuseTestWall{2}(T(NaN), (0,))),
                 (planar(T), DiffuseTestWall{1}(T(1), (0.1, -0.2))), (planar(T), DiffuseTestWall{1}(T(NaN), (0.1, -0.2)))]
        for (host_eq, op) in cases
            eq = kernel_tables(Array, host_eq)
            D, nb = length(first(eq.table)), HyperCloudCore.num_blocks(eq)
            Y  = [State{2, T}(1 + rand(rng, T), 1 + rand(rng, T)) for _ in 1:nb]
            Yw = [State{2, T}(1 + rand(rng, T), 1 + rand(rng, T)) for _ in 1:nb]
            for wall in (at_rest(D), moving(D))
                θ, ρ = _WS.block_wall_reduce(op, eq, Y, 1, nb, 1, wall, Yw)
                for P in unique((1, 2, 3, 4, nb))
                    params, _ = reduced(op, eq, Y, Yw, wall, P)
                    θp, ρp = params
                    @test typeof(params) === _WS.wall_reduction_type(op, eq)
                    @test close_to(θp, θ) && close_to(ρp, ρ)
                    isnan(op.theta) || @test θp === θ
                end
                _, s = reduced(op, eq, Y, Yw, wall, 2)
                partial_bytes(op, eq, U, wall, Uw) = (_WS.block_wall_partial(op, eq, U, 1, wall, Uw); @allocated _WS.block_wall_partial(op, eq, U, 1, wall, Uw))
                finalize_bytes(op, eq, s, wall) = (_WS.block_wall_finalize(op, eq, s, wall); @allocated _WS.block_wall_finalize(op, eq, s, wall))
                @test partial_bytes(op, eq, Y[1], wall, Yw[1]) == 0 && finalize_bytes(op, eq, s, wall) == 0
            end
        end
    end

    @testset "Cold Float32 emission stays finite across partitions" begin
        eq = kernel_tables(Array, equation(Float32))
        wall = WallPoint(Space{1, Float32}(0), Space{1, Float32}(1), 0.02f0, Space{1, Float32}(0))
        op = DiffuseTestWall{1}(NaN32, (0,))
        tiny = 8.2927996f-5
        Y = fill(State{2, Float32}(tiny, tiny), 4)
        Y[3] = State{2, Float32}(1, tiny)
        whole = block_wall_reduce(op, eq, Y, 1, 4, 1, wall, Y)
        left = _WS._sum_wall_partial(op, eq, view(Y, 1:2), view(Y, 1:2), 1, 2, 0, 1, wall)
        right = _WS._sum_wall_partial(op, eq, view(Y, 3:4), view(Y, 3:4), 1, 2, 2, 1, wall)
        split = block_wall_finalize(op, eq, left + right, wall)
        emitted(params) = block_wall_apply(op, eq, Y[2], 2, params, wall, nothing, 1, 4, 1)
        @test all(isfinite, emitted(split))
        @test emitted(split) ≈ emitted(whole)
        @test emitted(split)[2] ≈ 2 * (0.5f0 + (1.0f0 + 1.5f0 + 2.0f0) * tiny)
    end

    # Runs of a gas between diffuse walls: no source and no moments, so the wall is the only sum over the blocks
    function gas_runs(eq::TabledTransport{D, W, T}, make_grid, field, backend; dt, n = 20, Ps = 2:4, tol = 100 * eps(T)) where {D, W, T}
        with_backend(backend) do
            whole = steps!(part(eq, 1:HyperCloudCore.num_blocks(eq), make_grid, field), eq, dt, n)
            start = host_state(split_state(eq, 2, make_grid, field))
            @test maxdiff(whole, start) > 1e-3                                     # (the walls act)
            for P in Ps
                d = split_state(eq, P, make_grid, field)
                @test maxdiff(steps!(d, dt, n), whole) < tol * maximum(U -> maximum(abs, U), whole)
                @test isequal(steps!(split_state(eq, P, make_grid, field), dt, n), host_state(d))      # the same parts: the same bits
                @test all(has_sums, d.parts)
                for (tag, (list, _)) in d.ghosts
                    @test !any(pt -> has_rows(pt, tag), d.parts)
                    # every part applies the same parameters
                    prm = [pt.ts.wall_params[first(tag)][g] for pt in d.parts, g in list]
                    @test all(k -> isequal(view(prm, k, :), view(prm, 1, :)), 2:P)
                end
            end
        end
    end
    tube(T, left, right) = () -> block_pg_1d(40, 2; T, bc = _WallBCs(1 => MirrorBC(left; bounded = false), 2 => MirrorBC(right; bounded = false)))
    gas(T, eq::TabledTransport, masses = (1, 1)) = function (x, b)
        nb = HyperCloudCore.num_blocks(eq)
        m = masses[length(masses) * (b - 1) ÷ nb + 1]
        State{2, T}(ntuple(j -> (v = eq.eq.speeds[2 * (b - 1) + j]; (1 + T(0.2) * x[1]) * exp(-m * sum(abs2, v) / T(2.4))), Val(2)))
    end
    cold, warm = DiffuseTestWall{1}(1.0, (0.0,)), DiffuseTestWall{1}(2.0, (0.0,))
    @testset "Diffuse walls against the whole state ($(nameof(typeof(backend))))" for backend in backends
        eq = equation(Float64)
        gas_runs(eq, tube(Float64, cold, warm), gas(Float64, eq), backend; dt = 5e-3)
        gas_runs(eq, tube(Float64, DiffuseTestWall{1}(NaN, (0.0,)), warm), gas(Float64, eq), backend; dt = 5e-3)
        mix = mixture(Float64)
        gas_runs(mix, tube(Float64, DiffuseTestWall{2}(NaN, (0.0,)), DiffuseTestWall{2}(1.5, (0.0,))), gas(Float64, mix, (1, 4)), backend; dt = 5e-3)
        # a box with three sides of one condition (one pass) and a sliding lid
        box = planar(Float64)
        side, lid = MirrorBC(DiffuseTestWall{1}(1.0, (0.0, 0.0)); bounded = false), MirrorBC(DiffuseTestWall{1}(1.3, (0.3, 0.0)); bounded = false)
        function cavity()
            geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); bc_map = _WallBCs(1 => side, 2 => side, 3 => side, 4 => lid))
            return ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 2; randomness = (0.01, 0.01), rng = Random.MersenneTwister(7))
        end
        gas_runs(box, cavity, gas(Float64, box), backend; dt = 5e-3, n = 10)
    end
    @testset "Diffuse walls of a moving cloud: the ghost list is made again in every step, the sums stay" begin
        eq = equation(Float64)
        function moving_tube()
            geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = _WallBCs(1 => MirrorBC(cold; bounded = false), 2 => MirrorBC(warm; bounded = false)))
            return ParticleGrid(geom, (0.05,), ExponentialWeightFunction(1.0, 0.125), 2; mover = PrescribedMover((x, t) -> SVector(0.4 * sinpi(x[1]))))
        end
        gas_runs(eq, moving_tube, gas(Float64, eq), PolyesterBackend(); dt = 5e-3, Ps = 3:3)
        d = split_state(eq, 2, moving_tube, gas(Float64, eq))
        S = SVector{4, Float64}
        d(0.0, 5e-3)
        version, sums = last(first(values(d.ghosts))), first(d.parts).rows[(:sums, S)]
        d(5e-3, 5e-3)
        @test last(first(values(d.ghosts))) > version && first(d.parts).rows[(:sums, S)] === sums
    end
    @testset "Diffuse walls in single precision" begin
        eq = equation(Float32)
        gas_runs(eq, tube(Float32, DiffuseTestWall{1}(1.0f0, (0,)), DiffuseTestWall{1}(NaN32, (0,))), gas(Float32, eq), PolyesterBackend(); dt = 5.0f-3)
    end

    @testset "Defaults and refusals" begin
        wall, U = WallPoint(Space{1, Float64}(0.0), Space{1, Float64}(1.0), 0.1, Space{1, Float64}(0.0)), State{2, Float64}(1, 2)
        @test all(name -> Base.isexported(HyperCloudCore, name), (:wall_apply_reads_blocks, :wall_partial_type, :block_wall_partial, :block_wall_finalize))
        @test wall_apply_reads_blocks(ReflectOp(), eq1)
        @test wall_partial_type(ReflectOp(), eq1) === nothing
        @test_throws "`block_wall_partial` not implemented" _WS.block_wall_partial(ReflectOp(), eq1, U, 1, wall)
        @test_throws "with the wall-point states not implemented" _WS.block_wall_partial(ReflectOp(), eq1, U, 1, wall, U)
        @test_throws "`block_wall_finalize` not implemented" _WS.block_wall_finalize(ReflectOp(), eq1, 1.0, wall)
        for (what, message) in ((:partial, "no `block_wall_partial(op, eq, U, b, wall)`"), (:finalize, "no `block_wall_finalize(op, eq, s::Float64, wall)`"),
                                (:bits, "must be a bits type"), (:non_type, "must return a bits type or nothing"),
                                (MissingZero, "requires `zero("), (WrongZero, "must return WrongZero"),
                                (MissingAdd, "requires `+(MissingAdd"), (WrongAdd, "requires `+(WrongAdd"))
            make_grid = grid1(MirrorBC(HalfWall{what}(); bounded = false))
            @test_throws message split_state(eq1, 2, make_grid, field1)
            # (a whole state and a split with one part do not ask for the hooks)
            @test isequal(steps!(part(eq1, 1:4, make_grid, field1), eq1, 1e-3, 1), steps!(split_state(eq1, 1, make_grid, field1), 1e-3, 1))
        end
    end
end
