@isdefined(block_pg_1d) || include("block_helpers.jl")

function chunk_e2_fixture(::Type{T}, ::Val{D}, width; wall = false, rare = false, mood = MOOD(NoMOOD()),
                          extra_sources = (), blocks = 1:4, tableau = IMEX_ARS222_Tableau(T), mover = NoGridMover(),
                          grid = nothing) where {T, D}
    C = HyperCloudCore
    dx = inv(T(D == 1 ? 16 : 6))
    bc = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => OutflowBC())
    lo, hi = ntuple(_ -> zero(T), Val(D)), ntuple(_ -> one(T), Val(D))
    domain = wall ? get_rectangular_domain(T, lo, hi; bc_map = bc) : get_rectangular_domain(T, lo, hi; is_periodic = true)
    pg = grid === nothing ? ParticleGrid(domain, ntuple(_ -> dx, Val(D)), ExponentialWeightFunction(one(T), T(2.5) * dx), 2; mover) : grid
    if rare
        for i in 1:pg.meta.N
            x = pg.core.positions[i][1]
            d = x - T(0.5)
            if zero(T) < abs(d) <= 2dx
                pg.core.positions[i] = SVector(T(0.5) + sign(d) * (T(2.6) * dx + abs(d) / 8))
            end
        end
        pg.neighbor(pg)
        update_volumes!(pg, ShepardVolumes())
    end
    grid === nothing && !C._is_moving(pg) && C._exact_sizes!(pg)
    speeds = [ntuple(d -> T(k - 4.5) / (2d), Val(D)) for k in 1:8]
    eq = DiscreteTransport(Val(2), speeds; T)
    bs = BlockState(eq, pg; blocks)
    set_block_states!((x, b) -> State{2, T}(1 + T(0.2) * sinpi(2x[1] + T(0.3) * b), 1 + x[1] / (b + 2)), bs, pg)
    limiter = D == 1 ? MinmodLimiter(:hard) : VenkatakrishnanLimiter(:hard)
    scheme = MUSCL(T, D, 2, 2, limiter, RusanovFlux())
    sources = (BlockSourceTerm(MeanRelaxation(T(0.05))), extra_sources...)
    ts = BlockTimeStepper(eq, scheme, mood, sources, tableau; blocks, blocks_per_launch = width)
    return (; eq, pg, bs, scheme, ts)
end

_chunk_e2_bits(xs) = reinterpret(UInt8, collect(xs))

function chunk_e2_snapshot(run)
    (; pg, bs, ts) = run
    N = pg.meta.N
    C = HyperCloudCore._launch_width(ts, bs.nb)
    return (_chunk_e2_bits(view(parent(bs.data), 1:(N * bs.nb))), _chunk_e2_bits(view(pg.core.particle_orders, 1:N)),
            _chunk_e2_bits(mood_flags(ts)), _chunk_e2_bits(view(parent(ts.grad_scratch), 1:(N * C))))
end

function chunk_e2_step!(run, chunk, k, dt)
    HyperCloudCore._CHUNK_E2[] = chunk
    run.ts(run.eq, run.pg, run.bs, k * dt, dt)
    return chunk_e2_snapshot(run)
end

function check_chunk_e2(::Type{T}, dim, width; active = width in (2, 3), kw...) where {T}
    C = HyperCloudCore
    a = chunk_e2_fixture(T, dim, width; kw...)
    b = chunk_e2_fixture(T, dim, width; kw...)
    C._CHUNK_E2[] = false
    old = memory_estimate(a.pg, a.ts, a.bs, a.scheme)
    C._CHUNK_E2[] = true
    @test (C._storage_plan(b.ts, b.pg) !== nothing) == active
    new = memory_estimate(b.pg, b.ts, b.bs, b.scheme)
    N = b.pg.meta.N
    @test old.allocated - new.allocated == (active ? (4 - width) * N * sizeof(State{2, T}) : 0)
    dt = T(0.002)
    for k in 0:2
        expected = chunk_e2_step!(a, false, k, dt)
        actual = chunk_e2_step!(b, true, k, dt)
        @test actual == expected
        @test !any(mood_flags(b.ts)) || !(b.ts.stages.mood.criterion isa NoMOOD)
        @test all(u -> all(isfinite, u), view(parent(b.bs.data), 1:(N * b.bs.nb)))
    end
    @test length(b.ts.stages.K_E_stages[2]) == (active ? width : 4) * N
    return a, b
end

@testset "Chunked ARS222 E2" begin
    C = HyperCloudCore
    switches = (C._CHUNK_E2[], C._CHUNK_E2_POISON[], C._STAGE_SKIP[])
    backend = get_backend()
    try
        C._CHUNK_E2_POISON[] = true
        @testset "Polyester state, orders, MOOD flags and gradients ($T, D=$D, walls=$wall)" for
                    T in (Float32, Float64), D in 1:3, wall in (false, true)
            check_chunk_e2(T, Val(D), wall ? 3 : 2)
        end
        check_chunk_e2(Float64, Val(1), 0)

        @testset "Exact reservation and cross-layout restart" begin
            a, b = check_chunk_e2(Float64, Val(1), 3; wall = true)
            ck_a, ck_b = checkpoint_state(a.pg, a.bs), checkpoint_state(b.pg, b.bs)
            for (ck, chunk) in ((ck_a, true), (ck_b, false))
                r = chunk_e2_fixture(Float64, Val(1), 3; wall = true)
                restore_checkpoint!(r.pg, r.bs, ck)
                C._CHUNK_E2[] = chunk
                objs = (r.pg, r.ts, r.bs, r.scheme)
                est = memory_estimate(objs...)
                res = reserve!(objs...; limit = est.allocated, tolerance = 0)
                @test res.particles == r.pg.meta.N && res.bytes == est.allocated
                actual = chunk_e2_step!(r, chunk, 3, 0.002)
                @test actual == chunk_e2_step!(deepcopy(a), false, 3, 0.002)
                C._CHUNK_E2[] = chunk
                buffers = Base.IdSet{Any}((r.pg.neighbor.ranges,))
                for o in objs
                    union!(buffers, C._buffer.(C.particle_buffers(o, false)), C._buffer.(C.slot_buffers(o)), first.(C.fixed_buffers(o)))
                end
                payload = sum(g -> sizeof(parent(g)), buffers) + sum(o -> sum(sizeof, C.fixed_arrays(o); init = 0), objs)
                @test memory_estimate(objs...).allocated == payload == res.bytes
                if chunk
                    e2 = parent(r.ts.stages.K_E_stages[2])
                    @test all(u -> all(isnan, u), view(e2, findall(view(r.pg.core.is_boundary, 1:r.pg.meta.N))))
                end
            end
        end

        @testset "Fallbacks" begin
            C._STAGE_SKIP[] = false
            check_chunk_e2(Float64, Val(1), 3; active = false)
            C._STAGE_SKIP[] = true
            check_chunk_e2(Float64, Val(1), 3; active = false, mood = MOOD(EPD1(), MOODu1(1e-3)))
            check_chunk_e2(Float64, Val(1), 3; active = false, extra_sources = (BlockSourceTerm(ExplicitMeanRelaxation(0.2)),))
            check_chunk_e2(Float64, Val(1), 3; active = false, tableau = IMEX_ARS222_Tableau(Float64, 0.5))
            moving = chunk_e2_fixture(Float64, Val(1), 3; mover = PrescribedMover((x, t) -> SVector(0.1)))
            @test C._storage_plan(moving.ts, moving.pg) === nothing
            function split(chunk)
                C._CHUNK_E2[] = chunk
                a = chunk_e2_fixture(Float64, Val(1), 1; blocks = 1:2)
                b = chunk_e2_fixture(Float64, Val(1), 1; blocks = 3:4)
                @test all(r -> C._storage_plan(r.ts, r.pg) === nothing, (a, b))
                devs = BlockDevices(a.eq, [BlockPart(r.pg, r.ts, r.bs) for r in (a, b)])
                devs(0.0, 0.002)
                @test all(r -> length(r.ts.stages.K_E_stages[2]) == 2 * r.pg.meta.N, (a, b))
                return _chunk_e2_bits(host_state(devs))
            end
            @test split(false) == split(true)
        end

        @testset "Unused E2 with custom gamma ($T)" for T in (Float32, Float64)
            gamma = T(2)^precision(T)
            tableau = IMEX_ARS222_Tableau(T, gamma)
            a = chunk_e2_fixture(T, Val(1), 3; tableau)
            b = deepcopy(a)
            @test iszero(tableau.a_t[3, 2])
            C._CHUNK_E2[] = false
            expected = memory_estimate(a.pg, a.ts, a.bs, a.scheme)
            C._CHUNK_E2[] = true
            @test memory_estimate(b.pg, b.ts, b.bs, b.scheme) == expected
            dt = T(0.001) / gamma
            @test chunk_e2_step!(a, false, 0, dt) == chunk_e2_step!(b, true, 0, dt)
            @test isempty(b.ts.stages.K_E_stages[2])
            @test all(u -> all(isfinite, u), parent(b.bs.data))
        end

        @testset "Adaptive run keeps full E2 storage" begin
            a = chunk_e2_fixture(Float64, Val(1), 1; grid = block_pg_1d(45, 2; jitter = 0.4))
            b = deepcopy(a)
            @test !C._exact_run(b.pg)
            C._CHUNK_E2[] = false
            expected = memory_estimate(a.pg, a.ts, a.bs, a.scheme)
            C._CHUNK_E2[] = true
            @test memory_estimate(b.pg, b.ts, b.bs, b.scheme) == expected
            @test chunk_e2_step!(a, false, 0, 0.001) == chunk_e2_step!(b, true, 0, 0.001)
            @test length(b.ts.stages.K_E_stages[2]) == length(a.ts.stages.K_E_stages[2])
            ad = ParticleAdaptivity(Float64; max_gap = 1.35, min_gap = 0.8, exclude_reduced_order = false)
            for r in (a, b)
                events = adapt_particles!(r.pg, ad, 2, r.bs)
                @test events.inserted > 0 && events.removed > 0
            end
            @test chunk_e2_step!(a, false, 1, 0.001) == chunk_e2_step!(b, true, 1, 0.001)
            @test length(b.ts.stages.K_E_stages[2]) == length(a.ts.stages.K_E_stages[2])
        end

        @testset "Exact reservation on one BlockDevices part" begin
            function one_device(chunk)
                C._CHUNK_E2[] = chunk
                bc = Dict{Int, AbstractBoundaryCondition}(tag => MirrorBC(ReflectOp()) for tag in 1:2)
                grid = block_pg_1d(16, 2; bc)
                C._exact_sizes!(grid)
                r = chunk_e2_fixture(Float64, Val(1), 3; grid)
                activations = Ref(0)
                devs = BlockDevices(r.eq, [BlockPart(r.pg, r.ts, r.bs; activate = () -> (activations[] += 1))])
                objs = (r.pg, r.ts, r.bs, r.scheme)
                est = memory_estimate(objs...)
                res = reserve!(objs...; limit = est.allocated, tolerance = 0)
                @test res.particles == r.pg.meta.N && res.bytes == est.allocated
                devs(0.0, 0.002)
                @test activations[] > 0
                # The source reduction uses host buffers. One-part walls use the stepper's ghost rows.
                @test !isempty(devs.host) && isempty(devs.ghosts)
                @test length(r.ts.stages.K_E_stages[2]) == (chunk ? 3 : 4) * res.particles
                return chunk_e2_snapshot(r), res
            end
            expected, full = one_device(false)
            actual, compact = one_device(true)
            @test actual == expected
            @test full.bytes - compact.bytes == full.particles * sizeof(State{2, Float64})
        end

        @testset "KA CPU, common and rare paths, short tail" begin
            set_backend!(KABackend(C.KA.CPU()))
            _, b = check_chunk_e2(Float64, Val(1), 3; rare = true)
            inds = findall(!, view(b.pg.core.is_boundary, 1:b.pg.meta.N))
            common = [C._muscl_cached(b.scheme, i, b.pg.neighbor.ranges[i], b.pg) for i in inds]
            @test any(common) && !all(common)
            check_chunk_e2(Float32, Val(1), 3; wall = true)
        end
    finally
        set_backend!(backend)
        C._CHUNK_E2[], C._CHUNK_E2_POISON[], C._STAGE_SKIP[] = switches
    end
end
