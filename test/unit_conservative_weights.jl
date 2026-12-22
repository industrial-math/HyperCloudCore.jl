@testset "Conservative plain MUSCL weights" begin
    HC = HyperCloudCore
    h = 1 / 12
    equation = DiscreteTransport(Val(2), [(1.0, 0.4), (-0.5, 0.7)])
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 2;
                      randomness = (0.2h, 0.0), rng = MersenneTwister(42), volume_estimator = MLSVolumes(2))
    args = (Float64, 2, 2, 2, NoLimiter(), AlignedRusanovFlux())
    scheme = MUSCL(args...; streamed = true, conservative_plain_weights = true)
    @test_throws ArgumentError MUSCL(args...; conservative_plain_weights = true)
    @test_throws ArgumentError MUSCL(Float64, 2, 2, 3, args[end-1:end]...;
                                     streamed = true, conservative_plain_weights = true)

    n = pg.meta.N
    vs = pg.core.volumes
    nb = pg.neighbor
    dt = 0.2get_time_step(pg, equation, scheme)
    dw = copy(scheme.dweights)
    base = MUSCL(args...; streamed = true)
    HC.prepare_geometry!(base, pg)
    active = Iterators.flatten(view(nb.ranges, 1:n))
    @test maximum(k -> norm(dw[k] - base.dweights[k]), active) > 0.01
    for i in 1:n
        zeroth = zero(SVector{2, Float64})
        first_moment = zero(SMatrix{2, 2, Float64, 4})
        for k in nb.ranges[i]
            j = nb.indices[k]
            reverse = HC._reverse_slot(nb.indices, nb.ranges, j, i)
            @test norm(vs[i] * dw[k] + vs[j] * dw[reverse]) < 1e-14
            zeroth += dw[k]
            first_moment += dw[k] * transpose(nb.distances[k])
        end
        @test norm(zeroth) < 1e-11
        @test first_moment ≈ one(first_moment) atol = 1e-12
    end

    step = GeneralRKTimeStepper(equation, scheme, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
    constant = State{2, Float64}(1.0, 0.5)
    fill!(pg.rhos, constant)
    step(equation, pg, 0.0, dt)
    @test all(i -> isequal(pg.rhos[i], constant), 1:n)
    @test HC.conservation_defect(base, pg).total.rel > 0.01
    @test HC.conservation_defect(scheme, pg).total.rel < 1e-14

    @testset "Volumes invalidate the projection" begin
        for estimator in (ShepardVolumes(), MLSVolumes(2))
            old_volumes = vs[1:n]
            update_volumes!(pg, estimator)
            @test vs[1:n] != old_volumes
            HC.prepare_geometry!(scheme, pg)
            defect = maximum(1:n) do i
                maximum(nb.ranges[i]) do k
                    j = nb.indices[k]
                    reverse = HC._reverse_slot(nb.indices, nb.ranges, j, i)
                    norm(vs[i] * scheme.dweights[k] + vs[j] * scheme.dweights[reverse])
                end
            end
            @test defect < 1e-14
            @test HC.conservation_defect(scheme, pg).total.rel < 1e-14

            for i in 1:n
                x, y = pg.core.positions[i]
                pg.rhos[i] = (x - 0.4)^2 + (y - 0.6)^2 < 0.12 ? constant : 0.5constant
            end
            total() = sum(i -> vs[i] * pg.rhos[i], 1:n)
            before = total()
            updated = [scheme.dweights[k] for k in active]
            drops = 0
            for k in 1:6
                step(equation, pg, (k - 1) * dt, dt)
                drops += count(mood_flags(step))
                @test mood_inadmissible(step) == 0
            end
            @test drops > 0
            @test total() ≈ before atol = 1e-13 rtol = 0
            @test isequal([scheme.dweights[k] for k in active], updated)
        end
    end

    @testset "Checkpoint restores on the same cloud" begin
        ck = checkpoint_state(pg)
        cfl = get_time_step(pg, equation, scheme)
        for reserved in (false, true)
            if reserved
                live_slots = maximum(active)
                reserve!(pg, scheme, step; limit = 2^20)
                @test length(nb.indices) > live_slots
                # Projection may only read and write the live extent even if
                # the neighbour list has a much larger reservation.
                weights = copy(base.dweights[1:live_slots])
                HC._project_plain_weights!(weights, scheme.div_weights.ok, pg, nothing)
                @test isequal(weights, scheme.dweights[1:live_slots])
            end
            restore_checkpoint!(pg, ck)
            @test isequal(get_time_step(pg, equation, scheme), cfl)
            fresh = MUSCL(args...; streamed = true, conservative_plain_weights = true)
            @test isequal(get_time_step(pg, equation, fresh), cfl)
            @test isequal([scheme.dweights[k] for k in active], [fresh.dweights[k] for k in active])
        end
        # A record on a different cloud must not be mistaken for an ordinary resume.
        positions = copy(ck.positions)
        positions[1] += SVector(0.01h, 0.0)
        restore_checkpoint!(pg, merge(ck, (; positions)))
        @test_throws "requires a fixed particle cloud" get_time_step(pg, equation, scheme)
    end
end

@testset "Conservative MUSCL builder order" begin
    minimal = Dict(:T => Float64)
    @test build_adaptivity(Dict(:enabled => true), minimal) isa ParticleAdaptivity
    @test build_adaptivity(Dict(:enabled => false), minimal) === nothing
    @test minimal == Dict(:T => Float64)
    ctx = Dict{Symbol, Any}(:D => 2, :M => 2, :T => Float64, :Flux => AlignedRusanovFlux(), :Limiter => NoLimiter())
    conf = Dict{Symbol, Any}(:order => 2, :streamed => true, :conservative_plain_weights => true)
    @test_throws ArgumentError build_scheme(Val(:WENO), conf, ctx)

    ctx[:Adaptivity] = build_adaptivity(Dict(:enabled => true), ctx)
    @test_throws ArgumentError build_scheme(Val(:MUSCL), conf, ctx)
    ordinary = merge(conf, Dict(:conservative_plain_weights => false))
    ctx[:Scheme] = build_scheme(Val(:MUSCL), ordinary, ctx)
    @test build_adaptivity(Dict(:enabled => true), ctx) isa ParticleAdaptivity

    ctx[:Adaptivity] = build_adaptivity(Dict(:enabled => false), ctx)
    ctx[:Scheme] = build_scheme(Val(:MUSCL), conf, ctx)
    @test_throws ArgumentError build_adaptivity(Dict(:enabled => true), ctx)
    @test build_adaptivity(Dict(:enabled => false), ctx) === nothing
    @test ctx[:Adaptivity] === nothing
end

@testset "Conservative projection certifies the original constraints" begin
    HC = HyperCloudCore
    # The periodic normal equations have a redundant row and very small
    # nonzero eigenvalues at long wavelengths on this cloud.
    h = 2 / 100
    geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 3.5h), 1;
                      randomness = (0.1h,), rng = MersenneTwister(10), volume_estimator = MLSVolumes(2))
    m = MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux();
              streamed = true, conservative_plain_weights = true)
    HC.update_size!(m, pg.meta.N)
    HC.prepare_geometry!(m, pg)
    nb = pg.neighbor
    for i in 1:pg.meta.N
        slots = nb.ranges[i]
        @test abs(sum(k -> only(m.dweights[k]), slots)) < 1e-11
        @test sum(k -> only(m.dweights[k] .* nb.distances[k]), slots) ≈ 1 atol = 1e-12
    end

    ad = ParticleAdaptivity(Float64; min_gap = 0.98, max_events = 1, exclude_reduced_order = false)
    result = adapt_particles!(pg, ad, 2)
    @test result.removed + result.inserted > 0
    @test_throws "requires a fixed particle cloud" HC.prepare_geometry!(m, pg)

    # Both local stencils span the linear basis, but the shared face cannot
    # have two different magnitudes. The shifted solve must reject this RHS.
    edges = [HC._PlainEdge(1, 2, 1, 1, SVector(1.0, 1.0), SVector(-1.0, 1.0)),
             HC._PlainEdge(1, 0, 2, 0, SVector(1.0, -1.0), SVector(0.0, 0.0)),
             HC._PlainEdge(2, 0, 2, 0, SVector(1.0, 1.0), SVector(0.0, 0.0))]
    faces = fill(SVector(0.0), length(edges))
    rhs = [SMatrix{2, 1}(0.0, 1.0), SMatrix{2, 1}(0.0, 2.0)]
    @test_throws "projection did not satisfy the linear constraints" HC._project_edge_vectors!(
        faces, edges, rhs, [SVector(0.0), SVector(1.0)])
end

@testset "Periodic projection matches the dense minimum-norm solution" begin
    HC = HyperCloudCore
    h = 1 / 8
    for T in (Float64, Float32)
        geom = get_rectangular_domain(T, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        pg = ParticleGrid(geom, (T(h), T(h)), ExponentialWeightFunction(one(T), T(2.5h)), 1;
                          randomness = (T(0.2h), T(0.2h)), rng = MersenneTwister(42))
        ordinary = MUSCL(T, 2, 1, 2, NoLimiter(), RusanovFlux(); streamed = true)
        projected = MUSCL(T, 2, 1, 2, NoLimiter(), RusanovFlux(); streamed = true, conservative_plain_weights = true)
        HC.prepare_geometry!(ordinary, pg)
        HC.prepare_geometry!(projected, pg)

        n = pg.meta.N
        x, volumes = pg.core.positions, pg.core.volumes
        row(i) = (3i - 2):3i
        # Reconstruct the periodic stencil directly from particle coordinates.
        # Both endpoints of an oriented edge use their own signed wrapped displacement.
        distance(i, j) = (d = SVector{2, Float64}(x[j]) - SVector{2, Float64}(x[i]); d - round.(d))
        edges = [(i, j) for i in 1:n for j in i+1:n if norm(distance(i, j)) <= 2.5h]
        @test any(((i, j),) -> norm(x[j] - x[i]) > 2.5h, edges)
        slot(i, j) = only(k for k in pg.neighbor.ranges[i] if pg.neighbor.indices[k] == j)
        A = zeros(3n, length(edges))
        target = zeros(length(edges), 2)
        b = zeros(3n, 2)
        for i in 1:n
            b[3i - 1, 1] = b[3i, 2] = volumes[i] / h^2
        end
        for (e, (i, j)) in enumerate(edges)
            A[row(i), e] .= (1, (distance(i, j) / h)...)
            A[row(j), e] .= (-1, (-distance(j, i) / h)...)
            target[e, :] .= (volumes[i] * ordinary.dweights[slot(i, j)] -
                             volumes[j] * ordinary.dweights[slot(j, i)]) / (2h)
        end
        reference = target + pinv(A) * (b - A * target)
        @test A * reference ≈ b atol = 1e-12
        for (e, (i, j)) in enumerate(edges)
            atol = T === Float32 ? 3e-7 : 3e-13
            @test volumes[i] / h * projected.dweights[slot(i, j)] ≈ reference[e, :] atol = atol
            @test volumes[j] / h * projected.dweights[slot(j, i)] ≈ -reference[e, :] atol = atol
        end
    end
end

@testset "Projection through the conjugate-gradient fallback" begin
    HC = HyperCloudCore
    h = 1 / 16
    geom = get_rectangular_domain(Float64, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0); is_periodic = true)
    pg = ParticleGrid(geom, (h, h, h), ExponentialWeightFunction(1.0, 2.5h), 1;
                      randomness = (0.2h, 0.2h, 0.2h), rng = MersenneTwister(42))
    scheme = MUSCL(Float64, 3, 1, 2, NoLimiter(), RusanovFlux(); streamed = true, conservative_plain_weights = true)
    logger = Test.TestLogger(min_level = HC.Logging.Debug)
    HC.Logging.with_logger(() -> HC.prepare_geometry!(scheme, pg), logger)
    solves = filter(log -> log.message == "Conservative plain weights projection", logger.logs)
    @test length(solves) == 1
    @test only(solves).kwargs[:method] === :cg
    @test only(solves).kwargs[:iterations] > 0
    @test HC.conservation_defect(scheme, pg).total.rel < 1e-14
end

@testset "Plain-weight normal multiply preserves row sums across partitions" begin
    HC = HyperCloudCore
    rng = MersenneTwister(5367)
    for D in (1, 2, 3)
        edge(i, j) = HC._PlainEdge(i, j, 0, 0, SVector{D + 1}(1.0, randn(rng, SVector{D, Float64})...),
                                    SVector{D + 1}(-1.0, randn(rng, SVector{D, Float64})...))
        # A long link can skip a whole partition (periodic wrap). A free
        # edge and a row with no outgoing edges also have to work.
        edges = [edge(1, 2), edge(1, 6), edge(1, 0), edge(2, 3), edge(4, 5), edge(4, 6), edge(6, 0)]
        p = [randn(rng, SMatrix{D + 1, D, Float64, (D + 1) * D}) for _ in 1:6]
        serial, parallel = similar(p), similar(p)
        HC._plain_normal_mul!(serial, edges, p)
        for blocks in (2, 3, 6)
            partitions = HC._plain_normal_partitions(edges, length(p), blocks)
            HC._plain_normal_mul!(parallel, edges, p, partitions)
            @test reinterpret(UInt8, serial) == reinterpret(UInt8, parallel)
        end
    end

    ai, aj = SVector(1.0, 0.0), SVector(-1.0, 0.0)
    edges = [HC._PlainEdge(i, 4, 0, 0, ai, aj) for i in 1:3]
    p = [SMatrix{2, 1}(-t, 0.0) for t in (2.0^54, -2.0^54, 1.0, 0.0)]
    serial, parallel = similar(p), similar(p)
    HC._plain_normal_mul!(serial, edges, p)
    HC._plain_normal_mul!(parallel, edges, p, HC._plain_normal_partitions(edges, 4, 4))
    # Reversing the three incoming edges loses the unit contribution.
    @test serial[4][1] == 1.0
    @test reinterpret(UInt8, serial) == reinterpret(UInt8, parallel)
end

function plain_rounding_witness(::Val{D}) where {D}
    HC = HyperCloudCore
    d = 1.4063841076358536
    displacement = ntuple(_ -> 0.0, D - 1)
    e = HC._PlainEdge(1, 2, 1, 2, SVector(1.0, d, displacement...), SVector(-1.0, d, displacement...))
    padding = ntuple(_ -> 0.0, (D + 1) * D - 2)
    p = [SMatrix{D + 1, D}(0.3516138077972247, 0.21276902072047854, padding...),
         SMatrix{D + 1, D}(0.1708679304074657, -0.82869730043816, padding...)]
    return e, p
end

@testset "A crossing edge uses the serial rounding" begin
    HC = HyperCloudCore
    for D in (1, 2, 3)
        edge, p = plain_rounding_witness(Val(D))
        edges = [edge]
        serial, parallel = similar(p), similar(p)
        HC._plain_normal_mul!(serial, edges, p)
        HC._plain_normal_mul!(parallel, edges, p, HC._plain_normal_partitions(edges, 2, 2))
        @test reinterpret(UInt8, serial) == reinterpret(UInt8, parallel)
    end
end

function plain_correction_contexts(edge, p)
    # Force the wrapper to compile in different contexts while leaving the
    # correction's own inlining policy intact.
    correction(edge, p) = HyperCloudCore._plain_normal_correction(edge, p)
    inlined = @inline correction(edge, p)
    out_of_line = @noinline correction(edge, p)
    return inlined, out_of_line
end

@testset "Plain-edge correction rounds identically in both call contexts" begin
    for D in (1, 2, 3)
        edge, p = plain_rounding_witness(Val(D))
        inlined, out_of_line = plain_correction_contexts(edge, p)
        @test reinterpret(UInt8, [inlined]) == reinterpret(UInt8, [out_of_line])
    end
end

@testset "Periodic 1-D CG projection matches the serial sweep" begin
    HC = HyperCloudCore
    h = 1 / 1024
    geom = get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true)
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 100.5h), 1;
                      randomness = (0.2h,), rng = MersenneTwister(42))
    args = (Float64, 1, 1, 2, NoLimiter(), RusanovFlux())
    ordinary = MUSCL(args...; streamed = true)
    projected = MUSCL(args...; streamed = true, conservative_plain_weights = true)
    HC.prepare_geometry!(ordinary, pg)
    serial = copy(ordinary.dweights)
    function solve_log(f)
        logger = Test.TestLogger(min_level = HC.Logging.Debug)
        HC.Logging.with_logger(f, logger)
        return only(log for log in logger.logs if log.message == "Conservative plain weights projection").kwargs
    end
    expected = solve_log() do
        HC._project_plain_weights!(serial, ordinary.div_weights.ok, pg, nothing; max_partitions = 1)
    end
    actual = solve_log(() -> HC.prepare_geometry!(projected, pg))
    slots = Iterators.flatten(pg.neighbor.ranges[1:pg.meta.N])
    @test actual[:method] === expected[:method] === :cg
    @test actual[:iterations] == expected[:iterations]
    @test isequal(actual[:residual], expected[:residual])
    @test reinterpret(UInt8, [projected.dweights[k] for k in slots]) ==
          reinterpret(UInt8, [serial[k] for k in slots])
end

struct PlainFactorGuard <: AbstractVector{SMatrix{2, 2, Float64, 4}}
    n::Int
end
Base.size(diag::PlainFactorGuard) = (diag.n,)
Base.getindex(::PlainFactorGuard, ::Int) = error("attempted numerical factorization")

@testset "Plain-weight Cholesky checks symbolic fill before factoring" begin
    HC = HyperCloudCore
    upper = [Tuple{Int, Int}[], [(1, 1)], [(1, 2)]]
    pattern = HC._plain_factor_pattern(upper, length(upper))
    @test pattern.filled == [1, 1, 2]
    @test pattern.ends == [0, 1, 3]
    # The complete graph exceeds the cap at 258 rows and reaches it exactly at 257.
    ai, aj = SVector(1.0, 0.0), SVector(-1.0, 0.0)
    edges(n) = [HC._PlainEdge(i, j, 0, 0, ai, aj) for j in 2:n for i in 1:(j - 1)]
    @test HC._plain_factor(edges(258), PlainFactorGuard(258), 1:258) === nothing
    @test_throws ErrorException("attempted numerical factorization") HC._plain_factor(edges(257), PlainFactorGuard(257), 1:257)
end

@testset "Disconnected plain components project independently" begin
    HC = HyperCloudCore
    h = 1 / 12
    left = Tagged(Ball((0.5, 0.5), 0.35), 1)
    right = Tagged(Ball((1.5, 0.5), 0.35), 2)
    walls = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(), 2 => MirrorBC())
    geom = GeometricDomain(union(left, right); bc_map = walls, mins = (0.0, 0.0), maxs = (2.0, 1.0))
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1;
                      randomness = (0.2h, 0.2h), rng = MersenneTwister(42))
    plain = findall(!, pg.core.is_boundary[1:pg.meta.N])
    left_ids = filter(i -> pg.core.positions[i][1] < 1, plain)
    right_ids = setdiff(plain, left_ids)
    @test !isempty(left_ids) && !isempty(right_ids)
    projected() = MUSCL(Float64, 2, 1, 2, NoLimiter(), RusanovFlux(); streamed = true,
                        conservative_plain_weights = true)
    scheme = projected()
    logger = Test.TestLogger(min_level = HC.Logging.Debug)
    HC.Logging.with_logger(() -> HC.prepare_geometry!(scheme, pg), logger)
    solves = filter(log -> log.message == "Conservative plain weights projection", logger.logs)
    @test [log.kwargs[:particles] for log in solves] == [length(left_ids), length(right_ids)]
    @test HC.conservation_defect(scheme, pg).total.rel < 1e-14

    # Perturb just one component. The solution on the other one is bitwise unchanged.
    pg.core.volumes[first(right_ids)] *= 1.1
    fresh = projected()
    HC.prepare_geometry!(fresh, pg)
    slots(ids) = Iterators.flatten(pg.neighbor.ranges[i] for i in ids)
    @test all(k -> isequal(scheme.dweights[k], fresh.dweights[k]), slots(left_ids))
    @test maximum(k -> norm(scheme.dweights[k] - fresh.dweights[k]), slots(right_ids)) > 1e-3
    @test HC.conservation_defect(fresh, pg).total.rel < 1e-14
end
