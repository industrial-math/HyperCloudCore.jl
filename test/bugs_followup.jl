# Regression tests of the follow-up fixes of the bug hunt of 2026-12-09/10 (T-20261210-1)

@testset "A stepper reused on another grid does not reuse its caches" begin
    # `geometry_version` was a per-grid counter: two clouds built alike carried the same version, and a scheme that had
    # cached the weights of the first took them for current on the second (8.4e-3 off with the same particle count, a
    # BoundsError with more particles)
    eq = make_advection_1d()
    mkpg(N, seed) = set_ic!(ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true), (2 / N,),
                                         ExponentialWeightFunction(1.0, 3.5 * 2 / N), 1; randomness = (0.3,), rng = MersenneTwister(seed)),
                            x -> 0.5 + 0.4 * sinpi(x))
    mkts() = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
    pga, pgb = mkpg(60, 1), mkpg(60, 2)
    @test pga.meta.geometry_version != pgb.meta.geometry_version
    w = mkts().divergence_interpolator.grad_weights
    HyperCloudCore.update_weights!(w, pga)
    @test HyperCloudCore.is_current(w, pga) && !HyperCloudCore.is_current(w, pgb)
    dt = 0.002
    for (Na, Nb) in ((60, 60), (40, 80))
        a, b, c = mkpg(Na, 1), mkpg(Nb, 2), mkpg(Nb, 2)
        ts, ts2 = mkts(), mkts()
        ts(eq, a, 0.0, dt)
        ts(eq, b, 0.0, dt)           # the stepper of cloud a on cloud b
        ts2(eq, c, 0.0, dt)          # a fresh stepper on the same cloud
        @test view(b.rhos, 1:b.meta.N) == view(c.rhos, 1:c.meta.N)
        @test get_time_step(b, eq, ts.divergence_interpolator) == get_time_step(c, eq, ts2.divergence_interpolator)
    end
end

@testset "The geometry refresh and the slot estimate use the search's cutoff" begin
    # The search accepts a pair at the cutoff within 4 eps (|x| + R) (`_in_cutoff`); the refresh of the distances and
    # weights compared with a bare R² and zeroed the weights of listed pairs at R (12 of 80 on an unmoved lattice), and
    # the slot estimate of the adaptivity missed such pairs (no upper bound)
    dx = 1 / 20
    pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true), (dx,), ExponentialWeightFunction(1.0, 2dx), 1)
    ns = first(pg.neighbor.ranges[pg.meta.N + 1]) - 1
    w0 = copy(pg.neighbor.weights[1:ns])
    refresh_geometry!(pg)                                     # positions unchanged
    @test pg.neighbor.weights[1:ns] == w0
    # a lattice away from the origin (positions with round-off of 10 eps): replacing a particle by one at its position
    # leaves the slot count as it is, and the estimate must be an upper bound of it
    pg = ParticleGrid(get_rectangular_domain(Float64, (10.0,), (11.0,); is_periodic = true), (dx,), ExponentialWeightFunction(1.0, 2dx), 1)
    total = sum(i -> length(pg.neighbor.ranges[i]), 1:pg.meta.N)
    est(k) = first(HyperCloudCore._slots_after_events(pg, [(removed = [k], added = [pg.core.positions[k]])]))
    @test minimum(est, 1:pg.meta.N) >= total
end

# A scalar equation that still implements only the three-argument bound (the deprecated route) and no signed speed
struct _LegacyScalarBound <: HyperbolicPDE{1, 1, Float64} end
HyperCloudCore.flux(::_LegacyScalarBound, u::State) = Flux{1, 1, Float64}((u,))
HyperCloudCore.max_eigenvalue(::_LegacyScalarBound, u::State, d::Int) = 1.0

@testset "A legacy scalar equation runs on the block pipeline on a grid at rest" begin
    # the block bound's default called the shifted bound also at shift 0, whose scalar default needs `wave_speed`: the
    # block run threw where the standard one ran
    eq = _LegacyScalarBound()
    pg_s, pg_b = (set_ic!(make_pg_1d(16; range = 2.4), x -> 1 + 0.5 * sinpi(x)) for _ in 1:2)
    sc() = MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux())
    ts_s = GeneralRKTimeStepper(eq, sc(), MOOD(), RK2_SSP_Tableau(Float64))
    ts_b = BlockTimeStepper(eq, sc(), RK2_SSP_Tableau(Float64))
    bs = BlockState(eq, pg_b)
    set_block_states!((x, b) -> State{1, Float64}(1 + 0.5 * sinpi(x[1])), bs, pg_b)
    for k in 0:2
        ts_s(eq, pg_s, k * 0.01, 0.01)
        ts_b(eq, pg_b, bs, k * 0.01, 0.01)
    end
    u_b = [block_view(bs, 1)[i][1] for i in 1:pg_b.meta.N]
    @test all(isapprox.(u_b, [pg_s.rhos[i][1] for i in 1:pg_s.meta.N]; atol = 1e-13))
    @test HyperCloudCore.block_max_eigenvalue(eq, State{1, Float64}(2.0), 1, 1) == 1.0
end
