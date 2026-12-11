# =========================================================================
# REGRESSION TESTS of the review of the performance branch (2026-12-11): each testset fails before its fix and passes
# after it
# =========================================================================

@isdefined(block_pg_1d) || include("block_helpers.jl")

@testset "Review of the performance branch" begin
    @testset "A stage evaluation nothing reads still caps the orders of a moving grid (both pipelines)" begin
        # ARS222 never reads the explicit right-hand side of its third stage, and the step skipped that pass, with it the
        # order cap of the pre-pass: a particle that lost a neighbour at stage 3 kept order 3 (main caps it at 2), and
        # adaptivity, which leaves the particles of a lowered order alone, then removed two particles of the same state.
        dx, dt, mid = 0.1, 0.01, 2.0
        bt = IMEX_ARS222_Tableau(Float64)
        # stage 2 keeps the geometry of the step start, stage 3 moves one of the two neighbours of the particle at `mid` away
        move(x, t) = SVector(t > 0 && abs(x[1] - (mid + 0.24)) < 1e-8 ? 0.03 / (dt * bt.b_t[2]) : 0.0)
        function grid(W)
            pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (4.0,); is_periodic = true), (dx,),
                              ExponentialWeightFunction(1.0, 0.25), W; mover = PrescribedMover(move))
            near(o) = argmin(i -> abs(pg.core.positions[i][1] - mid - o), 1:pg.meta.N)
            moved = near.((-0.2, -0.1, 0.1, 0.2))
            for (i, o) in zip(moved, (-0.32, -0.24, 0.24, 0.32))
                pg.core.positions[i] = SVector(mid + o)
            end
            pg.neighbor(pg)
            update_volumes!(pg, ShepardVolumes())
            return pg, near(0.0)
        end
        u(x) = 2 + 0.12 * sinpi(x[1])
        pg, p = grid(1)
        set_ic!(pg, u)
        @test length(pg.neighbor.ranges[p]) == 2
        ts = GeneralRKTimeStepper(LinearAdvection(((1.0,),), Float64), MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(NoMOOD()), bt;
                                  full_search_per_stage = true)
        ts(LinearAdvection(((1.0,),), Float64), pg, 0.0, dt)
        @test length(pg.neighbor.ranges[p]) == 1
        @test pg.core.particle_orders[p] == 2
        @test isempty(HyperCloudCore._detect_events(pg, ParticleAdaptivity(Float64; max_events = 1), 3))
        # the block pipeline: the same cap
        eq = DiscreteTransport(Val(2), [(1.0,), (1.0,)])
        pgb, pb = grid(2)
        bs = BlockState(eq, pgb)
        set_block_states!((x, b) -> State{2, Float64}(u(x), u(x)), bs, pgb)
        tsb = BlockTimeStepper(eq, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), (), bt; full_search_per_stage = true)
        tsb(eq, pgb, bs, 0.0, dt)
        @test length(pgb.neighbor.ranges[pb]) == 1
        @test pgb.core.particle_orders[pb] == 2
    end

    @testset "A stage evaluation nothing reads still leaves MOOD's final check the gradients of the last stage" begin
        # MOODu2 reads the curvature of the scheme's gradient cache at the final checkpoint: with the third pass of ARS222
        # skipped, that was the cache of stage 2, and a particle main dropped to order 1 kept order 3 (the same state)
        n = 30
        dx = 1 / n
        pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true), (dx,), ExponentialWeightFunction(1.0, 3.5dx), 1;
                          randomness = (0.12dx,), rng = MersenneTwister(14))
        rng = MersenneTwister(10_014)
        pg.core.positions[2] = pg.core.positions[1] + Space{1, Float64}(0.15dx)
        pg.neighbor(pg)
        update_volumes!(pg, ShepardVolumes())
        for p in 1:pg.meta.N
            x = pg.core.positions[p][1]
            pg.rhos[p] = State{1, Float64}(2 + 0.3sinpi(2x) + 0.4sinpi(6x) + 0.04randn(rng))
        end
        eq = LinearAdvection(((1.0,),), Float64)
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(EPD2(), MOODu2(2e-4; plateau = 0.0); diagnostics = true),
                                  IMEX_ARS222_Tableau(Float64))
        ts(eq, pg, 0.0, 0.6dx)
        @test pg.core.particle_orders[1:n] == [3, 3, 3, 2, 3, 3, 3, 3, 1, 3, 3, 3, 2, 3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 3]
        # the gradient cache after the step is that of the last stage's state (`cached_gradients` is public)
        G = copy(view(cached_gradients(ts.divergence_interpolator), 1:n))
        g = ts.divergence_interpolator
        for i in 1:n
            update_content!(g, i, ts.stages.Y_stages[3][i], pg.neighbor.ranges[i], pg, ts.stages.Y_stages[3], ts.int_buffer)
        end
        @test view(cached_gradients(g), 1:n) == G
    end
end
