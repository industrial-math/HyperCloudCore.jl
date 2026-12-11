# =========================================================================
# REGRESSION TESTS of the review of the performance branch (2026-12-11): each testset fails before its fix and passes
# after it
# =========================================================================

@isdefined(block_pg_1d) || include("block_helpers.jl")

# A very slow scalar transport (a tabulated speed: the block pipeline's upwind loop) and a weight function with small
# weights, for states near `floatmax(Float32)`
struct _RvSlowLinear <: HyperbolicPDE{1, 1, Float32} end
HyperCloudCore.transport_speeds(::_RvSlowLinear, ::Int) = State{1, Float32}(-1.0f-28)
HyperCloudCore.max_eigenvalue(::_RvSlowLinear, ::State, d::Int, shift::Real) = abs(-1.0f-28 - Float32(shift))
HyperCloudCore.flux(::_RvSlowLinear, u::State) = Flux{1, 1, Float32}((-1.0f-28 * u,))
struct _RvLowWeight <: HyperCloudCore.MLSWeightFunction
    base::ExponentialWeightFunction{Float32}
end
HyperCloudCore.get_cutoff(w::_RvLowWeight) = HyperCloudCore.get_cutoff(w.base)
(w::_RvLowWeight)(r2::Real) = 0.05f0 * w.base(r2)
# A scheme defined outside the package that takes EPD2 at its public call and hands the work to MUSCL
struct _RvEPD2Scheme{G} <: DivergenceInterpolator
    muscl::G
end
HyperCloudCore.scheme_order(g::_RvEPD2Scheme) = scheme_order(g.muscl)
HyperCloudCore.uses_slot_buffers(g::_RvEPD2Scheme) = HyperCloudCore.uses_slot_buffers(g.muscl)
HyperCloudCore.update_size!(g::_RvEPD2Scheme, n::Int) = update_size!(g.muscl, n)
HyperCloudCore.prepare_geometry!(g::_RvEPD2Scheme, pg::ParticleGrid) = HyperCloudCore.prepare_geometry!(g.muscl, pg)
HyperCloudCore.order_reach(g::_RvEPD2Scheme, s::EPD2) = order_reach(g.muscl, s)
HyperCloudCore.update_content!(g::_RvEPD2Scheme, i, u, nb, pg, U, ib) = update_content!(g.muscl, i, u, nb, pg, U, ib)
@inline (g::_RvEPD2Scheme)(eq, i, u, nb, pg, U, ib, s::EPD2) = g.muscl(eq, i, u, nb, pg, U, ib, s)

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

    @testset "A scheme defined outside the package gets EPD2 at its call" begin
        # The flux pass handed every scheme the table of EPD2's levels in place of `EPD2`: a scheme that takes `EPD2` at
        # its call (it ran on main) threw a MethodError. The table is MUSCL's alone; the extension gets MUSCL's results.
        function run(g)
            pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true), (0.05,), ExponentialWeightFunction(1.0, 0.175), 1)
            set_ic!(pg, x -> 2 + sinpi(2x))
            eq = LinearAdvection(((1.0,),), Float64)
            ts = GeneralRKTimeStepper(eq, g, MOOD(EPD2(), MOODu1(1e-3)), RK2_SSP_Tableau(Float64))
            ts(eq, pg, 0.0, 0.01)
            return pg.rhos[1:pg.meta.N], ts.work.levels
        end
        u_ext, levels_ext = run(_RvEPD2Scheme(MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())))
        u, levels = run(MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()))
        @test u_ext == u
        @test levels_ext === nothing && levels !== nothing
    end

    @testset "The upwind flux loop keeps the range of the general flux loop (Float32)" begin
        # The loop formed `a (f_up − f_i)`: at states of opposite sign near `floatmax` the difference overflowed where the
        # products of the general loop's `F_num − F_i` are finite (main: 5.65e9 at the particle, the loop: Inf)
        T, N, dx, p = Float32, 20, 8.0f0, 10
        pg = ParticleGrid(get_rectangular_domain(T, (0.0f0,), (N * dx,); is_periodic = true), (dx,),
                          _RvLowWeight(ExponentialWeightFunction(0.01f0, 1.05f0 * dx)), 1)
        for i in 1:N
            pg.core.positions[i] = SVector(4.0f0 * (i - 1))
        end
        pg.neighbor(pg)
        eq = _RvSlowLinear()
        bs = BlockState(eq, pg)
        ts = BlockTimeStepper(eq, MUSCL(T, 1, 1, 2, NoLimiter(), RusanovFlux(); streamed = true, div_order = 1), RK1_Euler_Tableau(T))
        vals = fill(-0.64f0, N)
        vals[[p - 3, p - 1, p + 1, p + 2]] .= 0.34f0
        vals[p - 2] = 0.0f0
        vals[p + 4] = -0.54f0
        for (scale, expected) in ((0.9f0, 5.081083f9), (1.0f0, 5.645648f9))
            for i in 1:N
                bs.data[i] = State{1, T}(floatmax(T) * scale * vals[i])
            end
            pt, ex = HyperCloudCore._OnePart(pg, ts, bs), HyperCloudCore._NoExchange()
            HyperCloudCore._part_begin!(pt, eq, 0.0f0, 1.0f0)
            HyperCloudCore._parts_form_candidate!(ex, (pt,), eq, 1, 1.0f0, 0.0f0)
            HyperCloudCore._parts_rhs!(ex, (pt,), eq, 1, 0.0f0, true)
            rhs = only.(ts.stages.K_E_stages[1][1:N])
            @test all(isfinite, rhs)
            @test rhs[p] ≈ expected rtol = 1.0f-5
        end
    end
end
