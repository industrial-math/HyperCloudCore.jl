@testset "MOODu3 uses the elapsed time of the checked candidate" begin
    C = HyperCloudCore
    eq = IsothermalEuler(1.0)
    dt = 0.01
    dx = 0.05
    geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
    ic(x) = State{2, Float64}(1.0, x[1])
    interp() = MUSCL(Float64, 1, 2, 2, NoLimiter(), RusanovFlux())
    mood = MOOD(EPD1(), MOODu3(0.0; gate = 8, ratio = -1))

    function check_stage_flags(pt)
        pg, stages = pt.pg, pt.ts.stages
        N = pg.meta.N
        p = argmin(i -> abs(pg.core.positions[i][1]), 1:N)
        C._part_begin!(pt, eq, 0.0, dt)
        C.prepare_geometry!(stages.divergence_interpolator, pg)
        if pt isa C._StandardPart
            fill!(stages.divergence_interpolator.gradients, SVector{1}(State{2, Float64}(0, 1)))
        end
        # Both tableaus reach the second stage at c̃₂ = 1/2, so the rate tolerance
        # there is 0.04. SSP2332's implicit abscissa would give only 0.02.
        for (i, increment, flagged) in ((2, 0.03, false), (2, 0.06, true), (stages.num_stages + 1, 0.06, false))
            copyto!(stages.Y_stages[i - 1], 1, stages.rho_n, 1, N)
            cand = C._stage_array(stages, i)
            copyto!(cand, 1, stages.rho_n, 1, N)
            cand[p] += State{2, Float64}(increment, 0)
            C._mood_reset!(stages.work, N)
            C._part_flag_pass!(pt, eq, i, true, dt)
            @test stages.work.triggered[p] == flagged
        end
    end

    # Use the same one-block isothermal Euler / MUSCL / MOODu3 fixture as the
    # block pipeline tests. Supply candidates directly to isolate the flag pass.
    for tableau in (RK4_Classical_Tableau(Float64), IMEX_SSP2332_Tableau(Float64))
        pg = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 2)
        for i in 1:pg.meta.N
            pg.rhos[i] = ic(pg.core.positions[i])
        end
        ts = GeneralRKTimeStepper(eq, interp(), mood, tableau)
        check_stage_flags(C._StandardPart(pg, ts))

        bs = BlockState(eq, pg)
        set_block_states!((x, b) -> ic(x), bs, pg)
        bt = BlockTimeStepper(eq, interp(), mood, (), tableau)
        check_stage_flags(C._OnePart(pg, bt, bs))
    end
end
