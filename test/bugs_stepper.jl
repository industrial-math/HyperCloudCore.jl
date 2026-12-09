# =========================================================================
# REGRESSION TESTS of the bug hunt in the time steppers and the block pipeline (2026-12-09): each testset fails before
# its fix and passes after it
# =========================================================================

@isdefined(block_pg_1d) || include("block_helpers.jl")

@testset "Bug hunt: time steppers and block pipeline" begin
    @testset "A block stepper called with another equation uses that equation's transport speeds" begin
        # The flux pass took the speeds from the stepper's table (made for its own equation) whatever equation the call got:
        # a stepper built for the speeds A and called with B was 1.6 off the stepper built for B
        symA = [(-2.0,), (-1.0,), (1.0,), (2.0,)]
        symB = [(-1.0,), (-0.5,), (0.5,), (1.0,)]
        eqA, eqB = SpeedTransport(DiscreteTransport(Val(2), symA)), SpeedTransport(DiscreteTransport(Val(2), symB))
        N = 40
        ic(x, k) = 1 + 0.5 * exp(-20 * x^2) * k
        function run(eq_ts, eq_call)
            pg = block_pg_1d(N, 2)
            ts = BlockTimeStepper(eq_ts, MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux()), RK3_SSP_Tableau(Float64))
            bs = BlockState(eq_call, pg)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
            advance!((t, d) -> ts(eq_call, pg, bs, t, d), 0.2, 0.3 * (2 / N) / 2.0)
            return copy(view(parent(bs.data), 1:2N))
        end
        @test run(eqA, eqB) == run(eqB, eqB)
    end

    @testset "A step of length zero with implicit sources leaves the state unchanged (both pipelines)" begin
        # The right-hand side of the implicit solve, (U_out − U_in) / (Δt a_ii), was 0 · Inf = NaN at Δt = 0, and the next
        # stage's (Δt a) K_I = 0 · NaN made every interior state NaN
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq8, eq2 = DiscreteTransport(Val(8), sym), DiscreteTransport(Val(2), sym)
        ic(x, k) = 1 + 0.3 * sin(π * x + 0.4k)
        pg = block_pg_1d(30, 8)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{8, Float64}(ntuple(k -> ic(pg.core.positions[i][1], k), 8))
        end
        U0 = pg.rhos[1:pg.meta.N]
        ts = GeneralRKTimeStepper(eq8, MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()),
                                  (MeanRelaxationFull(0.05),), IMEX_ARS222_Tableau(Float64))
        ts(eq8, pg, 0.0, 0.0)
        @test pg.rhos[1:pg.meta.N] == U0
        pgb = block_pg_1d(30, 2)
        tsb = BlockTimeStepper(eq2, MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux()), (BlockSourceTerm(MeanRelaxation(0.05)),),
                               IMEX_ARS222_Tableau(Float64))
        bs = BlockState(eq2, pgb)
        set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pgb)
        B0 = parent(bs.data)[1:4 * pgb.meta.N]
        tsb(eq2, pgb, bs, 0.0, 0.0)
        @test parent(bs.data)[1:4 * pgb.meta.N] == B0
    end
end
