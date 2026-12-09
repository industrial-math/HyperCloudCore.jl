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
end
