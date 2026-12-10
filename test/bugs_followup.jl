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

