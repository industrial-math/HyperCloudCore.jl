@testset "MOODu2 on an empty cloud" begin
    geom = GeometricDomain(Val(:empty), Space{1, Float64}(-1), Space{1, Float64}(1),
                          SVector(true), _ -> false, _ -> 1, Dict{Int, AbstractBoundaryCondition}())
    pg = ParticleGrid(geom, (0.25,), ExponentialWeightFunction(1.0, 0.6), 1)
    eq = make_advection_1d()
    g = CentralDivergence(Float64, 1, 1, 2)
    ts = GeneralRKTimeStepper(eq, g, MOOD(MOODu2(1e-6)), RK1_Euler_Tableau(Float64))
    @test pg.meta.N == 0
    ts(eq, pg, 0.0, 0.1)
    @test isempty(mood_flags(ts))
    @test mood_inadmissible(ts) == 0
end
