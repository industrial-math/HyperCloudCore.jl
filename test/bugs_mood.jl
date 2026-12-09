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

@testset "MOODu3 and MOODk keep smooth extrema at small scales" begin
    for (T, small) in ((Float32, 1f-24), (Float64, 1e-170))
        pg = make_pg_1d(16; T)
        p = findfirst(x -> iszero(x[1]), pg.core.positions)
        g = CentralDivergence(T, 1, 1, 2)
        for scale in (one(T), small)
            U = [State{1, T}(scale * (1 + x[1]^2)) for x in pg.core.positions]
            cand = State{1, T}(T(1.25) * scale)
            for crit in (MOODu3(zero(T)), MOODk(zero(T)))
                @test !MOOD(crit)(g, p, U[p], pg.neighbor.ranges[p], cand, pg, U)
            end
        end
    end
end
