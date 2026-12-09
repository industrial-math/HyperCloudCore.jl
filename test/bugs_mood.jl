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

@testset "MOODu2 compares curvature signs at small scales" begin
    for (T, small) in ((Float32, 1f-24), (Float64, 1e-170))
        S = State{1, T}
        pg = make_pg_1d(16; T)
        p = findfirst(x -> iszero(x[1]), pg.core.positions)
        g = MUSCL(T, 1, 1, 3, NoLimiter(), RusanovFlux())
        update_size!(g, pg.meta.N)
        fill!(pg.core.particle_orders, 3)
        U = [S(small * (1 + x[1]^2)) for x in pg.core.positions]
        for j in 1:pg.meta.N
            x = pg.core.positions[j][1]
            g.gradients[j] = SVector(S(2small * x), S(2small))
        end
        mood = MOOD(MOODu2(T(0.001) * small; plateau = 0))
        @test !mood(g, p, U[p], pg.neighbor.ranges[p], S(T(1.25) * small), pg, U)
    end
end

function nad_implicit_fields(criterion, prev, cand, increment; eq = nothing)
    c = HyperCloudCore
    dx = 0.125
    geom = get_rectangular_domain(Float64, (-1,), (1,); is_periodic = true)
    pg = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 2)
    N = pg.meta.N
    g = CentralDivergence(Float64, 1, 2, 2)
    d = MOODDiagnostics{Float64}(Array, 2)
    work = c.MOODWork(Array; diagnostics = d)
    c.update_size!(work, N)
    fill!(pg.core.particle_orders, 2)
    U = fill(prev, N)
    candidates = copy(U)
    candidates[1] = cand
    parts = ((c.Growable(fill(increment, N)),), (1.0,))
    c.detect_and_drop!(MOOD(EPD1(), criterion; diagnostics = true), work, g, pg, U, candidates, true; eq, parts)
    return mood_diagnostic_fields(d)
end

@testset "MOOD transport reasons use each component's threshold" begin
    S = State{2, Float64}
    f = nad_implicit_fields(MOODNAD(0.0; epsilon = 0), S(1e9, 1), S(1e9 + 1e-4, 2), S(1e-4, 1 - 1e-8))
    reasons = mood_reason_names(f.reasons[1])
    @test f.component[1] == 1
    @test f.transport[1] == 0
    @test :relaxation in reasons
    @test :transport in reasons
end

@testset "Conserved NAD can flag without an equation on KA CPU" begin
    S = State{2, Float64}
    backend = get_backend()
    primitive = OnComponents(MOODNAD(; primitive = true), 1)
    pg = make_pg_1d(16)
    s = State{1, Float64}(1)
    g = CentralDivergence(Float64, 1, 1, 2)
    @test_throws ArgumentError MOOD(primitive)(g, 1, s, pg.neighbor.ranges[1], s, pg, pg.rhos)
    set_backend!(KABackend(HyperCloudCore.KA.CPU()))
    try
        f = nad_implicit_fields(MOODNAD(), S(1, 2), S(1, 3), S(0, 1))
        @test f.component[1] == 2
        @test f.transport[1] == 0
        @test_throws ArgumentError nad_implicit_fields(OnComponents(MOODNAD(; primitive = true), 2),
                                                      S(1, 2), S(1, 3), S(0, 1))
    finally
        set_backend!(backend)
    end
end

HyperCloudCore.is_admissible(::_EntropyTestEq, U::State) = all(isfinite, U)

@testset "Primitive NAD measures transport in primitive variables" begin
    S = State{2, Float64}
    nad = MOODNAD(0.0; epsilon = 0, primitive = true)
    for criterion in (nad, OnComponents(nad, 2))
        f = nad_implicit_fields(criterion, S(1, 2), S(1, 3), S(0, 1); eq = _EntropyTestEq())
        reasons = mood_reason_names(f.reasons[1])
        @test f.component[1] == 2
        @test f.transport[1] == 0
        @test :relaxation in reasons
        @test :transport ∉ reasons
    end
end

@testset "MOODk records the wall tolerance only when used" begin
    c = HyperCloudCore
    bc = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => FixedDirichlet())
    geom = get_rectangular_domain(Float64, (-1,), (1,); bc_map = bc)
    pg = ParticleGrid(geom, (0.125,), ExponentialWeightFunction(1.0, 0.3125), 1)
    g = CentralDivergence(Float64, 1, 1, 2)
    p = findfirst(i -> !pg.core.is_boundary[i] && c._has_boundary_neighbour(pg, pg.neighbor.ranges[i]), 1:pg.meta.N)
    S = State{1, Float64}
    U = [S(2 + x[1]) for x in pg.core.positions]
    cand = S(4)
    crit = MOODk(0.0; rough = 1e6, ratio = -1, relative_wall = 0.02)
    flagged, ev = c._criterion_check(MOOD(crit), g, p, U[p], pg.neighbor.ranges[p], cand, pg, U,
                                     nothing, nothing, c._new_event(true, cand))
    reasons = mood_reason_names(ev.reasons)
    @test flagged
    @test :smooth in reasons
    @test :at_boundary ∉ reasons
end
