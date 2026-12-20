@testset "Conservative plain MUSCL weights" begin
    HC = HyperCloudCore
    h = 1 / 12
    equation = DiscreteTransport(Val(2), [(1.0, 0.4), (-0.5, 0.7)])
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 2;
                      randomness = (0.2h, 0.0), rng = MersenneTwister(42), volume_estimator = MLSVolumes(2))
    args = (Float64, 2, 2, 2, NoLimiter(), AlignedRusanovFlux())
    scheme = MUSCL(args...; streamed = true, conservative_plain_weights = true)
    @test_throws ArgumentError MUSCL(args...; conservative_plain_weights = true)
    @test_throws ArgumentError MUSCL(Float64, 2, 2, 3, args[end-1:end]...;
                                     streamed = true, conservative_plain_weights = true)

    ctx = Dict{Symbol, Any}(:D => 2, :M => 2, :T => Float64, :Flux => args[end], :Limiter => args[end-1], :Grid => pg)
    conf = Dict{Symbol, Any}(:order => 2, :streamed => true, :conservative_plain_weights => true)
    @test_throws ArgumentError build_scheme(Val(:WENO), conf, ctx)
    build_adaptivity(Dict(:enabled => true), ctx)
    @test_throws ArgumentError build_scheme(Val(:MUSCL), conf, ctx)
    build_adaptivity(Dict(:enabled => false), ctx)
    @test build_scheme(Val(:MUSCL), conf, ctx) isa MUSCL

    n = pg.meta.N
    vs = pg.core.volumes
    nb = pg.neighbor
    dt = 0.2get_time_step(pg, equation, scheme)
    dw = copy(scheme.dweights)
    base = MUSCL(args...; streamed = true)
    HC.prepare_geometry!(base, pg)
    active = Iterators.flatten(view(nb.ranges, 1:n))
    @test maximum(k -> norm(dw[k] - base.dweights[k]), active) > 0.01
    for i in 1:n
        zeroth = zero(SVector{2, Float64})
        first_moment = zero(SMatrix{2, 2, Float64, 4})
        for k in nb.ranges[i]
            j = nb.indices[k]
            reverse = HC._reverse_slot(nb.indices, nb.ranges, j, i)
            @test norm(vs[i] * dw[k] + vs[j] * dw[reverse]) < 1e-14
            zeroth += dw[k]
            first_moment += dw[k] * transpose(nb.distances[k])
        end
        @test norm(zeroth) < 1e-11
        @test first_moment ≈ one(first_moment) atol = 1e-12
    end

    step = GeneralRKTimeStepper(equation, scheme, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
    constant = State{2, Float64}(1.0, 0.5)
    fill!(pg.rhos, constant)
    step(equation, pg, 0.0, dt)
    @test all(i -> isequal(pg.rhos[i], constant), 1:n)
    for i in 1:n
        x, y = pg.core.positions[i]
        pg.rhos[i] = (x - 0.4)^2 + (y - 0.6)^2 < 0.12 ? constant : 0.5constant
    end
    total() = sum(i -> vs[i] * pg.rhos[i], 1:n)
    before = total()
    drops = 0
    for k in 1:6
        step(equation, pg, (k - 1) * dt, dt)
        drops += count(mood_flags(step))
        @test mood_inadmissible(step) == 0
    end
    @test drops > 0
    @test total() ≈ before atol = 1e-13 rtol = 0
    @test all(k -> isequal(scheme.dweights[k], dw[k]), active)
end

@testset "Conservative projection certifies the original constraints" begin
    HC = HyperCloudCore
    # The periodic normal equations have a redundant row and very small
    # nonzero eigenvalues at long wavelengths on this cloud.
    h = 2 / 100
    geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 3.5h), 1;
                      randomness = (0.1h,), rng = MersenneTwister(10), volume_estimator = MLSVolumes(2))
    m = MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux();
              streamed = true, conservative_plain_weights = true)
    HC.update_size!(m, pg.meta.N)
    HC.prepare_geometry!(m, pg)
    nb = pg.neighbor
    for i in 1:pg.meta.N
        slots = nb.ranges[i]
        @test abs(sum(k -> only(m.dweights[k]), slots)) < 1e-11
        @test sum(k -> only(m.dweights[k] .* nb.distances[k]), slots) ≈ 1 atol = 1e-12
    end

    pg.meta.geometry_version = HC._next_geometry_version!()
    @test_throws "requires a fixed particle cloud" HC.prepare_geometry!(m, pg)

    # Both local stencils span the linear basis, but the shared face cannot
    # have two different magnitudes. The shifted solve must reject this RHS.
    edges = [HC._PlainEdge(1, 2, 1, 1, SVector(1.0, 1.0), SVector(-1.0, 1.0)),
             HC._PlainEdge(1, 0, 2, 0, SVector(1.0, -1.0), SVector(0.0, 0.0)),
             HC._PlainEdge(2, 0, 2, 0, SVector(1.0, 1.0), SVector(0.0, 0.0))]
    faces = fill(SVector(0.0), length(edges))
    rhs = [SMatrix{2, 1}(0.0, 1.0), SMatrix{2, 1}(0.0, 2.0)]
    @test_throws "projection did not satisfy the linear constraints" HC._project_edge_vectors!(
        faces, edges, rhs, [SVector(0.0), SVector(1.0)])
end
