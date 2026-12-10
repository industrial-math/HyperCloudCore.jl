@testset "Free-body knots one representable time apart" begin
    for T in (Float32, Float64)
        body = free_body(Cuboid((zero(T),), (one(T),)); mass = 1, center = (0,), gravity = (1,)).motion
        t = T(1.75)
        dt = nextfloat(t) - t
        for _ in 1:5
            advance_body!(body, t, dt, zero(Space{1, T}), SVector{0, T}())
            t = nextfloat(t)
        end
        @test body_history(body).time == vcat(zero(T), [T(1.75) + k * dt for k in 0:4])
        @test body_state(body, t).velocity == Space{1, T}(5dt)

        # An exact retry still replaces the last knot and starts from its incoming velocity.
        advance_body!(body, prevfloat(t), dt, Space{1, T}(2), SVector{0, T}())
        @test length(body_history(body).time) == 6
        @test body_state(body, t).velocity == Space{1, T}(7dt)
    end
end

@testset "An escaping particle cannot block an inflow seed" begin
    h = 0.1
    bc = Dict{Int, AbstractBoundaryCondition}(1 => OutflowBC(), 2 => OutflowBC())
    geom = get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = bc)
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 3.5h), 1; mover = LagrangianMover())
    for i in 1:pg.meta.N
        pg.rhos[i] = State{1, Float64}(1.0)
        pg.core.is_boundary[i] && continue
        x = pg.core.positions[i][1]
        pg.core.positions[i] = Space{1, Float64}(iszero(x) ? -0.002 : x + 0.12 * (1 - x) / 0.9)
    end
    pg.neighbor(pg)
    extra = fill(State{1, Float64}(2.0), pg.meta.N)
    mass_before = interior_mass(pg)
    ad = ParticleAdaptivity(Float64; max_gap = 2.5, min_gap = 0, max_rounds = 1)
    report = adapt_particles!(pg, ad, 2; states = (extra,))
    @test report.escaped == report.seeded == 1
    @test report.seeded_content ≈ State{1, Float64}(h)
    @test interior_mass(pg) ≈ mass_before - report.escaped_content + report.seeded_content
    i = pg.meta.N
    @test pg.core.positions[i] ≈ Space{1, Float64}(0.06)
    @test !pg.core.is_boundary[i] && pg.core.tags[i] == 0 && pg.core.particle_orders[i] == 2
    @test extra[i] == State{1, Float64}(2.0)
end

@testset "Swept volumes reach neighbours across a periodic seam" begin
    h = 0.05
    wf = ExponentialWeightFunction(1.0, 2.5h)
    piece = Moving(Tagged(Cuboid((0.031,), (0.30,)), 3), translating((1.0,)))
    geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - piece;
                           mins = (0.0,), maxs = (1.0,), is_periodic = true)
    pg = ParticleGrid(geom, (h,), wf, 1)
    N = pg.meta.N
    pg.rhos[1:N] .= Ref(State{1, Float64}(1.0))
    x, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
    i = findfirst(p -> p[1] ≈ 0.95, x)
    volume = pg.core.volumes[i]

    # The left face exposes just the quadrature point x = 0.0375.
    offset(p) = p[1] - 0.0375 - round(p[1] - 0.0375)
    S = sum(wf(offset(p)^2) for p in x[.!isb] if abs(offset(p)) <= pg.meta.R)
    share = (h / 2) * wf(offset(x[i])^2) / S
    place_ghosts!(pg, pg.core.positions, 0.0, 0.01)
    pg.neighbor(pg)
    report = sweep_boundaries!(pg, 0.0, 0.01, 1)
    @test report.inserted == report.removed == 0
    @test report.mass_residual ≈ State{1, Float64}(h / 2)
    @test pg.core.volumes[i] - volume ≈ share
end

struct _PeriodicPressureFluid <: HyperbolicPDE{1, 1, Float64} end
HyperCloudCore.wall_traction(::_PeriodicPressureFluid, moments, wall) = moments[1] * wall.normal

@testset "Uniform pressure on a free body near a periodic seam" begin
    h = 0.05
    for a in (0.02, 0.42, 0.80)
        body = free_body(Tagged(Cuboid((a,), (a + 0.18,)), 3); mass = 1.0, center = (a + 0.09,))
        geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - body;
                               mins = (0.0,), maxs = (1.0,), is_periodic = true)
        pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 1)
        N = pg.meta.N
        x, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
        moments = fill(SVector(5.0), N)
        force, _ = body_load(_PeriodicPressureFluid(), pg, body, moments, x, isb, 0.0)
        # (round-off: the one-sided fit of the ghosts, 20 eps at the worst position; a missed periodic image is O(1))
        @test abs(only(force)) <= 32eps(Float64)
    end
end

@testset "A constrained free body keeps clearance from an oblique wall" begin
    h = 0.02
    wall = Tagged(HalfSpace((0.55, 0.55), (1.0, 1.0)), 6)
    rest = intersect(Cuboid((0.0, 0.0), (1.0, 1.0)), wall)
    piece = free_body(Tagged(Ball((0.4, 0.5), 0.06), 5); mass = 1.0, center = (0.4, 0.5),
                      rotate = false, translate = (true, false), velocity = (1.5, 0.0), clearance = 0.08)
    geom = GeometricDomain(rest - piece; mins = (0.0, 0.0), maxs = (1.0, 1.0))
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
    dt = 0.02
    advance_bodies!(nothing, pg, 0.0, dt, _ -> error("unexpected stress evaluation"))
    body = piece.motion
    pose = body(dt)
    @test body_state(body, dt).center[2] == 0.5
    surf = body_surface(piece.shape, h / 2)
    distance = minimum(-signed_distance(rest, HyperCloudCore.body_to_world(pose, y)) for y in surf.points)
    @test distance ≈ body.clearance atol = 1e-14

    advance_bodies!(nothing, pg, dt, dt, _ -> error("unexpected stress evaluation"))
    @test norm(body_state(body, dt).velocity) < 1e-12
end
