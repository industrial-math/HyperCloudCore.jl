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

@testset "A free body with a non-finite or runaway update stops with a clear error" begin
    for T in (Float32, Float64)
        body = free_body(Cuboid((zero(T),), (one(T),)); mass = 0.25, center = (0,)).motion
        nosuch = SVector{0, T}()
        # a finite load is recorded as before
        advance_body!(body, zero(T), T(0.1), Space{1, T}(1), nosuch; label = "piece 1, tag 3", max_move = 10)
        advance_body!(body, T(0.1), T(0.1), Space{1, T}(1), nosuch; label = "piece 1, tag 3", max_move = 10)
        @test length(body_history(body).time) == 2
        # a non-finite load: an error naming the body, its mass and the docs, and the record untouched
        for bad in (T(NaN), T(Inf))
            err = try
                advance_body!(body, T(0.1), T(0.1), Space{1, T}(bad), nosuch; label = "piece 1, tag 3"); nothing
            catch e
                e
            end
            @test err isa ErrorException
            msg = err.msg
            @test occursin("piece 1, tag 3", msg) && occursin("mass 0.25", msg) && occursin("non-finite", msg)
            @test occursin("t = 0.1", msg) && occursin("Moving Boundaries", msg) && occursin("Limits", msg)
            @test length(body_history(body).time) == 2
        end
        # a runaway velocity: more than `max_move` in one step
        err = try
            advance_body!(body, T(0.1), T(0.1), Space{1, T}(1e6), nosuch; label = "piece 1", max_move = 10); nothing
        catch e
            e
        end
        @test err isa ErrorException && occursin("runaway", err.msg) && occursin("mass 0.25", err.msg)
        @test length(body_history(body).time) == 2
        # the error comes before the clearance limit sees the velocity
        called = Ref(false)
        @test_throws ErrorException advance_body!(body, T(0.1), T(0.1), Space{1, T}(NaN), nosuch;
                                                  limit = (X, R, V, W) -> (called[] = true; V))
        @test !called[]
        # without `max_move` there is no bound (direct calls keep their behaviour)
        advance_body!(body, T(0.1), T(0.1), Space{1, T}(1e6), nosuch)
        @test length(body_history(body).time) == 2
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
    report = sweep_boundaries!(pg, 0.01, 1)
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
        @test abs(only(force)) <= 16eps(Float64)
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

@testset "Guided clearance in a cuboid chamber" begin
    # `steps` steps of `dt` without a load from the centre `X`: the gaps `gap(X)` (the start first), the velocities
    # of the steps and the one the body keeps
    function guided(shape::AbstractShape{D, T}, rest, X, V, gap; translate, clearance, h, dt = 0.01, steps = 20) where {D, T}
        lo, hi = bounding_box(shape)
        body = free_body(Tagged(shape, 5); mass = 1.0, center = Tuple((lo + hi) / 2), rotate = false, translate, clearance).motion
        surf = body_surface(shape, T(h))
        R, W = one(SMatrix{D, D, T}), zero(body.W0)
        X, V = SVector{D, T}(X), SVector{D, T}(V)
        gaps, Vs = [gap(X)], typeof(V)[]
        for _ in 1:steps
            Vstep, V = HyperCloudCore._keep_clearance(body, surf, rest, X, R, V, W, T(dt))
            X += T(dt) * Vstep
            push!(gaps, gap(X)); push!(Vs, Vstep)
        end
        return (; gaps, Vs, V)
    end
    chamber = Cuboid((0.0, 0.0), (0.25, 1.0))
    slab(a, b) = Cuboid((a, 0.45), (b, 0.55))
    lid(X) = 1 - 0.05 - X[2]
    ground(X) = X[2] - 0.05
    along_y = (translate = (false, true), clearance = 0.02, h = 0.0125)

    # One step from just outside the clearance ends on it (the full-width slab went on to 0.01985), up and down, with
    # the sides at gap 0, inside the clearance and outside it
    for inset in (0.0, 0.01, 0.03), (y, v, gap) in ((0.95 - 0.0201, 0.05, lid), (0.05 + 0.0201, -0.05, ground))
        r = guided(slab(inset, 0.25 - inset), chamber, (0.125, y), (0.0, v), gap; along_y..., dt = 0.005, steps = 1)
        @test r.gaps[end] ≈ 0.02 atol = 1e-14
        @test r.Vs[1] ≈ SVector(0.0, sign(v) * 0.02) atol = 1e-11
        @test iszero(r.V)
    end
    # a body that starts inside the clearance is still moved out once, and keeps none of it
    r = guided(slab(0.0, 0.25), chamber, (0.125, 0.95 - 0.01), (0.0, 0.0), lid; along_y..., dt = 0.005, steps = 3)
    @test r.gaps[2:end] ≈ fill(0.02, 3) atol = 1e-13
    @test iszero(r.V) && all(v -> norm(v) < 1e-10, r.Vs[2:end])

    # A correction after the trial pose approaches the lid clearance from
    # inside it preserves the body's velocity directed away from the lid.
    r = guided(slab(0.0, 0.25), chamber, (0.125, 0.94), (0.0, -0.1), lid;
               along_y..., dt = 0.005, steps = 1)
    @test r.gaps[end] ≈ 0.02
    @test r.V == SVector(0.0, -0.1)

    # Approach and stop: never closer than the clearance, no step longer than the approach's, at rest afterwards
    up = (0.0, 0.5)
    for (name, shape, rest, X, V, gap, kw) in (
            ("up", slab(0.0, 0.25), chamber, (0.125, 0.9), up, lid, along_y),
            ("down", slab(0.0, 0.25), chamber, (0.125, 0.1), (0.0, -0.5), ground, along_y),
            ("Float32", Cuboid((0.0f0, 0.45f0), (0.25f0, 0.55f0)), Cuboid((0.0f0, 0.0f0), (0.25f0, 1.0f0)), (0.125, 0.9), up, lid, along_y),
            # every point of the lid's side is nearer to a side wall than the clearance
            ("channel narrower than two clearances", Cuboid((0.0, 0.45), (0.03, 0.55)), Cuboid((0.0, 0.0), (0.03, 1.0)),
             (0.015, 0.9), up, lid, (; along_y..., h = 0.005)),
            ("wider than the chamber", slab(-0.06, 0.31), chamber, (0.125, 0.9), up, lid, along_y),
            # the sides' normals have a round-off component along the free axis
            ("turned chamber", Cuboid((-0.55, 0.0), (-0.45, 0.25)), Rotated(chamber, pi / 2; center = (0.0, 0.0)),
             (-0.9, 0.125), (-0.5, 0.0), X -> 0.95 + X[1], (; along_y..., translate = (true, false))),
            # 3-D, one axis locked: the edge between two walls, along both free axes
            ("3-D", Cuboid((0.0, 0.2, 0.2), (0.2, 0.3, 0.3)), Cuboid((0.0, 0.0, 0.0), (0.2, 0.6, 0.6)), (0.1, 0.5, 0.5),
             (0.0, 0.5, 0.5), X -> 0.55 - max(X[2], X[3]), (translate = (false, true, true), clearance = 0.03, h = 0.02)))
        @testset "$name" begin
            r = guided(shape, rest, X, V, gap; kw...)
            tol = 100 * eps(eltype(shape))
            @test minimum(r.gaps) >= kw.clearance - tol
            @test r.gaps[end] ≈ kw.clearance atol = tol
            @test maximum(norm, r.Vs) <= norm(V) * (1 + tol)
            @test norm(r.V) <= tol && norm(r.Vs[end]) <= tol / 0.01
        end
    end

    # Both ends of a 3-D piston with two locked axes, in both precisions.
    for T in (Float32, Float64), sign in (-1, 1)
        shape = Cuboid(T.((0, 0, 0.45)), T.((0.25, 0.25, 0.55)))
        rest = Cuboid(T.((0, 0, 0)), T.((0.25, 0.25, 1)))
        gap(X) = sign == 1 ? T(0.95) - X[3] : X[3] - T(0.05)
        r = guided(shape, rest, (0.125, 0.125, 0.5 + 0.4sign), (0, 0, 0.5sign), gap;
                   translate = (false, false, true), clearance = 0.02, h = 0.025)
        @test minimum(r.gaps) >= T(0.02) - 8eps(T)
        @test r.gaps[end] ≈ T(0.02) atol = 8eps(T)
        @test iszero(r.V)
    end

    # Rotating the body changes the sampled end extent; only translation is corrected.
    shape = slab(0.0, 0.25)
    body = free_body(shape; mass = 1, center = (0.125, 0.5), inertia = 1,
                     translate = (false, true), clearance = 0.02).motion
    surf = body_surface(shape, 0.005)
    X, V = SVector(0.125, 0.925), SVector(0.0, 0.5)
    R, W, dt = one(SMatrix{2, 2, Float64}), SVector(10.0), 0.01
    Vstep, Vkept = HyperCloudCore._keep_clearance(body, surf, chamber, X, R, V, W, dt)
    Re = HyperCloudCore._rotation(dt * W, Val(2)) * R
    @test maximum(y -> (X + dt * Vstep + Re * (y - body.com))[2], surf.points) ≈ 0.98
    @test Vstep[2] < 0 && iszero(Vkept)

    # Prescribed chamber at the end of the step, with an overwide piston
    # already through the closest side faces and the approaching lid.
    moving = Moving(Tagged(Cuboid((0., 0.), (0.25, 0.5501)), 3), translating((0., -0.05)))
    overwide = slab(-0.06, 0.31)
    piston = free_body(Tagged(overwide, 5); mass = 1, center = (0.125, 0.5),
                       translate = (false, true), rotate = false, clearance = 0.02)
    geom = GeometricDomain(moving - piston; mins = (0., -0.1), maxs = (0.25, 0.65))
    rest = HyperCloudCore._surroundings(geom, piston, HyperCloudCore._ClearanceTimes(0., 0.005))
    r = guided(overwide, rest, (0.125, 0.5), (0., 0.), X -> 0.5501 - 0.05 * 0.005 - X[2] - 0.05;
               along_y..., steps = 1, dt = 0.005)
    @test r.Vs[1][2] ≈ -4.03 atol = 1e-12
    @test r.gaps[end] ≈ 0.02
    @test iszero(r.V)

    # Insufficient height along the free axis. The best common gap is 0.01.
    r = @test_logs (:warn, r"cannot fit at the requested clearance") guided(
        slab(0.0, 0.25), Cuboid((0.0, 0.0), (0.25, 0.12)), (0.125, 0.055), (0.0, 0.0), X -> X[2] - 0.05;
        along_y..., steps = 3)
    @test r.gaps[2:end] ≈ fill(0.01, 3)
    @test iszero(r.V)

    # Even motion away from the single violated face is cancelled when the
    # opposing clearances cannot both be met.
    r = guided(slab(0.0, 0.25), Cuboid((0.0, 0.0), (0.25, 0.12)), (0.125, 0.045), (0.0, 0.1), ground;
               along_y..., dt = 0.005, steps = 1)
    @test r.gaps[end] ≈ 0.01
    @test iszero(r.V)

    # The warning uses chamber-sized lengths even when the Float32 chamber
    # is far from the origin. Its two sampled gaps can differ by one ulp.
    offset = 32768f0
    short32 = Cuboid((0f0, offset), (0.25f0, offset + 0.12f0))
    piston32 = Cuboid((0f0, 0.45f0), (0.25f0, 0.55f0))
    r = @test_logs (:warn, r"cannot fit at the requested clearance") guided(
        piston32, short32, (0.125, offset + 0.055f0), (0, 0), X -> X[2] - offset;
        along_y..., dt = 0.005, steps = 1)
    @test r.gaps[end] ≈ (short32.maxs[2] - offset) / 2 atol = eps(offset) / 2
    @test iszero(r.V)

    # A sampled deficit of a few epsilons of the chamber extent is round-off.
    height = 0.25f0 - 4eps(0.25f0)
    @test_logs guided(Cuboid((0f0, 0f0), (0.25f0, 0.1875f0)), Cuboid((0f0, 0f0), (0.25f0, height)),
                      (0.125, height / 2), (0, 0), X -> X[2]; along_y..., clearance = 0.03125f0, steps = 1)

    # End faces are treated as planes. The upright of this L-shaped body
    # is wholly beyond the locked side and still sets the upper bound.
    arm = union(slab(-0.07, 0.25), Cuboid((-0.07, 0.5), (-0.03, 0.82)))
    r = guided(arm, chamber, (0.09, 0.815), (0.0, 0.0), X -> 1 - (X[2] + 0.185);
               along_y..., dt = 0.005, steps = 1)
    @test r.Vs[1][2] ≈ -4.0
    @test r.gaps[end] ≈ 0.02
    @test iszero(r.V)

    # A large Float32 clearance at a single orthogonal wall used to stall the
    # ray march once the increment fell below half an ulp of its position.
    shape32 = Cuboid((0f0, 0f0), (0.125f0, 0.125f0))
    plane32 = HalfSpace((0f0, 0f0), (-1f0, 0f0))
    large = free_body(shape32; mass = 1, center = (0.0625f0, 0.0625f0), rotate = false,
                      translate = (false, true), clearance = 10000f0).motion
    sf32 = HyperCloudCore.BodySurface([SVector(0f0, 0.125f0)], [SVector(0f0, 1f0)], [1f0], 1f0 / 256)
    Vlarge = SVector(0f0, 0.5f0)
    @test HyperCloudCore._keep_clearance(large, sf32, plane32, large.com, one(SMatrix{2, 2, Float32}),
                                        Vlarge, large.W0, 0.01f0) === (Vlarge, Vlarge)

    # The nearest-wall rule still applies to non-cuboid chambers.
    function nearest_rule(shape::AbstractShape{D, T}, rest, X, V; h = 0.005) where {D, T}
        lo, hi = bounding_box(shape)
        body = free_body(shape; mass = 1, center = Tuple((lo + hi) / 2), rotate = false,
                         translate = ntuple(i -> i != 1, D), clearance = 0.02).motion
        surf = body_surface(shape, T(h))
        args = (body, surf, rest, X, one(SMatrix{D, D, T}), V, body.W0, T(0.01))
        result = HyperCloudCore._keep_clearance(args...)
        @test result === HyperCloudCore._keep_clearance_nearest(args...)
        return result
    end
    for angle in (10, 15, 29, 45)
        n = (cosd(angle), sind(angle))
        wall = HalfSpace((0.25, 0.55 + 0.0201 / n[2]), n)
        rest = intersect(chamber, wall)
        # Compare inside the range where the old ray found an inclined wall,
        # as well as at the initial position from the review reproducer.
        for y in (0.5, 0.55, 0.57)
            nearest_rule(slab(0.0, 0.25), rest, SVector(0.125, y), SVector(0.0, 0.2))
        end
    end
    c3 = Cuboid((0., 0., 0.), (0.25, 1., 1.))
    s3 = Cuboid((0., 0.45, 0.45), (0.25, 0.55, 0.55))
    n3 = SVector(cosd(35), sind(35) / sqrt(2), sind(35) / sqrt(2))
    wall3 = HalfSpace(Tuple(SVector(0.25, 0.55, 0.55) + 0.0201n3), Tuple(n3))
    for y in (0.5, 0.521)
        nearest_rule(s3, intersect(c3, wall3), SVector(0.125, y, y), SVector(0., 0.35, 0.35); h = 0.0125)
    end
    nearest_rule(s3, Rotated(c3, (0., 0., 1.), pi / 6), SVector(0.125, 0.5, 0.5), SVector(0., 0.35, 0.35))
    neck = union(chamber, Cuboid((0.1, 0.9), (0.15, 1.6)))
    for inset in (0., 0.01), y in (1.125, 1.206)
        rod = union(slab(0.0, 0.25), Cuboid((0.1 + inset, 0.5), (0.15 - inset, 1.2)))
        nearest_rule(rod, neck, SVector(0.125, y), SVector(0., 0.5))
    end
    obstacle = Ball((-0.012, 0.55 + sqrt(0.041^2 - 0.012^2)), 0.02)
    small = slab(0.0, 0.03)
    V = SVector(0., 0.01)
    @test nearest_rule(small, chamber - obstacle, SVector(0.015, 0.5), V; h = 0.002) === (V, V)

    # Pin the round-off allowance and the nearby-side guard independently of
    # whether the nearest-wall calculation gives the same displacement.
    b32 = Cuboid((0f0, 0f0), (0.25f0, 1f0))
    R32 = one(SMatrix{2, 2, Float32})
    X32, v32 = SVector(0.125f0, 0.9299f0), SVector(0f0, 0.05f0)
    for (inset, tilt, use_box) in ((0f0, 4eps(Float32), true), (0f0, 12eps(Float32), false), (0.03f0, 0f0, false))
        s32 = Cuboid((inset, 0.45f0), (0.25f0 - inset, 0.55f0))
        b = free_body(s32; mass = 1, center = (0.125f0, 0.5f0), rotate = false,
                      translate = (false, true), clearance = 0.02f0).motion
        rest = Rotated(b32, tilt; center = (0.125f0, 0.5f0))
        result = HyperCloudCore._keep_clearance_box(b, body_surface(s32, 0.0125f0), rest, X32, R32, v32, b.W0, 0.005f0)
        @test (result !== nothing) == use_box
    end

    # No wall orthogonal to the free axis: every surface point keeps the clearance, as for a body free along both axes,
    # also those of the sides (the nearest ones to a steep wall)
    box = Cuboid((0.42, 0.42), (0.58, 0.58))
    body = free_body(Tagged(box, 5); mass = 1.0, center = (0.5, 0.5), rotate = false, translate = (false, true), clearance = 0.04).motion
    surf = body_surface(box, 0.0125)
    for a in (pi / 18, 17pi / 18, 19pi / 18, 35pi / 18)
        n = SVector(cos(a), sin(a))
        wall = HalfSpace(Tuple(0.5 .+ 0.3n), Tuple(n))
        gap(X) = minimum(-signed_distance(wall, X + y - body.com) for y in surf.points)
        X = SVector(0.5, 0.5); X += SVector(0.0, (gap(X) - 0.045) / n[2])
        V = SVector(0.0, 0.01 / n[2]) / 0.01
        Vstep, Vkept = HyperCloudCore._keep_clearance(body, surf, wall, X, one(SMatrix{2, 2, Float64}), V, zero(body.W0), 0.01)
        @test gap(X + 0.01V) < 0.04
        @test gap(X + 0.01Vstep) ≈ 0.04 atol = 1e-13
        @test norm(Vkept) < 1e-12
    end

    # Float32 reproducer for a fully free body: reordering the arithmetic in
    # the unconstrained scan changed both the step and the stored velocity.
    square = Cuboid((0.4f0, 0.4f0), (0.6f0, 0.6f0))
    free = free_body(square; mass = 1, center = (0.5, 0.5), inertia = 1, clearance = 0.04).motion
    sf = body_surface(square, 0.033)
    rot = SMatrix{2, 2, Float32}(0.8748884, 0.4843245, -0.4843245, 0.8748884)
    V32 = SVector(0f0, -0.2f0)
    @test HyperCloudCore._keep_clearance(free, sf, Cuboid((0f0, 0f0), (1f0, 1f0)),
                                        SVector(0.5f0, 0.16992992f0), rot, V32, SVector(0f0), 0.01f0) === (V32, V32)

    # through the stepper's entry point, on a grid whose two chambers the slab separates
    h = 0.025
    piece = free_body(Tagged(slab(0.0, 0.25), 5); mass = 0.25, center = (0.125, 0.5), rotate = false,
                      translate = (false, true), velocity = (0.0, 2.0), clearance = 0.02)
    pg = ParticleGrid(GeometricDomain(chamber - piece; mins = (0.0, 0.0), maxs = (0.25, 1.0)), (h, h),
                      ExponentialWeightFunction(1.0, 2.5h), 1)
    for k in 0:29
        advance_bodies!(nothing, pg, 0.01k, 0.01, _ -> error("unexpected stress evaluation"))
    end
    @test body_state(piece.motion, 0.3).center[2] ≈ 0.93 atol = 1e-13
    @test all(v -> -1e-10 < v[2] < 2 + 1e-10, piece.motion.V) && iszero(piece.motion.Vc[end])

    # With both side gaps wider than the clearance, the nearest-wall
    # correction used to drive a stationary piston through the floor.
    shallow = Cuboid((0.0, 0.0), (0.25, 0.115))
    piece = free_body(Tagged(Cuboid((0.03, 0.005), (0.22, 0.105)), 5); mass = 1,
                      center = (0.125, 0.055), rotate = false, translate = (false, true), clearance = 0.02)
    h = 0.0025
    pg = ParticleGrid(GeometricDomain(shallow - piece; mins = (0.0, 0.0), maxs = (0.25, 0.115)), (h, h),
                      ExponentialWeightFunction(1.0, 2.5h), 1)
    dt = 0.005
    @test_logs (:warn, r"cannot fit at the requested clearance") advance_bodies!(nothing, pg, 0.0, dt, _ -> error("unexpected stress evaluation"))
    b = piece.motion
    @test body_state(b, dt).center[2] ≈ 0.0575
    @test minimum(y -> HyperCloudCore.body_to_world(b(dt), y)[2], b.surface.points) ≈ 0.0075
    @test iszero(b.Vc[end])
end
