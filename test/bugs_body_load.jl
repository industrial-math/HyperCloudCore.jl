@isdefined(block_pg_1d) || include("block_helpers.jl")

# The load of the fluid on a free body is the traction of the state the wall's condition gives at the wall (the body's
# ghosts), not of the fit of the interior particles: a wall that emits (a diffuse kinetic wall) makes the force, and the
# interior state of a uniform gas has none.

# A diffusely emitting wall for the 1-D transport gas: the components moving into the wall (relative to it) keep the
# mirrored value, the others come back with one shared value that returns the mass flux the gas sends
struct _EmitOp end
@inline function (::_EmitOp)(eq::DiscreteTransport{1, M, T, 1, L}, U::State{M, T}, wall) where {M, T, L}
    n, w = wall.normal[1], wall.velocity[1]
    sent = zero(T); back = zero(T)
    @inbounds for k in 1:M
        c = (eq.speeds[k][1] - w) * n
        c > zero(T) ? (sent += c * U[k]) : (back -= c)
    end
    ρw = back > zero(T) ? sent / back : zero(T)
    return State{M, T}(ntuple(k -> ((@inbounds eq.speeds[k][1]) - w) * n > zero(T) ? U[k] : ρw, Val(M)))
end

@testset "A slab held in a drifting transport gas: its load is the momentum the gas loses" begin
    sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq  = DiscreteTransport(Val(8), sym)
    h   = 1 / 40
    # a free body that may not move (its load is recorded all the same), in a periodic tube: gas and body are closed
    slab = free_body(Tagged(Cuboid((0.4,), (0.6,)), 3); mass = 0.5, center = (0.5,), translate = false)
    geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - slab; mins = (0.0,), maxs = (1.0,), is_periodic = true,
                           bc_map = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(_EmitOp())))
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 8)
    for i in 1:pg.meta.N                                                  # a uniform gas drifting to the right
        pg.rhos[i] = State{8, Float64}(ntuple(k -> 1.0 + 0.25 * sym[k][1], 8))
    end
    ts  = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()), RK2_SSP_Tableau(Float64))
    gas = () -> sum(pg.core.volumes[i] * sum(sym[k][1] * pg.rhos[i][k] for k in 1:8) for i in 1:pg.meta.N if !pg.core.is_boundary[i])
    P0  = gas()
    dt  = 0.3 * h / 2.0
    advance!((t, d) -> ts(eq, pg, t, d), 0.1, dt)
    body = only(free_bodies(pg))
    F = body_history(body).force
    # The uniform gas against a wall that returns what it receives: on the face the gas drifts onto, the incident half
    # Σ_{v>0} v² f = 10.625 and the emission 1.375 Σ_{v<0} v² = 10.3125 push; on the other face 4.375 + 4.6875 push back.
    # The first load is this, from the ghosts the conditions give the initial state (the interior fit of the uniform gas
    # had no force at all, and 1.78 at the second step).
    @test F[1][1] ≈ 11.875 rtol = 1e-12
    @test all(f -> 11 < f[1] < 12.5, F)
    # what the body takes is what the gas loses, up to the discretisation of the wall (0.98; 0.76 with the interior fit,
    # whose load grew from 0 as the gas next to the wall took up what the wall emits)
    @test 0.97 < dt * sum(f -> f[1], F) / (P0 - gas()) < 1.01
    @test body_state(body, 0.1).center[1] == 0.5
end

@testset "A light free slab in a drifting transport gas stops with an error, not an InexactError" begin
    # k dt / M > 2: the explicit update of a body of 0.002 in a gas of 0.2 per slab grows by a factor ~ -2.5 per step
    # (before the guard it ended as `InexactError: Int64(6.3e37)` in an index conversion); a body of 0.05 is stable
    sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq  = DiscreteTransport(Val(8), sym)
    h   = 1 / 40
    function run_slab(mass)
        slab = free_body(Tagged(Cuboid((0.4,), (0.6,)), 3); mass, center = (0.5,))
        geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - slab; mins = (0.0,), maxs = (1.0,), is_periodic = true,
                               bc_map = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(_EmitOp())))
        pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 8)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{8, Float64}(ntuple(k -> 1.0 + 0.25 * sym[k][1], 8))
        end
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()), RK2_SSP_Tableau(Float64))
        advance!((t, d) -> ts(eq, pg, t, d), 0.1, 0.3 * h / 2.0)
        return only(free_bodies(pg))
    end
    err = try
        run_slab(0.002); nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("piece 1, tag 3", err.msg) && occursin("mass 0.002", err.msg) && occursin("runaway", err.msg)
    @test occursin("k Δt / M > 2", err.msg) && occursin("Moving Boundaries", err.msg)
    @test isfinite(body_state(run_slab(0.05), 0.1).velocity[1])
end

# A fluid whose wall traction is its one moment times the wall normal: a uniform pressure
struct _PressureProbe{T} <: HyperbolicPDE{2, 1, T} end
HyperCloudCore.wall_traction(::_PressureProbe, m, wall) = m[1] * wall.normal

@testset "Uniform pressure on a thin slab and an L-shaped body: no force, no torque (Float32, Float64)" begin
    # The fit of the ghosts at a facet of a slab thinner than the spacing: its ghosts form one column, collinear, and in
    # Float32 the normal matrix of the affine fit was not singular by round-off (x-force −0.50, torque 0.019 under a
    # pressure of 5 on a body of perimeter 0.5; −2.68 at one facet)
    for T in (Float32, Float64)
        thin = Cuboid((T(0.42), T(0.40)), (T(0.46), T(0.61)))
        ell  = union(Cuboid((T(0.34), T(0.35)), (T(0.60), T(0.46))), Cuboid((T(0.49), T(0.39)), (T(0.60), T(0.65))))
        for shape in (thin, ell)
            body = free_body(Tagged(shape, 7); mass = 1, center = (0.5, 0.5), rotate = false)
            geom = GeometricDomain(Cuboid((zero(T), zero(T)), (one(T), one(T)); open = true) - body;
                                   mins = (0, 0), maxs = (1, 1), is_periodic = true)
            pg = ParticleGrid(geom, (T(0.05), T(0.05)), ExponentialWeightFunction(one(T), T(0.125)), 1)
            N  = pg.meta.N
            x, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
            F, τ = body_load(_PressureProbe{T}(), pg, body, fill(SVector(T(5)), N), x, isb, zero(T))
            @test norm(F) <= 100 * eps(T) * 5 && norm(τ) <= 100 * eps(T) * 5
            # a 2-D transport gas at rest, the same state at every particle (its stress: the pressure 2 on every wall)
            eq = DiscreteTransport(Val(4), [(1, 0), (-1, 0), (0, 1), (0, -1)]; T = T)
            m  = stress_moments(eq, State{4, T}(1, 1, 1, 1))
            F, τ = body_load(eq, pg, body, fill(m, N), x, isb, zero(T))
            @test norm(F) <= 100 * eps(T) * 2 && norm(τ) <= 100 * eps(T) * 2
        end
    end
end

@testset "The fit at a facet changes continuously as a particle crosses the reach" begin
    # (a ghost that left the reach changed the load of a facet from 8 to 0 in a displacement of 2e-5)
    r   = 0.2
    pos = [SVector(0.05, 0.02), SVector(0.1, -0.08), SVector(-0.07, 0.03), SVector(0.0, 0.0)]
    val = [SVector(1.0), SVector(2.0), SVector(1.5), SVector(9.0)]
    fit(p) = begin
        pos[end] = p
        bins = HyperCloudCore._bin_points(pos, falses(4), 4, SVector(-1.0, -1.0), SVector(1.0, 1.0), r, SVector(0.0, 0.0), SVector(0.0, 0.0))
        first(HyperCloudCore._fit_at(bins, pos, val, SVector(0.0, 0.0), r, 1))
    end
    @test abs(fit(SVector(0.0, r - 1e-6))[1] - fit(SVector(0.0, r + 1e-6))[1]) < 1e-4
    # three collinear particles span one direction: the fit there is linear along it, the mean across it (in Float32
    # too, where round-off made the normal matrix of the old fit look regular)
    for T in (Float32, Float64)
        p = [SVector{2, T}(0.1, y) for y in (-0.1, 0.0, 0.1)]
        v = [SVector(T(1) + 3y) for (_, y) in p]
        bins = HyperCloudCore._bin_points(p, falses(3), 3, SVector{2, T}(-1, -1), SVector{2, T}(1, 1), T(0.3), SVector{2, T}(0, 0), SVector{2, T}(0, 0))
        x = SVector{2, T}(0, 0.05)
        @test first(HyperCloudCore._fit_at(bins, p, v, x, T(0.3), 1))[1] ≈ T(1.15) rtol = 10eps(T)
        keep(i) = i == 2 ? T(0.8) : one(T)
        idx, ws, sw = HyperCloudCore._fit_row(bins, p, x, T(0.3), keep)
        expected, expected_sw = HyperCloudCore._fit_at(bins, p, v, x, T(0.3), 1, keep)
        @test sum(w * v[i] for (i, w) in zip(idx, ws)) ≈ expected rtol = 10eps(T)
        @test sw === expected_sw
        @test HyperCloudCore._fit_row(bins, p, SVector{2, T}(0.7, 0.7), T(0.3)) === nothing
    end
end

@testset "A free piston: the load of every step from the ghosts of its start, nothing else changed (both pipelines)" begin
    sym  = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq_f = DiscreteTransport(Val(8), sym)
    eq_b = DiscreteTransport(Val(2), sym)
    h    = 0.025
    tube() = intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), free_body(Tagged(HalfSpace((1.0,), (1.0,)), 2); mass = 2.0, center = (1.0,)))
    bcm() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp()))
    ic(x, k) = 1 + 0.2 * sin(4x[1] + k)
    function piston()
        pg_f = ParticleGrid(GeometricDomain(tube(); mins = (0.0,), maxs = (1.5,), bc_map = bcm()), (h,), ExponentialWeightFunction(1.0, 2.5h), 8)
        pg_b = ParticleGrid(GeometricDomain(tube(); mins = (0.0,), maxs = (1.5,), bc_map = bcm()), (h,), ExponentialWeightFunction(1.0, 2.5h), 2)
        for i in 1:pg_f.meta.N
            pg_f.rhos[i] = State{8, Float64}(ntuple(k -> ic(pg_f.core.positions[i], k), 8))
        end
        bs = BlockState(eq_b, pg_b)
        set_block_states!((x, b) -> State{2, Float64}(ic(x, 2b - 1), ic(x, 2b)), bs, pg_b)
        ts_f = GeneralRKTimeStepper(eq_f, MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()), RK2_SSP_Tableau(Float64))
        ts_b = BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux()), RK2_SSP_Tableau(Float64))
        return pg_f, pg_b, bs, ts_f, ts_b
    end
    # a step of length zero changes no particle (the conditions for the load ran on a copy; they were written into the
    # state before the first step, 0.14 in the distribution of a free body's gas)
    pg_f, pg_b, bs, ts_f, ts_b = piston()
    U0, B0 = pg_f.rhos[1:pg_f.meta.N], parent(bs.data)[1:4 * pg_b.meta.N]
    ts_f(eq_f, pg_f, 0.0, 0.0)
    ts_b(eq_b, pg_b, bs, 0.0, 0.0)
    @test pg_f.rhos[1:pg_f.meta.N] == U0 && parent(bs.data)[1:4 * pg_b.meta.N] == B0
    # every step's load is that of the ghosts the conditions give the state at its start: also the second step (the
    # first leaves one knot), and the steps after a sweep, whose ghosts in the state were interpolated
    pg_f, pg_b, bs, ts_f, ts_b = piston()
    bf, bb = only(free_bodies(pg_f)), only(free_bodies(pg_b))
    dt = 0.3 * h / 2.0
    swept = 0
    for k in 0:23
        t = k * dt
        N = pg_f.meta.N
        buf = copy(pg_f.rhos)
        HyperCloudCore.apply_boundary_conditions!(pg_f, buf, ts_f, eq_f, t, pg_f.rhos)
        F, _ = body_load(eq_f, pg_f, only(pg_f.geometry.pieces), [stress_moments(eq_f, buf[i]) for i in 1:N],
                         pg_f.core.positions[1:N], pg_f.core.is_boundary[1:N], t)
        stale = maximum(i -> norm(buf[i] - pg_f.rhos[i]), 1:N) > 1e-8
        swept += stale
        ts_f(eq_f, pg_f, t, dt)
        ts_b(eq_b, pg_b, bs, t, dt)
        @test body_history(bf).force[end] ≈ F rtol = 1e-12
        @test body_history(bb).force[end] ≈ F rtol = 1e-11
    end
    @test swept > 1                         # (the state's ghosts were not those of its conditions at some steps)
    @test body_state(bf, 24dt).center[1] > 1.0 + h
end

@testset "With MOOD: the load from the ghosts at the scheme's orders; the gas and the orders as at a piece held at rest" begin
    sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq  = DiscreteTransport(Val(8), sym)
    h   = 1 / 40
    dt  = 0.3 * h / 2.0
    function run(piece)
        geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - piece; mins = (0.0,), maxs = (1.0,), is_periodic = true,
                               bc_map = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(_EmitOp())))
        pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 8)
        for i in 1:pg.meta.N
            x = pg.core.positions[i][1]
            pg.rhos[i] = State{8, Float64}(ntuple(k -> 1.0 + 0.25 * sym[k][1] + (abs(x - 0.25) < 0.1 ? 0.5 : 0.0), 8))
        end
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 8, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
        orders, fresh = Int[], SVector{1, Float64}[]
        for k in 0:15
            N, t = pg.meta.N, k * dt
            # the load of the ghosts the conditions give the state, at the orders of the step's start (the maximum; a
            # ghost's fit is capped by its donor's order), evaluated on a copy
            o = pg.core.particle_orders[1:N]
            fill!(view(pg.core.particle_orders, 1:N), 3)
            buf = copy(pg.rhos)
            HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, t, pg.rhos)
            copyto!(pg.core.particle_orders, 1, o, 1, N)
            piece isa Moving && piece.motion isa RigidBody &&
                push!(fresh, first(body_load(eq, pg, piece, [stress_moments(eq, buf[i]) for i in 1:N], pg.core.positions[1:N],
                                             pg.core.is_boundary[1:N], t)))
            ts(eq, pg, t, dt)
            append!(orders, view(pg.core.particle_orders, 1:pg.meta.N))
        end
        return pg.rhos[1:pg.meta.N], orders, fresh
    end
    slab() = Tagged(Cuboid((0.4,), (0.6,)), 3)
    free = free_body(slab(); mass = 0.5, center = (0.5,), translate = false)
    U_free, o_free, F_fresh = run(free)
    U_held, o_held, _ = run(Moving(slab(), translating((0.0,))))
    @test count(<(3), o_held) > 10          # (MOOD lowered orders at the front, next to the wall too)
    # the load of every step: also of those after a step whose orders MOOD lowered at the wall (the ghosts in the state
    # hold the conditions of that step's end, fitted at the lowered orders)
    @test all(isapprox.(body_history(free.motion).force, F_fresh; rtol = 1e-12))
    @test U_free == U_held && o_free == o_held
end

@testset "A linear pressure on the L: every facet of the ghost fit exact, at corners too (lattice offsets)" begin
    # Next to a corner only three ghosts of the facet's face are in reach (the corner's ghosts belong to the other face).
    # They span the plane, but thinly (λ / r² ≈ 0.002), and the bound of the fit in λ / r² alone took the mean across:
    # 2.5e-2 off at those facets, the force of a pressure gradient on the L 1.06 % off (0.17 % with the interior fit).
    g = SVector(2.0, -3.0)
    p(x) = 5.0 + sum(g .* x)
    h = 1 / 40
    # (at other offsets the 4h-wide arm keeps only ghosts 0.5h and 0.6h deep for its end face, the deeper ones being as
    # near the side faces: their lever of 0.1h across is too short to be fitted, and the mean stays, up to 1.8 %)
    for o in ((0.0, 0.0), (0.25h, 0.0), (0.2h, 0.4h), (0.6h, 0.8h))
        ell  = union(Cuboid((0.4 + o[1], 0.35 + o[2]), (0.6 + o[1], 0.45 + o[2])), Cuboid((0.5 + o[1], 0.45 + o[2]), (0.6 + o[1], 0.65 + o[2])))
        body = free_body(Tagged(ell, 5); density = 3.0)
        geom = GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - body; mins = (0.0, 0.0), maxs = (1.0, 1.0),
                               bc_map = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 1) for t in 1:5))
        pg   = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        N    = pg.meta.N
        x, isb, nrm = pg.core.positions[1:N], pg.core.is_boundary[1:N], pg.core.normals[1:N]
        vals = [SVector(p(y)) for y in x]
        r    = pg.meta.R
        bins = HyperCloudCore._bin_points(x, [!(isb[i] && pg.core.tags[i] == 5) for i in 1:N], N, SVector(0.0, 0.0),
                                          SVector(1.0, 1.0), r, pg.domain.L_wrap, pg.domain.invL_wrap)
        surf = body_surface(ell, h / 2)
        err  = maximum(eachindex(surf.points)) do s
            y, n = surf.points[s], -surf.normals[s]                         # into the body: the ghosts' wall normals
            fit = HyperCloudCore._fit_at(bins, x, vals, y, r, 1, i -> HyperCloudCore._align_weight(sum(nrm[i] .* n)))
            abs(first(fit)[1] - p(y))
        end
        @test err < 1e-12
        # the force is that of the exact pressure at the facets, Archimedes' −g |S| up to the surface quadrature (≤ 0.2 %)
        F, _ = body_load(_PressureProbe{Float64}(), pg, body, vals, x, isb, 0.0)
        Fq   = sum(s -> surf.weights[s] * p(surf.points[s]) * -surf.normals[s], eachindex(surf.points))
        @test norm(F - Fq) < 1e-12 && isapprox(F, -0.04g; rtol = 2e-3)
    end
end

@testset "Compact load donors and fixed patch traction on KA" begin
    H = HyperCloudCore
    old = get_backend()
    try
        for T in (Float32, Float64), periodic in (false, true)
            h = T(1 / 32)
            ctr = SVector(T(0.26), T(0.53))
            disc = Ball(Tuple(ctr), T(0.12))
            body = free_body(Tagged(disc, 7); mass = 1, center = Tuple(ctr), inertia = 0.02)
            box = Cuboid((zero(T), zero(T)), (one(T), one(T)); open = periodic)
            bc = Dict{Int, AbstractBoundaryCondition}(tag => MirrorBC(ReflectOp()) for tag in (periodic ? (7,) : (1, 2, 3, 4, 7)))
            geometry(piece) = GeometricDomain(box - piece; mins = (0, 0), maxs = (1, 1), is_periodic = periodic, bc_map = bc)
            grid(piece) = ParticleGrid(geometry(piece), (h, h), ExponentialWeightFunction(one(T), T(2.5) * h), 4)
            eq = DiscreteTransport(Val(4), [(1, 0), (-1, 0), (0, 1), (0, -1)]; T)
            pg = grid(body)
            N = pg.meta.N
            p, ghosts = pg.core.positions[1:N], pg.core.is_boundary[1:N]
            for (i, x) in enumerate(p)
                pg.rhos[i] = State{4, T}(1 + x[1], 1 + x[1], 1 + x[2], 1 + x[2])
            end
            m = [stress_moments(eq, pg.rhos[i]) for i in 1:N]
            ref = body_load(eq, pg, body, m, p, ghosts, zero(T))
            set_backend!(H.KA.CPU())
            out = H._compact_body_load(eq, pg, body, zero(T)) do dst, ids, n
                foreach_particle(H._load_stress!, get_backend(), n, (dst, ids, pg.rhos, eq))
            end
            @test H.kernel_view(pg.shared).load === nothing
            @test H.device_grid(Array, pg).shared.load[] === nothing
            @test (out.force, out.torque) == ref
            @test norm(out.force) > T(0.01)
            quads = H._body_quadrature(pg, body, zero(T))
            take(i) = (!ghosts[i] || pg.core.tags[i] == 7) && any(eachindex(quads.points)) do j
                dx = H._wrapped_diff(p[i], quads.points[j], pg.domain.L_wrap, pg.domain.invL_wrap)
                sum(abs2, dx) < pg.meta.R^2 &&
                    (!ghosts[i] || H._align_weight(sum(pg.core.normals[i] .* quads.normals[j])) > zero(T))
            end
            @test out.ghost_donors == count(i -> ghosts[i] && take(i), 1:N) > 0
            @test out.interior_donors == count(i -> !ghosts[i] && take(i), 1:N) > 0
            @test out.host_bytes < N * (sizeof(eltype(m)) + 2sizeof(eltype(p)) + sizeof(Int) + sizeof(Bool))

            pg0 = grid(Tagged(disc, 7))
            for i in 1:pg0.meta.N
                x = pg0.core.positions[i]
                pg0.rhos[i] = State{4, T}(1 + x[1], 1 + x[1], 1 + x[2], 1 + x[2])
            end
            patch = PatchLoad(7, zip(quads.points, quads.normals, quads.weights); center = ctr)
            if T === Float64 && !periodic
                prepare_patch_loads!(eq, pg0, patch)
                scratch = pg0.shared.load[]
                budget = memory_estimate(pg0)
                reserve!(pg0; limit = 2 * budget.bytes, tolerance = 0.0)
                @test scratch.rows.fixed && scratch.moments.fixed && scratch.facets.fixed
            end
            static = patch_load(eq, pg0, patch)
            n0, c0 = pg0.meta.N, pg0.core
            p0, isb0 = c0.positions[1:n0], c0.is_boundary[1:n0]
            m0 = [stress_moments(eq, pg0.rhos[i]) for i in 1:n0]
            ghost0 = [isb0[i] && c0.tags[i] == 7 for i in 1:n0]
            full = H._integrate_load(eq, pg0, H._patch_quadrature(pg0, patch), p0, c0.normals, m0, ghost0, isb0, n0)
            @test (static.force, static.torque) == full
            @test static.ghost_donors > 0 && static.interior_donors > 0
            @test_throws ArgumentError patch_load(eq, pg, patch)
        end
    finally
        set_backend!(old)
    end
end


# Distinguish no tag support from failure to find interior donors too. A supported facet must not
# mask any unsupported facet of the same patch.
@testset "Static patch coverage and reservations" begin
    bc = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(ReflectOp()) for t in (1, 2))
    eq = DiscreteTransport(Val(2), [(-1.0,), (1.0,)])
    function grid()
        pg = block_pg_1d(40, 2; bc)
        fill!(pg.rhos, State{2, Float64}(1, 1))
        return pg
    end
    good = ((-1.0,), (-1.0,), 1.0)
    wrong = ((1.0,), (1.0,), 1.0)
    outside = ((3.0,), (1.0,), 1.0)
    patch = PatchLoad(1, [good])
    pg = grid()
    @test patch_load(eq, pg, patch).force ≈ SVector(-2.0)
    @test_throws ["tag 1", "facet 1"] patch_load(eq, pg, PatchLoad(1, [wrong]))
    @test_throws ["tag 1", "facet 1"] patch_load(eq, pg, PatchLoad(1, [outside]))
    @test_throws ["tag 1", "facet 2"] patch_load(eq, pg, PatchLoad(1, [good, wrong]))

    fixed = grid()
    limit = memory_estimate(fixed).bytes + 100
    reserve!(fixed; limit, tolerance = 0)
    @test_throws CapacityError patch_load(eq, fixed, patch)
    @test fixed.shared.load[] === nothing

    exact = grid()
    HyperCloudCore._exact_sizes!(exact)
    prepare_patch_loads!(eq, exact, (patch,))
    scratch = exact.shared.load[]
    @test scratch.rows.exact && scratch.moments.exact && length(scratch.facets) == 1
    reserve!(exact; limit = memory_estimate(exact).bytes, tolerance = 0)
    @test patch_load(eq, exact, patch).force ≈ SVector(-2.0)
    @test_throws CapacityError patch_load(eq, exact, PatchLoad(1, [good, good]))
    @test_throws CapacityError HyperCloudCore._grid_load_scratch!(exact, SVector{2, Float64})
    @test exact.shared.load[] === scratch
end
