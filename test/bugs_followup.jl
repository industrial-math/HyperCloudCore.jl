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

@testset "One cutoff for the search, the refresh and the slot estimate, wherever the cloud lies" begin
    # The cutoff of the lists is R² (1 + 64 eps) (`_cutoff_sq`). It replaced a tolerance of the positions' magnitude,
    # 4 eps (|x| + R): a Float32 pair 0.25098 apart with R = 0.25 was listed at the origin 10 000 and not at 0, and missed
    # when its particles lay two bins apart (bins exactly R wide). The refresh of the distances and weights compared with
    # the bare R² and zeroed the weights of listed pairs at R (12 of 80 on an unmoved lattice); the slot estimate of the
    # adaptivity searched with a smaller radius than the search and was no upper bound.
    dx = 1 / 20
    pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true), (dx,), ExponentialWeightFunction(1.0, 2dx), 1)
    ns = first(pg.neighbor.ranges[pg.meta.N + 1]) - 1
    w0 = copy(pg.neighbor.weights[1:ns])
    refresh_geometry!(pg)                                     # positions unchanged
    @test pg.neighbor.weights[1:ns] == w0
    for T in (Float32, Float64), t in (0, 10_000)
        R = T(1) / 4
        mk() = ParticleGrid(get_rectangular_domain(T, (T(t),), (T(t) + 1,); is_periodic = true), (T(1) / 32,), ExponentialWeightFunction(one(T), R), 1)
        # a pair just outside the cutoff in Float32 at both origins (one ulp of 10 000 beyond R), and one exactly at R
        for (a, b, listed) in ((T(1) / 8, T(1) / 8 + R + T(2)^-10, false), (T(1) / 4, T(1) / 2, true))
            pg = mk()
            pg.core.positions[1], pg.core.positions[2] = SVector(T(t) + a), SVector(T(t) + b)
            pg.meta.N = 2
            pg.neighbor(pg)
            d2 = sum(abs2, pg.core.positions[2] - pg.core.positions[1])
            @test (pg.neighbor.counts[1] == 1) == (d2 <= HyperCloudCore._cutoff_sq(R)) == listed
        end
        # a jittered cloud with particles on the bin edges: the search lists exactly the pairs within the cutoff (all
        # pairs, minimum image), and the slot estimate of replacing a particle by one at its place is an upper bound
        pg = mk()
        N = pg.meta.N
        rng = MersenneTwister(3)
        for i in 1:N
            pg.core.positions[i] = SVector(T(t) + mod(T(i - 1) / N + (isodd(i) ? zero(T) : T(0.01) * randn(rng, T)), one(T)))
        end
        pg.neighbor(pg)
        L, Li = pg.domain.L_wrap, pg.domain.invL_wrap
        cut = HyperCloudCore._cutoff_sq(R)
        brute(i) = count(j -> j != i && sum(abs2, HyperCloudCore.get_distance(pg.core.positions, i, j, L, Li)) <= cut, 1:N)
        @test all(i -> pg.neighbor.counts[i] == brute(i), 1:N)
        total = sum(view(pg.neighbor.counts, 1:N))
        est(k) = first(HyperCloudCore._slots_after_events(pg, [(removed = [k], added = [pg.core.positions[k]])]))
        @test minimum(est, 1:N) >= total
    end
end

# A scalar equation that still implements only the three-argument bound (the deprecated route) and no signed speed
struct _LegacyScalarBound <: HyperbolicPDE{1, 1, Float64} end
HyperCloudCore.flux(::_LegacyScalarBound, u::State) = Flux{1, 1, Float64}((u,))
HyperCloudCore.max_eigenvalue(::_LegacyScalarBound, u::State, d::Int) = 1.0

@testset "A legacy scalar equation runs on the block pipeline on a grid at rest" begin
    # the block bound's default called the shifted bound also at shift 0, whose scalar default needs `wave_speed`: the
    # block run threw where the standard one ran
    eq = _LegacyScalarBound()
    pg_s, pg_b = (set_ic!(make_pg_1d(16; range = 2.4), x -> 1 + 0.5 * sinpi(x)) for _ in 1:2)
    sc() = MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux())
    ts_s = GeneralRKTimeStepper(eq, sc(), MOOD(), RK2_SSP_Tableau(Float64))
    ts_b = BlockTimeStepper(eq, sc(), RK2_SSP_Tableau(Float64))
    bs = BlockState(eq, pg_b)
    set_block_states!((x, b) -> State{1, Float64}(1 + 0.5 * sinpi(x[1])), bs, pg_b)
    for k in 0:2
        ts_s(eq, pg_s, k * 0.01, 0.01)
        ts_b(eq, pg_b, bs, k * 0.01, 0.01)
    end
    u_b = [block_view(bs, 1)[i][1] for i in 1:pg_b.meta.N]
    @test all(isapprox.(u_b, [pg_s.rhos[i][1] for i in 1:pg_s.meta.N]; atol = 1e-13))
    @test HyperCloudCore.block_max_eigenvalue(eq, State{1, Float64}(2.0), 1, 1) == 1.0
end

@testset "The ghost-fit degree check covers the wall point" begin
    # Two planes of data, degree 2, the target on one of them: the undetermined part of the fit vanishes at the target,
    # which passed the check of the weights there, and not at the wall point (linear data: wall value 0.9095 for 0.9).
    # The degree is now dropped there as well.
    for T in (Float32, Float64)
        pos = [Space{2, T}(x, y) for x in (0, 0.1) for y in (-0.2, -0.1, 0, 0.1, 0.2)]
        xt, xw = Space{2, T}(0, 0), Space{2, T}(-0.1, 0)
        vals = [State{1, T}(1 + x[1]) for x in pos]
        j = findfirst(==(xt), pos)
        ix = filter(!=(j), eachindex(pos))
        q, (u_t, u_w) = HyperCloudCore._fit_weights(Val(2), 2, HyperCloudCore._SumStates(vals, true), xw, j, xt, eachindex(ix), ix, pos,
                                                    falses(length(pos)), zero(xt), zero(xt), ExponentialWeightFunction(one(T), T(0.5)), T(10))
        @test q == 1
        @test abs(u_w[1] - T(0.9)) < 100 * eps(T) && abs(u_t[1] - 1) < 100 * eps(T)
    end
end

# A stiff decay: a finite implicit solve, an infinite explicit rate
struct _StiffDecay{T} <: AbstractImplicitSourceTerm
    tau::T
end
HyperCloudCore.evaluate_source(s::_StiffDecay, U, p::Int, pg, t::Real) = -U / s.tau
HyperCloudCore.implicit_solve(s::_StiffDecay, U, dt_coeff::Real, p::Int, pg, t::Real) = U / (1 + dt_coeff / s.tau)

@testset "A step of length zero advances nothing, also with a stiff source" begin
    # The hunt's fix evaluated the implicit sources explicitly at Δt = 0: with a stiff source the rate is infinite and the
    # state became 0 · Inf = NaN (finite at Δt = 0.001), in both precisions. The driver now skips the stages of a
    # zero-length step. (Float64 only: every precision compiles a stepper of its own.)
    for T in (Float64,)
        pg = ParticleGrid(get_rectangular_domain(T, (-one(T),), (one(T),); is_periodic = true), (T(0.25),), ExponentialWeightFunction(one(T), T(0.6)), 1)
        fill!(pg.rhos, State{1, T}(1))
        ts = GeneralRKTimeStepper(LinearAdvection(((zero(T),),), T), CentralDivergence(T, 1, 1, 2), MOOD(NoMOOD()),
                                  (_StiffDecay(floatmin(T) / 16),), IMEX_ARS222_Tableau(T))
        eqT = LinearAdvection(((zero(T),),), T)
        ts(eqT, pg, 0.0, zero(T))
        @test all(i -> pg.rhos[i] == State{1, T}(1), 1:pg.meta.N)
        ts(eqT, pg, 0.0, T(0.001))
        @test all(i -> all(isfinite, pg.rhos[i]), 1:pg.meta.N)
    end
end

# Primitive variables that exist only for an admissible state (a logarithm of the density)
struct _LogPrimitive <: HyperbolicPDE{1, 2, Float64} end
HyperCloudCore.cons2prim(::_LogPrimitive, U::State) = State{2, Float64}(log(U[1]), U[2])
HyperCloudCore.is_admissible(::_LogPrimitive, U::State) = U[1] > 0 && all(isfinite, U)

@testset "Primitive NAD diagnostics of an inadmissible transport-only state" begin
    # The transport value of the diagnostics converted the candidate without its implicit terms to primitive variables:
    # a valid candidate whose transport-only density is −1 threw `DomainError` (only with diagnostics on). Its transport
    # value is now unavailable (NaN), without a transport or relaxation reason.
    pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true), (0.125,), ExponentialWeightFunction(1.0, 0.3125), 2)
    N = pg.meta.N
    sc = CentralDivergence(Float64, 1, 2, 2)
    d = MOODDiagnostics{Float64}(Array, 2)
    U = fill(State{2, Float64}(1, 2), N)
    v = copy(U)
    v[1] = State{2, Float64}(1, 3)
    parts = ((HyperCloudCore.Growable(fill(State{2, Float64}(2, 1), N)),), (1.0,))   # implicit part: the transport-only density is −1
    work = HyperCloudCore.MOODWork(Array; diagnostics = d)
    HyperCloudCore.update_size!(work, N)
    fill!(pg.core.particle_orders, 2)
    HyperCloudCore.detect_and_drop!(MOOD(EPD1(), MOODNAD(0.0; primitive = true); diagnostics = true), work, sc, pg, U, v, true;
                                    eq = _LogPrimitive(), parts)
    f = mood_diagnostic_fields(d)
    @test f.rejections[1] > 0 && isnan(f.transport[1])
    @test f.reasons[1] & (HyperCloudCore.MOOD_TRANSPORT | HyperCloudCore.MOOD_RELAXATION) == 0
end

@testset "An exact reservation holds the seed that replaces an escaped particle" begin
    # Round 1 removes the escaped particles and adds the seeds; its capacity check counted the seed and not the escape,
    # so a grid reserved for exactly its particles and slots was asked for one particle more and threw `CapacityError`
    h = 0.1
    bc = Dict{Int, AbstractBoundaryCondition}(1 => OutflowBC(), 2 => OutflowBC())
    function mk()
        pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = bc), (h,), ExponentialWeightFunction(1.0, 3.5h), 1;
                          mover = LagrangianMover())
        for i in 1:pg.meta.N
            pg.rhos[i] = State{1, Float64}(1.0)
            pg.core.is_boundary[i] && continue
            x = pg.core.positions[i][1]
            pg.core.positions[i] = SVector(iszero(x) ? -0.002 : x + 0.12 * (1 - x) / 0.9)
        end
        pg.neighbor(pg)
        return pg
    end
    ad = ParticleAdaptivity(Float64; max_gap = 2.5, min_gap = 0, max_rounds = 1)
    free = mk()
    r0 = adapt_particles!(free, ad, 2)
    @test (r0.escaped, r0.seeded) == (1, 1)
    pg = mk()
    est = memory_estimate(pg)
    @test (free.meta.N, memory_estimate(free).slots) == (est.particles, est.slots)   # the fixture: an exact fit after the round
    reserve!(pg; limit = est.bytes, tolerance = 0)
    r = adapt_particles!(pg, ad, 2)
    @test (r.escaped, r.seeded) == (1, 1) && pg.meta.N == est.particles
end

@testset "The stress fit of a free body bins only the particles near it, across a periodic seam" begin
    # The fix of the periodic seam binned every interior particle of a periodic cloud for every body and step (1.27 MB
    # and 0.6 ms per load on 25 555 particles instead of 17 kB and 0.03 ms); the box around the body is now filtered
    # with its periodic images
    pg = ParticleGrid(get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true), (0.02, 0.02), ExponentialWeightFunction(1.0, 0.05), 1)
    N = pg.meta.N
    pos, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
    L, Li = pg.domain.L_wrap, pg.domain.invL_wrap
    binned(lo, hi) = sort!(reduce(vcat, values(HyperCloudCore._bin_points(pos, isb, N, SVector(lo...), SVector(hi...), 0.05, L, Li).cells); init = Int[]))
    near(lo, hi) = [i for i in 1:N if !isb[i] && all(d -> HyperCloudCore._in_box(pos[i][d], lo[d], hi[d], 1, L[d], Li[d]), 1:2)]
    @test binned((0.4, 0.4), (0.6, 0.6)) == near((0.4, 0.4), (0.6, 0.6)) && length(binned((0.4, 0.4), (0.6, 0.6))) < N ÷ 10
    seam = binned((-0.1, 0.4), (0.1, 0.6))                    # across the seam at x = 0: the particles on both sides
    @test any(i -> pos[i][1] > 0.85, seam) && any(i -> pos[i][1] < 0.15, seam) && length(seam) < N ÷ 10
end

@testset "Reservation in exact arithmetic: narrow ratios, tiny tolerances, an empty grid" begin
    grid() = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true), (0.25,), ExponentialWeightFunction(1.0, 0.6), 1)
    pg = grid()
    n = 66_000
    limit = memory_estimate(pg; particles = n, slots = n).bytes
    # a Float16 ratio overflowed at 65 504 slots (65 519 particles reserved where 66 000 fit)
    for s in (Float16(1), 1.0f0, 1.0, 1)
        r = reserve!(grid(); limit, tolerance = 0, slots_per_particle = s)
        @test r.particles == n && r.slots == n && r.bytes <= limit
    end
    # limit (1 − 2^-60) rounded up to the limit: 2 224 bytes reserved against an allowance of 2 223
    limit = memory_estimate(pg).bytes
    for tolerance in (2.0f0^-60, 2.0^-60, big(2)^-60)
        @test_throws ArgumentError reserve!(grid(); limit, tolerance)
        r = reserve!(grid(); limit = limit + 1, tolerance)
        @test r.bytes <= limit
    end
    # an empty grid: the fixed buffers alone fit the limit exactly
    geom = GeometricDomain(Val(:empty), SVector(-1.0), SVector(1.0), SVector(true), _ -> false, _ -> 1, Dict{Int, AbstractBoundaryCondition}())
    pge = ParticleGrid(geom, (0.25,), ExponentialWeightFunction(1.0, 0.6), 1)
    est = memory_estimate(pge)
    @test reserve!(pge; limit = est.fixed, tolerance = 0) == (particles = 0, slots = 0, bytes = est.fixed, limit = est.fixed)
end

@testset "MOODu2 opposite curvature signs on both sides of the strict threshold" begin
    # The sign test `lo hi > −δ²` (lo, hi: the extreme curvatures times h²) was rewritten without the product (it
    # underflowed at small scales); with opposite signs the strict threshold must stay where it was, at every scale
    for (T, small) in ((Float32, 1.0f-24), (Float32, 1.0f0), (Float64, 1e-170), (Float64, 1.0))
        S = State{1, T}
        pg = make_pg_1d(16; T)                                    # h = 1/8, h² = 1/64
        p = findfirst(x -> iszero(x[1]), pg.core.positions)
        far = findfirst(x -> abs(x[1] - T(0.25)) < T(1e-3), pg.core.positions)   # in the stencil, beyond the nearest neighbours
        g = MUSCL(T, 1, 1, 3, NoLimiter(), RusanovFlux())
        update_size!(g, pg.meta.N)
        fill!(pg.core.particle_orders, 3)
        U = [S(small * (1 + x[1]^2)) for x in pg.core.positions]
        δ = T(0.001) * small
        mood = MOOD(MOODu2(δ; plateau = 0))
        flagged(a) = begin                                        # curvature 2δ/h² everywhere but at `far`: −a δ/h²
            for j in 1:pg.meta.N
                g.gradients[j] = SVector(S(2small * pg.core.positions[j][1]), S(j == far ? -a * 64δ : 128δ))
            end
            mood(g, p, U[p], pg.neighbor.ranges[p], S(T(1.25) * small), pg, U)
        end
        @test !flagged(T(0.5) * (1 - T(2)^-8))                     # lo hi just above −δ²: one sign, accepted
        @test flagged(T(0.5))                                      # lo hi = −δ²: the strict test rejects
        @test flagged(T(0.5) * (1 + T(2)^-8))                      # below: rejected
    end
end
