# =========================================================================
# SCHEME TESTS (group `schemes`): aligned dissipation, moment correction, SSP substep checks, implicit
# stage, streamed divergence, CFL estimate, MOODPAD, memory budget, moving grids, volumes, adaptivity.
# =========================================================================

# Measure a row of the first-order RHS by applying it to each neighbour's unit state.
function _aligned_coefficients(pg, eq, m, tableau, particles; prepare = identity)
    N, nb = pg.meta.N, pg.neighbor
    ts = GeneralRKTimeStepper(eq, m, MOOD(), tableau)
    HyperCloudCore.update_size!(ts, N, length(nb.indices), false)
    HyperCloudCore.update_size!(m, N)
    orders = view(pg.core.particle_orders, 1:N)
    rhos = view(pg.rhos, 1:N)
    fill!(orders, 1)
    HyperCloudCore.prepare_geometry!(m, pg)
    prepare(m)
    coefficients = Float64[]
    for i in particles
        fill!(orders, 1)
        for k in nb.ranges[i]
            fill!(rhos, zero(State{1, Float64}))
            rhos[nb.indices[k]] = State{1, Float64}(1.0)
            HyperCloudCore.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
            push!(coefficients, parent(ts.K_E_stages[1])[i][1])
        end
    end
    return coefficients
end

@testset "Zero-share point-value remap" begin
    # A point just beyond a boundary can have a donor in range while no
    # quadrature point in the region is in its support. A sweep can reach the
    # same geometry at the corner of a narrowing fluid region.
    function zero_share_case(h, f; added = -2.3h, zero_survivor = false, strict = true)
        geom = get_rectangular_domain(Float64, (0.0,), (1.0,))
        pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 1)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{1, Float64}(f(pg.core.positions[i][1]))
        end
        extra = [2u for u in view(pg.rhos, 1:pg.meta.N)]
        if zero_survivor
            i = findfirst(i -> !pg.core.is_boundary[i] && abs(pg.core.positions[i][1]) < h / 4, 1:pg.meta.N)
            pg.core.volumes[i] = 0.0
        end
        before = copy(view(pg.rhos, 1:pg.meta.N))
        mass = interior_mass(pg)
        pos = Space{1, Float64}(added)
        ev = HyperCloudCore._AdaptEvent{1, Float64}(pos, Int[], [pos])
        np, nr, nv = Space{1, Float64}[], [State{1, Float64}[], State{1, Float64}[]], Float64[]
        states = HyperCloudCore._state_list(pg, (extra,))
        ok = HyperCloudCore._remap_event!(pg, ParticleAdaptivity(Float64; samples_per_dx = 1), ev, np, nr, nv;
                                          point_values = true, states = states, strict = strict)
        return (; pg, before, extra, mass, ok, np, nr, nv)
    end

    result = zero_share_case(0.1, x -> 2.0; zero_survivor = true)
    @test result.ok !== false
    @test result.nv == [0.0]
    @test result.nr[1] == [State{1, Float64}(2.0)]
    @test result.nr[2] == [State{1, Float64}(4.0)]
    @test view(result.pg.rhos, 1:result.pg.meta.N) == result.before
    @test all(==(State{1, Float64}(4.0)), result.extra)
    @test interior_mass(result.pg) ≈ result.mass

    refused = zero_share_case(0.1, x -> 2.0; strict = false)
    @test refused.ok == false && isempty(refused.np) && isempty(refused.nv)
    @test view(refused.pg.rhos, 1:refused.pg.meta.N) == refused.before

    positive = zero_share_case(0.1, x -> 2.0; added = -0.2)
    @test only(positive.nv) > 0
    @test only(positive.nr[1]) ≈ State{1, Float64}(2.0)
    @test interior_mass(positive.pg) + only(positive.nv) * only(positive.nr[1]) ≈ positive.mass

    errors = Float64[]
    for h in (0.1, 0.05, 0.025)
        r = zero_share_case(h, x -> 1 + x)
        @test only(r.nv) == 0
        u = only(r.nr[1])[1]
        @test minimum(first, r.before) <= u <= maximum(first, r.before)
        push!(errors, abs(u - (1 - 2.3h)))
    end
    @test errors[2] <= 0.51errors[1] && errors[3] <= 0.51errors[2]

    # The same zero-share case in single precision.
    h = 0.1f0
    geom32 = get_rectangular_domain(Float32, (0f0,), (1f0,))
    pg32 = ParticleGrid(geom32, (h,), ExponentialWeightFunction(1f0, 2.5f0 * h), 1)
    fill!(pg32.rhos, State{1, Float32}(2f0))
    y = Space{1, Float32}(-2.3f0 * h)
    ev32 = HyperCloudCore._AdaptEvent{1, Float32}(y, Int[], [y])
    np32, nr32, nv32 = Space{1, Float32}[], [State{1, Float32}[]], Float32[]
    HyperCloudCore._remap_event!(pg32, ParticleAdaptivity(Float32; samples_per_dx = 1), ev32, np32, nr32, nv32; point_values = true)
    @test nv32 == [0f0] && nr32[1] == [State{1, Float32}(2f0)]

    # An event with no usable local volume fails rather than inventing data.
    far = Space{1, Float32}(-10f0)
    evfar = HyperCloudCore._AdaptEvent{1, Float32}(far, Int[], [far])
    @test_throws ErrorException HyperCloudCore._remap_event!(pg32, ParticleAdaptivity(Float32), evfar,
        Space{1, Float32}[], [State{1, Float32}[]], Float32[]; point_values = true)
end

@testset "A sweep fills a zero-share point in a narrow gap" begin
    outer = Cuboid((0.0, 0.0), (1.0, 1.0))
    obstacle = Tagged(Cuboid((0.3, 0.0), (1.0, 0.98)), 5)
    bc = Dict{Int, AbstractBoundaryCondition}(i => MirrorBC() for i in 1:5)
    geom = GeometricDomain(outer - obstacle; mins = (0.0, 0.0), maxs = (1.0, 1.0), bc_map = bc)
    h = 0.1
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 3h), 1)
    fill!(pg.rhos, State{1, Float64}(2.0))
    point = Space{2, Float64}(0.6, 1.0)
    mask = falses(pg.meta.N)
    for i in 1:pg.meta.N
        pg.core.positions[i] == point && (mask[i] = true)
    end
    @test count(mask) == 1
    HyperCloudCore._apply_topology!(pg, mask, Space{2, Float64}[], State{1, Float64}[], Float64[], 1)
    pg.neighbor(pg)
    @test HyperCloudCore._is_interior(geom, point, 0.0)
    mass = interior_mass(pg)
    ev = HyperCloudCore._AdaptEvent{2, Float64}(point, Int[], [point])
    HyperCloudCore._sweep_round!(pg, ParticleAdaptivity(Float64; samples_per_dx = 1), [ev], 1, State{1, Float64}[])
    i = findfirst(i -> pg.core.positions[i] == point, 1:pg.meta.N)
    @test i !== nothing
    @test iszero(pg.core.volumes[i]) && pg.rhos[i] == State{1, Float64}(2.0)
    @test all(i -> all(isfinite, pg.rhos[i]), 1:pg.meta.N)
    @test interior_mass(pg) ≈ mass
end

@testset "Aligned dissipation: non-negative first-order coefficients with high-degree weights" begin
    # Linear advection with constant reconstructions (order 1 everywhere) and a fixed degree-3 divergence:
    # the RHS is linear, K_i = Σ_j a_ij (u_j - u_i), and a unit state at neighbour j returns a_ij directly.
    # Sorted by the weight signs (AlignedRusanovFlux) every a_ij is non-negative, so the first-order update
    # is local-extremum-diminishing for any zero-sum weights; sorted by the distance (RusanovFlux) the
    # high-degree weights make some a_ij negative.
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    dx   = 1 / 16
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 3.5dx), 1; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(9))
    N    = pg.meta.N
    eq   = LinearAdvection(((1.0,), (0.7,)), Float64)
    particles = (1, N ÷ 4, N ÷ 2, N)
    tableau = RK3_SSP_Tableau(Float64)
    aligned = MUSCL(Float64, 2, 1, 3, NoLimiter(), AlignedRusanovFlux(); div_order = 3)
    geometric = MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux(); div_order = 3)
    a_aligned = _aligned_coefficients(pg, eq, aligned, tableau, particles)
    a_geo = _aligned_coefficients(pg, eq, geometric, tableau, particles)
    @test length(a_aligned) > 100 && minimum(a_aligned) >= -1e-12
    @test minimum(a_geo) < -1e-6                                       # the geometric sorting is not monotone here
    @test length(MUSCL(Float64, 2, 1, 3, NoLimiter(), AlignedRusanovFlux(); div_order = 3).dweights) == 0   # filled by prepare_geometry!
    @test build_flux(Dict{Symbol, Any}(:name => :AlignedRusanov), Dict{Symbol, Any}()) isa AlignedRusanovFlux
end

@testset "Aligned dissipation also for a first-order scheme (K = 1)" begin
    # MUSCL order 1 has no particle below the full order, so the aligned orientation used to be inactive and the
    # degree-1 divergence weights of a jittered cloud with κ = 2.5 gave some negative first-order coefficients.
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    dx   = 1 / 24
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(9))
    N    = pg.meta.N
    eq   = LinearAdvection(((1.0,), (0.7,)), Float64)
    tableau = RK2_SSP_Tableau(Float64)
    aligned = MUSCL(Float64, 2, 1, 1, NoLimiter(), AlignedRusanovFlux())
    geometric = MUSCL(Float64, 2, 1, 1, NoLimiter(), RusanovFlux())
    a_aligned = _aligned_coefficients(pg, eq, aligned, tableau, 1:N)
    a_geo = _aligned_coefficients(pg, eq, geometric, tableau, 1:N)
    @test minimum(a_aligned) >= -1e-12
    @test count(<(-1e-12), a_geo) > 0                                  # geometric sorting: some negative coefficients
end

@testset "Aligned dissipation uses the signs of the weights in use" begin
    # Particles off the cached path multiply their flux differences with a dynamic fit; the orientation used to
    # come from the cached full-degree weights anyway (G1: the safeguard lowers the degree; G3: coupled mode), or
    # was geometric without a cached factorisation (G2). First-order coefficients a_ij as above, with every
    # particle lowered to order 1 so that the aligned orientation is active on every edge.
    tableau = RK3_SSP_Tableau(Float64)
    eq1 = make_advection_1d()

    @testset "G1: safeguard-lowered degree (1-D, R = 2.5Δx, div_order = 3), $(jit ? "jittered" : "lattice"), streamed = $streamed" for
            jit in (false, true), streamed in (false, true)
        dx = 2 / 40
        geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
        pg = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (jit ? 0.2dx : 0.0,), rng = MersenneTwister(4))
        N = pg.meta.N
        mk = () -> MUSCL(Float64, 1, 1, 3, NoLimiter(), AlignedRusanovFlux(); div_order = 3, streamed = streamed)
        a = _aligned_coefficients(pg, eq1, mk(), tableau, 1:N)
        @test minimum(a) >= -1e-12
    end

    @testset "G2: no cached factorisation (2-D jittered, K = 1), streamed = $streamed" for streamed in (false, true)
        dx = 1 / 24
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        pg = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(9))
        eq2 = LinearAdvection(((1.0,), (0.7,)), Float64)
        mk = () -> MUSCL(Float64, 2, 1, 1, NoLimiter(), AlignedRusanovFlux(); streamed = streamed)
        idx = 1:3:pg.meta.N
        a_cached = _aligned_coefficients(pg, eq2, mk(), tableau, idx)
        a_dynamic = _aligned_coefficients(pg, eq2, mk(), tableau, idx; prepare = m -> fill!(m.div_weights.ok, false))
        @test minimum(a_dynamic) >= -1e-12
        @test a_dynamic ≈ a_cached rtol = 1e-10                  # the dynamic fit of the same degree, solved per slot
    end

    @testset "G3: coupled mode (div_order = 0), lowered particles fit a lower degree (2-D jittered)" begin
        dx = 1 / 20
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        pg = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(5))
        eq2 = LinearAdvection(((1.0,), (0.7,)), Float64)
        mk = () -> MUSCL(Float64, 2, 1, 4, NoLimiter(), AlignedRusanovFlux())
        a = _aligned_coefficients(pg, eq2, mk(), tableau, 1:5:pg.meta.N)
        @test minimum(a) >= -1e-12
    end
end

@testset "Moment-corrected first-order dissipation" begin
    # The first-order RHS of linear advection is Σ_j a_ij (u_j - u_i) ≈ (Σ_j a_ij x_ij) · ∇u: consistency needs
    # Σ_j a_ij x_ij = -a for every particle. The Rusanov dissipation adds Σ_d s |c^d_ij| x_ij, which only vanishes
    # by symmetry; the correction cancels it.
    function velocity_errors(D, jit, flux; moment, n = D == 1 ? 60 : 16)
        dx   = 1 / n
        geom = get_rectangular_domain(Float64, ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); is_periodic = true)
        pg   = ParticleGrid(geom, ntuple(_ -> dx, D), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = ntuple(_ -> jit * dx, D), rng = MersenneTwister(4))
        a    = D == 1 ? (1.0,) : (1.0, -0.6)
        eq   = LinearAdvection(ntuple(d -> (a[d],), D), Float64)
        m    = MUSCL(Float64, D, 1, 1, NoLimiter(), flux; moment_correction = moment)
        return _velocity_errors(pg, eq, m, a)                     # (a function barrier: `D` and `moment` are run-time values)
    end
    function _velocity_errors(pg::ParticleGrid{D}, eq, m, a) where {D}
        N, nb = pg.meta.N, pg.neighbor
        ts   = GeneralRKTimeStepper(eq, m, MOOD(), RK2_SSP_Tableau(Float64))
        HyperCloudCore.update_size!(ts, N, length(nb.indices), false); HyperCloudCore.update_size!(m, N)
        fill!(view(pg.core.particle_orders, 1:N), 1)
        errs, amin = Float64[], Inf
        for i in 1:(D == 1 ? 1 : 3):N
            v = zero(Space{D, Float64})
            for k in nb.ranges[i]
                j = nb.indices[k]
                fill!(view(pg.rhos, 1:N), zero(State{1, Float64})); pg.rhos[j] = State{1, Float64}(1.0)
                HyperCloudCore.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
                a_ij = parent(ts.K_E_stages[1])[i][1]
                v   += a_ij * nb.distances[k]
                amin = min(amin, a_ij)
            end
            push!(errs, maximum(abs, v + Space{D, Float64}(a)))
        end
        return errs, amin, m, nb, N
    end
    # the slots in use (the neighbour arrays keep spare capacity after the last range)
    slots(nb, N) = (k for i in 1:N for k in nb.ranges[i])
    @testset "$(D)-D, jitter $jit, $(nameof(typeof(flux)))" for D in (1, 2), jit in (0.2, 0.4), flux in (AlignedRusanovFlux(), RusanovFlux())
        e0, _, _, _, _      = velocity_errors(D, jit, flux; moment = false)
        e1, amin, m, nb, N  = velocity_errors(D, jit, flux; moment = true)
        @test maximum(e0) > 1e-2                                  # O(1) local inconsistency without the correction
        @test maximum(e1) < 1e-10                                 # exact first moment with it
        flux isa AlignedRusanovFlux && @test amin >= -1e-12       # coefficients stay non-negative
        @test all(k -> all(>=(0), m.mweights[k]), slots(nb, N))
    end

    @testset "boundaries: capped, finite; Float32" begin
        for (T, D) in ((Float64, 2), (Float32, 2), (Float64, 1))
            dx   = T(1 / 20)
            geom = get_rectangular_domain(T, ntuple(_ -> zero(T), D), ntuple(_ -> one(T), D); is_periodic = false)
            pg   = ParticleGrid(geom, ntuple(_ -> dx, D), ExponentialWeightFunction(one(T), T(2.5) * dx), 1; randomness = ntuple(_ -> T(0.3) * dx, D), rng = MersenneTwister(3))
            m    = MUSCL(T, D, 1, 1, NoLimiter(), AlignedRusanovFlux(); moment_correction = true)
            HyperCloudCore.update_size!(m, pg.meta.N); HyperCloudCore.prepare_geometry!(m, pg)
            nb   = pg.neighbor
            @test all(k -> all(isfinite, m.mweights[k]) && all(>=(0), m.mweights[k]), slots(nb, pg.meta.N))
            @test all(i -> sum(k -> sum(m.mweights[k]), nb.ranges[i]; init = zero(T)) <=
                           (1 + 10eps(T)) * sum(k -> sum(abs, m.dweights[k]), nb.ranges[i]; init = zero(T)) + 100floatmin(T), 1:pg.meta.N)
        end
    end

    @testset "off, higher orders and the builder key" begin
        pg = make_pg_1d(30); set_ic!(pg, x -> sin(π * x))
        eq = make_advection_1d()
        @test length(MUSCL(Float64, 1, 1, 1, NoLimiter(), AlignedRusanovFlux()).mweights) == 0
        function rhs(m)
            ts = GeneralRKTimeStepper(eq, m, MOOD(), RK2_SSP_Tableau(Float64))
            HyperCloudCore.update_size!(ts, pg.meta.N, length(pg.neighbor.indices), false); HyperCloudCore.update_size!(m, pg.meta.N)
            fill!(view(pg.core.particle_orders, 1:pg.meta.N), 2)
            HyperCloudCore.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
            return copy(view(parent(ts.K_E_stages[1]), 1:pg.meta.N))
        end
        # ignored above order 1 (bitwise)
        @test rhs(MUSCL(Float64, 1, 1, 2, NoLimiter(), AlignedRusanovFlux(); moment_correction = true)) ==
              rhs(MUSCL(Float64, 1, 1, 2, NoLimiter(), AlignedRusanovFlux()))
        ctx = Dict{Symbol, Any}(:T => Float64, :D => 1, :M => 1, :Flux => AlignedRusanovFlux(), :Limiter => NoLimiter())
        @test build_scheme(Dict{Symbol, Any}(:name => :MUSCL, :order => 1, :moment_correction => true), ctx).moment === Val(true)
        @test build_scheme(Dict{Symbol, Any}(:name => :MUSCL, :order => 1), ctx).moment === Val(false)
    end
end

@testset "SSP coefficients and the canonical Shu–Osher form" begin
    @test ssp_coefficient(RK1_Euler_Tableau(Float64)) ≈ 1 atol = 1e-9
    @test ssp_coefficient(RK2_SSP_Tableau(Float64)) ≈ 1 atol = 1e-9
    @test ssp_coefficient(RK2_Ralston_Tableau(Float64)) ≈ 0.5 atol = 1e-9
    @test ssp_coefficient(RK3_SSP_Tableau(Float64)) ≈ 1 atol = 1e-9
    @test ssp_coefficient(RK4_SSP_Tableau(Float64)) ≈ 1.50818004918983 atol = 1e-8   # Spiteri & Ruuth
    @test ssp_coefficient(RK4_Classical_Tableau(Float64)) == 0
    @test ssp_coefficient(IMEX_ARS222_Tableau(Float64)) == 0
    # Rounded copies of the built-in tableaus get the Float64 coefficient (the rounded SSPRK(5,4) alone gave 1.5032);
    # other Float32 tableaus are computed from their own coefficients
    for f in (RK1_Euler_Tableau, RK2_Ralston_Tableau, RK3_SSP_Tableau, RK4_SSP_Tableau, RK4_Classical_Tableau)
        @test ssp_coefficient(f(Float32)) == ssp_coefficient(f(Float64))
    end
    @test ssp_coefficient(IMEX_ARS222_Tableau(Float32)) == 0
    own32 = RKButcherTableau(Float32[0 0; 0.5 0], Float32[0, 1], Float32[0, 0.5])          # explicit midpoint: not SSP
    @test ssp_coefficient(own32) == 0
    @test HyperCloudCore._ssp_coefficient(RK4_SSP_Tableau(Float32)) < 1.504                  # what the rounded coefficients give
    # At C the canonical coefficients are non-negative, above C some are negative
    bt = RK4_SSP_Tableau(Float64); C = ssp_coefficient(bt); s = num_stages(bt)
    K = zeros(s + 1, s + 1); K[1:s, 1:s] .= bt.a_t; K[s + 1, 1:s] .= bt.b_t
    canon(r) = (α = r * K / (I + r * K); (α, (I - α) * ones(s + 1)))
    α, v = canon(C)
    @test minimum(α) >= -1e-10 && minimum(v) >= -1e-10
    α2, v2 = canon(1.01C)
    @test min(minimum(α2), minimum(v2)) < 0
    # The final update reuses the substeps of stages 2 and 4: why checking the stage candidates is not enough
    @test α[s + 1, 2] > 0.1 && α[s + 1, 4] > 0.1
end

# A criterion that records the candidate it is shown for one particle and never flags
struct RecordCriterion <: MOODCriterion end
const RECORDED = Tuple{Float64, Float64}[]                              # (U_prev, candidate) of particle 7
function (m::MOOD{<:MOODStrategy, RecordCriterion})(g, p, rho_i, nb_slice, cand, pg, U_prev)
    p == 7 && push!(RECORDED, (rho_i[1], cand[1]))
    return false
end

@testset "MOOD checks the Euler substeps of SSP tableaus" begin
    for (bt, C) in ((RK3_SSP_Tableau(Float64), 1.0), (RK4_SSP_Tableau(Float64), 1.50818004918983))
        s = num_stages(bt)
        for substeps in (true, false)
            pg = set_ic!(make_pg_1d(40), x -> 1 + 0.5 * sin(π * x))
            eq = make_advection_1d()
            ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), RecordCriterion()), bt;
                                      mood_substeps = substeps)
            @test ts.substep_ratio ≈ (substeps ? 1 / C : 0.0) atol = 1e-9
            empty!(RECORDED)
            dt = 0.01
            u_n = pg.rhos[7][1]
            ts(eq, pg, 0.0, dt)
            @test length(RECORDED) == s                                  # one check per checkpoint 2 … s+1
            for i in 2:(s + 1)
                Yp, cand = RECORDED[i - 1]
                @test Yp ≈ (substeps ? ts.Y_stages[i - 1][7][1] : u_n)    # (the reference: the substep's start, else Uⁿ)
                if substeps
                    @test cand ≈ Yp + dt / C * ts.K_E_stages[i - 1][7][1]
                else
                    @test cand ≈ (i <= s ? ts.Y_stages[i][7][1] : pg.rhos[7][1])
                end
            end
        end
    end
    # IMEX and non-SSP tableaus keep checking the stage candidates
    eq = make_advection_1d()
    @test GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-6)), RK4_Classical_Tableau(Float64)).substep_ratio == 0
    ctx = Dict{Symbol, Any}(:T => Float64, :Equation => eq, :Scheme => MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()),
                            :MOOD => MOOD(EPD1(), MOODu1(1e-6)), :Tableau => RK3_SSP_Tableau(Float64),
                            :ExplicitSources => (), :ImplicitSources => ())
    @test build_timestepper(ctx).substep_ratio ≈ 1 atol = 1e-9
    @test build_timestepper(ctx; time_conf = Dict{Symbol, Any}(:mood_substeps => false)).substep_ratio == 0
    # the removed `reset_orders_per_stage` is refused, not ignored
    @test_throws ArgumentError build_timestepper(ctx; time_conf = Dict{Symbol, Any}(:reset_orders_per_stage => true))
    # The reference of a check: the state an Euler substep starts from (SSP), else the step start Uⁿ (the stages of
    # ARS(2,3,3) are at 0, 0.79 Δt, 0.21 Δt: its third stage was checked against the bounds of the later second one)
    interp3 = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
    for (tab, substeps) in ((RK3_SSP_Tableau(Float64), true), (IMEX_ARS233_Tableau(Float64), false), (RK4_Classical_Tableau(Float64), false))
        ts = GeneralRKTimeStepper(eq, interp3, MOOD(EPD1(), MOODu1(1e-6)), tab)
        @test HyperCloudCore._mood_reference(ts, 2) === (substeps ? ts.Y_stages[1] : ts.rho_n)
        @test HyperCloudCore._mood_candidate(ts, 2) === (substeps ? ts.rho_sub : ts.Y_stages[2])
    end
end

@testset "Implicit stage: RHS from the solve" begin
    # One implicit source: K_I of a diagonal stage is (U_out - U_in) / (dt a_ii), which equals S(U_out) for an
    # exact solve. Constant state, so the explicit RHS is zero and the step is the ARS222 solution of u' = -λu.
    # Decay rate λ (1 + κ sin(π x_i)); κ ≠ 0 makes it vary in space, so it does not commute with the advection
    struct DecaySource <: AbstractImplicitSourceTerm; λ::Float64; κ::Float64; end
    DecaySource(λ) = DecaySource(λ, 0.0)
    decay_rate(s::DecaySource, i, pg) = s.λ * (1 + s.κ * sinpi(pg.core.positions[i][1]))
    HyperCloudCore.evaluate_source(s::DecaySource, U, i::Int, pg, t::Real) = -decay_rate(s, i, pg) * U
    HyperCloudCore.implicit_solve(s::DecaySource, U_in, γ::Real, i::Int, pg, t::Real) = U_in / (1 + γ * decay_rate(s, i, pg))
    eq  = make_advection_1d()
    pg  = set_ic!(make_pg_1d(40), x -> 1.0)
    src = DecaySource(3.0)
    ts  = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux()), MOOD(), (), (src,), IMEX_ARS222_Tableau(Float64))
    dt  = 0.1
    ts(eq, pg, 0.0, dt)
    bt  = ts.tableau
    checked = 0
    for i in 1:HyperCloudCore.num_stages(bt)
        abs(bt.a[i, i]) > 1e-14 || continue
        Y = parent(ts.Y_stages[i]); K = parent(ts.K_I_stages[i])
        @test all(j -> isapprox(K[j][1], -src.λ * Y[j][1]; rtol = 1e-12), interior_indices(pg))
        checked += 1
    end
    @test checked >= 1
    @test all(j -> abs(pg.rhos[j][1] - exp(-src.λ * dt)) < 5e-3, interior_indices(pg))     # second-order IMEX step
end

@testset "IMEX tableaus: observed order through the stepper" begin
    # The decay rate varies in space so that advection and decay do not commute. Error against the same
    # spatial scheme with a small time step measures temporal accuracy, including the coupling conditions.
    function imex_run(bt, n, eq, src, initial_state, tend)
        pg = set_ic!(make_pg_1d(20), initial_state)
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux()), MOOD(), (src,), bt)
        dt = tend / n
        for k in 0:(n - 1); ts(eq, pg, k * dt, dt); end
        return [pg.rhos[i][1] for i in interior_indices(pg)]
    end
    eq = make_advection_1d()
    src = DecaySource(3.0, 0.8)
    for (make, order) in ((IMEX_Euler_Tableau, 1), (IMEX_ARS222_Tableau, 2), (IMEX_ARS233_Tableau, 3),
                          (IMEX_PRSSP3_Tableau, 2), (IMEX_SSP2332_Tableau, 2))
        bt = make(Float64)
        smooth(n, tab = bt) = imex_run(tab, n, eq, src, sinpi, 0.4)
        ref = smooth(1280)
        coarse, fine = smooth(20), smooth(40)
        e20, e40 = maximum(abs, coarse - ref), maximum(abs, fine - ref)
        @test log2(e20 / e40) > order - 0.2

        make in (IMEX_Euler_Tableau, IMEX_ARS222_Tableau, IMEX_ARS233_Tableau) || continue
        perturbed = IMEXButcherTableau(bt.a + 1e-12 * I, bt.a_t, bt.c, bt.c_t, bt.b, bt.b_t)
        @test maximum(abs, coarse - smooth(20, perturbed)) < 1e-12

        # With no transport and spatially constant decay the exact solution is exp(-200t).
        stationary = make_advection_1d(0.0)
        stiff(n, tab = bt) = imex_run(tab, n, stationary, DecaySource(200.0), _ -> 1.0, 0.025)
        coarse, fine = stiff(20), stiff(40)
        exact = exp(-5.0)
        e20, e40 = maximum(abs, coarse .- exact), maximum(abs, fine .- exact)
        @test log2(e20 / e40) > order - 0.2
        @test maximum(abs, coarse - stiff(20, perturbed)) < 1e-12
    end
end

@testset "Implicit solve threshold for custom tableaus" begin
    # Deliberately distinguish the two source paths in the stage state.
    struct ImplicitSolveProbe <: AbstractImplicitSourceTerm end
    HyperCloudCore.evaluate_source(::ImplicitSolveProbe, U, i::Int, pg, t::Real) = zero(U)
    HyperCloudCore.implicit_solve(::ImplicitSolveProbe, U, coeff::Real, i::Int, pg, t::Real) = U .+ one(coeff)

    # The threshold is sqrt(eps(T)) (T(1e-14) up to 0.11: 2e-14 and 1e-10 solved)
    thr(T) = sqrt(eps(T))
    @test HyperCloudCore._implicit_solve_threshold(Float64) === sqrt(eps(Float64)) && HyperCloudCore._implicit_solve_threshold(Float32) === sqrt(eps(Float32))
    for T in (Float32, Float64), (diag, solves) in ((0, false), (1e-20, false), (1e-15, false), (1e-14, false), (2e-14, false),
                                                    (1e-10, false), (thr(T), false), (nextfloat(thr(T)), true), (1e-3, true), (0.25, true))
        eq = LinearAdvection(((zero(T),),), T)
        pg = make_pg_1d(10; T)
        fill!(pg.rhos, State{1, T}(one(T)))
        interp = MUSCL(T, 1, 1, 2, NoLimiter(), RusanovFlux())
        bt = IMEXButcherTableau(fill(T(diag), 1, 1), zeros(T, 1, 1), zeros(T, 1), zeros(T, 1), ones(T, 1), zeros(T, 1))
        make_stepper() = GeneralRKTimeStepper(eq, interp, MOOD(), (ImplicitSolveProbe(),), bt)
        ts = if iszero(diag)
            @test_logs (:warn, r"zero diagonal") make_stepper()
        elseif !solves
            @test_logs (:warn, r"no diagonal entry") make_stepper()
        else
            @test_logs make_stepper()
        end
        @test ts.tableau.a[1, 1] === T(diag)
        @test HyperCloudCore._solves_implicit(ts.tableau, 1) == solves
        if solves
            @test HyperCloudCore._implicit_sources_tableau(bt, true, :block) === bt
        else
            @test_throws ArgumentError HyperCloudCore._implicit_sources_tableau(bt, true, :block)
        end
        @test_logs ts(eq, pg, zero(T), one(T))
        expected = State{1, T}(solves ? T(2) : one(T))
        @test all(i -> ts.Y_stages[1][i] == expected, 1:pg.meta.N)
    end
end

@testset "Implicit solve threshold: tiny diagonals behave like zero ones" begin
    # The RHS of a single implicit source is recovered from the solve, (U_out - U_in) / (Δt a_ii), which cancels for a
    # tiny diagonal. With the threshold T(1e-14) (up to 0.11), on u' = -λu from u = 1 at n = 20 and 40 steps:
    # - Float32, sole diagonal 1e-12, b = 1, λ = 1e4 to t = 5e-4: the result stayed 1 (order 0); now explicit Euler
    #   as with a zero diagonal (order 0.87 at these steps, error 3.6e-3 against exp(-5)).
    # - Float64, first diagonal nextfloat(1e-14) before the row (1/2, 1/2) = b, λ = 200 to t = 0.025: order -2.3; now
    #   the trapezoidal rule of a zero first diagonal (order 2.0). Same in Float32 with a first diagonal 1e-12 or 1e-9
    #   (order 0.1 up to 0.11).
    # Tiny diagonals now give the results of a zero one bit for bit (the diagonal of a stage that does not solve is unused).
    struct TypedDecay{T} <: AbstractImplicitSourceTerm; λ::T; end
    HyperCloudCore.evaluate_source(s::TypedDecay, U, i::Int, pg, t::Real) = -s.λ * U
    HyperCloudCore.implicit_solve(s::TypedDecay, U, γ::Real, i::Int, pg, t::Real) = U / (1 + γ * s.λ)
    tab(a, b) = IMEXButcherTableau(a, zero(a), vec(sum(a; dims = 2)), zero(b), b, zero(b))
    function decay(T, bt, λ, tend, n)
        eq = LinearAdvection(((zero(T),),), T)
        pg = make_pg_1d(10; T)
        fill!(pg.rhos, State{1, T}(one(T)))
        make_stepper() = GeneralRKTimeStepper(eq, MUSCL(T, 1, 1, 2, NoLimiter(), RusanovFlux()), MOOD(), (), (TypedDecay(T(λ)),), bt)
        ts = if all(i -> iszero(bt.a[i, i]), axes(bt.a, 1))
            @test_logs (:warn, r"zero diagonal") make_stepper()
        elseif !any(i -> HyperCloudCore._solves_implicit(bt, i), axes(bt.a, 1))
            @test_logs (:warn, r"no diagonal entry") make_stepper()
        else
            @test_logs make_stepper()
        end
        dt = T(tend / n)
        for k in 0:(n - 1); ts(eq, pg, k * dt, dt); end
        return [pg.rhos[i][1] for i in interior_indices(pg)]
    end
    order(run, exact) = log2(maximum(abs, Float64.(run(20)) .- exact) / maximum(abs, Float64.(run(40)) .- exact))
    for T in (Float32, Float64)
        sole(γ) = n -> decay(T, tab(fill(T(γ), 1, 1), T[1]), 1e4, 5e-4, n)
        @test order(sole(0), exp(-5)) > 0.8
        for γ in (1e-12, nextfloat(1e-14))
            @test sole(γ)(20) == sole(0)(20) && sole(γ)(40) == sole(0)(40)
            @test order(sole(γ), exp(-5)) > 0.8
        end
        trap(γ) = n -> decay(T, tab(T[γ 0; 0.5 0.5], T[0.5, 0.5]), 200.0, 0.025, n)
        @test order(trap(0), exp(-5)) > 1.9
        for γ in (nextfloat(1e-14), 1e-12, 1e-9)
            @test trap(γ)(20) == trap(0)(20) && trap(γ)(40) == trap(0)(40)
            @test order(trap(γ), exp(-5)) > 1.9
        end
    end
end

@testset "BeforeImplicit with a skipped point-source diagonal" begin
    function decay_with_mood(γ)
        T = Float32
        eq = LinearAdvection(((0f0,),), T)
        pg = make_pg_1d(20; T)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{1, T}(1f0 + 0.2f0 * sin(T(pi) * pg.core.positions[i][1]))
        end
        a = T[0.5 0; 0 γ]
        b = T[1, 3e-4]
        bt = IMEXButcherTableau(a, zero(a), vec(sum(a; dims = 2)), zero(b), b, zero(b))
        mood = MOOD(EPD1(), BeforeImplicit(MOODu1(1f-6)))
        ts = @test_logs GeneralRKTimeStepper(eq, MUSCL(T, 1, 1, 2, NoLimiter(), RusanovFlux()), mood, (TypedDecay(1f0),), bt)
        dt = 0.1f0
        ts(eq, pg, 0f0, dt)
        @test HyperCloudCore._mood_implicit_parts(ts.stages, 3, dt, true)[2] == Tuple(dt .* b)
        return copy(pg.rhos), count(mood_flags(ts))
    end

    # Transport is zero. Subtracting the skipped diagonal falsely flags the maximum of the profile.
    reference, reference_flags = decay_with_mood(0f0)
    state, flags = decay_with_mood(3f-4)
    @test state == reference
    @test flags == reference_flags == 0
end

@testset "Implicit sources with an explicit tableau are applied explicitly" begin
    # Used to be dropped (b = 0): one RK3 step of u' = -λu from u = 1 is the cubic Taylor polynomial of exp(-λΔt)
    eq  = make_advection_1d()
    pg  = set_ic!(make_pg_1d(20), x -> 1.0)
    src = DecaySource(3.0)
    ts  = @test_logs (:warn, r"applied explicitly") GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux()),
                                                                          MOOD(), (), (src,), RK3_SSP_Tableau(Float64))
    @test ts.substep_ratio ≈ 1 atol = 1e-9                          # still the SSP coefficient of RK3
    # Only a tableau without an implicit part (a = 0 and b = 0) is converted: a hand-made a = 0, b ≠ 0 keeps its b,
    # with a warning that nothing is solved implicitly either
    own = IMEXButcherTableau(zeros(2, 2), [0.0 0.0; 1.0 0.0], [0.0, 1.0], [0.0, 1.0], [0.25, 0.75], [0.5, 0.5])
    ts2 = @test_logs (:warn, r"zero diagonal") GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux()), MOOD(), (), (src,), own)
    @test ts2.tableau.b == [0.25, 0.75] && iszero(ts2.tableau.a)
    dt = 0.1; z = -src.λ * dt
    ts(eq, pg, 0.0, dt)
    @test all(j -> isapprox(pg.rhos[j][1], 1 + z + z^2 / 2 + z^3 / 6; rtol = 1e-13), interior_indices(pg))
    # The Euler substep MOOD would check includes the source (not sized here: no MOOD criterion)
    HyperCloudCore.ensure_capacity!(ts.rho_sub, pg.meta.N)
    HyperCloudCore._part_substep!(HyperCloudCore._StandardPart(pg, ts), 2, dt)
    W = ts.rho_sub
    Y, KE, KI = ts.Y_stages[1], ts.K_E_stages[1], ts.K_I_stages[1]
    @test all(j -> W[j] ≈ Y[j] + dt * (KE[j] + KI[j]) && KI[j][1] ≈ -src.λ * Y[j][1], interior_indices(pg))
end

@testset "Central/Upwind: the neighbour-count safeguard counts the intercept" begin
    # The divergence fit has basis_count(D, q) + 1 unknowns. On a jittered 1-D cloud with R = 2.5Δx, particles with
    # exactly 4 neighbours used to fit degree 4 through the Tikhonov retry: div(x) off by up to 8e-3 (and Central4
    # did not converge, errors 4.5e-3, 5.7e-3, 3.8e-3 for N = 40, 80, 160). Now they fit degree 3: exact for F = x.
    geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
    dx   = 2 / 40
    pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.2dx,), rng = MersenneTwister(1))
    N    = pg.meta.N
    eq   = make_advection_1d()
    for i in 1:N; pg.rhos[i] = State{1, Float64}(pg.core.positions[i][1]); end    # F = u = x: div F = 1
    ib   = HyperCloudCore.InteractionBuffer{1, 1, Float64}()
    update_size!(ib, length(pg.neighbor.indices))
    central = CentralDivergence(Float64, 1, 1, 4)
    fill!(view(pg.core.particle_orders, 1:N), 4)
    inner = [i for i in 1:N if abs(pg.core.positions[i][1]) < 0.7]               # away from the periodic seam of x
    @test any(i -> length(pg.neighbor.ranges[i]) == HyperCloudCore.basis_count(1, 4), inner)
    err = maximum(i -> abs(central(eq, i, pg.rhos[i], pg.neighbor.ranges[i], pg, pg.rhos, ib, EPD1())[1] - 1), inner)
    @test err < 1e-10
    # Upwind (degree 1, D + 1 = 2 unknowns): a single neighbour is not enough
    upwind = UpwindDivergence(Float64, 1, 1, 1, :Classic, RusanovFlux())
    fill!(view(pg.core.particle_orders, 1:N), 1)
    i  = inner[1]
    sl = first(pg.neighbor.ranges[i]):first(pg.neighbor.ranges[i])
    @test upwind(eq, i, pg.rhos[i], sl, pg, pg.rhos, ib, EPD1()) == zero(State{1, Float64})
end

@testset "MUSCL: a starved particle keeps the highest order its neighbours support" begin
    # MUSCL4 reconstructs with degree 3 (9 unknowns in 2-D). A particle with 5-8 neighbours went straight to
    # order 1 (no slope at all); now it reconstructs with degree 2 (order 3), with 2-4 neighbours degree 1.
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    dx   = 1 / 16
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 1.6dx), 1; randomness = (0.25dx, 0.25dx), rng = MersenneTwister(3))
    N    = pg.meta.N
    for i in 1:N; x = pg.core.positions[i]; pg.rhos[i] = State{1, Float64}(x[1] + 2x[2]); end    # linear: exact for degree ≥ 1
    m  = MUSCL(Float64, 2, 1, 4, NoLimiter(), AlignedRusanovFlux())
    update_size!(m, N)
    ib = HyperCloudCore.InteractionBuffer{2, 1, Float64}()
    update_size!(ib, length(pg.neighbor.indices))
    fill!(view(pg.core.particle_orders, 1:N), 4)
    nnb(i) = length(pg.neighbor.ranges[i])
    inner = [i for i in 1:N if all(d -> 3dx < pg.core.positions[i][d] < 1 - 3dx, 1:2)]   # away from the periodic seam of x + 2y
    for i in inner; update_content!(m, i, pg.rhos[i], pg.neighbor.ranges[i], pg, pg.rhos, ib); end
    expected(n) = n >= 9 ? 4 : n >= 5 ? 3 : n >= 2 ? 2 : 1
    starved = filter(i -> 2 <= nnb(i) < 9, inner)
    has_linear_gradient(i) = isapprox(m.gradients[i][1][1], 1; atol = 1e-8) && isapprox(m.gradients[i][2][1], 2; atol = 1e-8)
    @test !isempty(starved) && any(i -> nnb(i) >= 5, starved)
    @test all(i -> pg.core.particle_orders[i] == expected(nnb(i)), inner)
    @test all(has_linear_gradient, starved)

    # Repeat the gather through the split launches so the starved particles use the inlined order dispatch.
    fill!(view(pg.core.particle_orders, 1:N), 4)
    update_size!(m, N)
    args = (pg.rhos, pg.core.is_boundary, pg.neighbor.ranges, ib, m, pg, pg.core.is_boundary, true)
    HyperCloudCore._foreach_particle_paths(HyperCloudCore._rhs_gather!, get_backend(), N, args, Val(5))
    @test all(i -> pg.core.particle_orders[i] == expected(nnb(i)), inner)
    @test all(has_linear_gradient, starved)
end

@testset "Streamed divergence" begin
    # The streamed flux pass (cached per-slot weights, dynamic per-slot weights for dropped particles) gives the
    # divergence of the buffered fit up to round-off, with both fluxes, and never touches the slot buffers.
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    dx   = 1 / 24
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 3.5dx), 2; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(21))
    N    = pg.meta.N
    for i in 1:N
        x = pg.core.positions[i]
        pg.rhos[i] = State{2, Float64}(exp(-sum(abs2, x - Space{2, Float64}(0.5, 0.5)) / 0.05), sin(2pi * x[1]) * cos(2pi * x[2]))
    end
    eq = LinearAdvection(SVector(SMatrix{2, 2, Float64}(1.0, 0.0, 0.0, 0.5), SMatrix{2, 2, Float64}(0.7, 0.0, 0.0, -0.3)), Float64)
    function rhs(flux, streamed, drop)
        m  = MUSCL(Float64, 2, 2, 3, NoLimiter(), flux; streamed = streamed)
        ts = GeneralRKTimeStepper(eq, m, MOOD(), RK3_SSP_Tableau(Float64))
        HyperCloudCore.update_size!(ts, N, length(pg.neighbor.indices), false); HyperCloudCore.update_size!(m, N)
        fill!(view(pg.core.particle_orders, 1:N), 3)
        drop && (pg.core.particle_orders[findall(i -> abs(pg.core.positions[i][1] - 0.5) < 0.1, 1:N)] .= 2)
        HyperCloudCore.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
        return copy(view(parent(ts.K_E_stages[1]), 1:N)), length(ts.int_buffer.df_flux)
    end
    for flux in (RusanovFlux(), AlignedRusanovFlux()), drop in (false, true)
        Kb, nb_b = rhs(flux, false, drop)
        Ks, nb_s = rhs(flux, true, drop)
        scale = maximum(maximum(abs, k) for k in Kb)
        @test maximum(maximum(abs, Kb[i] - Ks[i]) for i in 1:N) < 1e-11 * scale
        @test nb_b >= length(pg.neighbor.indices) && nb_s == 0      # the streamed scheme never sizes the slot buffers
    end
    fill!(view(pg.core.particle_orders, 1:N), 0)
end

@testset "MUSCL: the divergence cache holds the degree each particle uses" begin
    # The neighbour-count safeguard lowers the divergence degree on small stencils (1-D MUSCL3, R = 2.5Δx: degree 2
    # for every particle); the cache and its per-slot weights were built for the full degree (3) regardless, so the
    # cache was never hit and the CFL estimate summed weights the scheme does not use (1.500 vs 0.644). Now the
    # per-slot weights are those of the fit in use.
    for (o, R, used_expected) in ((3, 2.5, 2), (5, 2.5, 3), (5, 3.5, 4), (3, 3.5, 3))
        pg = make_pg_1d(40; range = R); nb = pg.neighbor
        m  = MUSCL(Float64, 1, 1, o, NoLimiter(), RusanovFlux())
        used = HyperCloudCore._divergence_index(Val(0), Val(1), o, length(nb.ranges[1])) - 1
        @test used == used_expected
        HyperCloudCore.prepare_geometry!(m, pg)
        S = zeros(Space{1, Float64}, length(nb.indices))
        HyperCloudCore._face_vectors!(S, nb.ranges[1], nb.distances, nb.weights, 1 / pg.meta.dx[1], 1.0, used, Val(1))
        @test all(k -> isapprox(m.dweights[k][1], S[k][1]; rtol = 1e-10, atol = 1e-10 / pg.meta.dx[1]), nb.ranges[1])
    end
    # Particles with different degrees in one cloud: 2-D MUSCL3 (divergence degree 3) on a jittered cloud with
    # R = 2Δx, where the safeguard lowers the particles with fewer than 9 neighbours to degree 2
    dx2 = 1 / 16
    pg2 = ParticleGrid(get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true), (dx2, dx2),
                       ExponentialWeightFunction(1.0, 2.0dx2), 1; randomness = (0.25dx2, 0.25dx2), rng = MersenneTwister(5))
    m2  = MUSCL(Float64, 2, 1, 3, NoLimiter(), AlignedRusanovFlux())
    HyperCloudCore.prepare_geometry!(m2, pg2)
    nb2 = pg2.neighbor
    deg(i) = HyperCloudCore._divergence_index(Val(0), Val(2), 3, length(nb2.ranges[i])) - 1
    @test any(i -> deg(i) == 2, 1:pg2.meta.N) && any(i -> deg(i) == 3, 1:pg2.meta.N)
    S2 = zeros(Space{2, Float64}, length(nb2.indices))
    ok = map(1:pg2.meta.N) do i
        HyperCloudCore._face_vectors!(S2, nb2.ranges[i], nb2.distances, nb2.weights, 1 / dx2, 1.0, deg(i), Val(2))
        all(k -> isapprox(m2.dweights[k], S2[k]; rtol = 1e-8, atol = 1e-8 / dx2), nb2.ranges[i])
    end
    @test all(ok)
end

@testset "CFL estimate: pair speeds, boundary states, cached weights" begin
    # A state-dependent wave speed 1 + 9u: a fast state on a boundary particle used to be invisible (boundary
    # particles are skipped), now it limits the step of its interior neighbours through the pair speed.
    struct FastWhereHigh <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.max_eigenvalue(::FastWhereHigh, U::State{1, Float64}, d::Int, shift::Real) = abs(1 + 9 * U[1] - shift)
    Nc = 60; dxc = 2.0 / Nc
    pgc = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = false,
                                              bc_map = Dict{Int, AbstractBoundaryCondition}(t => FixedDirichlet() for t in 1:2)),
                       (dxc,), ExponentialWeightFunction(1.0, 2.5dxc), 1)
    eqc = FastWhereHigh()
    interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
    fill!(view(pgc.rhos, 1:pgc.meta.N), zero(State{1, Float64}))
    tstep(pg, eq) = get_time_step(pg, eq, interp; cached_weights = false)    # the assembled fit (no geometry caches)
    dt_slow = tstep(pgc, eqc)
    # the boundary particle next to the interior (the outermost ones are beyond the cutoff of every interior particle)
    b = findlast(i -> pgc.core.is_boundary[i] && pgc.core.positions[i][1] < 0, 1:pgc.meta.N)
    pgc.rhos[b] = State{1, Float64}(1.0)
    dt_b = tstep(pgc, eqc)
    @test dt_b < 0.6 * dt_slow && dt_b >= 0.99 * dt_slow / 10
    pgc.rhos[b] = zero(State{1, Float64})
    i_fast = findfirst(i -> !pgc.core.is_boundary[i] && abs(pgc.core.positions[i][1]) < dxc, 1:pgc.meta.N)
    pgc.rhos[i_fast] = State{1, Float64}(1.0)
    dt_i = tstep(pgc, eqc)
    @test 0.99 * dt_slow / 10 <= dt_i <= dt_slow
    # With the divergence cache the cached per-slot weights are used (no factorisation): `get_time_step` refreshes
    # the cache itself, the kernel equals the host sum over the weights
    @test HyperCloudCore._cfl_slot_weights(interp, pgc) === nothing
    dt_c = get_time_step(pgc, eqc, interp)
    dw = HyperCloudCore._cfl_slot_weights(interp, pgc)
    @test dw !== nothing
    nbc = pgc.neighbor
    dt_host = minimum(begin
            lam_i = 1 + 9 * pgc.rhos[i][1]
            s = sum(abs(dw[k][1]) * max(lam_i, 1 + 9 * pgc.rhos[nbc.indices[k]][1]) for k in nbc.ranges[i])
            s > floatmin() ? 1 / s : Inf
        end for i in 1:pgc.meta.N if !pgc.core.is_boundary[i])
    @test isapprox(dt_c, dt_host; rtol = 1e-12)
    # They are the weights of the fit in use: with R = 2.5Δx (4 neighbours) the safeguard lowers MUSCL3's divergence
    # to degree 2 (Σ|c|Δx = 0.644 instead of 1.500 for degree 3, a 2.3× longer step); the assembled fit of the opt-out
    # takes the same degree per particle (`_cfl_degree_of`), so the two agree (Taylor fit vs fit with intercept)
    @test isapprox(dt_c, dt_i; rtol = 0.05)
    @test get_time_step(pgc, eqc, interp; cached_weights = false) == dt_i
    @test 2 * HyperCloudCore.get_time_step(pgc, eqc, CentralDivergence(Float64, 1, 1, 3); cached_weights = false) < dt_c
    @test get_time_step(pgc, eqc, interp; cached_weights = false) == dt_i     # the opt-out assembles the fit as before
    @test (@allocated get_time_step(pgc, eqc, interp)) < 8192
    # No particle restricts the step (zero wave speeds): Inf, without a warning (a field at rest; drivers decide);
    # very slow waves still restrict it (the former absolute cut-off 1e-14 of Σ|c|λ gave Inf for λ ≲ 1e-15)
    struct StandStill <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.max_eigenvalue(::StandStill, U::State{1, Float64}, d::Int, shift::Real) = abs(Float64(shift))
    @test (@test_logs get_time_step(pgc, StandStill(), interp)) == Inf
    struct Creeping <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.max_eigenvalue(::Creeping, U::State{1, Float64}, d::Int, shift::Real) = abs(1e-20 - shift)
    struct UnitSpeed <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.max_eigenvalue(::UnitSpeed, U::State{1, Float64}, d::Int, shift::Real) = abs(1.0 - shift)
    @test get_time_step(pgc, Creeping(), interp) ≈ 1e20 * get_time_step(pgc, UnitSpeed(), interp) rtol = 1e-12
end

@testset "Limiters, WENO weights and the upwind speed are scale invariant" begin
    # The round-off thresholds were absolute (1e-12, 1e-14): a box of height 1e-15 was left unlimited (Venkatakrishnan
    # increments below 1e-12, Minmod slopes below 1e-12 taken as r = 1) and WENO blended it half/half, while the same
    # box of height 1 was limited. Relative to the local data a power-of-two scale now gives bitwise scaled results.
    eq  = make_advection_1d()
    box = x -> abs(x) < 0.3 ? 1.0 : 0.0
    sc  = 2.0^-50
    @testset "$name" for (name, mk) in (("MUSCL3 VK", () -> MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux())),
                                        ("MUSCL2 Minmod", () -> MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux())),
                                        ("WENO2", () -> WENO(Float64, 1, 1, 2)))
        function run_box(a)
            pg = set_ic!(make_pg_1d(60), x -> a * box(x))
            m  = mk()
            ts = GeneralRKTimeStepper(eq, m, MOOD(), RK2_SSP_Tableau(Float64))
            dt = 0.4 * 2 / 60
            for k in 0:9; ts(eq, pg, k * dt, dt); end
            return [pg.rhos[i][1] for i in 1:pg.meta.N]
        end
        u1 = run_box(1.0)
        us = run_box(sc)
        @test us == sc .* u1
        name == "WENO2" || @test minimum(u1) >= -1e-12 && maximum(u1) <= 1 + 1e-12
    end
    # UpwindFlux (Murman–Roe) for Burgers: the secant speed for states 1e-20 apart near 1e-20 (the absolute 1e-14
    # took the Jacobian at u_L, off by half), the Jacobian only where the secant has lost its digits
    struct TinyBurgers <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.flux(::TinyBurgers, U::State{1, Float64}) = Flux{1, 1, Float64}((State{1, Float64}(U[1]^2 / 2),))
    HyperCloudCore.wave_speed(::TinyBurgers, U::State{1, Float64}, d::Int) = U[1]
    eqb = TinyBurgers()
    upw(uL, uR) = begin
        fL = Flux{1, 1, Float64}((State{1, Float64}(uL),)); fR = Flux{1, 1, Float64}((State{1, Float64}(uR),))
        UpwindFlux()(fL, fR, flux(eqb, fL[1]), flux(eqb, fR[1]), eqb)[1][1]
    end
    @test upw(1e-20, 3e-20) ≈ (0.5e-40 + 4.5e-40) / 2 - 2e-20 * 2e-20 / 2 rtol = 1e-12    # s = 2e-20 (secant)
    @test upw(1e-20, 3e-20) == 2.0^-264 * upw(2.0^132 * 1e-20, 2.0^132 * 3e-20)
    # Which speed is taken: a flux F = u whose Jacobian is reported as 7 (only to tell the branches apart). States
    # 1e-10 apart near 1 are below √ε |u|: Jacobian (s = 7); 1e-6 apart: secant (s = 1)
    struct TwoSpeeds <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.flux(::TwoSpeeds, U::State{1, Float64}) = Flux{1, 1, Float64}((U,))
    HyperCloudCore.wave_speed(::TwoSpeeds, U::State{1, Float64}, d::Int) = 7.0
    upw2(uL, uR) = (fL = Flux{1, 1, Float64}((State{1, Float64}(uL),)); fR = Flux{1, 1, Float64}((State{1, Float64}(uR),));
                    UpwindFlux()(fL, fR, fL, fR, TwoSpeeds())[1][1])
    @test upw2(1.0, 1.0 + 1e-10) ≈ (2 + 1e-10) / 2 - 7 * 1e-10 / 2 rtol = 1e-15
    @test upw2(1.0, 1.0 + 1e-6) ≈ (2 + 1e-6) / 2 - 1e-6 / 2 rtol = 1e-15
    # Float32 WENO: the offset relative to the indicators normalised by max(u_i², IS_C) keeps the weights scale free
    # (an offset 1e-12 max(u_i², IS_C) underflows below |u| ≈ 1e-13 in Float32: deviations of 1.4e-4 to 4.2e-4 of the
    # peak at 2^-50). Bitwise while u² and the indicators stay normal numbers (box, wide Gaussian); within 5e-8 where
    # they underflow (Gaussian tails below 1e-21, the zero-slope points of a sine)
    pg32 = ParticleGrid(get_rectangular_domain(Float32, (-1.0,), (1.0,); is_periodic = true), (2f0 / 60,),
                        ExponentialWeightFunction(1f0, 2.5f0 * 2f0 / 60), 1)
    eq32 = LinearAdvection(((1f0,),), Float32)
    w32  = WENO(Float32, 1, 1, 2)
    ib32 = HyperCloudCore.InteractionBuffer{1, 1, Float32}()
    update_size!(ib32, length(pg32.neighbor.indices))
    fill!(view(pg32.core.particle_orders, 1:pg32.meta.N), 2)
    function weno_div(a, f)
        for i in 1:pg32.meta.N; pg32.rhos[i] = State{1, Float32}(a * Float32(f(pg32.core.positions[i][1]))); end
        return [w32(eq32, i, pg32.rhos[i], pg32.neighbor.ranges[i], pg32, pg32.rhos, ib32, EPD1())[1] for i in 1:pg32.meta.N]
    end
    s50 = Float32(2.0^-50)
    for f in (box, x -> exp(-x^2 / 0.2))
        @test weno_div(s50, f) == s50 .* weno_div(1f0, f)
    end
    for f in (x -> sinpi(x), x -> exp(-x^2 / 0.02))
        d1 = weno_div(1f0, f)
        @test maximum(abs.(weno_div(s50, f) ./ s50 .- d1)) <= 1f-6 * maximum(abs.(d1))
    end
end

@testset "Limiters keep Float32 reconstructions positive at near-vacuum minima" begin
    # u = 1e-9 at every 7th particle, 1 elsewhere: at such a minimum the gradient is at round-off level. A cut-off
    # relative to the whole local range (16 eps · 1) let it through and took 22 interface values below zero (down to
    # -4e-7); relative to u_i and the bound the increment points to (u_min ≈ 0), it is limited
    N  = 100
    pg = ParticleGrid(get_rectangular_domain(Float32, (-1.0,), (1.0,); is_periodic = true), (2f0 / N,),
                      ExponentialWeightFunction(1f0, 2.5f0 * 2f0 / N), 1)
    n  = pg.meta.N
    for i in 1:n
        pg.rhos[i] = State{1, Float32}(mod(round(Int, (pg.core.positions[i][1] + 1) * N / 2), 7) == 3 ? 1f-9 : 1f0)
    end
    nb = pg.neighbor
    ib = HyperCloudCore.InteractionBuffer{1, 1, Float32}()
    update_size!(ib, length(nb.indices))
    for lim in (BarthJespersenLimiter(:hard), VenkatakrishnanLimiter(:hard))
        m = MUSCL(Float32, 1, 1, 2, lim, RusanovFlux())
        update_size!(m, n)
        fill!(view(pg.core.particle_orders, 1:n), 2)
        for i in 1:n; update_content!(m, i, pg.rhos[i], nb.ranges[i], pg, pg.rhos, ib); end
        @test all(i -> all(k -> pg.rhos[i][1] + m.gradients[i][1][1] * 0.5f0 * nb.distances[k][1] >= 0, nb.ranges[i]), 1:n)
    end
end

@testset "Limited reconstructions stay in the local bounds" begin
    # The interface (midpoint) reconstructions of a limited MUSCL3 lie within [min, max] of the neighbourhood, for
    # steps, kinks, narrow peaks and ramps; unlimited they overshoot (16 % on the box)
    eq = make_advection_1d()
    function max_overshoot(limiter, ic; order = 3, N = 60)
        pg = set_ic!(make_pg_1d(N), ic)
        m  = MUSCL(Float64, 1, 1, order, limiter, RusanovFlux())
        ts = GeneralRKTimeStepper(eq, m, MOOD(), RK3_SSP_Tableau(Float64))
        HyperCloudCore.update_size!(ts, N, length(pg.neighbor.indices), false); HyperCloudCore.update_size!(m, N)
        fill!(view(pg.core.particle_orders, 1:N), order)
        HyperCloudCore.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
        nb = pg.neighbor; worst = 0.0
        for i in 1:N
            lo, hi = extrema(push!([pg.rhos[nb.indices[k]][1] for k in nb.ranges[i]], pg.rhos[i][1]))
            for k in nb.ranges[i]
                p = HyperCloudCore.build_basis(Val(order - 1), 0.5 * nb.distances[k])
                r = pg.rhos[i][1] + sum(m.gradients[i][b][1] * p[b] for b in eachindex(p))
                worst = max(worst, r - hi, lo - r)
            end
        end
        return worst
    end
    ics = (x -> 0.5 * (1 + tanh(x / 0.04)), x -> abs(x) < 0.3 ? 1.0 : 0.0, x -> abs(x), x -> exp(-x^2 / 0.002),
           x -> x < 0 ? 0.0 : x < 0.2 ? 5x : 0.5)
    for lim in (BarthJespersenLimiter(:soft), VenkatakrishnanLimiter(:hard), MinmodLimiter(:hard)), ic in ics
        @test max_overshoot(lim, ic) <= 1e-12
    end
    @test max_overshoot(NoLimiter(), ics[2]) > 0.1
end

@testset "MOODPAD: admissibility only" begin
    # Scalar advection with the admissible set u ≥ 0. An unlimited MUSCL3 undershoots a box; with MOODPAD the
    # inadmissible candidates drop their order and the solution stays admissible, with no DMP involved. On a
    # smooth profile MOODPAD never triggers and reproduces the run without MOOD.
    struct PositiveAdvection <: HyperbolicPDE{1, 1, Float64} end
    HyperCloudCore.flux(::PositiveAdvection, U::State{1, Float64}) = Flux{1, 1, Float64}((U,))
    HyperCloudCore.wave_speed(::PositiveAdvection, U::State{1, Float64}, d::Int) = 1.0
    HyperCloudCore.cons2prim(::PositiveAdvection, U::State) = U
    HyperCloudCore.is_admissible(::PositiveAdvection, U::State{1, Float64}) = U[1] >= 0
    eqp = PositiveAdvection()
    function run_pad(ic, mood, steps)
        pg = set_ic!(make_pg_1d(100), ic)
        m  = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
        ts = GeneralRKTimeStepper(eqp, m, mood, RK3_SSP_Tableau(Float64))
        drops = 0; umin = Inf
        for k in 1:steps
            dt = 0.4 * get_time_step(pg, eqp, m)
            ts(eqp, pg, (k - 1) * dt, dt)
            drops += count(<(3), view(pg.core.particle_orders, 1:pg.meta.N))
            umin = min(umin, minimum(pg.rhos[i][1] for i in 1:pg.meta.N))
        end
        return [pg.rhos[i][1] for i in 1:pg.meta.N], umin, drops
    end
    box = x -> abs(x) < 0.3 ? 1.0 : 0.0
    _, umin_none, _ = run_pad(box, MOOD(), 30)
    _, umin_pad, drops_pad = run_pad(box, MOOD(EPD1(), MOODPAD()), 30)
    @test umin_none < -1e-3                      # the unlimited scheme undershoots
    @test umin_pad >= -1e-12 && drops_pad > 0    # PAD alone keeps the solution admissible
    gauss = x -> 1 + exp(-x^2 / 0.02)           # strictly positive: the unlimited scheme's small undershoots stay admissible
    u_none, _, _ = run_pad(gauss, MOOD(), 20)
    u_pad, _, drops_smooth = run_pad(gauss, MOOD(EPD1(), MOODPAD()), 20)
    @test drops_smooth == 0 && all(isapprox.(u_none, u_pad; atol = 1e-14))
    # Above the positivity limit of the first-order update a candidate at order 1 stays inadmissible: MOOD accepts it
    # (it cannot drop further), counts it and warns once per stepper; admissible steps count zero
    pg = set_ic!(make_pg_1d(100), box)
    m  = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
    ts = GeneralRKTimeStepper(eqp, m, MOOD(EPD1(), MOODPAD()), RK3_SSP_Tableau(Float64))
    dt = get_time_step(pg, eqp, m)
    @test_logs ts(eqp, pg, 0.0, 0.4dt)
    @test mood_inadmissible(ts) == 0
    @test_logs (:warn, r"inadmissible candidate") ts(eqp, pg, 0.4dt, 3dt)
    n_bad = mood_inadmissible(ts)
    @test n_bad > 0                       # (the substeps are checked: the RK3 combination itself may be positive again)
    @test_logs ts(eqp, pg, 3.4dt, 0.4dt)
    @test build_mood_criterion(Val(:PAD), Dict{Symbol, Any}(), Dict{Symbol, Any}()) isa MOODPAD
    @test MOOD(EPD1(), MOODPAD())(nothing, 1, State{1, Float64}(0.0), 1:0, State{1, Float64}(-1.0), nothing, nothing) == false
end

@testset "Memory budget" begin
    N  = 400
    eq = make_advection_1d()
    pg = set_ic!(make_pg_1d(N), x -> exp(-x^2 / 0.02))
    interp = MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux())
    ts = GeneralRKTimeStepper(eq, interp, MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
    h  = 0.4 * (2 / N)
    ts(eq, pg, 0.0, h)                                       # sizes the stepper and interpolator buffers
    S, F = sizeof(State{1, Float64}), sizeof(Flux{1, 1, Float64})

    @testset "estimate" begin
        est = memory_estimate(pg, ts, interp)
        @test est.particles == N && est.slots == sum(view(pg.neighbor.counts, 1:N))   # row-major: the neighbour total
        @test slots_per_particle(pg) == est.slots / N
        @test est.bytes == N * est.per_particle + est.slots * est.per_slot + est.fixed
        @test est.fixed == sizeof(Int) * (length(pg.bins.cell_start) + length(pg.bins.cell_count)) +
                           sizeof(eltype(pg.bins.bin_neighbors)) * length(pg.bins.bin_neighbors) + sizeof(UnitRange{Int})
        g = memory_estimate(pg)
        # Stepper: rho_n, rho_cand, 3 stages × (Y, K_E) = 8 states (without implicit sources no K_I is written, and none
        # is sized), plus the Euler substep MOOD checks with an SSP tableau (rho_sub) if MOOD is on; 5 Bool masks, 1 Int
        # snapshot; per slot df_flux, df_scratch, mask. No position buffers on a static grid.
        @test memory_estimate(pg, ts).per_particle - g.per_particle ==
              (8 + HyperCloudCore._checks_substeps(ts)) * S + 5 + sizeof(Int)
        @test memory_estimate(pg, ts).per_slot - g.per_slot == F + S + 1
        # MUSCL3: gradients SVector{2, State} + the reconstruction cache (SMatrix{2,2} + Bool) + the divergence
        # cache (degree 3 with a constant term: SMatrix{4,4} + Bool)
        @test memory_estimate(pg, interp).per_particle - g.per_particle ==
              2S + sizeof(SMatrix{2, 2, Float64, 4}) + 1 + sizeof(SMatrix{4, 4, Float64, 16}) + 1
        @test memory_estimate(pg, interp).per_slot == g.per_slot + sizeof(Space{1, Float64})   # the per-slot divergence weights (CFL, aligned flux, streaming)
        interp_a = MUSCL(Float64, 1, 1, 3, NoLimiter(), AlignedRusanovFlux())
        @test memory_estimate(pg, interp_a).per_slot == g.per_slot + sizeof(Space{1, Float64})
        # A streamed scheme keeps the per-slot weights and the stepper drops its per-slot flux buffers
        interp_s = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux(); streamed = true)
        ts_s     = GeneralRKTimeStepper(eq, interp_s, MOOD(), RK3_SSP_Tableau(Float64))
        @test memory_estimate(pg, ts_s, interp_s).per_slot - g.per_slot == sizeof(Space{1, Float64})
        @test !uses_slot_buffers(interp_s) && uses_slot_buffers(interp)
        # A moving grid adds x_n, x_cand and 3 stages × (X, K_X): 8 position buffers, and the same 8 volume buffers
        pgm = make_pg_1d(N; mover = LagrangianMover())
        tsm = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
        @test memory_estimate(pgm, tsm).per_particle - memory_estimate(pgm).per_particle == 8S + 5 + sizeof(Int) + 8 * sizeof(Space{1, Float64}) + 8 * sizeof(Float64)
        @test memory_estimate(pg, ts, interp; particles = 2N, slots = 3).bytes == 2N * est.per_particle + 3 * est.per_slot + est.fixed
    end

    @testset "reserve!" begin
        est = memory_estimate(pg, ts, interp)
        spp = slots_per_particle(pg)
        r = reserve!(pg, ts, interp; limit = 2 * est.bytes, tolerance = 0.1)
        @test r.limit == 2 * est.bytes
        @test r.particles == floor(Int, (floor(Int, 0.9 * r.limit) - est.fixed) / (est.per_particle + spp * est.per_slot))
        @test r.slots == ceil(Int, r.particles * spp)
        @test r.bytes == memory_estimate(pg, ts, interp; particles = r.particles, slots = r.slots).bytes <= 0.9 * r.limit
        @test length(ts.rho_n) == r.particles && length(interp.gradients) == r.particles
        @test length(pg.neighbor.indices) == r.slots && length(ts.int_buffer.df_flux) == r.slots
        @test length(pg.neighbor.ranges) == r.particles + 1 && all(isempty, view(pg.neighbor.ranges, (N + 2):(r.particles + 1)))
        @test ts.rho_n.fixed && pg.neighbor.indices.fixed && pg.rhos.fixed && !Growable(zeros(2)).fixed
        ts(eq, pg, h, h); ts(eq, pg, 2h, h)                  # steps run inside the reservation
        @test length(ts.rho_n) == r.particles && length(pg.neighbor.indices) == r.slots
        @test_throws CapacityError HyperCloudCore.ensure_capacity!(pg, r.particles + 1)
        @test_throws CapacityError HyperCloudCore.ensure_capacity!(pg.neighbor, r.slots + 1)
        @test_throws CapacityError HyperCloudCore.ensure_capacity!(ts.rho_n, r.particles + 1)
        HyperCloudCore.ensure_capacity!(ts.rho_n, r.particles)                    # within the reservation: no-op
        @test_throws ArgumentError reserve!(pg, ts, interp; limit = est.bytes ÷ 2)
        @test_throws ArgumentError reserve!(pg, ts, interp; limit = 2 * est.bytes, slots_per_particle = 0)   # lists do not fit
        @test_throws ArgumentError reserve!(pg, ts, interp; limit = 2 * est.bytes, tolerance = 1.0)
        @test_throws ArgumentError reserve!(pg, ts, interp; limit = est.fixed)
        gr = Growable(zeros(2))
        HyperCloudCore.ensure_capacity!(gr, 3)                                    # an unreserved buffer grows
        @test length(gr) == ceil(Int, 3 * 1.25)
    end

    @testset "exact fit and outgrowing the budget" begin
        pg2 = set_ic!(make_pg_1d(N), x -> 0.0)
        est = memory_estimate(pg2)
        r = reserve!(pg2; limit = est.bytes + 1, tolerance = 0)
        @test r.particles == N && r.bytes == est.bytes
        pg2.neighbor(pg2)                                    # a search with the same lists fits
        @test length(pg2.neighbor.indices) == r.slots
        pos = pg2.core.positions
        for i in 1:N; pos[i] = pos[i] / 2; end               # twice as dense: more neighbours than reserved
        @test_throws CapacityError pg2.neighbor(pg2)
    end
end

@testset "Moving grids" begin
    N  = 60
    c  = 0.7
    eq = make_advection_1d(c)
    ic = x -> 0.5 + 0.3 * sin(π * x)
    dx = 2 / N

    @testset "grid_velocity" begin
        pg = make_pg_1d(N)
        u  = State{1, Float64}(1.0)
        @test grid_velocity(NoGridMover(), eq, u, 1, pg, 0.0) == zero(Space{1, Float64})
        @test grid_velocity(LagrangianMover(), eq, u, 1, pg, 0.0) == Space{1, Float64}(c)
        @test grid_velocity(ScaledLagrangianMover(0.5), eq, u, 1, pg, 0.0) == Space{1, Float64}(0.5c)
        pm = PrescribedMover((x, t) -> Space{1, Float64}(2.0 * x[1] + t))
        @test grid_velocity(pm, eq, u, 3, pg, 1.0) == Space{1, Float64}(2.0 * pg.core.positions[3][1] + 1.0)
    end

    @testset "refresh_geometry! matches the full search and respects periodicity" begin
        pg = make_pg_1d(N)
        Np = pg.meta.N
        n_tot = last(pg.neighbor.ranges[Np])                  # buffers are over-allocated; compare active slots only
        d0, w0 = pg.neighbor.distances[1:n_tot], pg.neighbor.weights[1:n_tot]
        refresh_geometry!(pg)
        @test pg.neighbor.distances[1:n_tot] == d0 && pg.neighbor.weights[1:n_tot] == w0

        shift = Space{1, Float64}(0.37 * 2.0)                 # rigid translation, leaves the canvas
        for i in 1:Np; pg.core.positions[i] += shift; end
        refresh_geometry!(pg)
        @test all(isapprox.(pg.neighbor.distances[1:n_tot], d0; atol = 1e-12))   # minimal-image distances unchanged
        @test all(isapprox.(pg.neighbor.weights[1:n_tot], w0; atol = 1e-12))

        # Pairs that drift beyond R lose their weight
        pg.core.positions[1] += Space{1, Float64}(0.5)
        refresh_geometry!(pg)
        @test all(k -> pg.neighbor.weights[k] == 0.0, pg.neighbor.ranges[1])
    end

    @testset "ALEFrame: relative flux, shifted spectrum" begin
        pg = make_pg_1d(N)
        u  = State{1, Float64}(0.8)
        ale = ALEFrame(eq, Space{1, Float64}(c))                   # frame moving with the flow
        @test flux(ale, u)[1][1] == 0.0
        @test max_eigenvalue(ale, u, 1) == 0.0
        @test wave_speed(ale, u, 1) == 0.0
        ale2 = ALEFrame(eq, Space{1, Float64}(-c))
        @test flux(ale2, u)[1][1] ≈ 2c * 0.8
        @test max_eigenvalue(ale2, u, 1) ≈ 2c
        @test cons2prim(ale, u) == u
    end

    @testset "Lagrangian transport is exact for every scheme" begin
        # w = u freezes the relative flux F − w_i ρ to zero, so ρ is carried unchanged by the particles
        schemes = (CentralDivergence(Float64, 1, 1, 1),
                   MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux()),
                   MUSCL(Float64, 1, 1, 4, NoLimiter(), RusanovFlux()),
                   WENO(Float64, 1, 1, 2),
                   UpwindDivergence(Float64, 1, 1, 1, :Classic, RusanovFlux()))
        for interp in schemes
            pg = set_ic!(make_pg_1d(N; mover = LagrangianMover()), ic)
            Np = pg.meta.N
            x0 = copy(view(pg.core.positions, 1:Np))
            r0 = copy(view(pg.rhos, 1:Np))
            ts = GeneralRKTimeStepper(eq, interp, MOOD(), RK2_SSP_Tableau(Float64))
            dt = 0.4 * dx / c
            n_steps = 12
            for k in 0:n_steps-1; ts(eq, pg, k * dt, dt); end
            t = n_steps * dt
            wrap(x) = -1.0 + mod(x + 1.0, 2.0)
            @test all(i -> isapprox(pg.rhos[i][1], r0[i][1]; atol = 1e-10), 1:Np)
            @test all(i -> isapprox(pg.core.positions[i][1], wrap(x0[i][1] + c * t); atol = 1e-10), 1:Np)
        end
    end

    @testset "Split passes of MUSCL (as on devices) reproduce the single pass: static, Lagrangian, scaled Lagrangian" begin
        # `_SPLIT_PATHS[] = true` runs the pre-pass and the flux pass twice on the CPU, over the particles with the cached
        # fit and over the others (MOOD lowers orders: both passes have particles), as a KA backend does
        eqs = Burgers()
        u0(x) = 0.5 + 0.5 * sin(π * x)
        function split_run(mover, split)
            HyperCloudCore._SPLIT_PATHS[] = split
            try
                pg = set_ic!(make_pg_1d(80; mover = mover, range = 3.5), u0)
                interp = MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux())
                ts = GeneralRKTimeStepper(eqs, interp, MOOD(EPD1(), MOODu1(1e-6)), RK2_SSP_Tableau(Float64))
                for k in 0:39; ts(eqs, pg, k * 0.01, 0.01); end                      # through the shock (t = 0.4)
                return copy(view(pg.rhos, 1:pg.meta.N)), copy(view(pg.core.positions, 1:pg.meta.N)), any(mood_flags(ts))
            finally
                HyperCloudCore._SPLIT_PATHS[] = nothing
            end
        end
        for mover in (NoGridMover(), LagrangianMover(), ScaledLagrangianMover(0.5))
            r1, x1, _ = split_run(mover, false)
            r2, x2, flagged = split_run(mover, true)
            @test r1 == r2 && x1 == x2                                                  # bit for bit
        end
    end

    @testset "Lagrangian Burgers: the conservative frame keeps the mass through a shock" begin
        # A cloud moving with w = 0.2 u crosses the shock of 0.5 + 0.5 sin(πx) (shock speed 0.5; particles compress by
        # (0.5 − 0.2 u_R) / (0.5 − 0.2 u_L) ≈ 3). With the particle's frozen velocity (ALEFrame, −div F + w_i·∇u) a
        # Lagrangian cloud gained mass at a shock at a rate independent of N (Sod: +0.1 % per 0.2 s, the shock 0.012 too
        # far at every N); the conservative form (LagrangianFrame, −div(F − wu) − u div w) keeps Σ V u (MLS volumes)
        # at its exact value 1 to the scheme's accuracy, and the drift shrinks with N.
        eqb = Burgers()                                           # (own names: the enclosing `eq`, `ic` are the advection's)
        ub0(x) = 0.5 + 0.5 * sin(π * x)
        function burgers_run(N, tend)
            pg = set_ic!(make_pg_1d(N; mover = ScaledLagrangianMover(0.2), range = 3.5), ub0)
            interp = MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux())
            ts = GeneralRKTimeStepper(eqb, interp, MOOD(), RK2_SSP_Tableau(Float64); volume_estimator = MLSVolumes(2))
            dt = 0.2 * (2 / N); t = 0.0
            while t < tend - 1e-12; d = min(dt, tend - t); ts(eqb, pg, t, d); t += d; end
            N_p = pg.meta.N
            return sum(pg.core.volumes[i] * pg.rhos[i][1] for i in 1:N_p) - 1.0, pg
        end
        dm100s, _ = burgers_run(100, 0.6)                         # smooth (breaking at t = 0.64)
        dm200s, _ = burgers_run(200, 0.6)
        @test abs(dm100s) < 2e-3 && abs(dm200s) < 2e-3                 # measured 5.0e-4 / 5.5e-4: the frame's flux 0.3 u² is not zero
        dm100, pg100 = burgers_run(100, 1.2)                      # through the shock
        dm200, pg200 = burgers_run(200, 1.2)
        @test abs(dm100) < 5e-3 && abs(dm200) < 4e-3                   # measured 3.4e-3 / 3.5e-3 (frozen frame: 1.0e-2 / 8.8e-3); w = 0.2 u: the
                                                                       # frame's flux 0.3 u² is not zero, its central part keeps the pair defect
        @test all(i -> 0.0 <= pg200.rhos[i][1] <= 1.1, 1:pg200.meta.N)
        # the exact LagrangianFrame flux and volume term
        fr = LagrangianFrame(eqb, 0.2)
        u = State{1, Float64}(0.8)
        @test flux(fr, u)[1][1] ≈ 0.8^2 / 2 - 0.2 * 0.8 * 0.8 && max_eigenvalue(fr, u, 1) ≈ 0.8 - 0.16
        @test abs(HyperCloudCore.ale_volume_term(fr, u, State{1, Float64}(1.0), State{1, Float64}(0.6))[1][1]) < 1e-15   # w_ij = w_i
        @test HyperCloudCore.ale_volume_term(fr, u, State{1, Float64}(1.0), State{1, Float64}(1.0))[1][1] ≈ 0.2 * (1.0 - 0.8) * 0.8
        @test HyperCloudCore.ale_volume_term(eqb, u, u, u) == zero(Flux{1, 1, Float64})
    end

    @testset "Lagrangian isothermal Euler: the mass is conserved to round-off (content form)" begin
        # For w = u the mass flux ρ(u − w) of the Lagrangian frame vanishes, the dissipation of every pair is antisymmetric,
        # and the stages carry the content V ρ: Σ V ρ on a periodic cloud is exact up to round-off, with the scheme's own
        # volumes (integrated from V div w; the estimator is not run after the step, see the volumes check below). With
        # w = u/2 the frame's mass flux ρu/2 is not zero and its central part keeps the collocation scheme's pair defect
        # (small on this smooth wave, not zero).
        eqi = IsothermalEuler(1.0)
        ρ0(x) = 1 + 0.2 * sin(2π * x); u0i(x) = 0.2 * sin(2π * x)
        function iso_run(mover, N, tend)
            dxi = 2 / N
            pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true), (dxi,), ExponentialWeightFunction(1.0, 3.5dxi), 2; mover = mover)
            for i in 1:pg.meta.N
                x = pg.core.positions[i][1]; pg.rhos[i] = State{2, Float64}(ρ0(x), ρ0(x) * u0i(x))
            end
            m0 = sum(pg.core.volumes[i] * pg.rhos[i][1] for i in 1:pg.meta.N)
            interp = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
            ts = GeneralRKTimeStepper(eqi, interp, MOOD(), RK2_SSP_Tableau(Float64); volume_estimator = MLSVolumes(2))
            dt = 0.2 * (2 / N) / 1.4; t = 0.0
            while t < tend - 1e-12; d = min(dt, tend - t); ts(eqi, pg, t, d); t += d; end
            return sum(pg.core.volumes[i] * pg.rhos[i][1] for i in 1:pg.meta.N) - m0, pg
        end
        dm_lag, pgl = iso_run(LagrangianMover(), 100, 0.5)
        @test abs(dm_lag) < 1e-12
        @test all(i -> pgl.rhos[i][1] > 0, 1:pgl.meta.N)
        # the volumes are the scheme's: Σ V drifts from |Ω| = 2 by the discretisation error of div w only, and they are
        # not the estimate (which would differ per particle by the jitter of the cloud); a collapsing stage volume is floored
        V_scheme = copy(view(pgl.core.volumes, 1:pgl.meta.N))
        @test abs(sum(V_scheme) - 2.0) < 2e-3
        update_volumes!(pgl, MLSVolumes(2))
        @test maximum(abs.(view(pgl.core.volumes, 1:pgl.meta.N) .- V_scheme)) > 1e-7
        @test HyperCloudCore._floor_volume(0.01, 1.0) == 0.1 && HyperCloudCore._floor_volume(0.5, 1.0) == 0.5 &&
              HyperCloudCore._floor_volume(0.01f0, 1.0f0) === 0.1f0
        dm_half, _ = iso_run(ScaledLagrangianMover(0.5), 100, 0.5)
        @test abs(dm_half) < 5e-3                                        # the pair defect of the central part (measured 1.3e-3)
    end

    @testset "A collapsing Lagrangian cloud is reported once" begin
        # Pure Lagrangian Burgers (w = u): the particles behind the shock of ½ + ½ sin πx are faster than those ahead and
        # pile into it; nearly coincident pairs feel no mutual dissipation (their MLS weights vanish with the distance), so
        # the stepper warns once when the closest interior pair is below a tenth of the spacing (or a particle has no
        # neighbour): on the Woodward-Colella blast such a run reported +78 % of mass without failing.
        eqb2 = Burgers()
        pgc = set_ic!(make_pg_1d(100; mover = LagrangianMover(), range = 3.5), x -> 0.5 + 0.5 * sin(π * x))
        tsc = GeneralRKTimeStepper(eqb2, MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(), RK2_SSP_Tableau(Float64);
                                   volume_estimator = MLSVolumes(2))
        HyperCloudCore._WARNED_CLOUD[] = false
        tc = 0.0; dtc = 0.2 * 0.02
        @test_logs (:warn, r"collapsing or stretching") match_mode = :any begin
            while tc < 1.5 - 1e-12 && !HyperCloudCore._WARNED_CLOUD[]          # (the collapsed cloud fails later on)
                tsc(eqb2, pgc, tc, dtc); tc += dtc
            end
        end
        @test HyperCloudCore._WARNED_CLOUD[]
        HyperCloudCore._WARNED_CLOUD[] = false
        # a regular cloud (the ScaledLagrangianMover(0.2) run of the previous testset) does not trigger it
        pgr = set_ic!(make_pg_1d(100; mover = ScaledLagrangianMover(0.2), range = 3.5), x -> 0.5 + 0.5 * sin(π * x))
        tsr = GeneralRKTimeStepper(eqb2, MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(), RK2_SSP_Tableau(Float64);
                                   volume_estimator = MLSVolumes(2))
        tr = 0.0
        while tr < 1.2 - 1e-12; tsr(eqb2, pgr, tr, dtc); tr += dtc; end
        @test !HyperCloudCore._WARNED_CLOUD[]
    end

    @testset "Prescribed motion keeps a 2nd-order MUSCL scheme accurate and conservative" begin
        mover = PrescribedMover((x, t) -> Space{1, Float64}(0.3 * sin(π * x[1])))
        errs = Float64[]
        for n in (60, 120)
            pg = set_ic!(make_pg_1d(n; mover = mover), ic)
            interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.3 * (2 / n) / (c + 0.3)
            t  = 0.0
            while t < 0.5 - 1e-12
                h = min(dt, 0.5 - t); ts(eq, pg, t, h); t += h
            end
            Np = pg.meta.N
            exact = i -> ic(pg.core.positions[i][1] - c * t)   # periodic, ic is 2-periodic on [-1,1]
            push!(errs, sqrt(sum((pg.rhos[i][1] - exact(i))^2 for i in 1:Np) / Np))
            @test all(r -> isfinite(r[1]), pg.rhos)
        end
        eoc = log2(errs[1] / errs[2])
        @test eoc > 1.5
    end
end

@testset "Moving boundaries" begin
    BCD = Dict{Int, AbstractBoundaryCondition}

    @testset "Rigid motions, moving pieces, shapes in time" begin
        m = translating((1.0, 0.0))
        p = m(0.5)
        @test p isa RigidMotion{2, Float64} && p.c == SVector(0.5, 0.0) && p.v == SVector(1.0, 0.0) && p.R == SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0)
        @test HyperCloudCore.body_to_world(p, SVector(0.1, 0.2)) == SVector(0.6, 0.2) && HyperCloudCore.body_velocity(p, SVector(3.0, 3.0)) == SVector(1.0, 0.0)
        r = rotating(2.0; center = (1.0, 0.0))(π / 4)
        @test HyperCloudCore.body_to_world(r, SVector(2.0, 0.0)) ≈ SVector(1.0, 1.0)            # (1,0) + R(π/2)(1,0)
        @test HyperCloudCore.body_velocity(r, SVector(1.0, 1.0)) ≈ SVector(-2.0, 0.0)           # ω k × (x - c0)
        r3 = rotating((0.0, 0.0, 1.0), 2.0; center = (1.0, 0.0, 0.0))(π / 4)
        @test HyperCloudCore.body_to_world(r3, SVector(2.0, 0.0, 0.0)) ≈ SVector(1.0, 1.0, 0.0)
        @test RigidMotion(2, Float32).R == SMatrix{2, 2, Float32}(1, 0, 0, 1)

        plate = Moving(Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4), rotating(1.0))
        chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate
        @test moving_pieces(chan) === (plate,) && moving_pieces(Cuboid((0.0,), (1.0,))) === ()
        @test signed_distance(chan, SVector(0.0, 0.0)) ≈ 0.05                                  # inside the plate at t = 0
        s1 = at_time(chan, π / 2)
        @test signed_distance(s1, SVector(0.0, 0.1)) > 0 && signed_distance(s1, SVector(0.1, 0.0)) < 0
        @test boundary_tag(s1, SVector(0.0, 0.3)) == 6 && boundary_normal(s1, SVector(0.0, 0.3)) ≈ SVector(0.0, -1.0)   # the plate's x-max face, outward of the fluid
        @test wall_velocity(chan, SVector(0.3, 0.0), 0.0) ≈ SVector(0.0, 0.3) atol = 1e-12
        @test wall_velocity(chan, SVector(0.0, 0.45), 0.0) == SVector(0.0, 0.0)
        @test at_time(Cuboid((0.0,), (1.0,)), 3.0) === Cuboid((0.0,), (1.0,)) || signed_distance(at_time(Cuboid((0.0,), (1.0,)), 3.0), SVector(0.5)) == -0.5
        @test shape_volume(plate) ≈ 0.04 && bounding_box(at_time(plate, π / 2))[2] ≈ SVector(0.05, 0.2)
        @test_throws ArgumentError Moving(chan, translating((1.0, 0.0)))                        # nested moving piece
        @test_throws ArgumentError Moving(Ball((0.0, 0.0), 1.0), t -> 1.0)                       # not a RigidMotion
    end

    @testset "Grid: pieces by tag, ghost motions, exact placement, KA parity" begin
        plate = Moving(Tagged(Cuboid((-0.2, -0.04), (0.2, 0.04)), t -> t + 4), rotating(1.0))
        chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate
        geom  = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                bc_map = BCD(t => MirrorBC(; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
        @test has_moving_pieces(geom) && !has_moving_pieces(get_rectangular_domain(Float64, (0.0,), (1.0,)))
        h  = 1 / 40
        pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        @test geom.piece_of_tag == [0, 0, 0, 0, 0, 1, 1, 1, 1]
        gm = HyperCloudCore.tag_motion(geom, 5, 0.0, 0.1)
        @test HyperCloudCore.move(gm, SVector(0.2, 0.0)) ≈ SVector(0.2cos(0.1), 0.2sin(0.1))
        @test HyperCloudCore.rotate(gm, SVector(1.0, 0.0)) ≈ SVector(cos(0.1), sin(0.1))
        @test HyperCloudCore.velocity(gm, SVector(0.0, 0.2)) ≈ SVector(-0.2, 0.0)
        @test HyperCloudCore.tag_motion(geom, 3, 0.0, 0.1) == HyperCloudCore.GhostMotion(Val(2), Float64)
        # a tag shared by a moving and a static piece is refused
        bad = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - Moving(Tagged(Cuboid((-0.2, -0.04), (0.2, 0.04)), 3), rotating(1.0))
        @test_throws ArgumentError ParticleGrid(GeometricDomain(bad; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5)),
                                                (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        # a moving piece without ghosts of its own (a piston face on the end of the canvas: the tie goes to the
        # static piece) is refused
        flush_face = intersect(Tagged(Cuboid((0.0,), (1.0,)), 1), Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((-0.5,))))
        @test_throws ArgumentError ParticleGrid(GeometricDomain(flush_face; mins = (0.0,), maxs = (1.0,)), (0.05,), ExponentialWeightFunction(1.0, 0.125), 1)
        # no interior particle within h/2 of a moving piece at t = 0 (the lattice point on the face is a ghost at h/2)
        tube = intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((-0.5,))))
        pgt = ParticleGrid(GeometricDomain(tube; mins = (0.0,), maxs = (1.5,)), (0.05,), ExponentialWeightFunction(1.0, 0.125), 1)
        @test all(i -> pgt.core.is_boundary[i] || pgt.core.positions[i][1] <= 1 - 0.025 + 1e-12, 1:pgt.meta.N)
        @test any(i -> pgt.core.is_boundary[i] && pgt.core.tags[i] == 2 && pgt.core.positions[i][1] ≈ 1.025, 1:pgt.meta.N)

        # 200 RK3 steps: the plate's ghosts are on the exactly rotated lattice, the normals unit, boundary_time = t;
        # the fluid at rest (velocity 0) so only the sweeps act: the scalar stays within its initial range
        eq0 = LinearAdvection(((0.0,), (0.0,)), Float64)
        u0(x) = 1 + exp(-(x[1]^2 + x[2]^2) / 0.05)
        for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i])); end
        ghost0 = [pg.core.positions[i] for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] >= 5]
        ts  = GeneralRKTimeStepper(eq0, MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux()), MOOD(), RK3_SSP_Tableau(Float64))
        dt  = 0.005; t = 0.0
        for _ in 1:200; ts(eq0, pg, t, dt); t += dt; end
        Rθ = SMatrix{2, 2}(cos(t), sin(t), -sin(t), cos(t))
        gh = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] >= 5]
        @test length(gh) == length(ghost0) && pg.meta.boundary_time ≈ t && pg.meta.sweep_time ≈ t
        @test maximum(minimum(norm(pg.core.positions[i] - Rθ * x0) for i in gh) for x0 in ghost0) < 1e-12
        @test all(i -> abs(norm(pg.core.normals[i]) - 1) < 1e-12, gh)
        sh = at_time(chan, t)
        inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
        @test all(i -> maximum(abs, pg.core.positions[i]) > 0.3 || signed_distance(sh, pg.core.positions[i]) <= -0.25h + 1e-12, inner)
        @test minimum(sqrt(minimum(sum(abs2, pg.neighbor.distances[k]) for k in pg.neighbor.ranges[i])) for i in inner) >= 0.5h - 1e-12
        @test all(i -> 1 - 1e-9 <= pg.rhos[i][1] <= 2 + 1e-9, inner)
        # the KA CPU backend places the ghosts the same way
        pgk = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        Xk  = copy(view(pgk.core.positions, 1:pgk.meta.N))
        place_ghosts!(pgk, Xk, 0.0, 0.3)
        nk  = copy(view(pgk.core.normals, 1:pgk.meta.N))
        pgp = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        Xp  = copy(view(pgp.core.positions, 1:pgp.meta.N))
        try
            set_backend!(KABackend(HyperCloudCore.KA.CPU(); workgroupsize = 32))
            place_ghosts!(pgp, Xp, 0.0, 0.3)
        finally
            set_backend!(PolyesterBackend())
        end
        @test maximum(norm(Xk[i] - Xp[i]) for i in 1:pgp.meta.N) < 1e-14
        @test maximum(norm(nk[i] - pgp.core.normals[i]) for i in 1:pgp.meta.N) < 1e-14
        # sweeping needs the ghosts at the new time
        @test_throws ArgumentError sweep_boundaries!(pgk, 0.5, 3)
        @test sweep_boundaries!(ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,)), (0.1,), ExponentialWeightFunction(1.0, 0.25), 1), 0.1, 3) ==
              (inserted = 0, removed = 0, mass_residual = State{1, Float64}(0.0))
    end

    @testset "Sweeps in 2-D: independent events, periodic seams, static walls behind a receding piece" begin
        h = 1 / 40
        f(x) = 1 + 0.5 * sin(2π * x[1]) * cos(4π * x[2])
        function piston_grid(w; periodic = false)
            piston = Moving(Tagged(HalfSpace((1.0, 0.0), (1.0, 0.0)), 5), translating((w, 0.0)))
            box  = Cuboid((0.0, 0.0), (2.0, 0.5); open = (false, periodic))
            geom = GeometricDomain(intersect(box, piston); is_periodic = (false, periodic), mins = (0.0, 0.0), maxs = (2.0, 0.5),
                                   bc_map = BCD(t => ExtrapolationBC(1) for t in (periodic ? (1, 2, 5) : (1, 2, 3, 4, 5))))
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(f(pg.core.positions[i])); end
            return pg
        end
        function advance!(pg, t)
            place_ghosts!(pg, pg.core.positions, pg.meta.boundary_time, t)
            pg.neighbor(pg)
            return sweep_boundaries!(pg, t, 3)
        end
        inner(pg) = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
        # one sweep that removes a whole row (20 particles): every particle that stays keeps its state (point values:
        # the remap's conservative update changed them by 0.023 up to 6 h from the face, and all events at once on
        # the old topology by 0.2 up to 12 h), the particles away from the face keep their volume (at once: factors
        # 0.5-2.8)
        pg = piston_grid(-0.5)
        before = Dict(pg.core.positions[i] => (pg.rhos[i][1], pg.core.volumes[i]) for i in inner(pg))
        r = advance!(pg, 1.5h)                                          # the face at 1 - 0.75 h
        @test r.removed >= 20
        @test all(i -> pg.rhos[i][1] == before[pg.core.positions[i]][1], inner(pg))
        far = [i for i in inner(pg) if pg.core.positions[i][1] < 1 - 6h]
        @test all(i -> 0.92 < pg.core.volumes[i] / before[pg.core.positions[i]][2] < 1.08, far)               # 0.95 .. 0.99
        # receding, periodic across the face: the box spans the periodic axis; every lattice point once (the seam
        # was inserted twice, coincident particles) and the volumes follow the region
        pg = piston_grid(1.0; periodic = true)
        t = 0.0
        for _ in 1:20; t += 0.2h; advance!(pg, t); end
        ii = inner(pg)
        @test minimum(sqrt(minimum(sum(abs2, pg.neighbor.distances[k]) for k in pg.neighbor.ranges[i])) for i in ii) >= 0.5h - 1e-12
        @test abs(sum(pg.core.volumes[i] for i in ii) - 0.5 * (1 + t)) < 0.25h * 0.5
        # receding next to static walls: their ghost band and wall rows follow (the band was the one at t = 0)
        pg = piston_grid(1.0)
        t = 0.0
        for _ in 1:40; t += 0.2h; advance!(pg, t); end
        face = 1 + t
        bottom = [pg.core.positions[i] for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] == 3]
        @test maximum(x -> x[1], bottom) >= face - h
        @test count(i -> pg.core.positions[i][2] == 0.0 && 1 + h < pg.core.positions[i][1] < face - h, inner(pg)) >= 5
        @test all(i -> pg.core.volumes[i] == 0, [i for i in 1:pg.meta.N if pg.core.is_boundary[i]])
        # a piece faster than the documented limit (1.5 spacings per sweep): particles it covered whole have no volume
        # left and go without a remap (they made the remaps divide 0 by 0: NaN up to 10 h from the face)
        pg = piston_grid(-0.5)
        t = 0.0
        for _ in 1:4; t += 3h; advance!(pg, t); end
        @test all(i -> isfinite(pg.rhos[i][1]) && isfinite(pg.core.volumes[i]), 1:pg.meta.N)
        @test abs(sum(pg.core.volumes[i] for i in inner(pg)) - 0.5 * (1 - 0.5t)) < 0.5h
        # a piece reaching across a periodic end is refused (no periodic images of pieces)
        plate = Moving(Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4), translating((1.0, 0.0)))
        chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate
        pgp   = ParticleGrid(GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                             bc_map = BCD(t => MirrorBC(; degree = 1) for t in (3, 4, 5, 6, 7, 8))),
                             (1 / 20, 1 / 20), ExponentialWeightFunction(1.0, 0.125), 1)
        place_ghosts!(pgp, pgp.core.positions, 0.0, 0.85)
        pgp.neighbor(pgp)
        @test_throws ArgumentError sweep_boundaries!(pgp, 0.85, 3)
    end

    @testset "A free body without a load moves like a prescribed piece; a gas at rest leaves it at rest" begin
        # the plate of the channel as a free body with an initial velocity, in a fluid that exerts no load (the scalar
        # advection has no stress moments): the run of the plate translating at that velocity
        h = 1 / 20
        shape() = Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4)
        function plate_run(plate)
            chan = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate
            geom = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                   bc_map = BCD(t => MirrorBC(; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            eq = LinearAdvection(((1.0,), (0.0,)), Float64)
            for i in 1:pg.meta.N
                x = pg.core.positions[i]
                pg.rhos[i] = State{1, Float64}(1 + exp(-((x[1] + 0.5)^2 + x[2]^2) / 0.05))
            end
            ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux()), MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.2h; t = 0.0
            for _ in 1:40; ts(eq, pg, t, dt); t += dt; end
            return pg, t
        end
        pg_p, t = plate_run(Moving(shape(), translating((1.0, 0.0))))
        body = free_body(shape(); mass = 1.0, center = (0.0, 0.0), inertia = 1.0, velocity = (1.0, 0.0))
        pg_b, _ = plate_run(body)
        s = body_state(body.motion, t)
        @test s.center ≈ SVector(t, 0.0) && s.velocity == SVector(1.0, 0.0) && s.force == SVector(0.0, 0.0) && s.angle == 0.0
        @test length(body_history(body.motion).time) == 40
        @test pg_b.meta.N == pg_p.meta.N
        @test maximum(norm(pg_b.core.positions[i] - pg_p.core.positions[i]) for i in 1:pg_b.meta.N) < 1e-12
        @test maximum(abs(pg_b.rhos[i][1] - pg_p.rhos[i][1]) for i in 1:pg_b.meta.N) < 1e-10
        @test wall_velocity(pg_b.geometry.shape, SVector(t + 0.1, 0.05), t) == SVector(1.0, 0.0)
    end

    @testset "Jittered clouds keep the clearance of moving pieces" begin
        # The jitter, and the reflection of a jittered point back inside, put interior particles within 0.01 h of a
        # moving piece at t = 0: covered at the first sweep, with a warning that blamed the time step. They are the
        # piece's ghosts half a spacing outside instead, as the lattice points on its face are.
        h = 1 / 40
        disc = Tagged(Ball((0.5, 0.25), 0.1), 5)
        geom = GeometricDomain(Cuboid((0.0, 0.0), (1.0, 0.5)) - Moving(disc, translating((1.0, 0.0))); mins = (0.0, 0.0), maxs = (1.0, 0.5),
                               bc_map = BCD(t => MirrorBC(; degree = 1) for t in 1:5))
        for seed in (1, 7)
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1; randomness = (0.2h, 0.2h), rng = MersenneTwister(seed))
            dmin = minimum(signed_distance(disc, pg.core.positions[i]) for i in 1:pg.meta.N if !pg.core.is_boundary[i])
            @test dmin >= 0.5h - 1e-12
            @test all(i -> !(pg.core.is_boundary[i] && pg.core.tags[i] == 5) || signed_distance(disc, pg.core.positions[i]) <= -0.5h * (1 - 1e-6), 1:pg.meta.N)
        end
    end

    @testset "Moving pieces: frames, float types, wall velocity, refused combinations" begin
        ball = Tagged(Ball((0.0, 0.0), 0.2), 5)
        # a Moving piece under a transformation would move in the wrapper's frame: refused
        @test_throws ArgumentError GeometricDomain(Cuboid((-1.0, -1.0), (1.0, 1.0)) - Translated(Moving(ball, rotating(1.0)), (0.3, 0.0)))
        @test_throws ArgumentError wall_velocity(Cuboid((-1.0, -1.0), (1.0, 1.0)) - Rotated(Moving(ball, translating((1.0, 0.0))), π / 2),
                                                 SVector(0.0, 0.3), 0.1)
        # motions in another float type than the shape are converted
        m32 = Moving(Ball((0f0, 0f0), 0.2f0), rotating(1f0))
        @test HyperCloudCore.pose(m32, 0.5) isa RigidMotion{2, Float32}
        @test HyperCloudCore.pose(Moving(Ball((0f0, 0f0), 0.2f0), translating((1.0, 0.0))), 0.5).c == SVector(0.5f0, 0f0)
        # the wall velocity a MirrorBC operator receives is the body's at the wall point (it was taken at the ghost)
        vy(eq, U, wall) = State{1, Float64}(wall.velocity[2])
        plate = Moving(Tagged(Cuboid((-0.2, -0.04), (0.2, 0.04)), t -> t + 4), rotating(1.0))
        chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - plate
        geom  = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                bc_map = BCD(t => MirrorBC(vy; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
        h  = 1 / 40
        pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        eq0 = LinearAdvection(((0.0,), (0.0,)), Float64)
        buf = copy(pg.rhos)
        for tag in 5:8; MirrorBC(vy; degree = 1)(pg, buf, tag, nothing, eq0, 0.0); end
        gh = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] >= 5]
        xw(i) = pg.core.positions[i] - pg.core.wall_distances[i] * pg.core.normals[i]
        @test maximum(abs(buf[i][1] - wall_velocity(chan, xw(i), 0.0)[2]) for i in gh) < 1e-12
        # ... and the body's acceleration there: centripetal for a rotation, zero for a uniform translation, c̈ for an
        # oscillating piston (by central differences of the pose), through `wall_acceleration` and the kernels' GhostMotion
        ax(eq, U, wall) = State{1, Float64}(wall.acceleration[1])
        geom_a = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                 bc_map = BCD(t => MirrorBC(ax; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
        pga = ParticleGrid(geom_a, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        bufa = copy(pga.rhos)
        for tag in 5:8; MirrorBC(ax; degree = 1)(pga, bufa, tag, nothing, eq0, 0.0); end      # (at t = 0: the stored ghosts)
        gha = [i for i in 1:pga.meta.N if pga.core.is_boundary[i] && pga.core.tags[i] >= 5]
        xwa(i) = pga.core.positions[i] - pga.core.wall_distances[i] * pga.core.normals[i]
        @test maximum(abs(bufa[i][1] - wall_acceleration(chan, xwa(i), 0.0)[1]) for i in gha) < 1e-9
        @test maximum(abs(wall_acceleration(chan, xwa(i), 0.0)[1] + (xwa(i)[1])) for i in gha) < 1e-7    # -ω² (x - c), ω = 1, c = 0
        trans = Cuboid((-1.0, -1.0), (1.0, 1.0)) - Moving(plate.shape, translating((1.0, 0.0)))
        @test wall_velocity(trans, SVector(0.3, 0.0), 0.2) == SVector(1.0, 0.0) && wall_acceleration(trans, SVector(0.3, 0.0), 0.2) == SVector(0.0, 0.0)
        osc(t) = RigidMotion(SVector(-0.1 * (1 - cos(3t))), SMatrix{1, 1, Float64, 1}(1.0), SVector(-0.3 * sin(3t)), zero(SMatrix{1, 1, Float64, 1}))
        tube_o = intersect(Tagged(Cuboid((0.0,), (2.0,)), 1), Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), osc))
        @test wall_acceleration(tube_o, SVector(0.95), 0.7) ≈ SVector(-0.9 * cos(2.1)) rtol = 1e-7
        pgo = ParticleGrid(GeometricDomain(tube_o; mins = (0.0,), maxs = (2.0,)), (0.05,), ExponentialWeightFunction(1.0, 0.125), 1)   # (the tag table is filled with the grid)
        @test HyperCloudCore.acceleration(HyperCloudCore.tag_motion(pgo.geometry, 2, 0.6, 0.7), SVector(0.95)) ≈ SVector(-0.9 * cos(2.1)) rtol = 1e-7
        # ... the piece's spin (Ω = ω J for the rotating plate) and the wall's curvature (the Hessian of the signed
        # distance at the wall point: zero on the plate's flat faces, -1/r around a disc obstacle, +1/r inside a circle)
        sp(eq, U, wall) = State{1, Float64}(wall.spin[2, 1])
        geom_s = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                 bc_map = BCD(t => MirrorBC(sp; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
        pgs = ParticleGrid(geom_s, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        bufs = copy(pgs.rhos)
        for tag in 3:8; MirrorBC(sp; degree = 1)(pgs, bufs, tag, nothing, eq0, 0.0); end
        @test all(i -> bufs[i][1] == (pgs.core.tags[i] >= 5 ? 1.0 : 0.0), [i for i in 1:pgs.meta.N if pgs.core.is_boundary[i]])
        kt(eq, U, wall) = (t = SVector(-wall.normal[2], wall.normal[1]); State{1, Float64}(t' * wall.hessian * t))
        ann = Ball((0.0, 0.0), 1.0) - Tagged(Ball((0.0, 0.0), 0.5), 2)
        pgk = ParticleGrid(GeometricDomain(ann; bc_map = BCD(1 => MirrorBC(kt), 2 => MirrorBC(kt))), (0.05, 0.05),
                           ExponentialWeightFunction(1.0, 0.125), 1)
        bufk = copy(pgk.rhos)
        for tag in 1:2; MirrorBC(kt)(pgk, bufk, tag, nothing, eq0, 0.0); end
        for (tag, κ) in ((1, 1.0), (2, -2.0))
            @test maximum(i -> abs(bufk[i][1] - κ), [i for i in 1:pgk.meta.N if pgk.core.is_boundary[i] && pgk.core.tags[i] == tag]) < 1e-12
        end
        # the 3-D encoding turns with a moving piece (stored in a tangent basis of the normal)
        n3 = normalize(SVector(0.3, -0.5, 0.8)); H3 = SMatrix{3, 3}((I - n3 * n3') / 0.4)
        R3 = SMatrix{3, 3}(cos(0.7), sin(0.7), 0, -sin(0.7), cos(0.7), 0, 0, 0, 1)
        c3 = HyperCloudCore._rotate_curvature(HyperCloudCore._encode_curvature(H3, n3), n3, R3 * n3, R3)
        @test HyperCloudCore._decode_curvature(c3, R3 * n3) ≈ R3 * H3 * R3' atol = 1e-13
        # no interior particle starts on the corner of a moving face and a static wall (the wall won the tie of the
        # nearest surface, and the particle was covered at the first step)
        for (Nx, Ny) in ((150, 25), (300, 50))
            hp = 1.5 / Nx
            gch = GeometricDomain(intersect(Cuboid((0.0, 0.0), (1.5, 0.25)), Moving(Tagged(HalfSpace((1.0, 0.0), (1.0, 0.0)), 5), translating((-0.5, 0.0))));
                                  mins = (0.0, 0.0), maxs = (1.5, 0.25))
            pgc = ParticleGrid(gch, (hp, 0.25 / Ny), ExponentialWeightFunction(1.0, 2.5hp), 1; randomness = (0.2hp, 0.2hp), rng = Random.Xoshiro(1))
            @test all(i -> pgc.core.is_boundary[i] || pgc.core.positions[i][1] <= 1 - hp / 2, 1:pgc.meta.N)   # (300 × 50: 0.16 h before)
        end
        # moving pieces need a static interior, and the adaptivity's volume estimators integrate the region at t = 0
        pgl = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1; mover = LagrangianMover())
        @test_throws ArgumentError HyperCloudCore._sync_boundaries!(pgl, 0.0, 3)
        @test_throws ArgumentError adapt_particles!(pg, ParticleAdaptivity(Float64; volume_estimator = ShepardVolumes()), 3)
        # ... so the builder gives a static cloud with moving pieces no estimator (it gave Shepard: the first call threw)
        ad = HyperCloudCore.build_adaptivity(Dict{Symbol, Any}(:enabled => true), Dict{Symbol, Any}(:T => Float64, :Grid => pg))
        @test ad.volume_estimator === nothing
        @test adapt_particles!(pg, ad, 3) isa NamedTuple
    end

    @testset "A plate translating with the flow: the solution translates (order 2)" begin
        eq = LinearAdvection(((1.0,), (0.0,)), Float64)
        u0(x, t) = 1 + exp(-((mod(x[1] - t + 1, 2.0) - 0.5)^2 + (x[2] - 0.2)^2) / 0.02)
        function run(N)
            h = 1 / N
            plate_shape = Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4)
            chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - Moving(plate_shape, translating((1.0, 0.0)))
            geom  = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                    bc_map = BCD(t => MirrorBC(; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i], 0.0)); end
            interp = MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.5 * get_time_step(pg, eq, interp); t = 0.0
            while t < 0.25 - 1e-12
                d = min(dt, 0.25 - t); ts(eq, pg, t, d); t += d
            end
            inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
            gh = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] >= 5]
            @test all(i -> signed_distance(plate_shape, pg.core.positions[i] - SVector(t, 0.0)) < 0, gh)   # ghosts inside the translated plate
            @test all(i -> 0.95 <= pg.rhos[i][1] <= 2.05, inner)                  # (the unlimited scheme undershoots by 2e-3)
            return maximum(abs(pg.rhos[i][1] - u0(pg.core.positions[i], t)) for i in inner)
        end
        e20, e40 = run(20), run(40)
        @test e40 < 0.5 * e20 && e40 < 0.08                                    # measured 0.26 / 0.065 at t = 0.5
        # a run that starts at t0 > 0 (or resumes): the first step places the ghosts and sweeps the cloud to t0 first,
        # in sub-steps of a quarter spacing (the ghosts used to move by one step from t0 and stay 0.3 behind)
        h = 1 / 20
        plate_shape = Tagged(Cuboid((-0.2, -0.05), (0.2, 0.05)), t -> t + 4)
        chan  = Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - Moving(plate_shape, translating((1.0, 0.0)))
        geom  = GeometricDomain(chan; is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5),
                                bc_map = BCD(t => MirrorBC(; degree = 1) for t in (3, 4, 5, 6, 7, 8)))
        pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i], 0.0)); end
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux()), MOOD(), RK3_SSP_Tableau(Float64))
        ts(eq, pg, 0.3, 0.005)
        @test pg.meta.boundary_time ≈ 0.305 && pg.meta.sweep_time ≈ 0.305
        gh = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] >= 5]
        inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
        @test all(i -> signed_distance(plate_shape, pg.core.positions[i] - SVector(0.305, 0.0)) < 0, gh)
        @test all(i -> signed_distance(plate_shape, pg.core.positions[i] - SVector(0.305, 0.0)) >= 0.25h - 1e-12, inner)
        @test abs(sum(pg.core.volumes[i] for i in inner) - 1.96) < 1e-9                                       # measured 3.5e-14
    end

    @testset "A piston receding at the flow speed along walls: the uncovered part converges" begin
        # Data consistent with every condition (zero normal derivative on the face and the walls). The sweep must not
        # rewrite the states of the particles that stay: the conservative remap blended every particle within R of the
        # face with the swept content at every step, and the scheme amplified that into 0.055 / 0.061 three to six
        # spacings behind the face (N = 40 / 80, non-convergent); point values give 0.021 / 0.018 there and
        # 0.088 / 0.053 next to the face (first order at the moving face).
        uc(x, t) = 1 + 0.5 * cos(2π * (x[1] - t - 1)) * cos(2π * x[2])
        eq = LinearAdvection(((1.0,), (0.0,)), Float64)
        function recede2d(N)
            h = 1 / N
            piston = Moving(Tagged(HalfSpace((1.0, 0.0), (1.0, 0.0)), 5), translating((1.0, 0.0)))
            geom = GeometricDomain(intersect(Cuboid((0.0, 0.0), (2.0, 0.5)), piston); mins = (0.0, 0.0), maxs = (2.0, 0.5),
                                   bc_map = BCD(1 => FixedDirichlet(), 2 => FixedDirichlet(), (t => MirrorBC(; degree = 1) for t in 3:5)...))
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(uc(pg.core.positions[i], 0.0)); end
            ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux()), MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.4h; t = 0.0
            while t < 0.5 - 1e-12; d = min(dt, 0.5 - t); ts(eq, pg, t, d); t += d; end
            face = 1 + t
            inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i] && pg.core.positions[i][1] > t + 0.2]
            e(i) = abs(pg.rhos[i][1] - uc(pg.core.positions[i], t))
            @test abs(sum(pg.core.volumes[i] for i in 1:pg.meta.N if !pg.core.is_boundary[i]) - 0.5 * face) < h^2   # the region's volume
            return maximum(e, inner), maximum(e(i) for i in inner if 3h <= face - pg.core.positions[i][1] < 6h)
        end
        e40, b40 = recede2d(40)
        e80, b80 = recede2d(80)
        @test e80 < 0.75 * e40 && e80 < 0.07
        @test b40 < 0.035 && b80 < 0.03
    end

    @testset "1-D pistons: receding at the flow speed (exact), advancing into a fluid at rest (sweep)" begin
        function tube(N, w, bc_face)
            h = 1 / N
            piston = Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((w,)))
            geom   = GeometricDomain(intersect(Tagged(Cuboid((0.0,), (2.0,)), 1), piston); mins = (0.0,), maxs = (2.0,),
                                     bc_map = BCD(1 => FixedDirichlet(), 2 => bc_face))
            return ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 1), h
        end
        # receding at the flow speed: u(x - t) is exact, the content grows by the inflow
        eq = LinearAdvection(((1.0,),), Float64)
        u0(x, t) = 1 + exp(-((x - 0.8 - t) / 0.08)^2)
        function recede(N)
            pg, h = tube(N, 1.0, MirrorBC(; degree = 1))
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i][1], 0.0)); end
            interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.4 * get_time_step(pg, eq, interp); t = 0.0
            m0 = interior_mass(pg)[1]
            while t < 0.5 - 1e-12
                d = min(dt, 0.5 - t); ts(eq, pg, t, d); t += d
            end
            inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
            xs = [pg.core.positions[i][1] for i in inner]
            @test maximum(xs) <= 1.5 - 0.25h + 1e-12 && maximum(xs) >= 1.5 - 1.5h        # the cloud reaches the face
            @test abs(interior_mass(pg)[1] - m0 - 0.5) < 0.02                              # the inflow, 1 per unit time
            return maximum(abs(pg.rhos[i][1] - u0(pg.core.positions[i][1], t)) for i in inner)
        end
        e50, e100 = recede(50), recede(100)
        @test e100 < 0.4 * e50 && e100 < 0.1                                                # measured 0.19 / 0.060
        # advancing into a fluid at rest: particles are removed, none closer than h/4, the volume follows the face,
        # the content of the swept part is gone (the sweep interpolates, it does not conserve)
        pg, h = tube(100, -0.5, ExtrapolationBC(1))
        f(x) = 1 + 0.5 * sin(2π * x)
        for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(f(pg.core.positions[i][1])); end
        eq0 = LinearAdvection(((0.0,),), Float64)
        ts  = GeneralRKTimeStepper(eq0, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(), RK3_SSP_Tableau(Float64))
        t = 0.0
        for _ in 1:200; ts(eq0, pg, t, 0.005); t += 0.005; end
        inner = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
        xs = sort([pg.core.positions[i][1] for i in inner])
        @test 48 <= length(inner) <= 51 && xs[end] <= 0.5 - 0.25h + 1e-12 && maximum(diff(xs)) <= 1.5h + 1e-12
        @test abs(sum(pg.core.volumes[i] for i in inner) - 0.5) < 5h
        swept = 0.5 - 0.5 / π                                                                 # ∫_{0.5}^{1} f
        @test abs(interior_mass(pg)[1] - (1.0 - swept)) < 5h
        @test all(i -> 0.5 - 1e-9 <= pg.rhos[i][1] <= 1.5 + 1e-9, inner)
    end
end

@testset "Particle volumes" begin
    @testset "Uniform periodic cloud: every V equals dx" begin
        pg = make_pg_1d(50)
        N  = pg.meta.N
        @test all(i -> isapprox(pg.core.volumes[i], 2 / 50; rtol = 1e-12), 1:N)
        @test sum(view(pg.core.volumes, 1:N)) ≈ domain_volume(pg)
        update_volumes!(pg, MLSVolumes(2))
        @test all(i -> isapprox(pg.core.volumes[i], 2 / 50; rtol = 1e-10), 1:N)
        update_volumes!(pg, ShepardVolumes(sweeps = 3))
        @test sum(view(pg.core.volumes, 1:N)) ≈ domain_volume(pg)
    end

    @testset "Quadrature order on a jittered cloud" begin
        geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = false)
        dx   = 2 / 80
        pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1;
                            randomness = (0.3dx,), rng = MersenneTwister(1))
        N    = pg.meta.N
        x    = i -> pg.core.positions[i][1]
        quad = f -> sum(pg.core.volumes[i] * f(x(i)) for i in 1:N)

        ghost = view(pg.core.is_boundary, 1:N)
        @test sum(view(pg.core.volumes, 1:N)) ≈ 2.0                 # Shepard: Σ V = |Ω| exactly ...
        @test all(i -> !ghost[i] || pg.core.volumes[i] == 0, 1:N)   # ... over the interior: ghosts carry none
        err_shepard = abs(quad(x -> x^2) - 2 / 3)

        update_volumes!(pg, MLSVolumes(2; samples_per_dx = 4))        # reproduces quadratics
        @test sum(view(pg.core.volumes, 1:N)) ≈ 2.0
        @test all(i -> !ghost[i] || pg.core.volumes[i] == 0, 1:N)
        @test all(v -> v >= 0, view(pg.core.volumes, 1:N))
        # The partition is formed by the interior particles, so quadratics are reproduced up to the wall (the
        # lattice's midpoint rule is what is left). Up to 0.8 the ghosts were part of the partition and their
        # negative volumes were clamped, which cost the exactness near the boundary (errors of 1e-3).
        err_mls = abs(quad(x -> x^2) - 2 / 3)
        @test err_mls < 2e-5
        @test err_mls < err_shepard
        @test abs(quad(x -> x) - 0.0) < 2e-5
    end

    @testset "Bounded 2-D box: the interior volumes sum to |Ω|, the ghosts carry none" begin
        # At N = 20 the ghost band holds 40 % of the particles: with the former all-particle renormalisation the
        # interior volumes summed to 0.6 |Ω| and Σ V f over the region was off by 40 %
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0))
        h    = 1 / 20
        pg   = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        N    = pg.meta.N
        inner = interior_indices(pg)
        # Not a harmonic f: for exp(x) cos(y) the leading terms of the lattice midpoint rule (∝ ∫ Δf) and Shepard's
        # wall terms cancel, and the errors look one to two orders smaller than they are
        f(x) = exp(x[1] + x[2]); If = (exp(1) - 1)^2
        quad = () -> sum(pg.core.volumes[i] * f(pg.core.positions[i]) for i in inner)
        @test sum(pg.core.volumes[i] for i in inner) ≈ 1.0
        @test all(i -> !pg.core.is_boundary[i] || pg.core.volumes[i] == 0, 1:N)
        @test abs(quad() - If) / If < 1.2e-2                          # Shepard: 8.7e-3, first order (was 0.43)
        update_volumes!(pg, MLSVolumes(1))
        @test sum(pg.core.volumes[i] for i in inner) ≈ 1.0 && all(i -> !pg.core.is_boundary[i] || pg.core.volumes[i] == 0, 1:N)
        @test abs(quad() - If) / If < 4e-3                            # 3.0e-3
        update_volumes!(pg, MLSVolumes(2))
        err20 = abs(quad() - If) / If
        @test err20 < 1e-4                                            # 5.1e-5
        # second order (the lattice midpoint rule) for every degree: 5.1e-5 -> 1.3e-5 at N = 40
        pg40   = ParticleGrid(geom, (h / 2, h / 2), ExponentialWeightFunction(1.0, 1.25h), 1; volume_estimator = MLSVolumes(2))
        inner40 = interior_indices(pg40)
        err40  = abs(sum(pg40.core.volumes[i] * f(pg40.core.positions[i]) for i in inner40) - If) / If
        @test err40 < 0.3 * err20
        # the content of the region: ghosts excluded (a ghost state of 100 must not enter, also not through a
        # renormalisation that makes the volumes of all particles sum to |Ω|)
        set_ic!(pg, x -> 3.0)
        for i in 1:N; pg.core.is_boundary[i] && (pg.rhos[i] = State{1, Float64}(100.0)); end
        @test total_mass(pg)[1] ≈ 3.0 && total_mass(pg) == interior_mass(pg)
    end

    @testset "Quadrature order on a jittered periodic cloud (no ghosts)" begin
        geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
        dx   = 2 / 80
        pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1;
                            randomness = (0.3dx,), rng = MersenneTwister(2))
        N    = pg.meta.N
        x    = i -> pg.core.positions[i][1]
        f    = x -> 1 + sin(π * x)                                   # ∫_{-1}^{1} f = 2
        quad = () -> sum(pg.core.volumes[i] * f(x(i)) for i in 1:N)

        err_shepard = abs(quad() - 2)
        update_volumes!(pg, MLSVolumes(2; samples_per_dx = 4))
        @test all(v -> v > 0, view(pg.core.volumes, 1:N))
        err_mls2 = abs(quad() - 2)
        update_volumes!(pg, MLSVolumes(3; samples_per_dx = 4))
        err_mls3 = abs(quad() - 2)
        @test err_mls2 < 1e-5
        @test err_mls2 < err_shepard
        @test err_mls3 <= 2 * err_mls2                                # degree 3 is not worse
    end

    @testset "Singular kernels fall back to uniform volumes" begin
        geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
        pg = @test_logs (:warn, r"bounded at zero") ParticleGrid(geom, (0.05,), InverseWeightFunction(0.125), 1)
        @test all(i -> pg.core.volumes[i] ≈ 2 / pg.meta.N, 1:pg.meta.N)
    end

    @testset "total_mass" begin
        pg = set_ic!(make_pg_1d(40), x -> 2.0)
        @test total_mass(pg)[1] ≈ 4.0
    end
end

# An estimator whose volumes are far too small (the check of the bound on estimates taken into kept volumes)
struct TinyVolumes <: HyperCloudCore.VolumeEstimator end
function HyperCloudCore.update_volumes!(pg::ParticleGrid, ::TinyVolumes)
    for i in 1:pg.meta.N; pg.core.volumes[i] = 1e-6 * minimum(pg.meta.dx); end
    return nothing
end

@testset "Particle adaptivity" begin
    ic   = x -> 1.0 + 0.5 * sin(π * x)
    kmax = 3
    ad   = ParticleAdaptivity(Float64)

    # Remove particle `p` through the remap machinery (exactly conservative) and return the new mass
    function punch_hole!(pg, p)
        N0 = pg.meta.N
        ev = HyperCloudCore._AdaptEvent{1, Float64}(pg.core.positions[p], [p], Space{1, Float64}[])
        np, nr, nv = Space{1, Float64}[], State{1, Float64}[], Float64[]
        HyperCloudCore._remap_event!(pg, ad, ev, np, nr, nv)
        mask = pg.shared.bit_buffer; fill!(view(mask, 1:N0), false); mask[p] = true
        HyperCloudCore._apply_topology!(pg, mask, np, nr, nv, kmax)
        pg.neighbor(pg)
        return nothing
    end

    @testset "Removal + re-insertion are exactly conservative and bounded" begin
        pg = set_ic!(make_pg_1d(40), ic)
        N0 = pg.meta.N
        m0 = total_mass(pg)
        x_hole = pg.core.positions[10][1]

        punch_hole!(pg, 10)
        @test pg.meta.N == N0 - 1
        @test maximum(abs.(total_mass(pg) - m0)) < 1e-12
        @test sum(view(pg.core.volumes, 1:pg.meta.N)) ≈ domain_volume(pg)

        rep = adapt_particles!(pg, ad, kmax)
        @test rep.inserted == 1 && rep.removed == 0
        @test pg.meta.N == N0
        @test maximum(abs.(rep.mass_residual)) < 1e-12
        @test maximum(abs.(total_mass(pg) - m0)) < 1e-12
        @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
        @test pg.core.particle_orders[pg.meta.N] == kmax                # new particle starts at max order

        # The new particle sits in the hole and carries a second-order accurate value
        x_new = pg.core.positions[pg.meta.N][1]
        @test abs(x_new - x_hole) < 0.3 * (2 / 40)
        @test abs(pg.rhos[pg.meta.N][1] - ic(x_new)) < 0.05

        rep2 = adapt_particles!(pg, ad, kmax)                             # nothing left to do
        @test rep2.inserted == 0 && rep2.removed == 0
    end

    @testset "Merge of a close pair" begin
        pg = set_ic!(make_pg_1d(40), ic)
        N0 = pg.meta.N
        pg.core.positions[21] = pg.core.positions[20] + Space{1, Float64}(0.2 * 2 / 40)
        pg.neighbor(pg)
        update_volumes!(pg, ShepardVolumes())
        m0 = total_mass(pg)
        rep = adapt_particles!(pg, ad, kmax)
        @test rep.removed == 2 && rep.inserted == 2                     # (the merged particle, and in the next round of
        @test pg.meta.N == N0                                           # the call one in the hole the moved particle left)
        @test maximum(abs.(rep.mass_residual)) < 1e-12
        @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
    end

    @testset "No insertion between an interior particle and a ghost" begin
        # The interior compresses towards 0, the ghosts stay: a gap opens at the right wall. The insertion used to
        # put an interior-flagged particle at x = 1.001, outside the domain.
        dx   = 0.01
        geom = get_rectangular_domain(Float64, (0.0,), (1.0,))
        pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{1, Float64}(1.0)
            pg.core.is_boundary[i] || (pg.core.positions[i] = 0.992 * pg.core.positions[i])
        end
        pg.neighbor(pg)
        update_volumes!(pg, ShepardVolumes())
        adapt_particles!(pg, ad, kmax)
        @test all(i -> pg.core.is_boundary[i] || geom.is_interior(pg.core.positions[i]), 1:pg.meta.N)
        @test HyperCloudCore._has_adapt_candidates(pg, ad) == false       # the kernel pre-check agrees
    end

    @testset "A CapacityError leaves the grid untouched" begin
        pg = set_ic!(make_pg_1d(40), ic)
        punch_hole!(pg, 10)
        N  = pg.meta.N
        reserve!(pg; limit = memory_estimate(pg).bytes + 1, tolerance = 0)   # exactly N particles
        U0, V0, m0 = copy(view(pg.rhos, 1:N)), copy(view(pg.core.volumes, 1:N)), total_mass(pg)
        @test_throws CapacityError adapt_particles!(pg, ad, kmax)
        @test pg.meta.N == N && view(pg.rhos, 1:N) == U0 && view(pg.core.volumes, 1:N) == V0 && total_mass(pg) == m0
    end

    @testset "A CapacityError of the neighbour slots also leaves the grid untouched" begin
        # One gap of 1.7Δx; room for 51 particles but only for the current slots per particle (200 slots): the
        # insertion needs 204, which used to throw in the neighbour search after the topology change.
        function gap_grid()
            geom = get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true)
            dx   = 0.02
            g    = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1)   # not `pg`: the closure
            n    = g.meta.N                                                               # would assign the outer one
            for i in 1:n; g.rhos[i] = State{1, Float64}(sin(2π * g.core.positions[i][1])); end
            order = sortperm([g.core.positions[i][1] for i in 1:n])
            s = (1 - 1.7dx) / (n - 1)
            for (k, i) in enumerate(order); g.core.positions[i] = Space{1, Float64}(0.001 + (k - 1) * s); end
            g.neighbor(g); update_volumes!(g, ShepardVolumes())
            return g
        end
        pg  = gap_grid()
        N   = pg.meta.N
        # the slot count of the new topology is predicted exactly (here, without a reservation)
        evs = HyperCloudCore._detect_events(pg, ad, kmax)
        tot, mx = HyperCloudCore._slots_after_events(pg, evs)
        pg2 = gap_grid()
        adapt_particles!(pg2, ad, kmax)
        @test pg2.meta.N == N + 1
        @test tot == sum(i -> length(pg2.neighbor.ranges[i]), 1:pg2.meta.N) && mx == pg2.meta.max_nb
        spp = slots_per_particle(pg)
        est = memory_estimate(pg; particles = 0, slots = 0)
        reserve!(pg; limit = est.fixed + ceil(Int, (N + 1.5) * (est.per_particle + spp * est.per_slot)), tolerance = 0,
                 slots_per_particle = spp)
        U0, V0, X0 = copy(view(pg.rhos, 1:N)), copy(view(pg.core.volumes, 1:N)), copy(view(pg.core.positions, 1:N))
        @test_throws CapacityError adapt_particles!(pg, ad, kmax)
        @test pg.meta.N == N && view(pg.rhos, 1:N) == U0 && view(pg.core.volumes, 1:N) == V0 && view(pg.core.positions, 1:N) == X0
        @test maximum(i -> last(pg.neighbor.ranges[i]), 1:N) <= length(pg.neighbor.indices)
    end

    @testset "Events next to a wall leave the boundary particles alone" begin
        # A merge with the wall particle of a FixedDirichlet box: the remap used to write the ghosts too (0.95 →
        # 0.9529 at x = -0.05), which changed the Dirichlet data for good. Ghost states and volumes stay now, and
        # Σ V U over the interior is exact.
        bc   = Dict{Int, AbstractBoundaryCondition}(t => FixedDirichlet() for t in 1:2)
        geom = get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = bc)
        dx   = 0.05
        pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1)
        N    = pg.meta.N
        for i in 1:N; pg.rhos[i] = State{1, Float64}(1 + pg.core.positions[i][1]); end
        i5 = argmin(i -> abs(pg.core.positions[i][1] - 0.05), 1:N)
        pg.core.positions[i5] = Space{1, Float64}(0.015); pg.rhos[i5] = State{1, Float64}(1.015)
        pg.neighbor(pg); update_volumes!(pg, ShepardVolumes())
        ghost(i) = pg.core.is_boundary[i]
        g0 = Dict(pg.core.positions[i] => (pg.rhos[i], pg.core.volumes[i]) for i in 1:N if ghost(i))
        content(g) = sum(i -> pg.core.volumes[i] * pg.rhos[i][1], filter(i -> ghost(i) == g, 1:pg.meta.N))
        c_in, c_gh = content(false), content(true)
        rep = adapt_particles!(pg, ad, kmax)
        @test rep.removed == 2 && rep.inserted == 2                     # (the merge, then the hole at 0.05 in the next round)
        @test Dict(pg.core.positions[i] => (pg.rhos[i], pg.core.volumes[i]) for i in 1:pg.meta.N if ghost(i)) == g0
        @test abs(content(false) - c_in) < 1e-14 && content(true) == c_gh
        @test all(i -> ghost(i) || 1 - 1e-12 <= pg.rhos[i][1] <= 2 + 1e-12, 1:pg.meta.N)

        # Jittered boxes with many events next to the walls, with and without the stepper's volume estimator: the
        # estimator used to change ghost volumes, whose content change was put onto the interior (interior content
        # off by ~1e-3 of the total in 1-D and 2-D). The ghosts carry no volume now, so total_mass is the interior
        # content and its change is the reported residual.
        for (D, n) in ((1, 20), (2, 16)), est in (nothing, ShepardVolumes())
            bcD   = Dict{Int, AbstractBoundaryCondition}(t => FixedDirichlet() for t in 1:2D)
            geomD = get_rectangular_domain(Float64, ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); bc_map = bcD)
            h     = 1 / n
            pgD   = ParticleGrid(geomD, ntuple(_ -> h, D), ExponentialWeightFunction(1.0, 2.5h), 1;
                                 randomness = ntuple(_ -> 0.45h, D), rng = MersenneTwister(1))
            for i in 1:pgD.meta.N
                x = pgD.core.positions[i]
                pgD.rhos[i] = State{1, Float64}(1 + sum(x) + 0.3sinpi(3x[1]))
            end
            update_volumes!(pgD, ShepardVolumes())
            gD(i) = pgD.core.is_boundary[i]
            states0 = Dict(pgD.core.positions[i] => pgD.rhos[i] for i in 1:pgD.meta.N if gD(i))
            inner() = sum(i -> pgD.core.volumes[i] * pgD.rhos[i][1], filter(!gD, 1:pgD.meta.N))
            scale   = sum(i -> pgD.core.volumes[i] * abs(pgD.rhos[i][1]), 1:pgD.meta.N)
            c0  = inner()
            m0  = total_mass(pgD)[1]
            rep = adapt_particles!(pgD, ParticleAdaptivity(Float64; volume_estimator = est), kmax)
            @test rep.inserted + rep.removed > 0
            @test Dict(pgD.core.positions[i] => pgD.rhos[i] for i in 1:pgD.meta.N if gD(i)) == states0
            @test abs(inner() - c0) < 1e-13 * scale
            @test abs(rep.mass_residual[1]) < 1e-13 * scale            # reports the interior content
            @test abs((total_mass(pgD)[1] - m0) - rep.mass_residual[1]) < 1e-13 * scale && total_mass(pgD) == interior_mass(pgD)
        end
    end

    @testset "No events inside the shock band" begin
        pg = set_ic!(make_pg_1d(40), ic)
        punch_hole!(pg, 10)
        pg.core.particle_orders[12] = 1                                   # pretend MOOD lowered a neighbour
        rep = adapt_particles!(pg, ad, kmax)
        @test rep.inserted == 0 && rep.removed == 0
        rep = adapt_particles!(pg, ParticleAdaptivity(Float64; exclude_reduced_order = false), kmax)
        @test rep.inserted == 1
    end

    @testset "DMP repair is conservative" begin
        U  = [State{1, Float64}(1.3), State{1, Float64}(0.4), State{1, Float64}(0.9)]
        V  = [1.0, 1.0, 2.0]
        lo = fill(State{1, Float64}(0.5), 3)
        hi = fill(State{1, Float64}(1.0), 3)
        m0 = sum(V .* getindex.(U, 1))
        HyperCloudCore._dmp_repair!(U, V, lo, hi)
        @test all(u -> 0.5 - 1e-12 <= u[1] <= 1.0 + 1e-12, U)
        @test sum(V .* getindex.(U, 1)) ≈ m0
        # Float32 with small volumes: the excess (1e-7) was below the absolute threshold eps(T) and dropped, 3 % of
        # the set's content; the threshold is relative to the content now
        U32 = [State{1, Float32}(1.1f0), State{1, Float32}(0.6f0), State{1, Float32}(0.8f0)]
        V32 = Float32[1f-6, 1f-6, 2f-6]
        m32 = sum(V32 .* getindex.(U32, 1))
        HyperCloudCore._dmp_repair!(U32, V32, fill(State{1, Float32}(0.5f0), 3), fill(State{1, Float32}(1f0), 3))
        @test all(u -> 0.5f0 - 1f-6 <= u[1] <= 1f0 + 1f-6, U32)
        @test isapprox(sum(V32 .* getindex.(U32, 1)), m32; rtol = 1f-5)
    end

    @testset "2-D: no event whose local set reaches a reduced-order particle" begin
        # A reduced-order particle A and a close pair next to it. The former 4R band let an event start 3.8 R from A
        # whose centre (4.01 R) lay inside the reach of its remap (R(1 + 2√2) + dx = 4.23 R): A's state changed by
        # 2.4e-6. The band is that reach plus R/2 now.
        n = 40; dx = 2 / n
        L(pg) = (pg.domain.L_wrap, pg.domain.invL_wrap)
        for dist_R in (3.8, 4.3)
            pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0, -1.0), (1.0, 1.0); is_periodic = true), (dx, dx),
                              ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.05dx, 0.05dx), rng = MersenneTwister(3))
            R, N = pg.meta.R, pg.meta.N
            Lw, Li = L(pg)
            d(i, x) = sqrt(sum(abs2, HyperCloudCore._wrapped_diff(pg.core.positions[i], x, Lw, Li)))
            A  = argmin(i -> d(i, Space{2, Float64}(0.0, 0.0)), 1:N)
            xA = pg.core.positions[A]
            q  = argmin(i -> d(i, xA + Space{2, Float64}(dist_R * R, 0.0)), 1:N)
            p  = argmin(i -> i == q ? Inf : (pg.core.positions[i][1] < pg.core.positions[q][1] - 0.5dx ? Inf : d(i, pg.core.positions[q])), 1:N)
            pg.core.positions[p] = HyperCloudCore._wrap_point(pg, pg.core.positions[q] + Space{2, Float64}(0.0, 0.2dx))
            pg.neighbor(pg)
            for i in 1:N
                x = pg.core.positions[i]; pg.rhos[i] = State{1, Float64}(1 + 0.5sinpi(x[1]) * cospi(x[2]) + 0.3x[1])
            end
            update_volumes!(pg, ShepardVolumes())
            fill!(view(pg.core.particle_orders, 1:N), 3); pg.core.particle_orders[A] = 1
            UA  = pg.rhos[A]
            ad2 = ParticleAdaptivity(Float64)
            reach = R * (1 + 2sqrt(2)) + dx
            @test all(ev -> d(A, ev.center) > reach, HyperCloudCore._detect_events(pg, ad2, 3))
            adapt_particles!(pg, ad2, 3)
            A2 = findfirst(i -> pg.core.positions[i] == xA, 1:pg.meta.N)
            @test pg.rhos[A2] == UA
        end
    end

    # 2-D cloud with close pairs about 4.2 R apart: the old 4R spacing accepted them in one call although
    # the local set of each remap (radius ≈ 4.2 R in 2-D) reached the particle the other merge removes.
    function clustered_cloud_2d(; spacing_R = 4.2, n = 40)
        dx   = 2 / n
        geom = get_rectangular_domain(Float64, (-1.0, -1.0), (1.0, 1.0); is_periodic = true)
        pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1;
                            randomness = (0.1dx, 0.1dx), rng = MersenneTwister(3))
        R, N = pg.meta.R, pg.meta.N
        L, Li = pg.domain.L_wrap, pg.domain.invL_wrap
        s  = spacing_R * R
        nc = floor(Int, 2 / s)
        for a in 1:nc, b in 1:nc
            c = Space{2, Float64}(-1 + (a - 0.5) * s, -1 + (b - 0.5) * s)
            p = argmin(i -> sum(abs2, HyperCloudCore._wrapped_diff(pg.core.positions[i], c, L, Li)), 1:N)
            q = argmin(i -> i == p ? Inf : sum(abs2, HyperCloudCore._wrapped_diff(pg.core.positions[i], pg.core.positions[p], L, Li)), 1:N)
            pg.core.positions[p] = HyperCloudCore._wrap_point(pg, pg.core.positions[q] + Space{2, Float64}(0.2dx, 0.0))
        end
        pg.neighbor(pg)
        update_volumes!(pg, ShepardVolumes())
        for i in 1:N
            x = pg.core.positions[i]
            pg.rhos[i] = State{1, Float64}(1 + 0.5 * sin(π * x[1]) * cos(π * x[2]))
        end
        return pg, nc^2
    end

    @testset "Simultaneous events in 2-D are independent (exactly conservative)" begin
        pg, n_pairs = clustered_cloud_2d()
        ad2 = ParticleAdaptivity(Float64; exclude_reduced_order = false)
        m0  = total_mass(pg)[1]
        evs = HyperCloudCore._detect_events(pg, ad2, kmax)
        @test length(evs) > 1                                              # several events per call
        spacing = HyperCloudCore._event_spacing(pg)
        L, Li = pg.domain.L_wrap, pg.domain.invL_wrap
        @test all(norm(HyperCloudCore._wrapped_diff(e1.center, e2.center, L, Li)) > spacing - pg.meta.R
                  for e1 in evs, e2 in evs if e1 !== e2)
        worst, merged, calls = 0.0, 0, 0
        while calls < 20
            rep = adapt_particles!(pg, ad2, kmax)
            rep.inserted + rep.removed == 0 && break
            worst   = max(worst, abs(rep.mass_residual[1]))
            merged += rep.removed
            calls  += 1
        end
        @test merged >= 2n_pairs                                           # every close pair was merged
        @test worst < 1e-13 * m0
        @test abs(total_mass(pg)[1] - m0) < 1e-12 * m0
        @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
    end

    @testset "max_events" begin
        pg, _ = clustered_cloud_2d()
        @test length(HyperCloudCore._detect_events(pg, ParticleAdaptivity(Float64; exclude_reduced_order = false, max_events = 1), kmax)) == 1
        @test_throws ArgumentError ParticleAdaptivity(Float64; max_events = 0)
    end

    @testset "Rounds: a call serves the events the spacing kept apart" begin
        # close pairs 4.2 R apart: the event spacing (4.8 R + dx) lets one round merge only some of them. One round per
        # call (the behaviour up to 0.9.9) leaves the others for later calls; enough rounds (the default is 8) repeat until
        # none is left, exactly conservative, with and without the re-estimation at the end
        pg1, n_pairs = clustered_cloud_2d()
        rep1 = adapt_particles!(pg1, ParticleAdaptivity(Float64; exclude_reduced_order = false, max_rounds = 1), kmax)
        @test rep1.removed < 2n_pairs && rep1.inserted > 0               # (the holes the moved particles left come first)
        for est in (nothing, ShepardVolumes())
            pg, _ = clustered_cloud_2d()
            est === nothing || update_volumes!(pg, est)
            m0  = total_mass(pg)[1]
            rep = adapt_particles!(pg, ParticleAdaptivity(Float64; exclude_reduced_order = false, volume_estimator = est, max_rounds = 8), kmax)
            @test rep.removed >= 2n_pairs && rep.refused == 0
            @test abs(rep.mass_residual[1]) < 1e-13 * m0 && abs(total_mass(pg)[1] - m0) < 1e-12 * m0
            @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
            rep2 = adapt_particles!(pg, ParticleAdaptivity(Float64; exclude_reduced_order = false, volume_estimator = est), kmax)
            @test rep2.inserted + rep2.removed == 0                        # nothing left for a second call
        end
        @test_throws ArgumentError ParticleAdaptivity(Float64; max_rounds = 0)
        @test ParticleAdaptivity(Float64).max_rounds == 8
    end

    @testset "Open boundaries of a moving cloud: escaped particles, seeds, the content balance" begin
        # The unit square with Dirichlet faces in x (tags 1, 2) and walls in y (tags 3, 4), a Lagrangian cloud
        bco  = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => FixedDirichlet(), 3 => MirrorBC(), 4 => MirrorBC())
        geo  = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); bc_map = bco)
        h    = 1 / 16
        field(x) = 1 + x[1] + 0.5 * x[2]
        function cloud(; mover = LagrangianMover())
            pgo = ParticleGrid(geo, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1; mover = mover)
            for i in 1:pgo.meta.N; pgo.rhos[i] = State{1, Float64}(field(pgo.core.positions[i])); end
            return pgo
        end
        inside(pgo) = all(i -> pgo.core.is_boundary[i] || HyperCloudCore._is_interior(geo, pgo.core.positions[i], 0.0), 1:pgo.meta.N)
        sane(pgo)   = all(i -> pgo.core.is_boundary[i] || (isfinite(pgo.rhos[i][1]) && pgo.core.volumes[i] > 0), 1:pgo.meta.N)
        interior(pgo) = [i for i in 1:pgo.meta.N if !pgo.core.is_boundary[i]]

        # 1. One particle through the open face x = 1, one through the wall y = 1
        pgo = cloud()
        ix  = argmax(i -> pgo.core.positions[i][1] - abs(pgo.core.positions[i][2] - 0.5), interior(pgo))
        iy  = argmax(i -> pgo.core.positions[i][2] - abs(pgo.core.positions[i][1] - 0.5), interior(pgo))
        xo  = pgo.core.positions[ix]; yo = pgo.core.positions[iy]
        pgo.core.positions[ix] = Space{2, Float64}(1 + 0.2h, xo[2])
        pgo.core.positions[iy] = Space{2, Float64}(yo[1], 1 + 0.2h)
        pgo.neighbor(pgo)
        @test HyperCloudCore._escaped_particles(pgo) == sort([ix, iy])
        lost = pgo.core.volumes[ix] * pgo.rhos[ix]
        m0   = interior_mass(pgo); N0 = pgo.meta.N
        rep  = adapt_particles!(pgo, ad, kmax)
        @test rep.escaped == 1 && rep.held == 1 && rep.refused == 0
        @test is_wall(MirrorBC()) && !is_wall(FixedDirichlet()) && !is_wall(OutflowBC())
        @test rep.escaped_content == lost
        @test inside(pgo) && sane(pgo)
        @test pgo.meta.N == N0 - 1 + rep.seeded + rep.inserted - rep.removed
        # the held particle sits on the wall, at the x it had; the balance of the call: what left, what the seeds brought
        @test any(i -> !pgo.core.is_boundary[i] && abs(pgo.core.positions[i][2] - 1) < 1e-12 && abs(pgo.core.positions[i][1] - yo[1]) < 1e-12, 1:pgo.meta.N)
        @test abs((interior_mass(pgo) - m0)[1] - (rep.seeded_content - rep.escaped_content + rep.mass_residual)[1]) < 1e-13
        @test abs(rep.mass_residual[1]) < 1e-13
        rep2 = adapt_particles!(pgo, ad, kmax)                               # nothing left to do
        @test rep2.escaped == 0 && rep2.held == 0 && rep2.seeded == 0 && rep2.inserted == 0 && rep2.removed == 0
        # a static cloud is not managed at its boundary (its particles do not move)
        pgs = cloud(; mover = NoGridMover())
        pgs.core.positions[ix] = Space{2, Float64}(1 + 0.2h, xo[2]); pgs.neighbor(pgs)
        @test isempty(HyperCloudCore._escaped_particles(pgs))

        # 2. The cloud translated by 1.3 h in x (a uniform flow through the box): a column leaves at x = 1, the gap at
        #    x = 0 is seeded in one call, with and without an estimator; the seeds carry the mean of the pair (the
        #    field itself here: it is linear, and the ghosts hold it)
        for (est, own) in ((nothing, false), (ShepardVolumes(), false), (ShepardVolumes(), true), (MLSVolumes(2), true))
            pgo = cloud()
            est === nothing || update_volumes!(pgo, est)
            for i in interior(pgo)
                pgo.core.positions[i] += Space{2, Float64}(1.3h, 0.0)
                pgo.rhos[i] = State{1, Float64}(field(pgo.core.positions[i]))
            end
            pgo.neighbor(pgo)
            n_out = count(i -> pgo.core.positions[i][1] > 1, interior(pgo))
            m0    = interior_mass(pgo); N0 = pgo.meta.N
            rep   = adapt_particles!(pgo, ParticleAdaptivity(Float64; volume_estimator = est), kmax; own_volumes = own)
            @test n_out >= 14 && rep.escaped == n_out && rep.held == 0
            @test rep.seeded >= 14 && rep.inserted == 0 && rep.removed == 0  # (a column of the lattice; no remap event)
            @test inside(pgo) && sane(pgo)
            seeds = (N0 - n_out + 1):(N0 - n_out + rep.seeded)               # appended after the compaction
            @test all(i -> pgo.core.positions[i][1] < 0.5h && abs(pgo.rhos[i][1] - field(pgo.core.positions[i])) < 1e-12, seeds)
            @test abs((interior_mass(pgo) - m0)[1] - (rep.seeded_content - rep.escaped_content + rep.mass_residual)[1]) < 1e-12
            @test abs(rep.mass_residual[1]) < 1e-12 && rep.seeded_content[1] > 0
            rep2 = adapt_particles!(pgo, ParticleAdaptivity(Float64; volume_estimator = est), kmax; own_volumes = own)
            @test rep2.seeded == 0 && rep2.escaped == 0                      # the gap is closed
        end
    end

    @testset "An event that cannot be remapped is refused, not written" begin
        # a hole next to a particle without a volume (an estimator clamps negative volumes to zero): the insertion would
        # leave that particle with the state 0/0; the event is left out and the cloud is untouched
        pg = set_ic!(make_pg_1d(40), ic)
        punch_hole!(pg, 10)
        pg.core.volumes[11] = 0.0
        pos0, rho0, vol0 = copy(view(pg.core.positions, 1:pg.meta.N)), copy(view(pg.rhos, 1:pg.meta.N)), copy(view(pg.core.volumes, 1:pg.meta.N))
        rep = adapt_particles!(pg, ad, kmax)
        @test rep.refused == 1 && rep.inserted == 0 && rep.removed == 0
        @test view(pg.core.positions, 1:pg.meta.N) == pos0 && view(pg.rhos, 1:pg.meta.N) == rho0 && view(pg.core.volumes, 1:pg.meta.N) == vol0
        # the remap itself: `false` and nothing appended; strict (the sweep of moving boundaries) writes as before
        ev = HyperCloudCore._detect_events(pg, ad, kmax)[1]
        np, nr, nv = Space{1, Float64}[], State{1, Float64}[], Float64[]
        @test HyperCloudCore._remap_event!(pg, ad, ev, np, nr, nv; strict = false) == false
        @test isempty(np) && isempty(nr) && isempty(nv) && view(pg.rhos, 1:pg.meta.N) == rho0
    end

    @testset "Re-estimation after an event: only the changed particles take the estimator's volumes" begin
        # volumes that are not the estimator's (the scheme's own of the content form: here 2 % larger everywhere). The
        # call used to replace all of them and to put the content change of the whole cloud, 2 % of the mass, onto the
        # particles around the event
        est = ShepardVolumes()
        pg = set_ic!(make_pg_1d(80), ic)
        punch_hole!(pg, 10)
        update_volumes!(pg, est)
        N = pg.meta.N
        for i in 1:N; pg.core.volumes[i] *= 1.02; end
        far  = [i for i in 1:N if abs(pg.core.positions[i][1] - pg.core.positions[10][1]) > 0.5 && abs(pg.core.positions[i][1] - pg.core.positions[10][1]) < 1.5]
        Vfar = [pg.core.volumes[i] for i in far]; Ufar = [pg.rhos[i] for i in far]
        U0   = [pg.rhos[i][1] for i in 1:N]
        rep  = adapt_particles!(pg, ParticleAdaptivity(Float64; volume_estimator = est), kmax; own_volumes = true)
        @test rep.inserted == 1 && abs(rep.mass_residual[1]) < 1e-12
        @test [pg.core.volumes[i] for i in far] == Vfar && [pg.rhos[i] for i in far] == Ufar
        # an estimate far from the particle's share is not taken as it is into kept volumes (an estimator of higher degree
        # gives single particles next to a hole 1e-3 of their neighbours' volume, and the Lagrangian frame's pair
        # dissipation weights with the ratio): within a factor 8 of the remap's volume
        pgt = set_ic!(make_pg_1d(80), ic)
        punch_hole!(pgt, 10)
        Vmin0 = minimum(view(pgt.core.volumes, 1:pgt.meta.N))
        rep = adapt_particles!(pgt, ParticleAdaptivity(Float64; volume_estimator = TinyVolumes()), kmax; own_volumes = true)
        @test rep.inserted == 1 && abs(rep.mass_residual[1]) < 1e-12
        @test minimum(view(pgt.core.volumes, 1:pgt.meta.N)) > Vmin0 / 20     # (the content is kept: the states of the changed
                                                                                # particles rise with such an estimator)
        # the stepper says which case it is: the content form of the Lagrangian movers with MUSCL
        muscl = MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux())
        ts_m  = GeneralRKTimeStepper(make_advection_1d(), muscl, MOOD(), RK2_SSP_Tableau(Float64))
        @test keeps_own_volumes(ts_m, make_pg_1d(20; mover = LagrangianMover())) && !keeps_own_volumes(ts_m, make_pg_1d(20))
        @test !keeps_own_volumes(GeneralRKTimeStepper(make_advection_1d(), WENO(Float64, 1, 1, 2), MOOD(), RK2_SSP_Tableau(Float64)),
                                 make_pg_1d(20; mover = LagrangianMover()))
        @test maximum(abs, [pg.rhos[i][1] for i in 1:N] .- U0) < 0.03          # (the 2 % of the changed particles' own volumes)
        @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
    end

    @testset "The insertion thresholds depend on the dimension: a regular 3-D lattice triggers nothing" begin
        # the body diagonal of a cubic cell is √3 dx > 1.6 dx and its midpoint, the cell centre, is 0.87 dx from the
        # corners: with the 2-D thresholds every cell centre of a 3-D lattice was an insertion
        geom3 = get_rectangular_domain(Float64, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0); is_periodic = true)
        h3    = 1 / 8
        pg3   = ParticleGrid(geom3, (h3, h3, h3), ExponentialWeightFunction(1.0, 2.5h3), 1; randomness = (0.1h3, 0.1h3, 0.1h3),
                             rng = MersenneTwister(2))
        @test !HyperCloudCore._has_adapt_candidates(pg3, ParticleAdaptivity(Float64))
        @test HyperCloudCore._has_adapt_candidates(pg3, ParticleAdaptivity(Float64; max_gap = 1.6, clearance = 0.7))
        ad0 = ParticleAdaptivity(Float64)
        @test HyperCloudCore._max_gap(ad0, Val(1)) == HyperCloudCore._max_gap(ad0, Val(2)) == 1.6
        @test HyperCloudCore._clearance(ad0, Val(2)) == 0.7
        @test HyperCloudCore._max_gap(ad0, Val(3)) ≈ 1.6 * sqrt(1.5) && HyperCloudCore._clearance(ad0, Val(3)) ≈ 0.7 * sqrt(1.5)
        @test HyperCloudCore._max_gap(ParticleAdaptivity(Float64; max_gap = 1.8), Val(3)) == 1.8
        @test_throws ArgumentError ParticleAdaptivity(Float64; max_gap = 0.9)
    end

    @testset "MLS volumes of single particles are those of the sweep over the region" begin
        # `_local_volumes` (the seeds of a cloud whose stepper keeps its volumes): the same lattice, without the
        # renormalisation of the whole cloud, on a periodic and on a bounded cloud
        for periodic in (true, false)
            geomL = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = periodic,
                                           bc_map = Dict{Int, AbstractBoundaryCondition}())
            h   = 1 / 16
            pgL = ParticleGrid(geomL, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1; randomness = (0.3h, 0.3h), rng = MersenneTwister(5))
            ids = [i for i in 1:pgL.meta.N if !pgL.core.is_boundary[i]][1:7:end]
            Vl  = HyperCloudCore._local_volumes(pgL, MLSVolumes(2), ids)
            update_volumes!(pgL, MLSVolumes(2))
            ratio = Vl ./ [pgL.core.volumes[i] for i in ids]
            @test maximum(ratio) - minimum(ratio) < 1e-12 && abs(ratio[1] - 1) < 1e-2     # (the factor of the renormalisation)
        end
        @test HyperCloudCore._local_volumes(make_pg_1d(20), ShepardVolumes(), [1, 2]) === nothing
    end

    @testset "Neighbour lists repaired after a change of the particle set are those of a full search" begin
        # particles removed and added as the particle management does it (`_apply_topology!`), twice in a row (the second
        # repair starts from the provisional slot layout of the first): every list equals the full search's, entry for entry
        lists(g) = [(collect(g.neighbor.indices[g.neighbor.ranges[i]]), collect(g.neighbor.weights[g.neighbor.ranges[i]]),
                     collect(g.neighbor.distances[g.neighbor.ranges[i]])) for i in 1:g.meta.N]
        for (D, n, per) in ((1, 60, true), (2, 20, true), (2, 16, false), (3, 8, true))
            geomR = get_rectangular_domain(Float64, ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); is_periodic = per,
                                           bc_map = Dict{Int, AbstractBoundaryCondition}())
            h   = 1 / n
            pgR = ParticleGrid(geomR, ntuple(_ -> h, D), ExponentialWeightFunction(1.0, 2.5h), 1;
                               randomness = ntuple(_ -> 0.2h, D), rng = MersenneTwister(4))
            rng = MersenneTwister(9)
            for round in 1:2
                N    = pgR.meta.N
                int  = [i for i in 1:N if !pgR.core.is_boundary[i]]
                gone = sort!(unique!(rand(rng, int, 4)))
                src  = unique!(rand(rng, setdiff(int, gone), 5))
                mask = pgR.shared.bit_buffer
                fill!(view(mask, 1:N), false)
                for i in gone; mask[i] = true; end
                near = unique!([pgR.neighbor.indices[k] for i in gone for k in pgR.neighbor.ranges[i]])
                new_index = zeros(Int, N); c = 0
                for i in 1:N; mask[i] || (c += 1; new_index[i] = c); end
                dirty   = [new_index[j] for j in near if new_index[j] != 0]
                new_pos = [HyperCloudCore._wrap_point(pgR, pgR.core.positions[i] + Space{D, Float64}(ntuple(_ -> 0.37h, D))) for i in src]
                HyperCloudCore._apply_topology!(pgR, mask, new_pos, [State{1, Float64}(1.0) for _ in new_pos], fill(h^D, length(new_pos)), 2)
                @test pgR.meta.N == N - length(gone) + length(new_pos)
                ref = deepcopy(pgR)
                ref.neighbor(ref; wrap = false)
                @test HyperCloudCore._repair_neighbours!(pgR, new_index, dirty)
                @test lists(pgR) == lists(ref)
                @test pgR.meta.max_nb >= maximum(length, view(pgR.neighbor.ranges, 1:pgR.meta.N))
            end
            pgR.neighbor(pgR; wrap = false)                # the full search afterwards restores the compact layout
            @test first(pgR.neighbor.ranges[pgR.meta.N + 1]) - 1 == sum(length, view(pgR.neighbor.ranges, 1:pgR.meta.N))
        end
    end

    @testset "The events of a device grid: a host copy with lists around the candidates only" begin
        # The path of a device grid, run on host arrays (the copy does not care where the arrays live): the host copy
        # starts without neighbour lists, searches those the events read, and gives the cloud of the direct path
        lists(g, ids) = [(collect(g.neighbor.indices[g.neighbor.ranges[i]]), collect(g.neighbor.weights[g.neighbor.ranges[i]]),
                          collect(g.neighbor.distances[g.neighbor.ranges[i]])) for i in ids]
        pg, _ = clustered_cloud_2d()
        hg = HyperCloudCore._event_grid(pg)
        N  = pg.meta.N
        @test hg !== pg && hg.core.positions !== pg.core.positions && hg.meta.N == N
        @test view(hg.core.positions, 1:N) == view(pg.core.positions, 1:N) && view(hg.rhos, 1:N) == view(pg.rhos, 1:N)
        @test all(isempty, view(hg.neighbor.ranges, 1:N))
        ids = [3, 17, 17, 400, 3, N]
        HyperCloudCore._ensure_lists!(hg, ids)
        @test lists(hg, unique(ids)) == lists(pg, unique(ids))                 # entry for entry those of the full search
        @test count(!isempty, view(hg.neighbor.ranges, 1:N)) == length(unique(ids))
        HyperCloudCore._ensure_lists!(hg, [17, 18])                            # a list that exists is kept
        @test lists(hg, [3, 17, 18, 400, N]) == lists(pg, [3, 17, 18, 400, N])
        @test HyperCloudCore._event_grid(pg) === hg                            # kept between the calls, and filled again
        @test all(isempty, view(hg.neighbor.ranges, 1:N))

        for est in (nothing, ShepardVolumes()), own in (false, true)
            (est === nothing && own) && continue
            ad_e = ParticleAdaptivity(Float64; exclude_reduced_order = false, volume_estimator = est)
            pg1, _ = clustered_cloud_2d()
            pg2, _ = clustered_cloud_2d()
            x1 = [State{1, Float64}(2 + cos(π * x[2])) for x in view(pg1.core.positions, 1:pg1.meta.N)]
            x2 = copy(x1)
            for call in 1:2                                                    # (the second call: a few events are left)
                rep1 = adapt_particles!(pg1, ad_e, kmax; states = (x1,), own_volumes = own)
                esc  = HyperCloudCore._escaped_particles(pg2)
                has  = HyperCloudCore._has_adapt_candidates(pg2, ad_e)
                rep2 = has ? HyperCloudCore._adapt_events!(pg2, HyperCloudCore._event_grid(pg2), ad_e, kmax, esc, has, (x2,), own, 0) : rep1
                n = pg1.meta.N
                @test (rep2.inserted, rep2.removed, rep2.refused) == (rep1.inserted, rep1.removed, rep1.refused)
                @test pg2.meta.N == n && abs(rep2.mass_residual[1]) < 1e-13
                @test view(pg2.core.positions, 1:n) == view(pg1.core.positions, 1:n)
                @test maximum(abs(a[1] - b[1]) for (a, b) in zip(view(pg2.rhos, 1:n), view(pg1.rhos, 1:n))) < 1e-13
                @test maximum(abs.(view(pg2.core.volumes, 1:n) .- view(pg1.core.volumes, 1:n))) < 1e-13
                @test maximum(abs(a[1] - b[1]) for (a, b) in zip(view(x2, 1:n), view(x1, 1:n))) < 1e-13
                @test lists(pg2, 1:n) == lists(pg1, 1:n)
            end
        end

        # the compaction by blocks: the entries that stay, in order
        a = collect(1:12)
        HyperCloudCore._compact!(a, [1, 2, 6, 11, 12], 12)
        @test a[1:7] == [3, 4, 5, 7, 8, 9, 10]
        g = Growable(collect(1.0:6.0))
        HyperCloudCore._compact!(g, [4], 6)
        @test g[1:5] == [1.0, 2.0, 3.0, 5.0, 6.0]
    end

    @testset "The remaps in chunks on the host threads: the same cloud however they are launched" begin
        # the quadrature slabs and the reconstruction chunks of a remap on Polyester, on Julia's threads and one after
        # the other (the launch under a KernelAbstractions backend): bit for bit the same cloud
        backend0 = get_backend()
        clouds = map((PolyesterBackend(), ThreadsBackend(), KABackend(HyperCloudCore.KA.CPU()))) do b
            set_backend!(PolyesterBackend())
            pg, n_pairs = clustered_cloud_2d()
            set_backend!(b)
            rep = adapt_particles!(pg, ParticleAdaptivity(Float64; exclude_reduced_order = false), kmax)
            @test rep.removed >= 2n_pairs && abs(rep.mass_residual[1]) < 1e-13
            (collect(view(pg.core.positions, 1:pg.meta.N)), collect(view(pg.rhos, 1:pg.meta.N)), collect(view(pg.core.volumes, 1:pg.meta.N)))
        end
        set_backend!(backend0)
        @test clouds[1] == clouds[2] == clouds[3]
        @test HyperCloudCore._slab_sum([1.0, 2.0, 10.0, 20.0, 100.0, 200.0], 2, 3) == [111.0, 222.0]
        seen = zeros(Int, 7)
        HyperCloudCore._host_chunks((c, s) -> (s[c] += c; nothing), clustered_cloud_2d()[1], 7, (seen,))
        @test seen == 1:7
    end

    @testset "A remap of many state arrays (the blocks of a block state): every array as if alone" begin
        # The quadrature of a remap loops over the state arrays as lists of one type. They were tuples up to 0.9.15, one
        # specialization per number of arrays: 100 arrays took a minute to compile, 225 (a kinetic state of 900
        # velocities in blocks of 8) did not get through in half an hour. 240 arrays here take what one takes.
        ad_m = ParticleAdaptivity(Float64; exclude_reduced_order = false, volume_estimator = ShepardVolumes())
        pg1, _ = clustered_cloud_2d()
        pg2, _ = clustered_cloud_2d()
        x0 = [State{1, Float64}(2 + cos(π * x[2])) for x in view(pg1.core.positions, 1:pg1.meta.N)]
        x1 = copy(x0)
        adapt_particles!(pg1, ad_m, kmax; states = (x1,))
        xs = [isodd(k) ? copy(x0) : [k * u for u in x0] for k in 1:240]
        t_many = @elapsed rep = adapt_particles!(pg2, ad_m, kmax; states = Tuple(xs))
        n = pg1.meta.N
        @test rep.removed > 0 && rep.inserted > 0 && pg2.meta.N == n
        @test view(pg2.rhos, 1:n) == view(pg1.rhos, 1:n) && view(pg2.core.volumes, 1:n) == view(pg1.core.volumes, 1:n)
        @test all(k -> view(xs[k], 1:n) == view(x1, 1:n), 1:2:240)                   # bit for bit the array alone
        @test all(k -> maximum(abs(a[1] - k * b[1]) for (a, b) in zip(view(xs[k], 1:n), view(x1, 1:n))) < 1e-11 * k, 2:2:240)
        @test t_many < 90                                                            # (a few seconds; minutes with the tuples)
    end

    @testset "The cloud warning reports the closest pair of the particles that have neighbours" begin
        # a particle without neighbours used to be reported as the closest pair, at -1 / dx spacings
        pg = make_pg_1d(40; mover = LagrangianMover())
        dx = 2 / 40
        for (k, p) in enumerate((10, 11, 13, 14))                              # the neighbours of particle 12 go elsewhere
            pg.core.positions[p] = pg.core.positions[30] + Space{1, Float64}((0.3 + 0.05k) * dx)
        end
        pg.neighbor(pg)
        @test isempty(pg.neighbor.ranges[12])
        HyperCloudCore._WARNED_CLOUD[] = false
        @test_logs (:warn, r"closest interior pair 0\.\d+ spacings apart, 1 interior particle") HyperCloudCore._check_cloud_quality(pg, 0.0)
        HyperCloudCore._WARNED_CLOUD[] = false
    end

    @testset "Re-estimated volumes: the call is exact for the stepper's volumes ($(nameof(typeof(est))))" for est in (ShepardVolumes(), MLSVolumes(2))
        function merged_cloud()
            dx = 2 / 40
            pg = make_pg_1d(40)
            pg.core.positions[21] = pg.core.positions[20] + Space{1, Float64}(0.2dx)
            pg.neighbor(pg)
            update_volumes!(pg, est)
            return set_ic!(pg, ic)
        end
        # Without the estimator the remap's volumes stay, and the next re-estimation changes the mass
        pg = merged_cloud(); m0 = total_mass(pg)[1]
        rep = adapt_particles!(pg, ad, kmax)
        @test rep.removed == 2 && abs(rep.mass_residual[1]) < 1e-12
        U_remap = [pg.rhos[i][1] for i in 1:pg.meta.N]
        update_volumes!(pg, est)
        defect_plain = abs(total_mass(pg)[1] - m0)
        @test defect_plain > 1e-8
        # With it the call ends on the estimator's volumes: exact, and the next re-estimation changes nothing
        pg = merged_cloud(); m0 = total_mass(pg)[1]
        ad_v = ParticleAdaptivity(Float64; volume_estimator = est)
        rep = adapt_particles!(pg, ad_v, kmax)
        @test rep.removed == 2 && abs(rep.mass_residual[1]) < 1e-12
        @test abs(total_mass(pg)[1] - m0) < 1e-12
        V = copy(view(pg.core.volumes, 1:pg.meta.N))
        update_volumes!(pg, est)
        @test view(pg.core.volumes, 1:pg.meta.N) ≈ V rtol = 1e-12
        @test abs(total_mass(pg)[1] - m0) < 1e-12
        @test all(r -> 0.5 - 1e-12 <= r[1] <= 1.5 + 1e-12, view(pg.rhos, 1:pg.meta.N))
        # The states stay the remap's up to a correction of the size of the volume defect (spread over the remap's
        # region, whose volume is O(1) here): measured 3.2e-4 for a defect of 2.7e-4. Keeping each particle's
        # content instead changed states by up to 18 %.
        δU = maximum(abs, [pg.rhos[i][1] for i in 1:pg.meta.N] .- U_remap)
        @test δU < 5 * defect_plain
    end

    @testset "Builders: the grid's volume estimator reaches the stepper and the adaptivity" begin
        eq  = make_advection_1d()
        ctx = Dict{Symbol, Any}(:T => Float64, :D => 1, :M => 1, :Equation => eq,
                                :ExplicitSources => (), :ImplicitSources => ())
        ctx[:Domain]     = build_domain(Dict{Symbol, Any}(:domain => :rectangular, :mins => (-1.0,), :maxs => (1.0,), :periodic => true), ctx)
        ctx[:WeightConf] = Dict{Symbol, Any}(:name => :exponential, :range => 2.5, :alpha => 1.0)
        pg = build_particle_grid(Dict{Symbol, Any}(:Ns => (40,), :mover => :sinusoidal, :mover_amplitude => 0.5,
                                                   :volumes => :mls, :volumes_degree => 2), ctx)
        @test ctx[:VolumeEstimator] isa MLSVolumes{2}
        ctx[:Flux]    = build_flux(Dict{Symbol, Any}(:name => :Rusanov), ctx)
        ctx[:Limiter] = build_limiter(Dict{Symbol, Any}(:name => :none), ctx)
        ctx[:MOOD]    = build_mood(Dict{Symbol, Any}(:criterion => :none), ctx)
        ctx[:Scheme]  = build_scheme(Dict{Symbol, Any}(:name => :MUSCL, :order => 2), ctx)
        ctx[:Tableau] = build_tableau(Dict{Symbol, Any}(:stepper => :RK2), ctx)
        @test build_timestepper(ctx).volume_estimator isa MLSVolumes{2}

        ad_b = build_adaptivity(Dict{Symbol, Any}(:enabled => true, :max_events => 3), ctx)
        @test ad_b.max_events == 3
        @test ad_b.volume_estimator isa MLSVolumes{2}                     # moving grid: the stepper's estimator
        @test build_adaptivity(Dict{Symbol, Any}(:enabled => true), ctx).max_events == typemax(Int)
        @test build_adaptivity(Dict{Symbol, Any}(), ctx) === nothing
        ctx_static = merge(ctx, Dict{Symbol, Any}(:Grid => make_pg_1d(20)))
        @test build_adaptivity(Dict{Symbol, Any}(:enabled => true), ctx_static).volume_estimator === nothing
    end

    @testset "MLS volumes through a host copy (device-grid path)" begin
        geom = get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true)
        dx   = 2 / 60
        pg   = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1;
                            randomness = (0.3dx,), rng = MersenneTwister(5))
        update_volumes!(pg, MLSVolumes(2))
        V = copy(view(pg.core.volumes, 1:pg.meta.N))
        update_volumes!(pg, ShepardVolumes())
        HyperCloudCore._update_volumes_on_host!(pg, MLSVolumes(2))
        @test view(pg.core.volumes, 1:pg.meta.N) ≈ V rtol = 1e-13
    end
end
