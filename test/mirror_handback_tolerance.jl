# Hand-back without opposing plain-pair weights (`handback_plain_tolerance`): the default refuses them, a bound
# accepts them, exposes the measured defect and warns once above the bound.
const HB_TOL_JITTER = 0.25 / 24       # 25 % of the fixture's spacing (the grid takes absolute jitter)

# Independent plain-pair defect from the scheme's cached weights: unordered interior pairs outside the wall rings,
# a = V_p c_pq, b = V_q c_qp, rel = Σ |a + b| / Σ ½(|a| + |b|).
function handback_tolerance_defect(s)
    pg, w, dw, nb, V = s.pg, s.w, s.scheme.dweights, s.pg.neighbor, s.pg.core.volumes
    defect = scale = largest = 0.0
    pairs = defective = 0
    for p in handback_interior(s), k in nb.ranges[p]
        q = nb.indices[k]
        (pg.core.is_boundary[q] || q <= p || !iszero(w.role[p]) || !iszero(w.role[q])) && continue
        kk = only(l for l in nb.ranges[q] if nb.indices[l] == p)
        a, b = V[p] * dw[k], V[q] * dw[kk]
        pairs += 1
        defective += norm(a + b) > 64eps() * max(norm(a), norm(b))
        defect += norm(a + b)
        scale += (norm(a) + norm(b)) / 2
        largest = max(largest, norm(a + b) / max(norm(a), norm(b)))
    end
    return (; rel = defect / scale, max = largest, pairs, defective)
end

handback_tolerance_cavity(; cells = (32, 32), jitter = HB_TOL_JITTER, kwargs...) =
    handback_cavity(HandbackGas(Val(9), HANDBACK_NODES), cells; jitter, seed = 1, project = false, kwargs...)

# Relative mass change per unit time over `steps` SSP-RK2 steps from the fixture's pulse.
function handback_tolerance_drift!(s; steps = 50, dt = 0.002)
    handback_init!(s, handback_pulse)
    mass0 = handback_rate(s, handback_state(s))
    for i in 1:steps
        handback_step!(s, (i - 1) * dt, dt)
    end
    return (handback_rate(s, handback_state(s)) - mass0) / mass0 / (steps * dt)
end

@testset "Hand-back plain-pair tolerance" begin
    gas = HandbackGas(Val(9), HANDBACK_NODES)

    @testset "Option values" begin
        s = handback_tolerance_cavity(; cells = (8, 8), jitter = 0.0)
        for bad in (-1.0, NaN, true, :loose, "strict", nothing)
            @test_throws "handback_plain_tolerance must be :strict or a nonnegative real bound" wall_faces(RusanovFlux(), gas, s.pg;
                handback_plain_tolerance = bad)
        end
        @test s.w.host.handback_setup.plain_tolerance === :strict
        @test handback_tolerance_cavity(; cells = (8, 8), jitter = 0.0, plain_tolerance = 1).w.host.handback_setup.plain_tolerance === 1.0
        @test handback_tolerance_cavity(; cells = (8, 8), jitter = 0.0, plain_tolerance = Inf).w.host.handback_setup.plain_tolerance === Inf
        # (ignored without hand-back; no defect for other fluxes)
        mirror = handback_channel(gas; mode = :none, project = false, plain_tolerance = 0.5)
        @test mirror.w isa RusanovFlux && handback_plain_defect(mirror.w) === nothing && handback_plain_defect(mirror.scheme) === nothing
        pair = handback_channel(gas; mode = :pairwise, plain_tolerance = 0.5)
        @test pair.w isa WallFaces && handback_plain_defect(pair.w) === nothing
        @test handback_plain_defect(s.w) === nothing             # (before the weights are prepared)
    end

    @testset "Strict default refuses a jittered cloud" begin
        for tolerance in ((;), (; plain_tolerance = :strict))
            s = handback_tolerance_cavity(; tolerance...)
            @test_throws ["plain neighbours", "need opposing volume-weighted coefficients",
                          ":Scheme_conservative_plain_weights => true"] HB.prepare_geometry!(s.scheme, s.pg)
        end
    end

    @testset "Lattice: round-off defect, results unchanged" begin
        strict = handback_tolerance_cavity(; cells = (16, 16), jitter = 0.0)
        relaxed = handback_tolerance_cavity(; cells = (16, 16), jitter = 0.0, plain_tolerance = 0.0)
        drift = @test_logs min_level = Base.CoreLogging.Warn handback_tolerance_drift!(relaxed; steps = 5)
        @test abs(handback_tolerance_drift!(strict; steps = 5)) < 1e-12 && abs(drift) < 1e-12
        @test strict.pg.rhos[1:strict.pg.meta.N] == relaxed.pg.rhos[1:relaxed.pg.meta.N]
        for s in (strict, relaxed)
            d = handback_plain_defect(s.w)
            expected = handback_tolerance_defect(s)
            @test d.pairs == expected.pairs > 100 && d.defective == expected.defective == 0
            @test d.rel < 1e-13 && d.max < 1e-13
        end
        @test handback_plain_defect(strict.w).tolerance === :strict && handback_plain_defect(relaxed.scheme).tolerance === 0.0
    end

    @testset "A loose bound runs and exposes the defect" begin
        s = handback_tolerance_cavity(; plain_tolerance = 0.5)
        @test_logs min_level = Base.CoreLogging.Warn HB.prepare_geometry!(s.scheme, s.pg)
        d = handback_plain_defect(s.w)
        expected = handback_tolerance_defect(s)
        @test d.pairs == expected.pairs > 1000 && d.defective == expected.defective > d.pairs ÷ 2
        @test d.rel ≈ expected.rel rtol = 1e-12
        @test d.max ≈ expected.max rtol = 1e-12
        @test 0.05 < d.rel < 0.5 && d.tolerance === 0.5
        @test handback_plain_defect(s.scheme) === d
        # The independent pair sum against the shipped diagnostic: the same normalisation over a subset of its pairs.
        @test HB.conservation_defect(s.scheme, s.pg).total.pairs > d.pairs
    end

    @testset "A bound below the defect warns once" begin
        s = handback_tolerance_cavity(; plain_tolerance = 1e-3)
        @test_logs (:warn, r"relative plain-pair defect 0\.1\d+ exceeds the bound handback_plain_tolerance = 0\.001 \(\d+ of \d+ plain pairs") HB.prepare_geometry!(s.scheme, s.pg)
        d = handback_plain_defect(s.w)
        @test d.rel > 1e-3 && d.tolerance == 1e-3
        s.w.host.version = -1                                       # (prepare the weights again: no second warning)
        @test_logs min_level = Base.CoreLogging.Warn HB._prepare_wall_faces!(s.w, s.pg, s.scheme.dweights)
        @test handback_plain_defect(s.w) == d
    end

    @testset "Mass drift against the measured defect" begin
        # Measured here (collisionless 9-velocity fixture, pulse 0.08, lid 0.04, 32² cavity with 25 % jitter, t = 0.1):
        # drift per unit time -7.07e-6 and rel = 0.152, so |drift| = 4.7e-5 rel. The bound allows about a factor 2
        # (c = 1e-4); the projected cloud of the same seed conserves to round-off.
        s = handback_tolerance_cavity(; plain_tolerance = Inf)
        drift = handback_tolerance_drift!(s)
        rel = handback_plain_defect(s.w).rel
        get(ENV, "W3_AUDIT", "") == "true" && println((; tolerance_drift = drift, rel, ratio = abs(drift) / rel))
        @test 1e-6 < abs(drift) <= 1e-4 * rel
        projected = handback_tolerance_cavity(; project = true, plain_tolerance = Inf)
        @test abs(handback_tolerance_drift!(projected; steps = 5)) < 1e-12
        @test handback_plain_defect(projected.w).rel < 1e-12
    end

    @testset "KernelAbstractions CPU" begin
        ref = handback_tolerance_cavity(; cells = (16, 16), plain_tolerance = Inf)
        drift_ref = handback_tolerance_drift!(ref; steps = 3)
        backend = get_backend()
        set_backend!(KABackend(HB.KA.CPU()))
        try
            s = handback_tolerance_cavity(; cells = (16, 16), plain_tolerance = Inf, slot_major = true)
            drift = handback_tolerance_drift!(s; steps = 3)
            @test handback_plain_defect(s.w).rel ≈ handback_plain_defect(ref.w).rel rtol = 1e-12
            @test handback_plain_defect(s.w).pairs == handback_plain_defect(ref.w).pairs
            @test abs(drift) > 1e-8
            @test drift ≈ drift_ref rtol = 1e-6
            strict = handback_tolerance_cavity(; cells = (16, 16), slot_major = true)
            @test_throws "need opposing volume-weighted coefficients" HB.prepare_geometry!(strict.scheme, strict.pg)
        finally
            set_backend!(backend)
        end
    end
end
