# Hand-back without opposing plain-pair weights (`handback_plain_tolerance`): the default refuses them, a bound
# accepts them, exposes the measured defect and warns once above the bound.
const HB_TOL_JITTER = 0.25 / 24       # 25 % of the fixture's spacing (the grid takes absolute jitter)
const HB_TOL_REMEDY = "Enable conservative_plain_weights (HyperCloud: :Scheme_conservative_plain_weights => true)"

# Independent plain-pair defect from the scheme's cached weights: unordered interior pairs outside the wall rings,
# a = V_p c_pq, b = V_q c_qp, rel = Σ |a + b| / Σ ½(|a| + |b|). The per-pair norms are taken in the grid type T
# (as the closure does) and returned as `terms`; the sums are widened to Float64 (BigFloat-free reference: the
# pair counts of the fixtures are far below where Float64 summation matters at Float32 precision).
function handback_tolerance_defect(s)
    pg, w, dw, nb, V = s.pg, s.w, s.scheme.dweights, s.pg.neighbor, s.pg.core.volumes
    T = eltype(V)
    defect = scale = 0.0
    largest = zero(T)
    pairs = defective = 0
    terms = NTuple{3, T}[]
    for p in handback_interior(s), k in nb.ranges[p]
        q = nb.indices[k]
        (pg.core.is_boundary[q] || q <= p || !iszero(w.role[p]) || !iszero(w.role[q])) && continue
        kk = only(l for l in nb.ranges[q] if nb.indices[l] == p)
        a, b = V[p] * dw[k], V[q] * dw[kk]
        d, la, lb = norm(a + b), norm(a), norm(b)
        push!(terms, (d, la, lb))
        pairs += 1
        defective += d > 64eps(T) * max(la, lb)
        defect += Float64(d)
        scale += (Float64(la) + Float64(lb)) / 2
        largest = max(largest, d / max(la, lb))
    end
    return (; rel = defect / scale, max = largest, pairs, defective, terms)
end

handback_tolerance_cavity(; cells = (32, 32), jitter = HB_TOL_JITTER, gas = HandbackGas(Val(9), HANDBACK_NODES), kwargs...) =
    handback_cavity(gas, cells; jitter = eltype(eltype(gas.nodes))(jitter), seed = 1, project = false, kwargs...)

# Relative mass change per unit time over `steps` SSP-RK2 steps from the fixture's pulse.
function handback_tolerance_drift!(s; steps = 50, dt = 0.002)
    handback_init!(s, handback_pulse)
    mass0 = handback_rate(s, handback_state(s))
    for i in 1:steps
        handback_step!(s, (i - 1) * dt, dt)
    end
    return (handback_rate(s, handback_state(s)) - mass0) / mass0 / (steps * dt)
end

# Prepare `s` again after a change of its cloud data (the cached weights are kept).
function handback_tolerance_reprepare!(s)
    s.w.host.version = -1
    return HB._prepare_wall_faces!(s.w, s.pg, s.scheme.dweights)
end

const HB_TOL_AUDIT = get(ENV, "W3_AUDIT", "") == "true"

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
        # (always validated; a valid value has no effect without hand-back, and there is no defect for other fluxes)
        @test_throws "handback_plain_tolerance must be" handback_channel(gas; mode = :none, project = false, plain_tolerance = -1.0)
        mirror = handback_channel(gas; mode = :none, project = false, plain_tolerance = 0.5)
        @test mirror.w isa RusanovFlux && handback_plain_defect(mirror.w) === nothing && handback_plain_defect(mirror.scheme) === nothing
        pair = handback_channel(gas; mode = :pairwise, plain_tolerance = 0.5)
        @test pair.w isa WallFaces && handback_plain_defect(pair.w) === nothing
        @test handback_plain_defect(s.w) === nothing             # (before the weights are prepared)
    end

    @testset "Strict default refuses a jittered cloud" begin
        message = ["plain neighbours", "need opposing volume-weighted coefficients", HB_TOL_REMEDY]
        for tolerance in ((;), (; plain_tolerance = :strict))
            s = handback_tolerance_cavity(; tolerance...)
            @test_throws message HB.prepare_geometry!(s.scheme, s.pg)
        end
        # The true default: `wall_faces` without the keyword and a fresh unprojected scheme.
        s = handback_tolerance_cavity()
        w = wall_faces(RusanovFlux(), gas, s.pg)
        @test w.host.handback_setup.plain_tolerance === :strict
        scheme = MUSCL(Float64, 2, 9, 2, NoLimiter(), w; streamed = true, conservative_plain_weights = false)
        @test_throws message HB.prepare_geometry!(scheme, s.pg)
        @test handback_plain_defect(w) === nothing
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

    @testset "Partly defective lattice" begin
        # One plain volume changed on a lattice: exactly the plain pairs of that particle fail the strict test.
        s = handback_tolerance_cavity(; cells = (16, 16), jitter = 0.0, plain_tolerance = 0.0)
        HB.prepare_geometry!(s.scheme, s.pg)
        before = handback_plain_defect(s.w)
        @test before.defective == 0
        pg, nb = s.pg, s.pg.neighbor
        plain(q) = !pg.core.is_boundary[q] && iszero(s.w.role[q])
        p = argmax(p -> plain(p) ? count(k -> nb.indices[k] != p && plain(nb.indices[k]), nb.ranges[p]) : -1, handback_interior(s))
        partners = count(k -> nb.indices[k] != p && plain(nb.indices[k]), nb.ranges[p])
        @test 4 <= partners < before.pairs
        pg.core.volumes[p] *= 1.001
        @test_logs (:warn, Regex("\\($partners of $(before.pairs) plain pairs do not oppose\\).*" *
                                 replace(HB_TOL_REMEDY, r"[()]" => s -> "\\" * s))) handback_tolerance_reprepare!(s)
        d = handback_plain_defect(s.w)
        expected = handback_tolerance_defect(s)
        @test d.pairs == before.pairs && d.defective == expected.defective == partners
        @test d.rel ≈ expected.rel rtol = 1e-12
        @test d.rel > 1e3 * before.rel
        @test d.max ≈ expected.max rtol = 1e-12
        # (a strict closure refuses the same cloud and names that particle)
        strict = handback_tolerance_cavity(; cells = (16, 16), jitter = 0.0)
        HB.prepare_geometry!(strict.scheme, strict.pg)
        strict.pg.core.volumes[p] *= 1.001
        @test_throws Regex("plain neighbours ($p and \\d+|\\d+ and $p) need opposing") handback_tolerance_reprepare!(strict)
        @test handback_plain_defect(strict.w).defective == 0       # (the last successful measurement stays)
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

    @testset "Warning bound" begin
        fresh(tolerance) = handback_tolerance_cavity(; cells = (16, 16), plain_tolerance = tolerance)
        s = fresh(Inf)
        @test_logs min_level = Base.CoreLogging.Debug HB.prepare_geometry!(s.scheme, s.pg)    # (Inf is silent)
        d = handback_plain_defect(s.w)
        @test d.defective > 0 && d.rel > 0.05
        # Equality is within the bound; the next smaller bound warns, naming defect, bound, counts and the remedy.
        at = fresh(d.rel)
        @test_logs min_level = Base.CoreLogging.Warn HB.prepare_geometry!(at.scheme, at.pg)
        @test handback_plain_defect(at.w).rel === d.rel
        below = fresh(prevfloat(d.rel))
        @test_logs (:warn, "mirror_handback: the relative plain-pair defect $(d.rel) exceeds the bound " *
                           "handback_plain_tolerance = $(prevfloat(d.rel)) ($(d.defective) of $(d.pairs) plain pairs do not " *
                           "oppose): mass is not conserved to round-off. $HB_TOL_REMEDY for round-off conservation"
                   ) HB.prepare_geometry!(below.scheme, below.pg)
        # Once per closure: preparing the weights again does not warn again.
        @test_logs min_level = Base.CoreLogging.Warn handback_tolerance_reprepare!(below)
        @test handback_plain_defect(below.w) == merge(d, (; tolerance = prevfloat(d.rel)))
    end

    @testset "Float32: sums in Float64" begin
        gas32 = HandbackGas(Val(9), Space{2, Float32}.(HANDBACK_NODES))
        s = handback_tolerance_cavity(; gas = gas32, plain_tolerance = Inf)
        HB.prepare_geometry!(s.scheme, s.pg)
        d = handback_plain_defect(s.w)
        expected = handback_tolerance_defect(s)
        @test d.rel isa Float32 && d.tolerance === Inf32
        @test d.pairs == expected.pairs && d.defective == expected.defective > d.pairs ÷ 2
        @test abs(d.rel - Float32(expected.rel)) <= eps(d.rel)
        @test d.max == expected.max
        # The same pair terms replayed many times (as in a cloud of 1e6–1e7 plain pairs): the ratio is unchanged,
        # so the accumulator must return the widened reference to an ulp (sequential Float32 sums are off by percents).
        reference = Float32(expected.rel)
        copies = 2048
        sums = HB._plain_defect_sums(Float32)
        for _ in 1:copies, (term, la, lb) in expected.terms
            sums = HB._add_plain_defect(sums, term, la, lb)
        end
        replayed = HB._plain_defect_rel(sums, Float32)
        HB_TOL_AUDIT && println((; float32_rel = d.rel, reference, replayed, terms = copies * length(expected.terms)))
        @test replayed isa Float32 && abs(replayed - reference) <= eps(reference)
    end

    @testset "Stage mass rate = directed plain fluxes" begin
        # Unprojected 32² cavity: the stage mass rate is the volume-weighted sum of the directed plain-pair fluxes
        # (each slot's own flux, `audit_handback_slots`), -2 Σ [a⋅m(F*_pq) + b⋅m(F*_qp)], plus the centre term
        # (round-off) and no open flux (closed cavity). Rusanov at full order and AlignedRusanov at reduced order,
        # where the two directed slots of a pair evaluate different fluxes.
        for (flux, order_drop) in ((RusanovFlux(), HB_KEEP_ORDER), (AlignedRusanovFlux(), HB_DROP_ALL))
            g = HandbackGas(Val(9), HANDBACK_NODES; order_drop)
            s = handback_tolerance_cavity(; gas = g, flux, low_storage = order_drop === HB_KEEP_ORDER, plain_tolerance = Inf)
            handback_init!(s, handback_pulse)
            mass0 = handback_rate(s, handback_state(s))
            handback_step!(s, 0.0, 0.001)
            rate = handback_rate(s, handback_stages(s).K_E_stages[2])
            a = audit_handback_slots(s, handback_interior(s))
            HB_TOL_AUDIT && println((; flux = nameof(typeof(flux)), rate, plain = a.plain, center = a.center, mass0))
            @test abs(a.plain) > 1e-7 * mass0
            @test rate ≈ a.center - a.plain atol = 64eps(Float64) * mass0 rtol = 0
        end
        # Projected control (same seed): no plain flux, mass conserved to round-off.
        projected = handback_tolerance_cavity(; project = true, plain_tolerance = Inf)
        @test abs(handback_tolerance_drift!(projected; steps = 5)) < 1e-12
        @test handback_plain_defect(projected.w).rel < 1e-12
        # Snapshot, not a bound: this seed's drift (rel 0.152, -7.07e-6 per unit time over t = 0.1) depends on the
        # cancellation over the cloud; other seeds of the same jitter drift up to 4e-4 per unit time.
        if HB_TOL_AUDIT
            s = handback_tolerance_cavity(; plain_tolerance = Inf)
            println((; snapshot_drift = handback_tolerance_drift!(s), rel = handback_plain_defect(s.w).rel))
        end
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
            @test handback_plain_defect(s.w).defective == handback_plain_defect(ref.w).defective
            @test abs(drift) > 1e-8
            @test drift ≈ drift_ref rtol = 1e-6
            strict = handback_tolerance_cavity(; cells = (16, 16), slot_major = true)
            @test_throws "need opposing volume-weighted coefficients" HB.prepare_geometry!(strict.scheme, strict.pg)
        finally
            set_backend!(backend)
        end
    end
end
