struct HandbackLegacyBCOperator end
HB.closes_wall_pairs(::MirrorBC{Q,HandbackLegacyBCOperator,B}) where {Q,B} = true
HB.wall_face(::HandbackLegacyBCOperator, gas::HandbackGas) = handback_face(gas, Space(0.0, 0.0), 1.0)

struct HandbackLegacyOperator end
HB.closes_wall_pairs(::HandbackLegacyOperator) = true
HB.wall_face(::HandbackLegacyOperator, gas::HandbackGas) = handback_face(gas, Space(0.0, 0.0), 1.0)

struct HandbackBCSuppressesPairs end
HB.closes_wall_pairs(::HandbackBCSuppressesPairs) = true
HB.closes_wall_pairs(::MirrorBC{Q,HandbackBCSuppressesPairs,B}) where {Q,B} = false

function select_handback!(pg)
    for tag in (3, 4)
        pg.geometry.bc_map[tag] = MirrorBC(HandbackWall(Space(0.0, 0.0), :mirror_handback))
    end
    return pg
end

@testset "Reject split and unwrapped hand-back before changing a stage" begin
    gas = HandbackGas(Val(3), HANDBACK_NODES)
    parts = map((1:1, 2:3)) do blocks
        s = handback_channel(gas; mode = :none, project = false, rows = 12)
        ts = BlockTimeStepper(gas, s.scheme, MOOD(), (), RK2_SSP_Tableau(Float64); blocks)
        bs = BlockState(gas, s.pg; blocks)
        handback_init!((; gas, s.pg, bs), handback_pulse)
        return BlockPart(s.pg, ts, bs)
    end
    devs = BlockDevices(gas, collect(parts))
    devs(0.0, 0.001)
    k = [copy(parent(pt.ts.stages.K_E_stages[2])) for pt in parts]
    u = [copy(parent(pt.bs.data)) for pt in parts]
    v = [pt.ts.stages.divergence_interpolator.div_weights.version[] for pt in parts]
    select_handback!.(getproperty.(parts, :pg))
    @test_throws "split block states" BlockDevices(gas, collect(parts))
    for _ in 1:2
        @test_throws "split block states" devs(0.001, 0.001)
        for (i, pt) in enumerate(parts)
            @test isequal(parent(pt.bs.data), u[i])
            @test isequal(parent(pt.ts.stages.K_E_stages[2]), k[i])
        end
    end

    pt = first(parts)
    pg, ts = pt.pg, pt.ts
    N, nb = pg.meta.N, pt.bs.nb
    for _ in 1:2
        @test_throws "requires streamed MUSCL2 with wall_faces" HB._launch_flux!(ts, gas, pg, 2, 0.001, true, N, nb)
        @test_throws "requires streamed MUSCL2 with wall_faces" HB._launch_flux!(
            get_backend(), ts, HB._keq(ts, gas), ts.block_table, pg, 2, 0.001, true, N, nb, nothing, nothing)
        @test isequal(parent(ts.stages.K_E_stages[2]), k[1])
        @test ts.stages.divergence_interpolator.div_weights.version[] == v[1]
    end

    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); mode = :none, project = false)
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    ts = s.ts
    K = ts.K_E_stages[2]
    saved = copy(parent(K))
    select_handback!(s.pg)
    for _ in 1:2
        @test_throws "requires streamed MUSCL2 with wall_faces" HB.compute_explicit_rhs!(
            ts, s.gas, s.pg, K, ts.K_X_stages[2], ts.K_V_stages[2], ts.V_stages[2], ts.Y_stages[2], 0.001, true)
        @test isequal(parent(K), saved)
    end

    # A cold cache must reject before advancing its version, including on retry.
    s.scheme.div_weights.version[] = -1
    for _ in 1:2
        @test_throws "requires streamed MUSCL2 with wall_faces" HB.prepare_geometry!(s.scheme, s.pg)
        @test s.scheme.div_weights.version[] == -1
    end
end

@testset "Legacy BC-level and operator-level wall selection" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); mode = :none, project = false)
    for op in (HandbackLegacyBCOperator(), HandbackLegacyOperator())
        bc = MirrorBC(op)
        @test closes_wall_pairs(bc)
        for tag in (3, 4)
            s.pg.geometry.bc_map[tag] = bc
        end
        for shared in ((), (3, 4))
            w = wall_faces(RusanovFlux(), s.gas, s.pg; shared_wall_tags = shared)
            @test w isa WallFaces && w.handback === nothing && all(w.closing[3:4])
        end
    end
    for tag in (3, 4)
        s.pg.geometry.bc_map[tag] = MirrorBC(HandbackBCSuppressesPairs())
    end
    @test wall_faces(RusanovFlux(), s.gas, s.pg) isa RusanovFlux
end

# The launches of the legacy factor pass, with arguments assembled in the caller.
function reference_pairwise_factors!(w, pg, key, dirty, full)
    N = pg.meta.N
    backend = get_backend()
    idx, ranges, V = pg.neighbor.indices, pg.neighbor.ranges, pg.core.volumes
    foreach_particle(HB._wall_zz_body!, backend, N, (w.zz, w.out, w.role, V, idx, ranges))
    foreach_particle(HB._wall_outer_handover_body!, backend, N, (w.r2, w.resid, w.zz, w.role, idx, ranges))
    foreach_particle(HB._wall_handover_body!, backend, N, (w.r2, w.resid, w.out, w.zz, w.role, V, idx, ranges))
    applied = HB._wall_applied!(w, key, N)
    foreach_particle(HB._wall_mu_body!, backend, N, (w.mu, applied, w.r2, w.zz, w.role, idx, ranges, w.cap, dirty, full))
    w.host.passes += 1
    return nothing
end

function pairwise_factor_allocations(w, pg, key, dirty)
    HB._wall_factors!(w, pg, key, dirty, true)
    reference_pairwise_factors!(w, pg, key, dirty, true)
    actual = @allocated HB._wall_factors!(w, pg, key, dirty, true)
    reference = @allocated reference_pairwise_factors!(w, pg, key, dirty, true)
    return actual, reference
end

@testset "Legacy factor pass uses the launch allocation budget" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); mode = :pairwise, project = false, jitter = 0.08)
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    actual, reference = pairwise_factor_allocations(s.w, s.pg, UInt(2), s.ts.work.dirty)
    @test actual <= reference
end

@testset "Float32 correction with a finite deposit" begin
    gas = HandbackGas(Val(9), Space{2,Float32}.(HANDBACK_NODES))
    top = HandbackWall(Space(0f0, 0f0), :mirror_handback; temperature = Float32(inv(2log(1e38))))
    s = handback_channel(gas; top)
    HB.prepare_geometry!(s.scheme, s.pg)
    w = s.w
    n = Space(0f0, 1f0)
    core = (; is_boundary = [false, true], tags = [0, 4], normals = [zero(n), n])
    neighbor = (; ranges = [1:1, 2:1], indices = [2], distances = [n])
    pg = (; core, neighbor, meta = (; N = 2))
    band = HB._BandFaces(w, [1, 0], 1)
    status = zeros(Int, 2)
    HB._handback_emission_body!(2, w, pg, w.handback.B, status, gas, nothing, Val(false), fill(zero(n), 4))
    @test iszero(status[2])
    U = State{9,Float32}(0, 0, 0, 0, 0.5, 0, 0, 0.5, 0)
    muscl = (; dweights = [4n])
    capacity() = HB._handback_capacity_slots!(
        HB.CachedWeights(), 1, 1:1, band, muscl, gas, nothing, pg, [U,U], 1, Val(false))
    a = capacity()
    HB._handback_mu_body!(1, w.mu, [SVector(8f0)], [SVector(8f0)], [SVector(2a)], [SVector(a)],
        UInt8[2,0], [1f0,0f0], neighbor.indices, neighbor.ranges, w.cap, status)
    @test iszero(status[1])
    @test isfinite(w.handback.gamma[1]) && isinf(only(w.mu[1]) * w.handback.gamma[1])
    rhs = [zero(U)]
    HB._handback_emit_body!(1, gas, rhs, band, pg)
    @test only(rhs) ≈ State{9,Float32}(0, 8, 0, 0, 0, 0, 0, 0, 0) atol = 8eps(Float32)

    @testset "Ineligible incoming halves clear the slot" begin
        for half in (-floatmin(Float32) / 128, 0f0)
            w.handback.B[2] = half
            w.handback.gamma[1] = 9f0
            @test iszero(capacity())
            @test iszero(w.handback.gamma[1])
        end
    end

    # The complete Euler path must also accept the cold wall case when its
    # per-component updates are representable.
    cold = HandbackWall(Space(0f0, 0f0), :mirror_handback; temperature = 0.005704948f0)
    c = handback_channel(gas; top = cold, jitter = 0.08f0)
    rng = MersenneTwister(1901)
    N = c.pg.meta.N
    for j in 1:89
        amp = 10f0^(-2f0 + 2f0rand(rng, Float32))
        x = [State{9,Float32}(ntuple(k -> (k > 6 ? amp : 1f0)*rand(rng, Float32)^4, 9)) for p in 1:N]
        j == 89 && (c.pg.rhos[1:N] .= x)
    end
    ts = GeneralRKTimeStepper(gas, c.scheme, MOOD(), RK1_Euler_Tableau(Float32))
    ts(gas, c.pg, 0f0, 1f-5)
    @test all(p -> all(isfinite, c.pg.rhos[p]), handback_interior(c))

    # A finite RHS plus a finite correction can still overflow on addition.
    normal = handback_channel(gas; jitter = 0.08f0)
    handback_init!(normal, handback_pulse)
    handback_step!(normal, 0f0, 0.001f0)
    pg, w, ts = normal.pg, normal.w, normal.ts
    @test any(p -> only(w.mu[p]) > 0.01f0, handback_interior(normal))
    for p in 1:pg.meta.N
        ts.Y_stages[2][p] *= 1f34
        w.resid[p] *= 1f34
    end
    huge = State{9,Float32}(ntuple(_ -> floatmax(Float32), 9))
    fill!(ts.K_E_stages[2], huge)
    @test_throws "nonfinite RHS after emission" HB._wall_closure!(
        w, ts, gas, pg, ts.K_E_stages[2], ts.Y_stages[2], true, 2)

    # Check the final block even when the first block's RHS is finite.
    pg = c.pg
    p = first(p for p in handback_interior(c) if c.w.role[p] == 2)
    k = fill(zero(U), 2N)
    k[N+p] = huge + huge
    @test_throws "explicit stage 2, row $p: nonfinite RHS after emission" HB._check_handback_emission!(
        c.w, pg, get_backend(), UInt(2), k, 2)
end

@testset "Reciprocal hand-back support rejects malformed checkpoint slots" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); jitter = 0.08, rows = 24)
    handback_init!(s, handback_pulse)
    pg = s.pg
    ck = checkpoint_state(pg)
    HB.prepare_geometry!(s.scheme, pg)
    p = first(p for p in handback_interior(s) if s.w.role[p] == 2 &&
              any(k -> s.w.role[pg.neighbor.indices[k]] == 1, pg.neighbor.ranges[p]))
    k = first(k for k in pg.neighbor.ranges[p] if s.w.role[pg.neighbor.indices[k]] == 1)
    for v in (ck.neighbor_indices, ck.neighbor_distances, ck.neighbor_weights)
        insert!(v, k, v[k])
    end
    ck.neighbor_counts[p] += 1
    restore_checkpoint!(pg, ck)
    @test_throws "duplicate interior neighbour" handback_step!(s, 0.0, 0.001)

    # Tied axes used for upwinding must not conceal a malformed raw offset.
    s = handback_channel(s.gas)
    pg = s.pg
    ck = checkpoint_state(pg)
    tied_link(k) = !pg.core.is_boundary[pg.neighbor.indices[k]] && any(iszero, pg.neighbor.distances[k])
    p = first(p for p in handback_interior(s) if any(tied_link, pg.neighbor.ranges[p]))
    k = first(k for k in pg.neighbor.ranges[p] if tied_link(k))
    ck.neighbor_distances[k] = HB._untied(ck.neighbor_distances[k])
    restore_checkpoint!(pg, ck)
    @test_throws "asymmetric interior support" HB.prepare_geometry!(s.scheme, pg)
end

@testset "Direct block RHS requires the whole stage" begin
    v = HANDBACK_NODES[[1,2,3,7,8,9,4,5,6]]
    s = handback_channel(HandbackGas(Val(3), v); chunk = 1, jitter = 0.08, rows = 24)
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    ts, gas, pg = s.ts, s.gas, s.pg
    N, nb = pg.meta.N, s.bs.nb
    K = parent(ts.stages.K_E_stages[2])
    saved = copy(K)
    for (n, b) in ((N, nb - 1), (N - 1, nb))
        @test_throws "full grid and all blocks" HB._launch_flux!(ts, gas, pg, 2, 0.001, true, n, b)
        @test_throws "full grid and all blocks" HB._launch_flux!(
            get_backend(), ts, HB._keq(ts, gas), ts.block_table, pg, 2, 0.001, true, n, b, nothing, nothing)
        @test isequal(K, saved)
    end
    @test_throws "entire stage RHS" HB._launch_flux!(ts, gas, pg, 2, 0.001, true, N, nb, :chunk_predictor)
    @test_throws "partial RHS" HB._launch_flux!(ts, gas, pg, 2, 0.001, false, N, nb)
    @test isequal(K, saved)
end

@testset "Checkpoint restores the volume estimator provenance" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); jitter = 0.08)
    handback_init!(s, handback_pulse)
    pg = s.pg
    mls = checkpoint_state(pg)
    HB.update_volumes!(pg, ShepardVolumes())
    shepard = checkpoint_state(pg)
    HB.update_volumes!(pg, MLSVolumes(2))
    restore_checkpoint!(pg, shepard)
    @test !pg.meta.mls_volumes
    @test_throws "requires MLSVolumes" handback_step!(s, 0.0, 0.001)
    restore_checkpoint!(pg, mls)
    @test pg.meta.mls_volumes
    handback_step!(s, 0.0, 0.001)
    old = Base.structdiff(mls, (mls_volumes = true,))
    restore_checkpoint!(pg, old)
    @test !pg.meta.mls_volumes
    @test_throws "requires MLSVolumes" handback_step!(s, 0.0, 0.001)
end

@testset "Scheme builder checks hand-back independently of projection" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES))
    ctx = Dict{Symbol,Any}(:Grid => s.pg, :Flux => s.w, :D => 2, :M => 9, :Limiter => NoLimiter())
    conf = Dict{Symbol,Any}(:name => :MUSCL, :order => 2, :streamed => true)
    @test HB.build_scheme(conf, ctx) isa MUSCL
    ctx[:Adaptivity] = ParticleAdaptivity(Float64)
    @test_throws "particle adaptivity" HB.build_scheme(conf, ctx)
    delete!(ctx, :Adaptivity)
    @test_throws "streamed MUSCL2" HB.build_scheme(merge(conf, Dict(:order => 3)), ctx)
    @test_throws "streamed MUSCL2" HB.build_scheme(merge(conf, Dict(:streamed => false)), ctx)
    @test_throws "streamed MUSCL2" HB.build_scheme(merge(conf, Dict(:name => :Central)), ctx)
    ctx[:Flux] = RusanovFlux()
    @test_throws "requires streamed MUSCL2 with wall_faces" HB.build_scheme(conf, ctx)
end

@testset "A band can relay through a layer row with no capacity" begin
    # Chain: outer (1) -> band (2) -> empty layer (3) -> receiving layer (4).
    ranges = [1:1, 2:3, 4:5, 6:6]
    indices = [2, 1, 3, 2, 4, 3]
    role = UInt8[3, 1, 2, 2]
    volumes = ones(4)
    out = SVector.([0.0, 0.0, 0.0, 0.25])
    zz, r2, mu = (fill(SVector(0.0), 4) for _ in 1:3)
    residual = SVector.([0.1, 0.05, 0.0, 0.0])
    flags = zeros(Int, 4)
    for p in 1:4
        HB._wall_zz_body!(p, zz, out, role, volumes, indices, ranges)
    end
    for p in 1:4
        HB._wall_outer_handover_body!(p, r2, residual, zz, role, indices, ranges)
    end
    for p in 1:4
        HB._wall_handover_body!(p, r2, residual, out, zz, role, volumes, indices, ranges)
    end
    for p in 1:4
        HB._handback_mu_body!(p, mu, residual, r2, zz, out, role, volumes, indices, ranges, 4.0, flags)
    end
    @test only(zz[2]) == -1.0
    @test all(iszero, flags)
    @test iszero(only(mu[3]))
    @test only(mu[4]) ≈ 0.3
end

@testset "Per-component return at a true two-tag corner" begin
    wall(v, t; kwargs...) = HandbackWall(v, :mirror_handback; temperature = t, kwargs...)
    rest = Space(0.0, 0.0)
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); jitter = 0.08, rows = 12,
        sides = (wall(rest, 0.8), wall(rest, 1.0)), top = wall(rest, 1.2; field = HANDBACK_ILLUMINATED))
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    audit_handback(s; require_corner = true)
end

@testset "Standard KernelAbstractions CPU hand-back" begin
    gas = HandbackGas(Val(9), HANDBACK_NODES)
    ref = handback_channel(gas; field = HANDBACK_ILLUMINATED, jitter = 0.08)
    handback_init!(ref, handback_pulse)
    handback_step!(ref, 0.0, 0.001)
    backend = get_backend()
    set_backend!(KABackend(HB.KA.CPU()))
    try
        s = handback_channel(gas; field = HANDBACK_ILLUMINATED, jitter = 0.08, slot_major = true)
        handback_init!(s, handback_pulse)
        handback_step!(s, 0.0, 0.001)
        for (rhs, expected) in zip(s.ts.K_E_stages, ref.ts.K_E_stages)
            @test maximum(p -> maximum(abs, rhs[p] - expected[p]), handback_interior(s)) < 4e-13
            @test abs(handback_rate(s, rhs)) < 64eps(Float64)
        end
    finally
        set_backend!(backend)
    end
end
