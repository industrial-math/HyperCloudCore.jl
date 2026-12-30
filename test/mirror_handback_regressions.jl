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
    HB._handback_emission_body!(2, w, pg, w.handback.B, status, gas, nothing, Val(false), fill(zero(n), 4), [false])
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
    q = pg.neighbor.indices[k]
    r = only(l for l in pg.neighbor.ranges[q] if pg.neighbor.indices[l] == p)

    # A degenerate reciprocal pair gives both directions the same tie-break.
    zero_offsets = copy(ck.neighbor_distances)
    zero_offsets[k] = zero_offsets[r] = Space(0.0, -0.0)
    restore_checkpoint!(pg, merge(ck, (neighbor_distances = zero_offsets,)))
    for _ in 1:2
        @test_throws "must be finite and nonzero" handback_step!(s, 0.0, 0.001)
    end
    restore_checkpoint!(pg, ck)
    HB.prepare_geometry!(s.scheme, pg)
    # Use the valid cached fits to isolate the support check from the MLS fit.
    pg.neighbor.distances[k] = Space(Inf, 0.0)
    pg.neighbor.distances[r] = -pg.neighbor.distances[k]
    @test_throws "must be finite and nonzero" HB._prepare_handback_weights!(s.w.handback, s.w, pg, s.scheme.dweights)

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
    @test !iszero(pg.neighbor.distances[k])
    @test HB.prepare_geometry!(s.scheme, pg) === nothing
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

function launch_handback_block!(s, backend = get_backend())
    ts, gas, pg = s.ts, s.gas, s.pg
    return HB._launch_flux!(backend, ts, HB._keq(ts, gas), ts.block_table, pg,
                            2, 0.001, true, pg.meta.N, s.bs.nb, nothing, nothing)
end

@testset "Backend block launch checks wall state before RHS writes" begin
    gas = HandbackGas(Val(3), HANDBACK_NODES)
    s = handback_channel(gas; jitter = 0.08, rows = 24, chunk = 2)
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    K = parent(s.ts.stages.K_E_stages[2])
    saved = copy(K)
    ck = checkpoint_state(s.pg, s.bs)
    bc = s.pg.geometry.bc_map[4]
    s.pg.geometry.bc_map[4] = MirrorBC(HandbackWall(Space(0.01, 0.0), :mirror_handback))
    @test_throws "boundary conditions changed" launch_handback_block!(s)
    @test isequal(K, saved)
    s.pg.geometry.bc_map[4] = bc
    restore_checkpoint!(s.pg, s.bs, ck)
    @test_throws "requires prepared wall geometry" launch_handback_block!(s)
    @test isequal(K, saved)
    @test HB._launch_flux!(s.ts, gas, s.pg, 2, 0.001, true, s.pg.meta.N, s.bs.nb) === nothing
    saved = copy(K)
    HB.update_volumes!(s.pg, ShepardVolumes())
    restore_checkpoint!(s.pg, s.bs, checkpoint_state(s.pg, s.bs))
    @test_throws "requires MLSVolumes" launch_handback_block!(s)
    @test isequal(K, saved)

    legacy = handback_channel(gas; mode = :pairwise, project = false, chunk = 2)
    handback_init!(legacy, handback_pulse)
    handback_step!(legacy, 0.0, 0.001)
    K = parent(legacy.ts.stages.K_E_stages[2])
    saved = copy(K)
    select_handback!(legacy.pg)
    @test_throws "wall mode on tag" launch_handback_block!(legacy)
    @test isequal(K, saved)
end

# Run the ordinary CPU kernels, then fault only the last block of one layer
# row in the emission launch. All setup, capacity and factor checks stay live.
struct HandbackEmissionFault{B <: ExecutionBackend} <: ExecutionBackend
    backend::B
    row::Int
end
HB.foreach_particle(body::F, b::HandbackEmissionFault, N::Int, args::Tuple) where {F} =
    HB.foreach_particle(body, b.backend, N, args)
function HB.foreach_block(body::typeof(HB._handback_emit_body!), b::HandbackEmissionFault,
                          N::Int, blocks::UnitRange{Int}, args::Tuple; kwargs...)
    HB.foreach_block(body, b.backend, N, blocks, args; kwargs...)
    K = args[2].a
    k = (last(blocks) - 1) * N + b.row
    K[k] *= NaN
    return nothing
end

@testset "Block launcher diagnoses a nonfinite last-block emission" begin
    s = handback_channel(HandbackGas(Val(3), HANDBACK_NODES); jitter = 0.08, chunk = 2)
    handback_init!(s, handback_pulse)
    handback_step!(s, 0.0, 0.001)
    p = first(p for p in handback_interior(s) if s.w.role[p] == 2)
    backend = HandbackEmissionFault(get_backend(), p)
    for _ in 1:2
        @test_throws "explicit stage 2, row $p: nonfinite RHS after emission" launch_handback_block!(s, backend)
        @test all(isfinite, s.ts.stages.K_E_stages[2][p])
    end
    launch_handback_block!(s)
    @test abs(handback_rate(s, s.ts.stages.K_E_stages[2])) < 64eps(Float64)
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
    live = checkpoint_state(pg)
    version = pg.meta.geometry_version
    @test live.volumes != shepard.volumes
    @test_throws "mls_volumes must be a Bool" restore_checkpoint!(pg, merge(shepard, (mls_volumes = nothing,)))
    @test pg.meta.geometry_version == version
    @test isequal(checkpoint_state(pg), live)
    handback_step!(s, 0.001, 0.001)
    @test all(K -> abs(handback_rate(s, K)) < 64eps(Float64), s.ts.K_E_stages)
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
    upwind = Dict(:name => :Upwind, :order => 1, :upwind_alg_nd => :Classic)
    @test_throws "requires streamed MUSCL2 with wall_faces" HB.build_scheme(upwind, ctx)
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

# Sum the directed fluxes from retained mirror states, reconstructing each
# endpoint according to its own order. Read reciprocal slots directly.
function audit_handback_slots(s, interior)
    pg, w = s.pg, s.w
    stage = handback_stages(s)
    Y = stage.Y_stages[2]
    @assert Y !== stage.rho_cand  # the input of the last flux pass must still be live
    dw, grads = s.scheme.dweights, s.scheme.gradients
    nb, V = pg.neighbor, pg.core.volumes
    orders = pg.core.particle_orders
    aligned = w.inner isa AlignedRusanovFlux
    states = [SVector{9}(handback_data(s, Y, p)) for p in 1:pg.meta.N]
    raw = center = plain = reverse_bias = ghost_bias = 0.0
    massflux(f, g, d, positive) = sum(v[d] * ((v[d] > 0) == positive ? f[l] : g[l])
                                      for (l, v) in enumerate(s.gas.nodes))
    for p in interior, k in nb.ranges[p]
        j, c, x = nb.indices[k], dw[k], nb.distances[k]
        f, g = states[p], states[j]
        basis = HB.build_basis(Val(1), x / 2)
        orders[p] == 2 && (f += sum(grads[p] .* basis))
        orders[j] == 2 && (g -= sum(grads[j] .* basis))
        by_weight = aligned && (orders[p] == 1 || orders[j] == 1)
        boundary = pg.core.is_boundary[j]
        plain_edge = by_weight && !boundary && iszero(w.role[p]) && !iszero(w.role[j])
        reverse = plain_edge ? only(l for l in nb.ranges[j] if nb.indices[l] == p) : 0
        for d in 1:2
            geometric = (iszero(x[d]) ? x[findfirst(!iszero, x)] : x[d]) > 0
            flux = massflux(f, g, d, by_weight ? c[d] > 0 : geometric)
            weight = 2V[p] * c[d]
            amount = weight * flux
            raw += amount
            center += weight * massflux(states[p], states[p], d, geometric)
            if boundary
                ghost_bias += weight * (massflux(f, g, d, geometric) - flux)
            elseif iszero(w.role[p]) && iszero(w.role[j])
                plain += amount
            elseif plain_edge
                reverse_bias += weight * (massflux(g, f, d, dw[reverse][d] > 0) - flux)
            end
        end
    end
    return (; raw, center, plain, reverse_bias, ghost_bias)
end

function check_handback_ledger(s)
    handback_init!(s, handback_pulse)
    mass0 = handback_rate(s, handback_state(s))
    pg, w = s.pg, s.w
    interior = handback_interior(s)
    stage = handback_stages(s)
    tol = 64eps(Float64) * mass0
    rates = Float64[]
    expected_orders = [handback_dropped(s.gas.order_drop, pg.core.is_boundary[p], p) ? 1 : 2 for p in 1:pg.meta.N]
    for i in 1:24
        handback_step!(s, (i - 1) * 0.001, 0.001)
        @test view(pg.core.particle_orders, 1:pg.meta.N) == expected_orders
        for rhs in stage.K_E_stages
            rate = handback_rate(s, rhs)
            push!(rates, rate)
            @test abs(rate) <= tol
        end
    end
    drift = handback_rate(s, handback_state(s)) - mass0
    @test abs(drift) <= tol
    ledger = sum(only(w.resid[p]) for p in interior if !iszero(w.role[p]))
    returned = sum(2pg.core.volumes[p] * only(w.mu[p]) * only(w.out[p]) for p in interior if w.role[p] == 2)
    @test abs(ledger) > 1e-7
    @test returned ≈ ledger atol = tol rtol = 0

    # Chunked blocks don't retain the full-order gradients for earlier chunks.
    # Their full-order RHS and ledger are compared against the audited standard run.
    if s.bs === nothing || s.gas.order_drop === HB_DROP_ALL
        a = audit_handback_slots(s, interior)
        @test abs(a.center) <= tol
        @test abs(a.plain) <= tol
        @test a.raw ≈ ledger atol = tol rtol = 0
        actual_return = last(rates) + a.raw - a.center
        @test actual_return ≈ returned atol = tol rtol = 0
        if s.gas.order_drop === HB_DROP_ALL && w.inner isa AlignedRusanovFlux
            @test abs(a.reverse_bias) > 1e-8
            @test abs(a.ghost_bias) > 1e-8
        end
        get(ENV, "T205_AUDIT", "") == "true" && println(a)
    end
    get(ENV, "T205_AUDIT", "") == "true" && println((; N = pg.meta.N, mass0, ledger, returned, rate = maximum(abs, rates), drift))
    rhs = [stack(handback_data(s, k, p) for p in interior) for k in stage.K_E_stages]
    return (; rhs, ledger, returned)
end

@testset "AlignedRusanov directed mass ledger" begin
    saved_backend = get_backend()
    try
        for cloud in (:channel, :cavity), reduced_order in (false, true)
            function fixture(width, backend; flux = AlignedRusanovFlux())
                gas = HandbackGas(width, HANDBACK_NODES; order_drop = reduced_order ? HB_DROP_ALL : HB_KEEP_ORDER)
                # The reduced-order audit needs Y₂ after RK2's final combination.
                # Keep its buffer separate from the final state while still chunking the flux.
                options = (; flux, jitter = 0.2 / 24, seed = 1, chunk = 2, low_storage = !reduced_order,
                           limiter = BarthJespersenLimiter(), slot_major = backend isa KABackend)
                return cloud === :channel ?
                    handback_channel(gas; options..., cols = 16, rows = 64, field = HANDBACK_ILLUMINATED) :
                    handback_cavity(gas, (32, 32); options...)
            end
            @testset "$cloud, reduced order = $reduced_order" begin
                set_backend!(PolyesterBackend())
                standard = fixture(Val(9), get_backend())
                @test standard.w.inner isa AlignedRusanovFlux
                reference = check_handback_ledger(standard)
                if !reduced_order
                    control = fixture(Val(9), get_backend(); flux = RusanovFlux())
                    check_jittered_handback(control)
                    for (k, expected) in zip(handback_stages(control).K_E_stages, reference.rhs)
                        @test stack(handback_data(control, k, p) for p in handback_interior(control)) ≈ expected atol = 4e-13 rtol = 0
                    end
                end
                for (backend, width) in ((PolyesterBackend(), Val(3)), (KABackend(HB.KA.CPU()), Val(9)),
                                         (KABackend(HB.KA.CPU()), Val(3)))
                    set_backend!(backend)
                    @testset "$(typeof(backend)), width $(typeof(width))" begin
                        sim = fixture(width, backend)
                        if sim.bs !== nothing
                            @test HB._launch_width(sim.ts, sim.bs.nb) == 2 < sim.bs.nb
                        end
                        result = check_handback_ledger(sim)
                        @test result.ledger ≈ reference.ledger atol = 64eps() rtol = 0
                        @test result.returned ≈ reference.returned atol = 64eps() rtol = 0
                        for (rhs, expected) in zip(result.rhs, reference.rhs)
                            @test maximum(abs, rhs - expected) < 4e-13
                        end
                    end
                end
            end
        end
    finally
        set_backend!(saved_backend)
    end
end

@testset "Mirror hand-back with mixed reconstruction orders" begin
    saved_backend = get_backend()
    try
        for flux in (RusanovFlux(), AlignedRusanovFlux()), order_drop in (HB_DROP_MIXED, HB_DROP_GHOSTS)
            @testset "$(typeof(flux)), $order_drop" begin
                options = (; flux, cols = 16, rows = 64, jitter = 0.2 / 24, seed = 1,
                           field = HANDBACK_ILLUMINATED, limiter = BarthJespersenLimiter(), chunk = 2)
                set_backend!(PolyesterBackend())
                standard = handback_channel(HandbackGas(Val(9), HANDBACK_NODES; order_drop); options...)
                reference = check_handback_ledger(standard)
                orders = standard.pg.core.particle_orders
                @test all(==(1), orders[p] for p in 1:standard.pg.meta.N if standard.pg.core.is_boundary[p])
                interior = handback_interior(standard)
                @test all(p -> orders[p] == (order_drop === HB_DROP_MIXED && p % 3 == 0 ? 1 : 2), interior)

                for backend in (PolyesterBackend(), KABackend(HB.KA.CPU()))
                    set_backend!(backend)
                    @testset "$(typeof(backend)), chunked" begin
                        sim = handback_channel(HandbackGas(Val(3), HANDBACK_NODES; order_drop);
                                               options..., slot_major = backend isa KABackend)
                        @test HB._launch_width(sim.ts, sim.bs.nb) == 2 < sim.bs.nb
                        result = check_handback_ledger(sim)
                        for (rhs, expected) in zip(result.rhs, reference.rhs)
                            @test maximum(abs, rhs - expected) < 4e-13
                        end
                    end
                end
            end
        end
    finally
        set_backend!(saved_backend)
    end
end
