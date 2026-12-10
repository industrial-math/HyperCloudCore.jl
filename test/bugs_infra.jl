@testset "Reservation rounds fractional slots within the byte limit" begin
    pg = make_pg_1d(8; range = 2.4)
    est = memory_estimate(pg)
    n = est.particles + 1
    spp = (est.slots + 0.25) / est.particles
    limit = est.fixed + n * est.per_particle + ceil(Int, n * spp * est.per_slot)
    r = reserve!(pg; limit, slots_per_particle = spp, tolerance = 0)
    @test r.particles == est.particles
    @test r.slots == est.slots + 1
    @test r.bytes == est.bytes + est.per_slot <= limit
    @test memory_estimate(pg; particles = n, slots = ceil(Int, n * spp)).bytes > limit
end

@testset "Reservation retains the byte limit with narrow floating-point tolerances" begin
    pg = make_pg_1d(8; range = 2.4)
    small = reserve!(pg; limit = 100_000, tolerance = Float16(0))
    @test small.bytes <= small.limit

    pg = make_pg_1d(8; range = 2.4)
    est = memory_estimate(pg)
    edge = memory_estimate(pg; particles = 66_000, slots = 66_000 * (est.slots ÷ est.particles)).bytes
    limit = edge - 1
    @test Float32(limit) == edge
    large = reserve!(pg; limit, tolerance = 0.0f0)
    @test large.particles == 65_999 && large.bytes <= limit
end

@testset "Default reservation ratio preserves the occupied slot count" begin
    dx = 1 / 11
    geom = get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true)
    pg = ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.8dx), 1;
                      randomness = (0.45dx,), rng = MersenneTwister(1))
    est = memory_estimate(pg)
    @test est.slots == 50 && slots_per_particle(pg) === 50 / 11
    r = reserve!(pg; limit = est.bytes, tolerance = 0)
    @test r.particles == est.particles && r.slots == est.slots && r.bytes == est.bytes
end

@testset "Upwind builder rejects unsupported :upwind_alg_nd values" begin
    conf(alg) = Dict(:name => :Upwind, :order => 1, :upwind_alg_nd => alg)
    ctx = Dict{Symbol, Any}(:D => 1, :M => 1, :Flux => RusanovFlux())
    @test_throws ":upwind_alg_nd" build_scheme(conf(:Praveen), ctx)
    @test_throws ":upwind_alg_nd" build_scheme(conf(:Praveeen), ctx)
    @test_throws ":upwind_alg_nd" build_scheme(conf("Praveen"), ctx)
    @test build_scheme(conf(:Tiwari), ctx) isa UpwindDivergence
    ctx[:D] = 2
    @test build_scheme(conf(:Praveen), ctx) isa UpwindDivergence
    ctx[:M] = 2
    @test_throws ":upwind_alg_nd" build_scheme(conf(:Tiwari), ctx)
    @test_throws ":upwind_alg_nd" build_scheme(conf(:Praveen), ctx)
    @test build_scheme(conf(:Classic), ctx) isa UpwindDivergence
end

@testset "Kernel IR labels captured bodies in wrapped launches" begin
    scale = 2
    body = @inline (i, dst) -> (dst[i] = scale * i; nothing)
    launches = Any[]
    HyperCloudCore.record_launch!(launches, HyperCloudCore._listed_body!, ([2], body, (zeros(Int, 2),)))
    args = (2, 1, 0, body, (HyperCloudCore.PerBlock(zeros(Int, 4)),))
    HyperCloudCore.record_launch!(launches, HyperCloudCore._pairs_linear_body!, (2, HyperCloudCore._block_pairs_body!, args))
    findings = HyperCloudCore.kernel_ir_findings(launches)
    name = string(nameof(typeof(body)))
    @test [f.label for f in findings] == ["_listed_body!>" * name, "_block_pairs_body!>" * name]
end

@testset "Checkpoint restores saved lists into a reserved grid" begin
    src = make_pg_1d(8; range = 2.4)
    set_positions!(src, [x / 2 for x in src.core.positions], false)
    ck = checkpoint_state(src)
    dst = make_pg_1d(8; range = 2.4)
    limit = memory_estimate(dst).bytes
    r = reserve!(dst; limit, tolerance = 0)
    @test r.slots == sum(ck.neighbor_counts) == 32
    restore_checkpoint!(dst, ck)
    @test isequal(checkpoint_state(dst), ck)
    @test length(dst.neighbor.indices) == r.slots
end

@testset "Reservation includes the block stepper's per-block scratch" begin
    pg = make_pg_1d(8)
    eq = make_advection_1d()
    bs = BlockState(eq, pg)
    sc = MUSCL(Float64, 1, 1, 2, NoLimiter(), RusanovFlux())
    ts = BlockTimeStepper(eq, sc, RK2_SSP_Tableau(Float64))
    est = memory_estimate(pg, ts, bs, sc)
    @test est.fixed == memory_estimate(pg).fixed + sizeof(State{1, Float64})
    r = reserve!(pg, ts, bs, sc; limit = est.bytes, tolerance = 0)
    @test r.bytes == est.bytes
    scratch = parent(ts.u2_ranges)
    @test length(scratch) == 1 && ts.u2_ranges.fixed
    HyperCloudCore._block_step_begin!(ts, eq, pg, bs, 0.0, 0.01)   # (the start of a step sizes the scratch; no full step compiled)
    @test parent(ts.u2_ranges) === scratch && length(scratch) == 1
end
