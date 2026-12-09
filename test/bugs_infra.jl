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
    ts(eq, pg, bs, 0.0, 0.01)
    @test parent(ts.u2_ranges) === scratch && length(scratch) == 1
end
