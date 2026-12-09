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
