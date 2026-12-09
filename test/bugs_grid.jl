# Regression tests of the bug hunt of 2026-12-09 in the grid, the neighbour search, the volumes and the boundary
# conditions (one testset per bug)

@testset "Bug hunt 2026-12-09: grid" begin
    @testset "_collect_near! beyond the canvas" begin
        # A query point more than `r` beyond the canvas of a non-periodic axis found nothing, although the cell list
        # keeps the particles out there in the edge bin
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0))
        pg   = ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        pos  = pg.core.positions
        pos[1] = SVector(3.0, 0.5); pos[2] = SVector(3.05, 0.5); pos[3] = SVector(-2.0, -2.0)
        pg.neighbor(pg)
        idx, dvec = Int[], SVector{2, Float64}[]
        n = HyperCloudCore._collect_near!(pg, pos[1], 0.25^2, idx, dvec)
        @test sort(idx[1:n]) == [1, 2]
        n = HyperCloudCore._collect_near!(pg, SVector(-2.1, -2.0), 0.25^2, idx, dvec)
        @test idx[1:n] == [3]
    end

    @testset "pairs at the cutoff on a lattice" begin
        # With R a multiple of the spacing, the pairs at distance R were listed or not by the rounding of the positions:
        # a uniform periodic lattice had particles with 3 and with 4 neighbours (1-D, R = 2Δx), and Shepard volumes off
        # Δx^D by up to 10 %
        for T in (Float64, Float32), (D, k, full) in ((1, 2, 4), (2, 3, 28))
            dx   = T(1) / 20
            geom = get_rectangular_domain(T, ntuple(_ -> T(0), D), ntuple(_ -> T(1), D); is_periodic = true)
            pg   = ParticleGrid(geom, ntuple(_ -> dx, D), ExponentialWeightFunction(one(T), T(k) * dx), 1)
            @test all(i -> length(pg.neighbor.ranges[i]) == full, 1:pg.meta.N)
            @test maximum(i -> abs(pg.core.volumes[i] / dx^D - 1), 1:pg.meta.N) < 100 * eps(T)
        end
    end
end
