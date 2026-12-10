function ghost_tag_grid(::Type{T}, ::Val{D}, cutout) where {T, D}
    lo, hi = ntuple(_ -> zero(T), Val(D)), ntuple(_ -> one(T), Val(D))
    box = Cuboid(lo, hi)
    shape = if cutout
        # The cutter shares the upper x plane and crosses the lower y wall.
        body_lo = ntuple(d -> d == 1 ? T(1//2) : -one(T), Val(D))
        body_hi = ntuple(d -> d == 1 ? one(T) : d == 2 ? T(1//2) : T(2), Val(D))
        box - Tagged(Cuboid(body_lo, body_hi), tag -> tag + 2D)
    else
        box
    end
    h = one(T) / 6
    return ParticleGrid(GeometricDomain(shape), ntuple(_ -> h, Val(D)),
                        ExponentialWeightFunction(one(T), T(5//2) * h), 1)
end

@testset "Lattice ghost face tags agree across precisions" begin
    for D in (2, 3), cutout in (false, true)
        @testset "dimension $D, cutout $cutout" begin
            pg64 = ghost_tag_grid(Float64, Val(D), cutout)
            pg32 = ghost_tag_grid(Float32, Val(D), cutout)
            g64, g32 = findall(pg64.core.is_boundary), findall(pg32.core.is_boundary)
            @test length(g64) == length(g32) > 0
            @test all(isapprox(x, y; atol = 2eps(Float32), rtol = 0)
                      for (x, y) in zip(pg64.core.positions[g64], pg32.core.positions[g32]))
            if cutout
                @test any(>(2D), pg64.core.tags[g64])
            end
            @test pg64.core.tags[g64] == pg32.core.tags[g32]
        end
    end
end

@testset "Near-tied pieces keep their face and motion" begin
    for T in (Float32, Float64)
        z, o = zero(T), one(T)
        box = Cuboid((z, z), (o, o))
        wall = HalfSpace((z, T(3//8) - eps(T)), (z, o))
        moving = Tagged(Moving(wall, translating((z, o))), 5)
        x, t = Space{2, T}(T(5//4), T(3//4)), T(1//8)
        for (shape, tag, n, p, v) in (
            (intersect(box, moving), 2, Space{2, T}(o, z), Space{2, T}(o, x[2]), Space{2, T}(z, z)),
            (intersect(moving, box), 5, Space{2, T}(z, o), Space{2, T}(x[1], o / 2 - eps(T)), Space{2, T}(z, o)),
        )
            geom = GeometricDomain(shape; volume = o)
            @test boundary_tag(at_time(shape, t), x) == tag
            @test boundary_normal(at_time(shape, t), x) == n
            ng, d = HyperCloudCore._ghost_geometry(geom, x, t)
            @test ng == n
            @test x - d * ng ≈ p
            @test wall_velocity(shape, x, t) == v
        end
    end
end

@testset "Piece ties are measured from the extremum" begin
    for T in (Float32, Float64)
        z, o = zero(T), one(T)
        # Adjacent distances tie, but the first and last are too far apart.
        walls = ntuple(i -> Tagged(HalfSpace((6(i - 1) * eps(T), z), (o, z)), i), 3)
        x = Space{2, T}(o, z)
        u, s = union(walls...), intersect(reverse(walls)...)
        @test signed_distance(u, x) == o - 12eps(T)
        @test signed_distance(s, x) == o
        @test boundary_tag(u, x) == boundary_tag(s, x) == 2

        # A long tangential axis should not enlarge the tolerance of the two crossed faces.
        box = Cuboid((z, z, z), (o, o, T(2_000_000)))
        @test boundary_tag(box, Space{3, T}(T(5//4), T(3//2), T(1_000_000))) == 4
    end
end
