include("sweep_transfer_helpers.jl")
const _SweepCore = HyperCloudCore

@testset "Device sweep queries and lazy block transfers" begin
    saved_backend = get_backend()
    set_backend!(_SweepCore.KA.CPU())
    try
        h = 1 / 32
        eq = DiscreteTransport(Val(1), [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
        host = _sweep_disc(32, Float64, 1)
        dev = _SweepCore.device_grid(_SweepVector, host)
        bs_host, bs_dev = BlockState(eq, host), BlockState(eq, dev; storage = _SweepVector)
        for (pg, bs) in ((host, bs_host), (dev, bs_dev))
            set_block_states!((x, b) -> State{1, Float64}(b + x[1] / 10 + x[2] / 20), bs, pg)
        end
        volume_only = false
        inserted = removed = 0
        for k in 1:8
            t = k * h / 16
            N = host.meta.N
            prior_ghosts = host.meta.N_ghost
            prior_volumes = host.core.volumes[1:N]
            for pg in (host, dev)
                _sweep_place!(pg, t)
            end
            expected = _SweepCore._with_block_vectors(bs_host, host) do blocks
                sweep_boundaries!(host, t, 1; states = blocks)
            end
            _sweep_reset_bytes!()
            actual = _SweepCore._with_block_vectors(bs_dev, dev) do blocks
                sweep_boundaries!(dev, t, 1; states = blocks)
            end
            moved_bytes = _sweep_bytes()
            @test (actual.inserted, actual.removed) == (expected.inserted, expected.removed)
            @test (dev.meta.N, dev.meta.N_ghost, dev.meta.sweep_time) == (host.meta.N, host.meta.N_ghost, t)
            @test actual.mass_residual ≈ expected.mass_residual atol = 2e-14 rtol = 0
            active = 1:host.meta.N
            for field in (:positions, :tags, :is_boundary, :normals, :wall_distances, :wall_curvatures)
                @test getproperty(dev.core, field)[active] == getproperty(host.core, field)[active]
            end
            @test dev.core.volumes[active] ≈ host.core.volumes[active] atol = 64eps(Float64) * h^2 rtol = 0
            @test dev.rhos[active] == host.rhos[active]
            @test parent(bs_dev.data)[1:(bs_dev.nb * length(active))] == parent(bs_host.data)[1:(bs_host.nb * length(active))]
            if expected.inserted + expected.removed == 0 && prior_ghosts == host.meta.N_ghost
                volume_only |= prior_volumes != host.core.volumes[active]
                # Uploads plus downloads, far below a download of the live neighbour slots.
                @test sum(moved_bytes) < 4 * N * sizeof(Int)
            else
                @test moved_bytes.download >= N * bs_dev.nb * sizeof(eltype(bs_dev.data))
                @test moved_bytes.upload >= dev.meta.N * bs_dev.nb * sizeof(eltype(bs_dev.data))
            end
            inserted += actual.inserted
            removed += actual.removed
        end
        @test volume_only && inserted > 0 && removed > 0

        # A debit this particle cannot afford, on a sweep that otherwise has no event.
        pg = _sweep_place!(_sweep_disc(32, Float64, 1), h / 16)
        trial = deepcopy(pg)
        sweep_boundaries!(trial, h / 16, 1)
        donor = findfirst(i -> trial.core.volumes[i] < pg.core.volumes[i], 1:pg.meta.N)
        @test donor !== nothing
        pg.core.volumes[donor] = (pg.core.volumes[donor] - trial.core.volumes[donor]) / 2
        device = _SweepCore.device_grid(_SweepVector, pg)
        expected = sweep_boundaries!(pg, h / 16, 1)
        actual = sweep_boundaries!(device, h / 16, 1)
        @test actual.removed == expected.removed > 0
        @test actual.inserted == expected.inserted
        @test device.core.positions[1:device.meta.N] == pg.core.positions[1:pg.meta.N]
        @test device.core.volumes[1:device.meta.N] ≈ pg.core.volumes[1:pg.meta.N] atol = 64eps(Float64) * h^2 rtol = 0

        # A static wall's ghost band can change while the interior set stays put.
        wall_box = Cuboid((0.0, 0.0), (1.0, 1.0))
        near_wall = Moving(Tagged(Ball((0.22, 0.52), 0.13), 5), translating((0.0, 0.0)))
        pg = ParticleGrid(GeometricDomain(wall_box - near_wall), (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
        ghost = findfirst(p -> pg.core.is_boundary[p] && pg.core.positions[p] ≈ Space{2, Float64}(-h, 0.5), 1:pg.meta.N)
        @test ghost !== nothing
        pg.core.positions[ghost] -= Space{2, Float64}(10h, 0.0)
        _sweep_place!(pg, h / 16)
        device = _SweepCore.device_grid(_SweepVector, pg)
        initial_ghosts = pg.meta.N_ghost
        expected = sweep_boundaries!(pg, h / 16, 1)
        actual = sweep_boundaries!(device, h / 16, 1)
        @test pg.meta.N_ghost > initial_ghosts
        @test actual.inserted == expected.inserted == actual.removed == expected.removed == 0
        @test device.meta.N_ghost == pg.meta.N_ghost
        @test device.core.positions[1:device.meta.N] == pg.core.positions[1:pg.meta.N]
        @test device.core.tags[1:device.meta.N] == pg.core.tags[1:pg.meta.N]

        # A changed lattice point's support reaches the other end of the periodic cell.
        T = Float32
        piece = Moving(Tagged(Cuboid((T(0.031),), (T(0.30),)), 3), translating((one(T),)))
        geom = GeometricDomain(Cuboid((zero(T),), (one(T),); open = true) - piece;
                               mins = (0,), maxs = (1,), is_periodic = true)
        pg = ParticleGrid(geom, (T(0.05),), ExponentialWeightFunction(one(T), T(0.125)), 1)
        device = _SweepCore.device_grid(_SweepVector, pg)
        for grid in (pg, device)
            _sweep_place!(grid, T(0.01))
        end
        i = findfirst(x -> x[1] ≈ T(0.95), pg.core.positions[1:pg.meta.N])
        old_volume = pg.core.volumes[i]
        expected = sweep_boundaries!(pg, T(0.01), 1)
        _sweep_reset_bytes!()
        actual = sweep_boundaries!(device, T(0.01), 1)
        @test actual.inserted == expected.inserted == actual.removed == expected.removed == 0
        @test _sweep_bytes().download < 4 * pg.meta.N * sizeof(T)
        @test device.core.volumes[i] > old_volume
        @test device.core.volumes[1:device.meta.N] ≈ pg.core.volumes[1:pg.meta.N] atol = 1e-8 rtol = 0
    finally
        set_backend!(saved_backend)
    end
end
