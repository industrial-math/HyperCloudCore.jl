include("sweep_transfer_helpers.jl")
const _SweepCore = HyperCloudCore

struct _SweepUniformWeight{T} <: MLSWeightFunction
    range::Float32
end
_SweepCore.get_cutoff(w::_SweepUniformWeight) = w.range
(::_SweepUniformWeight{T})(::Real) where {T} = one(T)
_SweepCore.Adapt.adapt_structure(::_SweepCore.KernelView, w::_SweepUniformWeight{Float32}) =
    _SweepUniformWeight{Float64}(w.range)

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

        @testset "Positive remainder below the depletion threshold" begin
            pg = _sweep_place!(_sweep_disc(32, Float64, 1), h / 16)
            debit = -trial.shared.float_buffer[donor]
            old_volume = nextfloat(debit)
            @test 0 < old_volume - debit < 1e-12 * old_volume
            x = pg.core.positions[donor]
            pg.core.volumes[donor] = old_volume
            device = _SweepCore.device_grid(_SweepVector, pg)
            expected = sweep_boundaries!(pg, h / 16, 1)
            _sweep_reset_bytes!()
            actual = sweep_boundaries!(device, h / 16, 1)
            @test actual.inserted == expected.inserted == 0
            @test actual.removed == expected.removed == 1
            @test _sweep_bytes().download > 4 * pg.meta.N * sizeof(Int)
            @test x ∉ device.core.positions[1:device.meta.N]
            @test isequal(device.core.volumes[1:device.meta.N], pg.core.volumes[1:pg.meta.N])
        end

        @testset "Float64 weights on a Float32 grid" begin
            geom = _sweep_disc(32, Float32, 1).geometry
            dx = Float32(h)
            t = dx / 16
            for (xy, volume, remainder, weight) in (
                ((0.5625, 0.40625), 2.491946f-5, nothing, ExponentialWeightFunction(1.0, 2.5 / 32)),
                ((0.65625, 0.5625), 2.1432212f-5, eps(2.1432212f-5), ExponentialWeightFunction(1.0, 2.5f0 / 32)),
            )
                pg = ParticleGrid(geom, (dx, dx), weight, 1)
                x = Space{2, Float32}(xy)
                i = findfirst(==(x), pg.core.positions[1:pg.meta.N])
                pg.core.volumes[i] = volume
                _sweep_place!(pg, t)
                device = _SweepCore.device_grid(_SweepVector, pg)
                N = pg.meta.N
                expected = sweep_boundaries!(pg, t, 1)
                _sweep_reset_bytes!()
                actual = sweep_boundaries!(device, t, 1)
                @test _sweep_bytes().download > 4 * N * sizeof(Int)
                @test actual.inserted == expected.inserted == 0
                @test actual.removed == expected.removed == Int(remainder === nothing)
                @test device.meta.N == pg.meta.N == N - expected.removed
                @test device.meta.N_ghost == pg.meta.N_ghost
                for field in (:positions, :tags, :is_boundary, :volumes)
                    @test isequal(getproperty(device.core, field)[1:device.meta.N],
                                  getproperty(pg.core, field)[1:pg.meta.N])
                end
                i = findfirst(==(x), device.core.positions[1:device.meta.N])
                @test (i === nothing ? nothing : device.core.volumes[i]) === remainder
            end
        end

        @testset "Kernel weight adaptation widens the result" begin
            geom = _sweep_disc(32, Float32, 1).geometry
            dx = Float32(h)
            t = dx / 16
            pg = ParticleGrid(geom, (dx, dx), _SweepUniformWeight{Float32}(2.5f0 * dx), 1)
            N = pg.meta.N
            x = Space{2, Float32}(0.5625, 0.40625)
            donor = findfirst(==(x), pg.core.positions[1:N])
            # The host debit empties this donor. After adaptation, wider
            # arithmetic would leave one Float32 ulp of its original volume.
            pg.core.volumes[donor] = 1.3964105f-5
            _sweep_place!(pg, t)
            device = _SweepCore.device_grid(_SweepVector, pg)
            expected = sweep_boundaries!(pg, t, 1; samples_per_dx = 8)
            _sweep_reset_bytes!()
            actual = sweep_boundaries!(device, t, 1; samples_per_dx = 8)
            @test _sweep_bytes().download > 4 * N * sizeof(Int)
            @test actual.inserted == expected.inserted == 0
            @test actual.removed == expected.removed == 1
            @test device.meta.N == pg.meta.N == N - 1
            @test device.meta.N_ghost == pg.meta.N_ghost
            @test x ∉ device.core.positions[1:device.meta.N]
            for field in (:positions, :tags, :is_boundary, :volumes)
                @test isequal(getproperty(device.core, field)[1:device.meta.N],
                              getproperty(pg.core, field)[1:pg.meta.N])
            end
        end

        @testset "Tight reservation takes the host sweep" begin
            t = h / 16
            pg = _sweep_place!(_sweep_disc(32, Float64, 1), t)
            device = _SweepCore.device_grid(_SweepVector, pg)
            N = pg.meta.N
            limit = memory_estimate(device; particles = N).bytes
            @test reserve!(device; limit, tolerance = 0).bytes == limit
            expected = sweep_boundaries!(pg, t, 1; samples_per_dx = 32)
            _sweep_reset_bytes!()
            actual = sweep_boundaries!(device, t, 1; samples_per_dx = 32)
            @test actual.inserted == expected.inserted == actual.removed == expected.removed == 0
            @test _sweep_bytes().download > 4 * N * sizeof(Int)
            @test _sweep_bytes().upload == N * (sizeof(eltype(pg.rhos)) + sizeof(eltype(pg.core.volumes)))
            @test isequal(device.core.volumes[1:N], pg.core.volumes[1:N])
        end

        @testset "Insertion gap tie and next float" begin
            for T in (Float32, Float64), beyond_gap in (false, true)
                pg = _sweep_disc(32, T, 1)
                x = Space{2, T}(0.25, 0.5)
                i = findfirst(==(x), pg.core.positions[1:pg.meta.N])
                tie = T(0.265625)
                pg.core.positions[i] = Space{2, T}(beyond_gap ? nextfloat(tie) : tie, x[2])
                t = T(h / 16)
                _sweep_place!(pg, t)
                device = _SweepCore.device_grid(_SweepVector, pg)
                N = pg.meta.N
                expected = sweep_boundaries!(pg, t, 1)
                _sweep_reset_bytes!()
                actual = sweep_boundaries!(device, t, 1)
                bytes = _sweep_bytes()
                @test actual.inserted == expected.inserted == Int(beyond_gap)
                @test actual.removed == expected.removed == 0
                @test (bytes.download > 4 * N * sizeof(Int)) == beyond_gap
                @test (x in device.core.positions[1:device.meta.N]) == beyond_gap
            end
        end

        @testset "Covered position in the upper bin" begin
            pg = _sweep_disc(32, Float64, 1)
            geom = pg.geometry
            t = 0.0
            posed = map(piece -> at_time(piece, t), geom.pieces)
            shape = at_time(geom.shape, t)
            x = Space{2, Float64}(0.47, 0.52)
            lo = x - pg.bins.coarse_size
            boxes = ((lo, x),)
            # At rest a box with this upper corner needs no events until
            # an interior particle is placed at the corner, inside the piece.
            device = _SweepCore.device_grid(_SweepVector, pg)
            @test _SweepCore._try_device_sweep!(device, geom, shape, posed, boxes, t, t, h / 4, h / 2, 2)
            i = findfirst(==(Space{2, Float64}(0.75, 0.5)), pg.core.positions[1:pg.meta.N])
            pg.core.positions[i] = x
            pg.neighbor(pg)
            device = _SweepCore.device_grid(_SweepVector, pg)
            @test !_SweepCore._try_device_sweep!(device, geom, shape, posed, boxes, t, t, h / 4, h / 2, 2)
        end

        @testset "Exact cutoff queries in one bin" begin
            # Binary coordinates give exact squared-distance ties. The query
            # outside the ghost cutoff also has a closer ghost, which cannot
            # serve as its interior donor.
            point(x) = Space{1, Float64}(x)
            grid = (point(0), point(1), (1,), SVector(false), point(0), point(0))
            r = 0.25
            cutoff = (r, r^2)
            X = _SweepVector(point.([r, 0.75]))
            isb = _SweepVector([false, true])
            cells = (_SweepVector([1, 3]), _SweepVector([1, 2]))
            flags = _SweepVector(fill(false, 2))
            queries = _SweepVector([(point(0), true), (point(nextfloat(0.5)), true)])
            backend = get_backend()
            _SweepCore.foreach_particle(_SweepCore._sweep_lattice_event!, backend, 2,
                                        (flags, queries, X, isb, cells, grid, (r / 4, (r / 4)^2), cutoff))
            @test Array(flags) == [true, false]

            # A donor at R contributes to both the normalization and the volume
            # update. The next float beyond R contributes to neither.
            X = _SweepVector(point.([0, r, nextfloat(r)]))
            isb = _SweepVector(fill(false, 3))
            cells = (_SweepVector([1, 4]), _SweepVector([1, 2, 3]))
            lattice = _SweepVector([(point(0), true)])
            scale = _SweepVector([0.0])
            w = ExponentialWeightFunction(1.0, r)
            ω = 1 / 16
            S = w(0.0) + w(r^2)
            _SweepCore.foreach_particle(_SweepCore._sweep_point_scale!, backend, 1,
                                        (scale, lattice, X, isb, cells, grid, r, r^2, w))
            @test only(Array(scale)) === S
            δV, V = _SweepVector(zeros(3)), _SweepVector(ones(3))
            flags = _SweepVector([false])
            map = (_SweepVector([1]), _SweepVector([1, 2]), _SweepVector([1]))
            _SweepCore.foreach_particle(_SweepCore._sweep_bin_delta!, backend, 1,
                                        (flags, δV, V, X, isb, cells, map, lattice, scale, grid[5], grid[6], r^2, ω, w))
            @test !any(flags)
            @test isequal(Array(δV), [ω * w(0.0) / S, ω * w(r^2) / S, 0.0])
        end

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
