# The initial cloud next to moving pieces and free bodies is the cloud the sweep leaves: a sweep at zero velocity
# changes nothing (no insertion, no removal, no warning, bitwise). Before, a jittered cloud left lattice points next
# to a piece empty that the first sweep of a body at rest filled, and `MLSVolumes(2)` gave particles behind the
# piece's ghost shell no volume, which the sweep dropped as "covered" (and warned at a body speed of 1e-21).

function _ic_piece(kind::Symbol, ::Type{T}, mode::Symbol) where {T}
    wrap(s, D) = mode === :free ? free_body(s; density = 3.0, samples = 10_000) :
                 mode === :moving ? Moving(s, translating(ntuple(_ -> zero(T), D))) : s
    kind === :disc && return wrap(Tagged(Ball{2, T}((0.5, 0.5), 0.15), 5), 2)
    if kind === :L
        return wrap(Tagged(union(Cuboid{2, T}((0.4, 0.35), (0.6, 0.45)), Cuboid{2, T}((0.5, 0.45), (0.6, 0.65))), 5), 2)
    end
    kind === :bar && return wrap(Tagged(Translated(Rotated(Cuboid{2, T}((-0.25, -0.04), (0.25, 0.04)), 0.37), (0.5, 0.5)), 5), 2)
    kind === :ball3 && return wrap(Tagged(Ball{3, T}((0.5, 0.5, 0.5), 0.2), 7), 3)
    lid = Tagged(Cuboid{2, T}((-1.0, 0.9), (2.0, 2.0)), 5)                      # :lid, a prescribed piece (at rest here)
    return mode === :static ? lid : Moving(lid, translating((zero(T), zero(T))))
end

function _ic_grid(kind, ::Type{T}, mode; n = 24, jitter = 0.0, range = 2.5, seed = 10, volumes = ShepardVolumes()) where {T}
    D = kind === :ball3 ? 3 : 2
    geom = GeometricDomain(Cuboid{D, T}(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D)) - _ic_piece(kind, T, mode);
                           mins = ntuple(_ -> 0.0, D), maxs = ntuple(_ -> 1.0, D),
                           bc_map = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 1) for t in 1:(2D + 1)))
    h = T(1 / n)
    return ParticleGrid(geom, ntuple(_ -> h, D), ExponentialWeightFunction(one(T), T(range) * h), 1;
                        randomness = ntuple(_ -> T(jitter) * h, D), rng = MersenneTwister(seed), volume_estimator = volumes)
end

# the particle set with its geometry and the neighbour lists (particle by particle, as a checkpoint holds them)
_ic_snapshot(pg) = (copy(pg.core.positions[1:pg.meta.N]), copy(pg.core.is_boundary[1:pg.meta.N]),
                    copy(pg.core.tags[1:pg.meta.N]), copy(pg.core.volumes[1:pg.meta.N]), copy(pg.core.normals[1:pg.meta.N]),
                    HyperCloudCore._neighbour_lists(pg))

@testset "A zero-velocity sweep leaves the initial cloud as it is" begin
    HyperCloudCore._WARNED_SWEEP[] = false
    cases = [(k, T, j) for k in (:disc, :L, :bar, :lid) for T in (Float32, Float64) for j in (0.0, 0.1, 0.2)]
    append!(cases, [(:ball3, T, j) for T in (Float32, Float64) for j in (0.0, 0.2)])
    for (kind, T, jitter) in cases, seed in (kind === :ball3 ? (10,) : (10, 11))
        HyperCloudCore._WARNED_SWEEP[] = false          # (the warning is given once per session)
        mode = kind === :lid ? :moving : :free
        pg = _ic_grid(kind, T, mode; n = kind === :ball3 ? 12 : 24, jitter, seed)
        before = _ic_snapshot(pg)
        # at t = 0, and over a step of a body at rest (the region pass runs, the poses do not change)
        for t in (zero(T), T(1e-3))
            place_ghosts!(pg, pg.core.positions, pg.meta.boundary_time, t)
            res = @test_logs sweep_boundaries!(pg, t, 1)
            @test (res.inserted, res.removed) == (0, 0)
            @test _ic_snapshot(pg) == before
        end
    end
    # with the volumes of the conservative walls (degree 2: zero weights behind the ghost shell were dropped)
    for kind in (:L, :disc), jitter in (0.0, 0.1)
        pg = _ic_grid(kind, Float64, :free; n = 32, jitter, range = 3.5, volumes = MLSVolumes(2))
        HyperCloudCore._WARNED_SWEEP[] = false
        N0 = pg.meta.N
        place_ghosts!(pg, pg.core.positions, 0.0, 1e-3)
        res = @test_logs sweep_boundaries!(pg, 1e-3, 1)
        @test (res.inserted, res.removed, pg.meta.N) == (0, 0, N0)
    end
end

@testset "A sweep redistributes covered volume when donors run out" begin
    for T in (Float32, Float64)
        volumes = T[0, 0.25, 2, 5]
        changes = T[0, -0.125, -0.125, 0]
        covered = [true, true, true, false]
        HyperCloudCore._redistribute_covered_volume!(changes, covered, volumes, length(volumes), one(T))
        @test volumes + changes == T[0, 0.0625, 0.9375, 5]
        HyperCloudCore._redistribute_covered_volume!(changes, covered, volumes, length(volumes), T(2))
        @test volumes + changes == T[0, 0, 0, 5]
    end
end

@testset "Closed wall motion balances the signed volume quadrature" begin
    n = 32
    h = 1 / n
    box = Cuboid((0.0, 0.0), (1.0, 1.0); open = true)
    L = _ic_piece(:L, Float64, :static)
    displacement = (4 * 0.0009394618709008354) * SVector(0.55, -0.37)
    rotation = SMatrix{2, 2, Float64, 4}(I)
    motion(t) = RigidMotion(displacement * ((1 - cospi(t)) / 2), rotation,
                            displacement * (π / 2 * sinpi(t)), zero(rotation))
    geom = GeometricDomain(box - Moving(L, motion); mins = (0.0, 0.0), maxs = (1.0, 1.0), is_periodic = true)
    pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1;
                      randomness = (0.2h, 0.2h), rng = MersenneTwister(10), volume_estimator = MLSVolumes(2))
    fill!(pg.rhos, SVector(1.0))
    volume() = sum(view(pg.core.volumes, 1:pg.meta.N))
    sampled(t) = count(CartesianIndices((2n, 2n))) do ij
        geom.is_interior(SVector((ij[1] - 0.5) * h / 2, (ij[2] - 0.5) * h / 2), t)
    end
    @test any(i -> !pg.core.is_boundary[i] && iszero(pg.core.volumes[i]), 1:pg.meta.N)
    v0 = volume()
    before = _ic_snapshot(pg)
    rest = @test_logs sweep_boundaries!(pg, 0.0, 1)
    @test (rest.inserted, rest.removed) == (0, 0)
    @test _ic_snapshot(pg) == before
    for (from, to) in ((0.0, 1.0), (1.0, 2.0))
        place_ghosts!(pg, pg.core.positions, from, to)
        pg.neighbor(pg)
        old_volume = volume()
        # the deprecated form with the (ignored) start time forwards to the short one
        res = from == 0.0 ? sweep_boundaries!(pg, to, 1) : @test_deprecated sweep_boundaries!(pg, from, to, 1)
        @test (res.inserted, res.removed) == (0, 0)
        expected = (sampled(to) - sampled(from)) * (h / 2)^2
        @test !iszero(expected)
        @test isapprox(volume() - old_volume, expected; atol = 8eps(v0), rtol = 0)
    end
    @test sampled(0.0) == sampled(2.0)
    @test isapprox(volume(), v0; atol = 8eps(v0), rtol = 0)
    @test isapprox(interior_mass(pg)[1], v0; atol = 8eps(v0), rtol = 0)
end

@testset "Settling validates the boundary tags of new static ghosts" begin
    h = 1 / 16
    box = Tagged(Cuboid((0.0,), (1.0,)), 1)
    moving = Moving(Tagged(Cuboid((0.5 + 3h,), (0.5 + 5h,)), 7), translating((1.0,)))
    function build(static_tag, bc_tags)
        obstacle = Tagged(Cuboid((0.5 - 0.6h,), (0.5 + 0.6h,)), static_tag)
        bc = Dict{Int, AbstractBoundaryCondition}(tag => MirrorBC(; degree = 1) for tag in bc_tags)
        geom = GeometricDomain(box - obstacle - moving; bc_map = bc)
        return ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 1;
                            randomness = (0.2h,), rng = MersenneTwister(1))
    end
    pg = @test_logs build(8, (1, 7, 8))
    static = findall(i -> pg.core.is_boundary[i] && pg.core.tags[i] == 8, 1:pg.meta.N)
    @test length(static) == 1
    @test pg.geometry.piece_of_tag[8 + 1] == 0
    before = pg.core.positions[static]
    @test before == [SVector(0.5)]
    place_ghosts!(pg, pg.core.positions, 0.0, 0.005)
    @test pg.core.positions[static] == before

    @test_logs (:warn, r"boundary particles with tag\(s\) \[8\] have no condition") build(8, (1, 7))
    @test_throws "boundary tag 7 belongs to a moving piece and to another piece" build(7, (1, 7))
end

# A moving plate of thickness `thick` spacings whose lower face is `off` spacings above a lattice row; the plate's
# faces carry the tags 11 ... 10 + 2D
function _ic_plate(::Type{T}, D, thick, off; n = 16, jitter = 0.0, seed = 1) where {T}
    h  = T(1) / n
    y0 = T(0.5) + T(off) * h
    lo = ntuple(d -> d == 2 ? y0 : T(0.25) + (d == 1 ? T(0.013) : T(0)), D)
    hi = ntuple(d -> d == 2 ? y0 + T(thick) * h : T(0.75), D)
    pl = Moving(Tagged(Cuboid{D, T}(lo, hi), i -> 10 + i), translating(ntuple(_ -> zero(T), D)))
    geom = GeometricDomain(Tagged(Cuboid{D, T}(ntuple(_ -> zero(T), D), ntuple(_ -> one(T), D)), 1) - pl;
                           mins = ntuple(_ -> zero(T), D), maxs = ntuple(_ -> one(T), D),
                           bc_map = Dict{Int, AbstractBoundaryCondition}(i => MirrorBC(; degree = 1) for i in [1; 11:(10 + 2D)]))
    # (faces without ghosts: their conditions are never applied, which the grid reports)
    return Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        ParticleGrid(geom, ntuple(_ -> h, D), ExponentialWeightFunction(one(T), T(2.5) * h), 1;
                     randomness = ntuple(_ -> T(jitter) * h, D), rng = MersenneTwister(seed))
    end
end

@testset "The settle pass keeps the ghosts of every face of a thin plate" begin
    # The settle pass removes covered particles and inserts empty lattice points; it leaves the ghosts the builder
    # placed (main's ghosts per face below, for both float types), and the clouds are no-ops for a zero-velocity sweep.
    ref2 = Dict((0.8, 0.0) => (0, 0, 9, 9), (0.8, 0.25) => (0, 0, 10, 8), (0.8, 0.5) => (0, 0, 2, 7), (0.8, 0.75) => (0, 0, 9, 9),
                (1.0, 0.0) => (2, 2, 14, 0), (1.0, 0.25) => (2, 2, 14, 0), (1.0, 0.5) => (1, 1, 7, 0), (1.0, 0.75) => (2, 2, 14, 0),
                (1.3, 0.0) => (2, 2, 7, 7), (1.3, 0.25) => (3, 3, 7, 14), (1.3, 0.5) => (2, 2, 7, 7), (1.3, 0.75) => (2, 2, 7, 7),
                (2.0, 0.0) => (4, 4, 12, 7), (2.0, 0.25) => (3, 3, 14, 7), (2.0, 0.5) => (2, 2, 7, 7), (2.0, 0.75) => (3, 3, 7, 14))
    ref3 = Dict((0.8, 0.0) => (0, 0, 46, 52, 0, 0), (1.0, 0.0) => (14, 14, 70, 0, 0, 0),
                (1.3, 0.25) => (21, 21, 35, 60, 5, 5), (2.0, 0.0) => (26, 26, 50, 35, 5, 5))
    jit2 = Dict((0.8, 1) => (0, 0, 9, 9), (1.0, 1) => (2, 2, 14, 0), (1.3, 1) => (3, 3, 7, 12), (2.0, 1) => (3, 3, 14, 7))
    faces(pg, D) = ntuple(k -> count(==(10 + k), pg.core.tags[1:pg.meta.N]), 2D)
    for T in (Float32, Float64)
        for ((thick, off), ref) in ref2
            pg = _ic_plate(T, 2, thick, off)
            @test faces(pg, 2) == ref
        end
        for ((thick, off), ref) in ref3
            @test faces(_ic_plate(T, 3, thick, off; n = 12), 3) == ref
        end
    end
    for ((thick, seed), ref) in jit2              # jittered (Float64: the jitter's random numbers depend on the type)
        @test faces(_ic_plate(Float64, 2, thick, 0.25; jitter = 0.2, seed), 2) == ref
    end
    # and the cloud is one the sweep accepts as it is
    for (T, D, thick, off) in ((Float32, 2, 1.3, 0.25), (Float64, 2, 0.8, 0.5), (Float64, 3, 1.3, 0.25))
        pg = _ic_plate(T, D, thick, off; n = D == 3 ? 12 : 16)
        before = _ic_snapshot(pg)
        HyperCloudCore._WARNED_SWEEP[] = false
        place_ghosts!(pg, pg.core.positions, zero(T), T(1e-3))
        res = @test_logs sweep_boundaries!(pg, T(1e-3), 1)
        @test (res.inserted, res.removed) == (0, 0) && _ic_snapshot(pg) == before
    end
end
