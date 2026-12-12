# The initial cloud next to moving pieces and free bodies is the cloud the sweep leaves: a sweep at zero velocity
# changes nothing (T-20261211-12). Before, a jittered cloud left lattice points next to a piece empty that the first
# sweep of a body at rest filled, and `MLSVolumes(2)` gave particles behind the piece's ghost shell no volume, which
# the sweep dropped as "covered" (and warned at a body speed of 1e-21).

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
            res = @test_logs sweep_boundaries!(pg, t, t, 1)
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
        res = @test_logs sweep_boundaries!(pg, 0.0, 1e-3, 1)
        @test (res.inserted, res.removed, pg.meta.N) == (0, 0, N0)
    end
end

@testset "The first layer next to a moving piece" begin
    # Interior particles within h/2 of a piece are moved to h/2 along the wall normal (the first layer) instead of
    # becoming ghosts: the gap between a piece and its first row is h/2 to h (was h/2 to 3h/2), no two particles
    # come closer than 0.45 h there, and `MLSVolumes(2)` gives every particle next to a curved or oblique piece a
    # volume (with R = 2.5 h, 8-17 particles next to a disc at n = 40 had none before).
    for kind in (:disc, :bar, :L), jitter in (0.0, 0.2)
        n, h = 32, 1 / 32
        pg = _ic_grid(kind, Float64, :free; n, jitter, range = 2.5, volumes = MLSVolumes(2))
        body = _ic_piece(kind, Float64, :static)
        N, X, isb = pg.meta.N, pg.core.positions, pg.core.is_boundary
        layer = [i for i in 1:N if !isb[i] && signed_distance(body, X[i]) <= 3h]
        @test minimum(i -> signed_distance(body, X[i]), layer) >= h / 2 * (1 - 1e-6)
        @test minimum(i -> minimum(j -> j == i ? Inf : norm(X[j] - X[i]), 1:N), layer) >= 0.4h
        # no hole: every point of the fluid within 2h of the piece has a particle within h
        pts = [SVector(x, y) for x in 0.2:h/4:0.8, y in 0.2:h/4:0.8 if 0 <= signed_distance(body, SVector(x, y)) <= 2h]
        @test maximum(p -> minimum(j -> norm(X[j] - p), 1:N), pts) < h
        kind === :L || @test minimum(i -> pg.core.volumes[i], layer) > 0.05h^2
    end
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

@testset "The first layer keeps the ghosts of every face" begin
    # The first layer adds interior particles; it does not take the lattice points the ghosts come from. Converting
    # them instead emptied the faces of a plate thinner than a spacing: (2, 2, 7, 7) ghosts per face became
    # (0, 0, 0, 7) at thickness 1.3 h, and a plate on two lattice rows was refused (no ghosts left). The ghosts per
    # face below are those of 0.10 (the rule without the layer), for both float types.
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
            # the layer is there: interior particles h/2 from the plate where a lattice row is within h/2 of it (the
            # row below the lower face at off = 0.25)
            ylo, yhi = T(0.5) + T(off) / 16, T(0.5) + T(off) / 16 + T(thick) / 16
            gap(y) = min(abs(y - ylo), abs(y - yhi)) - T(1 / 32)
            off == 0.25 && @test any(i -> !pg.core.is_boundary[i] && abs(gap(pg.core.positions[i][2])) < 1e-4, 1:pg.meta.N)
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
        res = @test_logs sweep_boundaries!(pg, zero(T), T(1e-3), 1)
        @test (res.inserted, res.removed) == (0, 0) && _ic_snapshot(pg) == before
    end
end

@testset "The first layer does not depend on where the box is (Float32)" begin
    # The tolerance of the layer's distance test is relative to the coordinates: a fixed fraction of the spacing was
    # below the round-off of Float32 coordinates in [32, 33]² (n = 32: 20 first-layer points instead of 28, n = 64:
    # 20 instead of 52 and 12 zero `MLSVolumes(2)` volumes)
    function layer(::Type{T}, shift) where {T}
        lo, hi = (T(shift), T(shift)), (T(shift + 1), T(shift + 1))
        body = Tagged(Ball{2, T}((shift + 0.5, shift + 0.5), T(3 / 16)), 7)
        geom = GeometricDomain(Tagged(Cuboid(lo, hi), 1) - Moving(body, translating((zero(T), zero(T)))); mins = lo, maxs = hi)
        h = one(T) / 32
        pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(one(T), T(2.5) * h), 1; volume_estimator = MLSVolumes(2))
        N, X, isb = pg.meta.N, pg.core.positions, pg.core.is_boundary
        first = count(i -> !isb[i] && signed_distance(body, X[i]) < T(0.501) * h, 1:N)
        return (pg.meta.N_interior, count(==(7), pg.core.tags[1:N]), first, count(i -> !isb[i] && iszero(pg.core.volumes[i]), 1:N))
    end
    ref = layer(Float64, 0)
    @test ref[3] > 0 && ref[4] == 0
    for (T, shift) in ((Float64, 32), (Float32, 0), (Float32, 32))
        @test layer(T, shift) == ref
    end
end

@testset "A checkpoint whose ghosts carry a tag the rebuilt grid has none of" begin
    # `piece_of_tag` is built from the ghosts of the grid at construction. A checkpoint of another version can hold
    # ghosts of a face the rebuilt grid has none of (a checkpoint of 0.10 restored next to a first layer that had
    # emptied the face: 11 ghosts stayed still): the restore finds their piece from the checkpoint's ghosts.
    mk() = let T = Float64, h = 1 / 16
        pl = Moving(Tagged(Cuboid((0.25, 0.5), (0.75, 0.58)), i -> 10 + i), translating((0.0, 0.2)))
        geom = GeometricDomain(Tagged(Cuboid((0.0, 0.0), (1.0, 1.0)), 1) - pl; mins = (0.0, 0.0), maxs = (1.0, 1.0),
                               bc_map = Dict{Int, AbstractBoundaryCondition}(i => MirrorBC(; degree = 1) for i in [1; 11:14]))
        ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
    end
    ck = checkpoint_state(mk())
    pg = mk()
    # the rebuilt grid as if it had no ghosts of the face 13 (another layout)
    N = pg.meta.N
    for i in 1:N
        pg.core.tags[i] == 13 && (pg.core.tags[i] = 1)
    end
    pg.geometry.piece_of_tag[14] = 0
    restore_checkpoint!(pg, ck)
    @test pg.geometry.piece_of_tag[14] == 1
    place_ghosts!(pg, pg.core.positions, 0.0, 0.01)
    ids = findall(==(13), ck.tags)
    @test length(ids) > 0 && all(i -> pg.core.positions[i] ≈ ck.positions[i] + SVector(0.0, 0.002), ids)
end
