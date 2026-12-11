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

_ic_snapshot(pg) = (copy(pg.core.positions[1:pg.meta.N]), copy(pg.core.is_boundary[1:pg.meta.N]),
                    copy(pg.core.tags[1:pg.meta.N]), copy(pg.core.volumes[1:pg.meta.N]))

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
