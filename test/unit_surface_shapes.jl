# Surface meshes as shapes (`PolylineShape`, `TriangleSurface`): load checks, distances, normals, tags, curvature and
# moments against the analytic shapes, and the clouds, ghost states and a small flow on them against `Ball`/`Cuboid`
using Test, HyperCloudCore, StaticArrays, LinearAlgebra, Random
include("shape_helpers.jl")

# -------------------------------------------------------------------------
# Test meshes (no file reader in Core): icosphere, torus, closed cylinder, box, L-prism, polygon disc
# -------------------------------------------------------------------------
function _icosphere(level::Int; radius = 1.0, center = (0.0, 0.0, 0.0))
    t = (1 + sqrt(5)) / 2
    vs = normalize.(SVector{3, Float64}[(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t),
                                        (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)])
    fs = NTuple{3, Int}[(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12), (2, 6, 10), (6, 12, 5), (12, 11, 3),
                        (11, 8, 7), (8, 2, 9), (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10), (5, 10, 6),
                        (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
    for _ in 1:level
        mid = Dict{Tuple{Int, Int}, Int}()
        m(a, b) = get!(mid, minmax(a, b)) do
            push!(vs, normalize((vs[a] + vs[b]) / 2)); length(vs)
        end
        fs = reduce(vcat, [[(a, m(a, b), m(c, a)), (b, m(b, c), m(a, b)), (c, m(c, a), m(b, c)), (m(a, b), m(b, c), m(c, a))]
                           for (a, b, c) in fs])
    end
    return [SVector(center) + radius * v for v in vs], fs
end
function _torus(nu::Int, nv::Int; R = 1.0, r = 0.3)
    vs = [SVector((R + r * cos(2π * j / nv)) * cos(2π * i / nu), (R + r * cos(2π * j / nv)) * sin(2π * i / nu), r * sin(2π * j / nv))
          for i in 0:(nu - 1) for j in 0:(nv - 1)]
    id(i, j) = mod(i, nu) * nv + mod(j, nv) + 1
    fs = reduce(vcat, [[(id(i, j), id(i + 1, j), id(i + 1, j + 1)), (id(i, j), id(i + 1, j + 1), id(i, j + 1))] for i in 0:(nu - 1) for j in 0:(nv - 1)])
    return vs, fs
end
# a closed cylinder around z from 0 to L: mantle tag 1, bottom 2, top 3 (as `Cylinder`)
function _cylinder_mesh(n::Int, m::Int; R = 0.5, L = 1.0)
    vs = [SVector(R * cos(2π * i / n), R * sin(2π * i / n), L * k / m) for k in 0:m for i in 0:(n - 1)]
    id(i, k) = k * n + mod(i, n) + 1
    fs, tg = NTuple{3, Int}[], Int[]
    for k in 0:(m - 1), i in 0:(n - 1)
        push!(fs, (id(i, k), id(i + 1, k), id(i + 1, k + 1)), (id(i, k), id(i + 1, k + 1), id(i, k + 1))); push!(tg, 1, 1)
    end
    push!(vs, SVector(0.0, 0.0, 0.0), SVector(0.0, 0.0, L))
    cb, ct = length(vs) - 1, length(vs)
    for i in 0:(n - 1)
        push!(fs, (cb, id(i + 1, 0), id(i, 0)), (ct, id(i, m), id(i + 1, m))); push!(tg, 2, 3)
    end
    return vs, fs, tg
end
# welds a triangle soup (exact coordinates) into vertices and index triples
function _weld(soup)
    idx = Dict{SVector{3, Float64}, Int}(); vs = SVector{3, Float64}[]
    key(p) = get!(idx, p) do
        push!(vs, p); length(vs)
    end
    return vs, [(key(a), key(b), key(c)) for (a, b, c) in soup]
end
# axis-aligned box with the tags of `Cuboid` (2d - 1 lower, 2d upper face of axis d), `refine` times subdivided
function _box_mesh(lo, hi; refine = 0)
    p(i, j, k) = SVector((lo[1], hi[1])[i], (lo[2], hi[2])[j], (lo[3], hi[3])[k])
    quads = (((1, 1, 1), (1, 1, 2), (1, 2, 2), (1, 2, 1), 1), ((2, 1, 1), (2, 2, 1), (2, 2, 2), (2, 1, 2), 2),
             ((1, 1, 1), (2, 1, 1), (2, 1, 2), (1, 1, 2), 3), ((1, 2, 1), (1, 2, 2), (2, 2, 2), (2, 2, 1), 4),
             ((1, 1, 1), (1, 2, 1), (2, 2, 1), (2, 1, 1), 5), ((1, 1, 2), (2, 1, 2), (2, 2, 2), (1, 2, 2), 6))
    soup, tags = NTuple{3, SVector{3, Float64}}[], Int[]
    for (a, b, c, d, t) in quads
        push!(soup, (p(a...), p(b...), p(c...)), (p(a...), p(c...), p(d...))); push!(tags, t, t)
    end
    soup, tags = _refine(soup, tags, refine)
    return _weld(soup)..., tags
end
function _refine(soup, tags, n)
    for _ in 1:n
        soup2, tags2 = empty(soup), empty(tags)
        for ((a, b, c), t) in zip(soup, tags)
            ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
            push!(soup2, (a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)); push!(tags2, t, t, t, t)
        end
        soup, tags = soup2, tags2
    end
    return soup, tags
end
# the L-shaped prism: the polygon (0,0)-(2,0)-(2,1)-(1,1)-(1,2)-(0,2) times z in [0, 1]; side k of the polygon has tag k,
# bottom 7, top 8
const _LPOLY = SVector{2, Float64}[(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]
function _l_prism(; refine = 0)
    soup, tags = NTuple{3, SVector{3, Float64}}[], Int[]
    q(v, z) = SVector(_LPOLY[v][1], _LPOLY[v][2], z)
    for k in 1:6
        a, b = k, mod1(k + 1, 6)
        push!(soup, (q(a, 0.0), q(b, 0.0), q(b, 1.0)), (q(a, 0.0), q(b, 1.0), q(a, 1.0))); push!(tags, k, k)
    end
    for (i, j, k) in ((1, 2, 3), (1, 3, 4), (1, 4, 6), (4, 5, 6))
        push!(soup, (q(i, 0.0), q(k, 0.0), q(j, 0.0)), (q(i, 1.0), q(j, 1.0), q(k, 1.0))); push!(tags, 7, 8)
    end
    soup, tags = _refine(soup, tags, refine)
    return _weld(soup)..., tags
end
_disc_poly(n; radius = 1.0, center = (0.0, 0.0)) =
    ([SVector(center[1] + radius * cos(2π * k / n), center[2] + radius * sin(2π * k / n)) for k in 0:(n - 1)], [(k, mod1(k + 1, n)) for k in 1:n])

# A stadium (cross-section in x-z: flats z = ±r for |x| <= a, half circles of radius r about (±a, 0)) as a closed polygon
# and extruded along y over [0, L] as a closed triangle mesh: tag 1 the flats, 2 the half cylinders, 3 / 4 the end caps.
# The flats meet the half cylinders at tangent seams. Returns the outline (counter-clockwise), and the corner
# curvatures (exact, per element corner) with `_stadium_corner`.
function _stadium_outline(nflat, narc; a = 1.0, r = 0.5)
    P = SVector{2, Float64}[]
    for k in 0:(nflat - 1); push!(P, SVector(-a + 2a * k / nflat, -r)); end                       # bottom flat, +x
    for k in 0:(narc - 1); θ = -π / 2 + π * k / narc; push!(P, SVector(a + r * cos(θ), r * sin(θ))); end   # right arc
    for k in 0:(nflat - 1); push!(P, SVector(a - 2a * k / nflat, r)); end                         # top flat, -x
    for k in 0:(narc - 1); θ = π / 2 + π * k / narc; push!(P, SVector(-a + r * cos(θ), r * sin(θ))); end   # left arc
    n = length(P)
    seg = [(k, mod1(k + 1, n)) for k in 1:n]
    tags = [k <= nflat || nflat + narc < k <= 2nflat + narc ? 1 : 2 for k in 1:n]
    return P, seg, tags
end
function _stadium_mesh(nflat, narc, m; a = 1.0, r = 0.5, L = 1.0)
    P, seg, stags = _stadium_outline(nflat, narc; a, r)
    n = length(P)
    vs = [SVector(p[1], L * j / m, p[2]) for j in 0:m for p in P]
    id(k, j) = j * n + mod1(k, n)
    fs, tg = NTuple{3, Int}[], Int[]
    for j in 0:(m - 1), (k, (_, l)) in enumerate(seg)
        push!(fs, (id(k, j), id(l, j + 1), id(l, j)), (id(k, j), id(k, j + 1), id(l, j + 1))); push!(tg, stags[k], stags[k])
    end
    push!(vs, SVector(0.0, 0.0, 0.0), SVector(0.0, L, 0.0))
    c0, c1 = length(vs) - 1, length(vs)
    for (k, (_, l)) in enumerate(seg)
        push!(fs, (c0, id(k, 0), id(l, 0)), (c1, id(l, m), id(k, m))); push!(tg, 3, 4)
    end
    return vs, fs, tg
end
_probe_alloc(m, x) = (boundary_hessian(m, x); boundary_probe(m, x); @allocated(boundary_hessian(m, x)) + @allocated(boundary_probe(m, x)))
# the exact Hessian of the signed distance at the corner (vertex `x`) of an element with tag `tag` (3-D: axis y)
function _stadium_corner(x::SVector{3}, tag; a = 1.0, r = 0.5)
    tag == 2 || return zero(SMatrix{3, 3, Float64, 9})
    n = normalize(SVector(x[1] - sign(x[1]) * a, 0.0, x[3]))
    return (I - n * n' - SVector(0.0, 1.0, 0.0) * SVector(0.0, 1.0, 0.0)') / r
end

# The particle of grid `pa` within a quarter spacing of each particle of `pm` (0 if none): the clouds are one lattice,
# the snapped wall points differ by the faceting error, the order may differ
function _match(pa, pm, h)
    D = length(pa.core.positions[1])
    key(p) = ntuple(d -> floor(Int, p[d] / h), D)
    ia = Dict{NTuple{D, Int}, Vector{Int}}()
    for i in 1:pa.meta.N
        push!(get!(ia, key(pa.core.positions[i]), Int[]), i)
    end
    return map(1:pm.meta.N) do j
        p, k = pm.core.positions[j], key(pm.core.positions[j])
        for off in Iterators.product(ntuple(_ -> -1:1, D)...), i in get(ia, k .+ off, Int[])
            norm(pa.core.positions[i] - p) < h / 4 && return i
        end
        return 0
    end
end

# the largest distance of the facets from the sphere / circle they approximate (the sag)
_sag(vs, fs, c, R) = maximum(fs) do f
    m = sum(vs[i] for i in f) / length(f)
    R - norm(m - SVector(c))
end

@testset "surface meshes as shapes" begin
    BCD = Dict{Int, AbstractBoundaryCondition}
    rng = MersenneTwister(7)

    # ---------------------------------------------------------------------
    # Load checks: closed, consistent, outward, no degenerate elements, positive tags
    # ---------------------------------------------------------------------
    vs, fs = _icosphere(1)
    @test TriangleSurface(vs, fs) isa TriangleSurface{Float64}
    @test TriangleSurface(reduce(hcat, vs), reduce(hcat, collect.(fs))) isa TriangleSurface{Float64}      # (matrices)
    msg(f) = try f(); "" catch e; e isa MeshDefectError ? sprint(showerror, e) : rethrow() end
    flip = copy(fs); flip[3] = reverse(flip[3])
    @test occursin("3 edge(s) used twice in the same direction", msg(() -> TriangleSurface(vs, flip)))
    @test occursin("3 open edge(s)", msg(() -> TriangleSurface(vs, fs[2:end])))
    @test occursin("oriented inwards", msg(() -> TriangleSurface(vs, reverse.(fs))))
    @test occursin("tag below 1", msg(() -> TriangleSurface(vs, fs; tags = [0; ones(Int, length(fs) - 1)])))
    @test occursin("degenerate", msg(() -> TriangleSurface([vs; [vs[1]]], [fs; [(1, 2, 2)]])))
    bv1, bf1, _ = _box_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    @test occursin("3 non-manifold edge(s)", msg(() -> TriangleSurface(bv1, [bf1; [reverse(bf1[1])]])))
    @test_throws MeshDefectError TriangleSurface(vs, [fs; [(1, 2, 99)]])
    pv, ps = _disc_poly(16)
    @test PolylineShape(pv, ps) isa PolylineShape{Float64}
    @test occursin("open end", msg(() -> PolylineShape(pv, ps[2:end])))
    @test occursin("oriented inwards", msg(() -> PolylineShape(pv, reverse.(ps))))
    @test occursin("branching", msg(() -> PolylineShape(pv, [ps[1:3]; [reverse(ps[4])]; ps[5:end]])))
    @test occursin("tag below 1", msg(() -> PolylineShape(pv, ps; tags = [-1; ones(Int, 15)])))

    # ---------------------------------------------------------------------
    # A box as 12 (and 48) triangles is the `Cuboid`: distances, tags (also at the ties of the edges, corners and
    # bisectors on a lattice), face normals, volume and moments
    # ---------------------------------------------------------------------
    cub = Cuboid((0.0, 0.0, 0.0), (1.0, 2.0, 1.5))
    for refine in (0, 1)
        bv, bf, bt = _box_mesh((0.0, 0.0, 0.0), (1.0, 2.0, 1.5); refine)
        bm = TriangleSurface(bv, bf; tags = bt)
        pts = vcat([SVector(4 * rand(rng) - 1.5, 5 * rand(rng) - 1.5, 4 * rand(rng) - 1.25) for _ in 1:5000],
                   vec([SVector(p) for p in Iterators.product(-0.5:0.25:1.5, -0.5:0.25:2.5, -0.5:0.25:2.0)]))
        @test all(x -> isapprox(signed_distance(bm, x), signed_distance(cub, x); atol = 1e-14) && boundary_tag(bm, x) == boundary_tag(cub, x) &&
                       boundary_face_normal(bm, x) == boundary_face_normal(cub, x) && HyperCloudCore._inside(bm, x) == HyperCloudCore._inside(cub, x), pts)
        @test shape_volume(bm) ≈ 3.0 && bounding_box(bm) == bounding_box(cub) && boundary_hessian(bm, SVector(0.5, 0.5, 0.0)) == zero(SMatrix{3, 3, Float64, 9})
        vol, c, S = HyperCloudCore._mass_moments(bm, 0)
        @test vol ≈ 3 && c ≈ SVector(0.5, 1.0, 0.75) && S ≈ 3 * Diagonal(SVector(1.0, 4.0, 2.25)) / 12
    end
    # a free body made of it: mass, centre and inertia of the polyhedron
    bv, bf, bt = _box_mesh((0.0, 0.0, 0.0), (1.0, 2.0, 1.5))
    fb = free_body(Tagged(TriangleSurface(bv, bf; tags = bt), t -> t + 6); density = 2.0)
    @test fb.motion.mass ≈ 6.0 && fb.motion.inertia ≈ Diagonal(SVector(6.25, 3.25, 5.0)) / 2

    # ---------------------------------------------------------------------
    # Sphere, torus and cylinder against the analytic shapes (E1): distance within the sag, signs, normals, curvature
    # ---------------------------------------------------------------------
    R = 0.5
    vs, fs = _icosphere(4; radius = R)                       # 5120 triangles
    sph = TriangleSurface(vs, fs)
    ball = Ball((0.0, 0.0, 0.0), R)
    sag = _sag(vs, fs, (0.0, 0.0, 0.0), R)
    band = [normalize(randn(rng, SVector{3, Float64})) * (R + 0.2 * R * (2 * rand(rng) - 1)) for _ in 1:4000]
    @test maximum(x -> abs(signed_distance(sph, x) - signed_distance(ball, x)), band) <= 1.01 * sag
    @test all(x -> sign(signed_distance(sph, x)) == sign(signed_distance(ball, x)) || abs(signed_distance(ball, x)) <= sag, band)
    angle(a, b) = acosd(clamp(dot(a, b), -1, 1))
    # (against the sphere's normal at the closest point of the mesh)
    wallp(s, x) = x - signed_distance(s, x) * boundary_normal(s, x)
    fac = maximum(x -> angle(boundary_normal(sph, x), normalize(wallp(sph, x))), band)
    smo = maximum(x -> angle(boundary_face_normal(sph, x), normalize(wallp(sph, x))), band)
    @test smo < fac / 4 && smo < 0.5                          # interpolated corner normals against facet normals (E1: 0.8° / 5.4° at level 3)
    # curvature at the wall points: (I - n n') / R, from the corner normals
    κerr = map(band) do x
        p = x - signed_distance(sph, x) * boundary_normal(sph, x)
        H = boundary_hessian(sph, p); n = normalize(p)
        norm(H - (I - n * n') / R) / (sqrt(2) / R)
    end
    @test sort(κerr)[end ÷ 2] < 0.03 && maximum(κerr) < 0.2
    # the CAD's own normals and curvatures are used where they are given
    sphc = TriangleSurface(vs, fs; normals = [normalize(v) for v in vs], curvatures = [(I - normalize(v) * normalize(v)') / R for v in vs])
    @test maximum(x -> angle(boundary_face_normal(sphc, x), normalize(wallp(sphc, x))), band) < smo
    @test maximum(band) do x
        p = x - signed_distance(sphc, x) * boundary_normal(sphc, x)
        n = normalize(p); t = normalize(cross(n, SVector(0.3, 0.1, 1.0)))
        abs(t' * boundary_hessian(sphc, p) * t - 1 / R) * R
    end < 0.02
    @test boundary_hessian(TriangleSurface(vs, fs; smooth_normals = false), vs[1] * 1.01) == boundary_hessian(sph, vs[1] * 1.01)
    @test isapprox(shape_volume(sph), 4π / 3 * R^3; rtol = 3 * sag / R) && shape_volume(sph) < 4π / 3 * R^3
    vol, c, S = HyperCloudCore._mass_moments(sph, 0)
    @test norm(c) < 1e-14 && isapprox(S, vol * R^2 / 5 * I; rtol = 0.01)
    # Float32: the same queries in single precision
    sph32 = TriangleSurface{Float32}(vs, fs)
    x32 = SVector{3, Float32}(0.3, 0.2, 0.35)
    @test signed_distance(sph32, x32) isa Float32 && boundary_probe(sph32, x32)[2] isa SVector{3, Float32} &&
          boundary_hessian(sph32, x32) isa SMatrix{3, 3, Float32} &&
          abs(signed_distance(sph32, x32) - signed_distance(sph, SVector{3, Float64}(x32))) < 1e-6
    # torus: distance within the sag, mean curvature from the corner normals
    Rt, rt = 1.0, 0.3
    tv, tf = _torus(96, 32; R = Rt, r = rt)
    tor = TriangleSurface(tv, tf)
    tsd(x) = sqrt((sqrt(x[1]^2 + x[2]^2) - Rt)^2 + x[3]^2) - rt
    tband = map(1:3000) do _
        u, v, s = 2π * rand(rng), 2π * rand(rng), rt * (0.4 * rand(rng) - 0.2)
        SVector((Rt + (rt + s) * cos(v)) * cos(u), (Rt + (rt + s) * cos(v)) * sin(u), (rt + s) * sin(v))
    end
    tsag = rt * (1 - cos(π / 32)) + (Rt + rt) * (1 - cos(π / 96))
    @test maximum(x -> abs(signed_distance(tor, x) - tsd(x)), tband) <= tsag
    mean_err = map(tband) do x
        p = x - signed_distance(tor, x) * boundary_normal(tor, x)
        ρ = sqrt(p[1]^2 + p[2]^2); cv = (ρ - Rt) / rt
        abs(tr(boundary_hessian(tor, p)) - (1 / rt + cv / (Rt + rt * cv))) / (1 / rt)
    end
    @test sort(mean_err)[end ÷ 2] < 0.03
    @test isapprox(shape_volume(tor), 2π^2 * Rt * rt^2; rtol = 0.01)
    # cylinder: distances within the sag, tags off the rims, face normals of the caps exact
    cv, cf, ct = _cylinder_mesh(128, 8; R = 0.5, L = 1.0)
    cm = TriangleSurface(cv, cf; tags = ct)
    cyl = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5)
    cpts = [SVector(1.6 * rand(rng) - 0.8, 1.6 * rand(rng) - 0.8, 1.6 * rand(rng) - 0.3) for _ in 1:4000]
    csag = 0.5 * (1 - cos(π / 128))
    @test maximum(x -> abs(signed_distance(cm, x) - signed_distance(cyl, x)), cpts) <= csag * 1.01
    # (tags may differ only where the two faces of a rim are within the sag of a tie)
    @test all(cpts) do x
        boundary_tag(cm, x) == boundary_tag(cyl, x) && return true
        z = x[3]; ρ = sqrt(x[1]^2 + x[2]^2)
        abs((ρ - 0.5) - max(-z, z - 1)) <= 2csag
    end
    @test boundary_face_normal(cm, SVector(0.1, 0.2, 1.3)) == SVector(0.0, 0.0, 1.0) && boundary_tag(cm, SVector(0.1, 0.2, -0.3)) == 2
    @test isapprox(shape_volume(cm), shape_volume(cyl); rtol = 1e-3)

    # ---------------------------------------------------------------------
    # 2-D: a polygonal disc against `Ball`, a polygonal box against `Cuboid` (ties included)
    # ---------------------------------------------------------------------
    pv, ps = _disc_poly(256; radius = 0.25)
    pd = PolylineShape(pv, ps)
    d2 = Ball((0.0, 0.0), 0.25)
    psag = 0.25 * (1 - cos(π / 256))
    ring = [0.25 * (1 + 0.4 * (2 * rand(rng) - 1)) * SVector(cos(θ), sin(θ)) for θ in 2π .* rand(rng, 3000)]
    @test maximum(x -> abs(signed_distance(pd, x) - signed_distance(d2, x)), ring) <= psag * 1.01
    @test maximum(x -> angle(boundary_face_normal(pd, x), normalize(wallp(pd, x))), ring) < 0.01
    @test maximum(x -> (p = x - signed_distance(pd, x) * boundary_normal(pd, x); t = SVector(-p[2], p[1]) / norm(p);
                        abs(t' * boundary_hessian(pd, p) * t - 4.0)), ring) < 1e-3
    @test isapprox(shape_volume(pd), π * 0.25^2; rtol = 1e-3) && norm(HyperCloudCore._mass_moments(pd, 0)[2]) < 1e-15
    sq = PolylineShape([SVector(0.0, 0.0), SVector(1.0, 0.0), SVector(1.0, 1.0), SVector(0.0, 1.0)], [(1, 2), (2, 3), (3, 4), (4, 1)];
                       tags = [3, 2, 4, 1])
    c2 = Cuboid((0.0, 0.0), (1.0, 1.0))
    pts2 = vcat([SVector(3 * rand(rng) - 1, 3 * rand(rng) - 1) for _ in 1:4000], vec([SVector(p) for p in Iterators.product(-0.5:0.125:1.5, -0.5:0.125:1.5)]))
    @test all(x -> signed_distance(sq, x) ≈ signed_distance(c2, x) && boundary_tag(sq, x) == boundary_tag(c2, x) &&
                   boundary_face_normal(sq, x) == boundary_face_normal(c2, x), pts2)
    @test HyperCloudCore._mass_moments(sq, 0)[3] ≈ SMatrix{2, 2}(1 / 12, 0, 0, 1 / 12)
    # ... and extruded, the L-prism of triangles is the extruded L-polygon (same rules: also at the ties)
    lp = PolylineShape(_LPOLY, [(k, mod1(k + 1, 6)) for k in 1:6]; tags = 1:6)
    lv, lf, lt = _l_prism()
    lm = TriangleSurface(lv, lf; tags = lt)
    le = Extruded(lp, 3, 0.0, 1.0; cap_tags = (7, 8))
    lpts = vec([SVector(p) for p in Iterators.product(-0.5:0.125:2.5, -0.5:0.125:2.5, -0.5:0.25:1.5)])
    @test all(x -> signed_distance(lm, x) ≈ signed_distance(le, x) && boundary_tag(lm, x) == boundary_tag(le, x) &&
                   boundary_face_normal(lm, x) == boundary_face_normal(le, x), lpts)

    # ---------------------------------------------------------------------
    # Clouds (E3): the same particles, roles and tags as on the analytic shapes, positions within the faceting error
    # ---------------------------------------------------------------------
    function same_cloud(ga, gm, h, D; postol)
        wf = ExponentialWeightFunction(1.0, 2.5h)
        pa, pm = ParticleGrid(ga, ntuple(_ -> h, D), wf, 1), ParticleGrid(gm, ntuple(_ -> h, D), wf, 1)
        pa.meta.N == pm.meta.N || return false, pa, pm, Int[]
        N = pa.meta.N
        jmatch = _match(pa, pm, h)
        all(>(0), jmatch) || return false, pa, pm, jmatch
        ok = all(1:N) do j
            i = jmatch[j]
            pa.core.is_boundary[i] == pm.core.is_boundary[j] && norm(pa.core.positions[i] - pm.core.positions[j]) <= postol
        end
        return ok, pa, pm, jmatch
    end
    box3 = Cuboid((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
    sv, sf = _icosphere(4; radius = 0.5)
    sphm = TriangleSurface(sv, sf)
    for (ga, gm, h) in ((GeometricDomain(box3 - Tagged(Ball((0.0, 0.0, 0.0), 0.5), 7)), GeometricDomain(box3 - Tagged(sphm, 7)), 0.1),
                        (GeometricDomain(Ball((0.0, 0.0, 0.0), 0.5)), GeometricDomain(sphm), 0.08))
        # (a snapped wall point moves by the sag and by its distance times the facet angle, about 4° at this level)
        ok, pa, pm, jm = same_cloud(ga, gm, h, 3; postol = _sag(sv, sf, (0.0, 0.0, 0.0), 0.5) + h / 2 * 0.07)
        @test ok && all(j -> pa.core.tags[jm[j]] == pm.core.tags[j], 1:pm.meta.N)
        # (the ghosts are reflected in the interpolated normal at their closest point, the analytic ones in the radius)
        gh = [j for j in 1:pm.meta.N if pm.core.is_boundary[j]]
        @test maximum(j -> angle(pm.core.normals[j], pa.core.normals[jm[j]]), gh) < 2.0
    end
    # L-prism against the CSG of boxes: identical positions; tags differ only at ties (points equally far outside two faces,
    # where the CSG gives the first piece and the mesh the lowest tag)
    csg = Tagged(Cuboid((0.0, 0.0, 0.0), (2.0, 2.0, 1.0)), t -> (6, 2, 1, 5, 7, 8)[t]) -
          Tagged(Cuboid((1.0, 1.0, -1.0), (3.0, 3.0, 2.0)), t -> t == 1 ? 4 : t == 3 ? 3 : 9)
    lmesh = TriangleSurface(lv, lf; tags = lt)
    ok, pa, pm, jm = same_cloud(GeometricDomain(csg), GeometricDomain(lmesh), 0.125, 3; postol = 1e-13)
    @test ok
    diff = [j for j in 1:pm.meta.N if pa.core.tags[jm[j]] != pm.core.tags[j]]
    @test length(diff) < 0.05 * count(view(pm.core.is_boundary, 1:pm.meta.N))
    # (each a tie: the ghost is equally far outside the two faces, whose plane distances both clouds store)
    @test all(j -> abs(pa.core.wall_distances[jm[j]] - pm.core.wall_distances[j]) < 1e-12, diff)
    # ... and the extruded L-polygon gives the mesh's tags exactly (the same rule)
    ok, pe, pm2, jm2 = same_cloud(GeometricDomain(le), GeometricDomain(lmesh), 0.125, 3; postol = 1e-13)
    @test ok && all(j -> pe.core.tags[jm2[j]] == pm2.core.tags[j] && (!pm2.core.is_boundary[j] || pe.core.normals[jm2[j]] ≈ pm2.core.normals[j]), 1:pm2.meta.N)
    # 2-D: a channel with a polygonal disc obstacle, the curvature stored per ghost
    chan = Cuboid((-1.0, -0.5), (1.0, 0.5))
    ok, pa, pm, jm = same_cloud(GeometricDomain(chan - Tagged(Ball((0.0, 0.0), 0.25), 5)), GeometricDomain(chan - Tagged(pd, 5)), 0.01, 2;
                                postol = psag + 0.01 / 2 * 2π / 256)
    @test ok && all(j -> pa.core.tags[jm[j]] == pm.core.tags[j], 1:pm.meta.N)
    g5 = [j for j in 1:pm.meta.N if pm.core.tags[j] == 5]
    @test maximum(j -> norm(pm.core.wall_curvatures[j] - pa.core.wall_curvatures[jm[j]]), g5) < 0.01 * 4
    @test maximum(j -> angle(pm.core.normals[j], pa.core.normals[jm[j]]), g5) < 0.2

    # ---------------------------------------------------------------------
    # A constant state survives the mirror condition on a mesh obstacle (2-D and 3-D)
    # ---------------------------------------------------------------------
    for (geom, h, D) in ((GeometricDomain(chan - Tagged(pd, 5); bc_map = BCD(t => MirrorBC() for t in 1:5)), 0.04, 2),
                         (GeometricDomain(box3 - Tagged(TriangleSurface(sv, sf), 7); bc_map = BCD(t => MirrorBC() for t in 1:7)), 0.2, 3))
        pg = ParticleGrid(geom, ntuple(_ -> h, D), ExponentialWeightFunction(1.0, 2.5h), 1)
        eq = LinearAdvection(ntuple(_ -> (0.0,), D), Float64)
        fill!(view(pg.rhos, 1:pg.meta.N), State{1, Float64}(1.7))
        buf = copy(pg.rhos)
        for t in sort!(unique(pg.core.tags[i] for i in 1:pg.meta.N if pg.core.is_boundary[i]))
            MirrorBC()(pg, buf, t, nothing, eq, 0.0)
        end
        @test maximum(i -> abs(buf[i][1] - 1.7), 1:pg.meta.N) < 1e-12
    end
end

# -------------------------------------------------------------------------
# A small flow past a polygonal disc against the `Ball` (E6): 2-D isothermal Euler, slip walls by reflection
# -------------------------------------------------------------------------
struct _IsoEuler2 <: HyperbolicPDE{2, 3, Float64} end
@inline function HyperCloudCore.flux(::_IsoEuler2, U::State{3, Float64})
    ρ, m1, m2 = U
    return Flux{2, 3, Float64}((State{3, Float64}(m1, m1^2 / ρ + ρ, m1 * m2 / ρ), State{3, Float64}(m2, m1 * m2 / ρ, m2^2 / ρ + ρ)))
end
@inline HyperCloudCore.max_eigenvalue(::_IsoEuler2, U::State, d::Int, shift::Real) = abs(U[1 + d] / U[1] - shift) + 1.0
struct _SlipReflect end
@inline function (::_SlipReflect)(eq, U::State{3, Float64}, wall)
    n = wall.normal
    mn = U[2] * n[1] + U[3] * n[2]
    return State{3, Float64}(U[1], U[2] - 2mn * n[1], U[3] - 2mn * n[2])
end

@testset "a flow past a polygonal disc against the Ball" begin
    BCD = Dict{Int, AbstractBoundaryCondition}
    eq = _IsoEuler2()
    U0 = State{3, Float64}(1.0, 0.4, 0.0)
    h = 1 / 32
    function run(obstacle)
        geom = GeometricDomain(Cuboid((-1.0, -0.5), (1.0, 0.5)) - Tagged(obstacle, 5);
                               bc_map = BCD(1 => FixedDirichlet(), 2 => ExtrapolationBC(1), 3 => MirrorBC(_SlipReflect()),
                                            4 => MirrorBC(_SlipReflect()), 5 => MirrorBC(_SlipReflect())))
        pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 3)
        fill!(view(pg.rhos, 1:pg.meta.N), U0)
        ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 2, 3, 2, VenkatakrishnanLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()), RK2_SSP_Tableau(Float64))
        dt = 0.25 * h / 1.4
        for k in 0:47
            ts(eq, pg, k * dt, dt)
        end
        return pg
    end
    ref = run(Ball((0.0, 0.0), 0.2))
    errs = map(((64, false), (64, true), (128, false), (128, true))) do (n, smooth)
        pv, ps = _disc_poly(n; radius = 0.2)
        pg = run(PolylineShape(pv, ps; smooth_normals = smooth))
        jm = _match(ref, pg, h)
        @test pg.meta.N == ref.meta.N && all(>(0), jm)
        maximum(j -> pg.core.is_boundary[j] ? 0.0 : abs(pg.rhos[j][1] - ref.rhos[jm[j]][1]), 1:pg.meta.N)
    end
    # (E6 measured 4.8e-3 with facet and 6.9e-4 with interpolated normals at 128 segments, over a longer run)
    @test all(isfinite, errs) && errs[2] < errs[1] / 2 && errs[4] < errs[3] / 2 && errs[4] < errs[2]
end

function _mesh_report(f)
    try
        f()
        return ""
    catch e
        e isa MeshDefectError || rethrow()
        return sprint(showerror, e)
    end
end

@testset "Mesh component orientation" begin
    v = [SVector(0., 0., 0.), SVector(1., 0., 0.), SVector(0., 1., 0.), SVector(0., 0., 1.)]
    f = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
    p = [SVector(0., 0.), SVector(1., 0.), SVector(0., 1.)]
    s = [(1, 2), (2, 3), (3, 1)]
    for (shape, vertices, faces, offset) in ((TriangleSurface, v, f, SVector(2., 0., 0.)),
                                             (PolylineShape, p, s, SVector(2., 0.)))
        nv = length(vertices)
        reversed = [faces; [reverse(t) .+ nv for t in faces]]
        disjoint = [vertices; [offset + x / 2 for x in vertices]]
        @test occursin("1 component(s) oriented inwards", _mesh_report(() -> shape(disjoint, reversed)))
        @test shape_volume(shape(disjoint, [faces; [t .+ nv for t in faces]])) ≈
              shape_volume(shape(vertices, faces)) * (1 + 0.5^length(offset))

        cavity_origin = zero(offset) .+ 0.125
        cavity = [vertices; [cavity_origin + x / 4 for x in vertices]]
        m = shape(cavity, reversed)
        @test signed_distance(m, cavity_origin .+ 0.025) > 0
        @test signed_distance(m, zero(offset) .+ 0.06) < 0
        @test occursin("odd nesting depth", _mesh_report(() -> shape(cavity, [faces; [t .+ nv for t in faces]])))

        island_origin = cavity_origin .+ 0.025
        nested = [cavity; [island_origin + x / 16 for x in vertices]]
        island = shape(nested, [reversed; [t .+ (2nv) for t in faces]])
        @test signed_distance(island, island_origin .+ 0.01) < 0
        @test signed_distance(island, cavity_origin .+ 0.02) > 0
    end
end

@testset "Mesh topology and input diagnostics" begin
    v = [SVector(0., 0., 0.), SVector(1., 0., 0.), SVector(0., 1., 0.), SVector(0., 0., 1.)]
    f = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
    p = [SVector(0., 0.), SVector(1., 0.), SVector(0., 1.)]
    s = [(1, 2), (2, 3), (3, 1)]
    link = [f; [map(i -> i == 1 ? i : i + 3, reverse(t)) for t in f]]
    @test occursin("1 non-manifold vertex/vertices (disconnected vertex link)",
                   _mesh_report(() -> TriangleSurface([v; -v[2:4]], link)))
    @test occursin("1 duplicate triangle(s)",
                   _mesh_report(() -> TriangleSurface([v; [x .+ 3 for x in v[1:3]]], [f; [(5, 6, 7), (5, 7, 6)]])))
    @test occursin("1 duplicate segment(s)", _mesh_report(() -> PolylineShape(p, [s; [(2, 1)]])))
    four = _mesh_report(() -> TriangleSurface([v; -v[3:4]], [f; [map(i -> i <= 2 ? i : i + 2, t) for t in f]]))
    @test occursin("1 non-manifold edge(s)", four) && occursin("1 edge(s) used twice", four)
    @test !occursin("(0.5, 0.0, 0.0), (0.5, 0.0, 0.0)", four)
    for (shape, vertices, faces) in ((TriangleSurface, v, f), (PolylineShape, p, s))
        for value in (NaN, Inf)
            @test occursin("non-finite vertices", _mesh_report(() -> shape([[(vertices[1] .+ value)]; vertices[2:end]], faces)))
            @test occursin("non-finite CAD normals", _mesh_report(() -> shape(vertices, faces; normals = fill(vertices[2] .+ value, length(vertices)))))
        end
        @test occursin("zero CAD normal", _mesh_report(() -> shape(vertices, faces; normals = fill(vertices[1], length(vertices)))))
        inds = reduce(hcat, collect.(faces))
        for invalid in (Float64.(inds), replace(Float64.(inds), 1.0 => 1.5),
                        replace(BigInt.(inds), big(1) => big(1) << 80))
            @test_throws MeshDefectError shape(vertices, invalid)
        end
        for tag in (1.5, big(1) << 80)
            @test_throws MeshDefectError shape(vertices, faces; tags = fill(tag, length(faces)))
        end
    end
    @test occursin("non-finite CAD curvature", _mesh_report(() -> PolylineShape(p, s; curvatures = [0., Inf, NaN])))
    report = _mesh_report(() -> TriangleSurface([v; [SVector(NaN, 0., 0.)]], [f; [(1, 2, 99), (1, 1, 2)]];
                          tags = [1, 1, 1, 1, 0, 1], normals = fill(v[1], 5),
                          curvatures = [zeros(3, 3), fill(Inf, 3, 3), [0 1 0; 0 0 0; 0 0 0], zeros(3, 3), zeros(3, 3)]))
    for label in ("invalid vertex indices", "degenerate", "non-manifold edge", "non-finite vertices",
                  "tag below 1", "zero CAD normal", "non-finite CAD curvature", "non-symmetric CAD curvature")
        @test occursin(label, report)
    end
    report2 = _mesh_report(() -> PolylineShape(p, [s; [(2, 99), (1, 1)]];
                           tags = [1, 1, 1, 0, 1], normals = fill(p[1], 3)))
    @test all(label -> occursin(label, report2), ("invalid vertex indices", "degenerate", "branching", "tag below 1", "zero CAD normal"))
end

@testset "Mesh conditioning, membership and round-off ties" begin
    hc = HyperCloudCore
    faces = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
    for (T, h, intercept) in ((Float32, 1f-4, 2), (Float64, 1e-9, 5))
        v = SVector{3, T}[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        m = TriangleSurface([p .+ T(400) for p in v], faces)
        @test shape_volume(m) ≈ T(1 / 6)
        tiny = T == Float32 ? T(1e-11) : T(1e-80)
        @test occursin("ill-conditioned triangle", _mesh_report(() -> TriangleSurface([tiny * p for p in v], faces)))
        sliver = SVector{3, T}[(0, 0, 0), (1, 0, 0), (0.5, h, 0), (0.2, 0, 1)]
        @test occursin("ill-conditioned triangle", _mesh_report(() -> TriangleSurface(sliver, faces; curvatures = fill(ones(3, 3), 4))))
        oblique = TriangleSurface([v[1:2]; [intercept * v[3], v[4]]], faces)
        coplanar = SVector{3, T}(0.25, intercept / 4, 0.5)
        @test signed_distance(oblique, coplanar) == 0 && hc._inside(oblique, coplanar)

        box, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
        x = SVector{3, T}(nextfloat(T(0.25)), 0.5, 0.25)
        b = TriangleSurface{T}(box, f; tags)
        perm = reverse(eachindex(f))
        br = TriangleSurface{T}(box, f[perm]; tags = tags[perm])
        @test boundary_tag(b, x) == boundary_tag(br, x) == boundary_tag(Cuboid{3, T}((0, 0, 0), (1, 1, 1)), x) == 1
        @test norm(boundary_normal(b, x)) ≈ one(T)
        @test boundary_probe(b, x)[1:3] == boundary_probe(br, x)[1:3]

        sq = SVector{2, T}[(0, 0), (1, 0), (1, 1), (0, 1)]
        seg = [(4, 1), (1, 2), (2, 3), (3, 4)]
        @test shape_volume(PolylineShape([p .+ SVector{2, T}(200000, 0) for p in sq], seg)) ≈ one(T)
        x2 = SVector{2, T}(nextfloat(T(0.25)), 0.25)
        sqmesh = PolylineShape(sq, seg)
        @test boundary_tag(sqmesh, x2) == 1
    end
    # The Float32 edge-to-altitude limit is local: translation along the
    # long edge leaves the admissibility of these plates unchanged.
    for offset in (0f0, 2f5)
        v, f, _ = _box_mesh((offset, 0f0, 0f0), (offset + 1f0, 1f0, 1f0 / 500))
        @test shape_volume(TriangleSurface{Float32}(v, f)) ≈ 1f0 / 500
        thin = [p .* SVector(1f0, 1f0, 500f0 / 520) for p in v]
        @test occursin("ill-conditioned triangle", _mesh_report(() -> TriangleSurface{Float32}(thin, f)))
    end
    # Project onto the flat face of a supported sliver close to its short altitude.
    # Gram-product cancellation moved these projections onto an edge.
    for (T, h, x) in ((Float32, 0.0021, SVector(0.07631135f0, 1.2559948f-6, -7.628846f-6)),
                      (Float64, 9e-8, SVector(0.20511044297686865, 3.68452012009304e-8, -2.4180309477731974e-10)))
        v = SVector{3, T}[(0, 0, 0), (1, 0, 0), (0.5, h, 0), (0.2, 0, 1)]
        m = TriangleSurface(v, faces)
        @test signed_distance(m, x) ≈ -x[3] rtol = 4eps(T)
    end
    # On a supported thin tetrahedron the two long faces can nearly tie but
    # disagree on the sign. This point is outside the closest long face.
    for (T, h, x) in ((Float32, 0.002, SVector(0.16231166f0, 6.388334f-5, 0.8113403f0)),
                      (Float64, 1e-7, SVector(0.09915010229214087, 3.803912732033082e-8, 0.4957504956590782)))
        v = SVector{3, T}[(0, 0, 0), (1, 0, 0), (0.5, h, 0), (0.2, 0, 1)]
        m = TriangleSurface(v, faces; curvatures = fill(ones(3, 3), 4))
        @test signed_distance(m, x) > 0
        @test all(isfinite, boundary_hessian(m, x))
    end
    v, f = _icosphere(1)
    m = TriangleSurface{Float32}(v, f)
    x = SVector(-0.2501762f0, 0.15461141f0, -0.90445024f0)
    @test norm(boundary_normal(m, x)) ≈ 1f0 atol = 2eps(Float32)
end

@testset "Mesh smooth fans and selected face curvature" begin
    hc = HyperCloudCore
    v, f = _icosphere(1)
    for normals in (nothing, normalize.(v .+ Ref(SVector(0., 0.27, 0.))))
        m = TriangleSurface(v, f; normals)
        jumps = Float64[]
        for i in eachindex(f), e in 1:3
            j = m.eadj[i][e]
            (m.esharp[i][e] || i >= j) && continue
            mid = (v[f[i][e]] + v[f[i][mod1(e + 1, 3)]]) / 2
            n(k) = boundary_face_normal(m, mid + 1e-8 * (sum(v[t] for t in f[k]) / 3 - mid))
            push!(jumps, norm(n(i) - n(j)))
        end
        @test !isempty(jumps) && maximum(jumps) < 1e-6
    end
    flat_sphere = TriangleSurface(v, f; smooth_normals = false)
    @test boundary_face_normal(flat_sphere, 1.1 * v[1]) in (flat_sphere.fnormal[i] for i in eachindex(f) if 1 in f[i])
    disc, seg = _disc_poly(16)
    # The CAD normal at vertex 1 agrees with only one incident segment.
    # Both segments must use the same fallback normal at their shared smooth vertex.
    cad = normalize.(disc)
    cad[1] = SVector(cosd(25.0), sind(25.0))
    smooth_disc = PolylineShape(disc, seg; normals = cad)
    near(a) = disc[1] + 1e-8 * (a - disc[1])
    @test norm(boundary_face_normal(smooth_disc, near(disc[2])) -
               boundary_face_normal(smooth_disc, near(disc[end]))) < 1e-6
    flat = PolylineShape(disc, seg; smooth_normals = false)
    x = 1.1 * disc[1]
    @test boundary_face_normal(flat, x) in (flat.snormal[1], flat.snormal[end])
    @test tr(boundary_hessian(flat, x)) > 0.9

    v, f, tags = _cylinder_mesh(64, 5)
    body = TriangleSurface(v, f; tags)
    pg = ParticleGrid(GeometricDomain(body), (0.1, 0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    c = pg.core
    motion = hc.GhostMotion(Val(3), Float64)
    rim = [i for i in 1:pg.meta.N if c.is_boundary[i] && c.tags[i] == 1 && !(0 < c.positions[i][3] < 1)]
    @test !isempty(rim) && all(rim) do i
        w = hc._ghost_wall_point(i, c.positions, c.normals, c.wall_distances, c.wall_curvatures, motion)
        tr(w.hessian) > 1.9
    end
end

@testset "BVH median splits and stable leaf ordering" begin
    # Deliberately shuffled centres, including a tie that stays in one leaf.
    points = [SVector(x, 0.) for x in (4., 1., 3., 1., 2., 0., 7., 6.)]
    tree = HyperCloudCore._BVH(points, points; leaf = 2)
    @test tree.order == [6, 2, 4, 5, 3, 1, 8, 7]
    @test all(i -> tree.left[i] <= 0 || tree.hi[tree.left[i]][1] <= tree.lo[tree.left[i] + 1][1], eachindex(tree.left))
end

@testset "Conservative mesh interior ball" begin
    v, f = _icosphere(2; center = (1., 2., 3.))
    sphere = TriangleSurface(v, f)
    @test 0.7 < sqrt(sphere.interior_radius2) < -signed_distance(sphere, sphere.centroid)
    v, f = _torus(24, 16)
    torus = TriangleSurface(v, f)
    @test torus.interior_radius2 == 0
    hc = HyperCloudCore
    for m in (sphere, torus)
        lo, hi = bounding_box(m)
        samples = (lo + SVector(p) .* (hi - lo) for p in Iterators.product(-0.2:0.1:1.2, -0.2:0.1:1.2, -0.2:0.1:1.2))
        @test all(x -> hc._inside(m, x) == (signed_distance(m, x) <= 0), samples)
    end
end

@testset "Mesh membership on opposite-sign distance ties" begin
    hc = HyperCloudCore
    faces = [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]
    for (T, k) in ((Float32, 28), (Float64, 56))
        h = T(2)^(-k)
        v = SVector{3, T}[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.25, 0.25, h)]
        m = TriangleSurface(v, faces)
        for z in (T(-1), T(1))
            d, n, _, _, _ = boundary_probe(m, SVector{3, T}(0.3, 0.3, z))
            @test d ≈ one(T)
            @test n ≈ SVector{3, T}(0, 0, z)
        end
        @test signed_distance(m, SVector{3, T}(0.25, 0.25, h / 2)) < 0

        p = SVector{2, T}[(0, 0), (1, 0), (1, 0.001), (0, 0.001)]
        poly = PolylineShape(p, [(1, 2), (2, 3), (3, 4), (4, 1)])
        d, n, _, _, _ = boundary_probe(poly, SVector{2, T}(0.3, 50000))
        @test d ≈ T(49999.999)
        @test n ≈ SVector{2, T}(0, 1) atol = 2e-5
    end

    # The centroid is between the shells and has a positive distance to their
    # boxes. Positive clearance on its own cannot justify an interior cache.
    v = SVector{3, Float32}[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0.25, 0.25, 2f0^-28)]
    s = 2f0^-10
    w = [SVector(0.25f0 + s * x, 0.25f0 + s * y, 4f0 + 0.25f0 * z / s^2) for (x, y, z) in v]
    m = TriangleSurface([v; w], [faces; [f .+ 4 for f in faces]])
    @test 0 < m.centroid[3] < 4
    @test m.interior_radius2 == 0
    x = SVector(0.6f0, 0.6f0, 0.7f0)
    @test !hc._inside(m, x) && signed_distance(m, x) > 0
    @test !hc._inside(m, m.centroid) && signed_distance(m, m.centroid) > 0
end

@testset "Mesh face selection under translation" begin
    v, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
    p = SVector{2, Float64}[(0, 0), (1, 0), (1, 1), (0, 1)]
    seg = [(1, 2), (2, 3), (3, 4), (4, 1)]
    # Give the farther y-face the lowest tag to expose an over-large tie interval.
    bt = [t == 4 ? 1 : t == 3 ? 2 : 3 + t for t in tags]
    for (T, offset) in ((Float32, 2e5), (Float64, 2e14)), δ in (0., offset)
        m = TriangleSurface{T}([a + SVector(δ, 0., 0.) for a in v], f; tags = bt)
        poly = PolylineShape{T}([a + SVector(δ, 0.) for a in p], seg; tags = [2, 3, 1, 4])
        for (shape, x, want) in ((m, SVector{3, T}(δ + 0.5, 0.4375, 0.5), SVector{3, T}(0, -1, 0)),
                                 (poly, SVector{2, T}(δ + 0.5, 0.4375), SVector{2, T}(0, -1)))
            d, n, tag, _, nf = boundary_probe(shape, x)
            @test d == T(-0.4375) && n == nf == want && tag == 2
        end
    end
end

@testset "Mesh face priority and closest displacement" begin
    for T in (Float32, Float64)
        e = eps(T)
        lo, hi = T.((0, 0, 0)), T.((1, 1, 1))
        v, f, tags = _box_mesh(lo, hi)
        mesh, box = TriangleSurface{T}(v, f; tags), Cuboid(lo, hi)
        for x in (SVector(one(T), 1 - 12e, 1 + 11e),
                  SVector(1 - 12e, 1 - 11e, 1 - 2e),
                  SVector(1 - 12e, T(0.5), 1 - 2e),
                  SVector{3, T}(1.01, 0.25, 0.2501),
                  SVector(-T(0.125) + 8e, -T(0.125) + 7e, T(0.5)))
            @test boundary_probe(mesh, x) == boundary_probe(box, x)
        end
        x = SVector(1 - 5e, T(0.6), 1 - 2e)
        d, n, tag, _, nf = boundary_probe(mesh, x)
        @test d == signed_distance(box, x)
        @test tag == boundary_tag(box, x) == 2 && nf == SVector{3, T}(1, 0, 0)
        @test n == SVector{3, T}(0, 0, 1)
        chamber = Cuboid(T.((-1, -1, -1)), T.((2, 2, 2)))
        @test HyperCloudCore._ghost_geometry(GeometricDomain(chamber - mesh), x) == (-nf, 5e)
        x = SVector(30e, 26e, 1 - 26e)
        @test boundary_tag(mesh, x) == boundary_tag(box, x) == 1

        lo2, hi2 = T.((0, 0)), T.((1, 1))
        square = PolylineShape(SVector{2, T}[(0, 0), (1, 0), (1, 1), (0, 1)],
                               [(1, 2), (2, 3), (3, 4), (4, 1)]; tags = [3, 2, 4, 1])
        box2 = Cuboid(lo2, hi2)
        for x in (SVector(1 - e, 1 + 2e), SVector(T(0.25) + 3e, T(0.25)))
            @test boundary_probe(square, x) == boundary_probe(box2, x)
        end
        lpoly = PolylineShape(SVector{2, T}.(_LPOLY), [(i, mod1(i + 1, 6)) for i in 1:6]; tags = 1:6)
        x = SVector(1 + 2e, 1 + 5e)
        d, n, tag, _, nf = boundary_probe(lpoly, x)
        @test (d, n, tag, nf) == (2e, SVector{2, T}(1, 0), 3, SVector{2, T}(0, 1))
        @test HyperCloudCore._ghost_geometry(GeometricDomain(lpoly), x) == (nf, 5e)

        a = one(T) / (8e)
        lo, hi = (a, zero(T), zero(T)), (a + 1, one(T), one(T))
        v, f, tags = _box_mesh(lo, hi)
        x = SVector(a + T(1.125), T(0.25), T(0.75))
        for perm in (eachindex(f), reverse(eachindex(f)))
            mesh = TriangleSurface{T}(v, f[perm]; tags = tags[perm])
            @test boundary_probe(mesh, x) == boundary_probe(Cuboid(lo, hi), x)
            @test HyperCloudCore._ghost_geometry(GeometricDomain(mesh), x) == (SVector{3, T}(1, 0, 0), T(0.125))
        end

        lo, hi = T.((0, 0, -16)), T.((1, 1, 16))
        v, f, tags = _box_mesh(lo, hi)
        box = Cuboid(lo, hi)
        mesh = TriangleSurface{T}(v, f; tags)
        for x in (SVector(-e / 4, 1 + 20e, 16 - 16e),
                  SVector(-17e, 1 + 32e, prevfloat(T(16))))
            @test boundary_probe(mesh, x) == boundary_probe(box, x)
        end
        rotated = Rotated(box, (0, 1, 0), T(π / 4))
        mesh = TriangleSurface{T}([rotated.R * SVector{3, T}(p) for p in v], f; tags)
        x = rotated.R * SVector(T(0.25) + 32e, T(0.25), T(8))
        @test boundary_probe(mesh, x) == boundary_probe(rotated, x)
    end
end

@testset "Selected mesh wall at a rim and across components" begin
    hc = HyperCloudCore
    v, f, tags = _l_prism()
    for T in (Float32, Float64)
        mesh = TriangleSurface{T}(v, f; tags)
        polygon = PolylineShape{T}(_LPOLY, [(i, mod1(i + 1, 6)) for i in 1:6]; tags = 1:6)
        extruded = Extruded(polygon, 3, 0, 1; cap_tags = (7, 8))
        y = T(1.125) + eps(T)
        normal = SVector{3, T}(0, 1, 0)
        for shape in (mesh, extruded), z in (one(T), T(1.0625))
            geom = GeometricDomain(shape)
            x = SVector(T(1.125), y, z)
            @test boundary_tag(shape, x) == 3
            @test hc._ghost_geometry(geom, x) == (normal, y - 1)
            inner, ghosts = typeof(x)[], typeof(x)[]
            hc._snap_near_wall!(inner, ghosts, [x], geom, T(0.2), identity)
            @test inner == [SVector(x[1], one(T), one(T))] && isempty(ghosts)
            # Reflection in the side plane above the cap cannot land inside.
            expected = z == 1 ? SVector(x[1], 2 - y, z) : zero(x)
            @test hc._reflect_inside(geom, x, zero(x), identity) == expected
        end
        tagged = Extruded(Tagged(polygon, t -> t + 10), 3, 0, 1; cap_tags = (7, 8))
        above_rim = SVector(T(1.125), y, T(1.0625))
        @test boundary_tag(tagged, above_rim) == 13
        @test hc._ghost_geometry(GeometricDomain(tagged), above_rim) == (normal, y - 1)

        x = SVector(T(1.125), y, T(1.25))
        @test boundary_tag(extruded, x) == 8
        @test hc._ghost_geometry(GeometricDomain(extruded), x) == (SVector{3, T}(0, 0, 1), T(0.25))

        vertices = [(0, 0), (1, 0), (1, 1), (0, 1), (3, 1.5), (3.5, 1.5), (3.5, 2.5), (3, 2.5)]
        edges = [(1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5)]
        x2 = SVector{2, T}(1.75, 2)
        a = Tagged(Cuboid(T.((0, 0)), T.((1, 1))), t -> (4, 2, 1, 3)[t])
        b = Tagged(Cuboid(T.((3, 1.5)), T.((3.5, 2.5))), t -> (8, 6, 5, 7)[t])
        shape = PolylineShape{T}(vertices, edges; tags = 1:8)
        @test boundary_probe(shape, x2) == boundary_probe(union(a, b), x2)
        shape = PolylineShape{T}(vertices, edges; tags = 8:-1:1)
        @test boundary_probe(shape, x2)[1:3] == (T(1.25), SVector{2, T}(0.6, 0.8), 6)
        perm = [5:8; 1:4]
        shape = PolylineShape{T}(vertices, edges[perm]; tags = perm)
        @test boundary_probe(shape, x2) == boundary_probe(union(b, a), x2)
    end
end

@testset "Hidden cutter wall and exact rim projections" begin
    hc = HyperCloudCore
    v, f, tags = _l_prism()
    square, faces, cube_tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
    edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
    for T in (Float32, Float64)
        e = eps(T)
        a = Cuboid(T.((-1, -1)), T.((2, 2)))
        b = Cuboid(T.((0, 0)), (1 + e, one(T)))
        c = Cuboid(T.((-2, -2)), T.((3, 0.9375)))
        poly = PolylineShape{T}([(0, 0), (1 + e, 0), (1 + e, 1), (0, 1)], edges; tags = [3, 2, 4, 1])
        h = T(0.375)
        x = SVector{2, T}(0.875, 0.875)
        for cutter in (b, poly)
            geom = GeometricDomain(setdiff(a, Tagged(cutter, t -> 4 + t), Tagged(c, t -> 8 + t)))
            grid = ParticleGrid(geom, (h, h), ExponentialWeightFunction(one(T), T(2.5) * h), 1)
            nearby = findall(p -> norm(p - x) < T(0.24), grid.core.positions[1:grid.meta.N])
            @test length(nearby) == 1 && !grid.core.is_boundary[only(nearby)]
        end

        x = SVector{3, T}(1.125, 1.125, 1.0625)
        function rim_geometry(p)
            geom = GeometricDomain(TriangleSurface{T}(v, f[p]; tags = tags[p]))
            return (boundary_tag(geom.shape, x), hc._ghost_geometry(geom, x),
                    hc._reflect_inside(geom, x, zero(x), identity))
        end
        rim = rim_geometry(eachindex(f))
        @test isequal(rim, rim_geometry(reverse(eachindex(f))))
        @test rim == (3, (SVector{3, T}(0, 1, 0), T(0.125)), zero(x))

        chamber = Cuboid(T.((-1, -1, -1)), T.((2, 2, 2)))
        cube = Cuboid(T.((0, 0, 0)), T.((1, 1, 1)))
        mesh = TriangleSurface{T}(square, faces; tags = cube_tags)
        poly = PolylineShape{T}([(0, 0), (1, 0), (1, 1), (0, 1)], edges; tags = [3, 2, 4, 1])
        ext = Extruded(poly, 3, 0, 1; cap_tags = (5, 6))
        x = SVector(1 - 5e, T(0.5), 1 - 2e)
        n = SVector{3, T}(-1, 0, 0)
        for cutter in (cube, mesh, ext)
            geom = GeometricDomain(chamber - cutter)
            @test boundary_tag(geom.shape, x) == 2
            offset = cutter === cube ? 2e : 5e
            @test hc._ghost_geometry(geom, x) == (n, offset)
            expected = cutter === cube ? zero(x) : SVector(1 + 5e, x[2], x[3])
            @test hc._reflect_inside(geom, x, zero(x), identity) == expected
        end
    end
end

@testset "Extruded unions skip hidden side projections" begin
    for T in (Float32, Float64), cap in (one(T), one(T) - eps(T))
        a = PolylineShape{T}([(0, 0), (1, 0), (1, 1), (0, 1)],
                             [(1, 2), (2, 3), (3, 4), (4, 1)]; tags = [3, 2, 4, 1])
        b = Cuboid(T.((0.8125, 0)), T.((1.5, 1)))
        shape = complement(Extruded(union(a, b), 3, 0, cap))
        geom = GeometricDomain(shape; is_periodic = true, mins = (-1, -1, -1), maxs = (2, 2, 2), volume = T(25.5))
        x = SVector{3, T}(0.875, 0.5, 0.875)
        p = SVector(x[1], x[2], cap)
        h = T(0.375)
        grid = ParticleGrid(geom, (h, h, h), ExponentialWeightFunction(one(T), T(2.5) * h), 1)
        nearby = findall(q -> norm(q - x) < T(0.24), grid.core.positions[1:grid.meta.N])
        @test length(nearby) == 1
        if length(nearby) == 1
            i = only(nearby)
            @test (grid.core.positions[i], grid.core.is_boundary[i], grid.core.tags[i]) == (p, false, 0)
        end
        @test HyperCloudCore._ghost_geometry(geom, x) == (SVector{3, T}(0, 0, -1), cap - x[3])
        @test HyperCloudCore._reflect_inside(geom, x, zero(x), identity) == 2p - x
    end
end

@testset "Flat face subdivisions preserve reflection" begin
    for T in (Float32, Float64), refine in 0:1
        v, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.); refine)
        geom = GeometricDomain(TriangleSurface{T}(v, f; tags))
        z = T(0.5) - sqrt(eps(T)) / 4
        x = SVector(T(1.125), T(1.0625), z)
        lattice = SVector(one(T), one(T), z)
        @test HyperCloudCore._reflect_inside(geom, x, lattice, identity) == SVector(T(0.875), T(0.9375), z)
    end
end

@testset "Mesh face weights agree across BVH orders" begin
    hc = HyperCloudCore
    v, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
    for T in (Float32, Float64)
        box = TriangleSurface{T}(v, f; tags)
        visits = zeros(Int, length(f))
        count_projection(m, i, x) = (visits[i] += 1; hc._tri_closest(m, i, x))
        x = SVector{3, T}(0.25, 0.25, 0.25)
        anchor = hc._closest_candidates(box, x, hc._tri_closest, sum(abs, x), nothing)[1][2]
        hc._closest_query(box, x, count_projection)
        @test visits[anchor] == 1

        mesh = TriangleSurface{T}(_icosphere(1)...)
        x = SVector{3, T}(-2.448524, 0.46733773, 0.6464879)
        expected = T === Float32 ? SVector{3, T}(-0.962231, 0.15837489, 0.22142488) :
                                   SVector{3, T}(-0.9622309554050571, 0.15837478701675264, 0.22142496538933745)
        @test boundary_face_normal(mesh, x) == expected
        bvh = mesh.bvh
        for (i, l) in enumerate(bvh.left)
            l > 0 || reverse!(view(bvh.order, -l:(-l + bvh.count[i] - 1)))
        end
        @test boundary_face_normal(mesh, x) == expected
    end
end

@testset "Mesh corner ties agree with Cuboid" begin
    function check_ghosts(analytic, mesh, h::T, ::Val{D}; distances = true) where {T, D}
        spacing = ntuple(_ -> h, Val(D))
        wf = ExponentialWeightFunction(one(T), T(2.5) * h)
        a = ParticleGrid(GeometricDomain(analytic), spacing, wf, 1)
        m = ParticleGrid(GeometricDomain(mesh), spacing, wf, 1)
        match = _match(a, m, h)
        @test a.meta.N == m.meta.N
        @test all(>(0), match)
        @test a.core.is_boundary[match] == m.core.is_boundary[1:m.meta.N]
        ghosts = findall(@view m.core.is_boundary[1:m.meta.N])
        @test !isempty(ghosts)
        @test a.core.tags[match[ghosts]] == m.core.tags[ghosts]
        normal_error = maximum(j -> norm(a.core.normals[match[j]] - m.core.normals[j]), ghosts)
        @test normal_error <= 32eps(T)
        if distances
            distance_error = maximum(j -> abs(a.core.wall_distances[match[j]] - m.core.wall_distances[j]), ghosts)
            @test distance_error <= 32eps(T)
        end
        @test all(j -> iszero(a.core.wall_curvatures[match[j]]) && iszero(m.core.wall_curvatures[j]), ghosts)
        return a, m, match
    end

    for T in (Float32, Float64)
        h = T(0.01)
        a = T(0.1)
        loop = [(1, 2), (2, 3), (3, 4), (4, 1)]
        corners = SVector{2, T}[(-a, -a), (a, -a), (a, a), (-a, a)]
        tags = [3, 2, 4, 1]
        solid = Cuboid((-a, -a), (a, a))
        poly = PolylineShape(corners, loop; tags)

        @testset "Square obstacle on a symmetric lattice ($T)" begin
            channel = Cuboid(T.((-1, -0.5)), T.((1, 0.5)))
            obstacle = channel - PolylineShape(corners, loop; tags = tags .+ 4)
            analytic_grid, mesh_grid, match = check_ghosts(channel - Tagged(solid, t -> t + 4), obstacle, h, Val(2))
            @test all(1:mesh_grid.meta.N) do j
                p = analytic_grid.core.positions[match[j]]
                q = mesh_grid.core.positions[j]
                p == q && return true
                # The mesh can snap exactly to its selected face while the
                # cuboid nudges the projected point inside by round-off.
                return !mesh_grid.core.is_boundary[j] && iszero(signed_distance(obstacle, q)) &&
                       maximum(abs, p - q) <= 64eps(T) * max(one(T), maximum(abs, q))
            end
        end

        @testset "Forward-facing step ($T)" begin
            duct = Cuboid(T.((0, 0)), T.((3, 1)))
            lo, hi = T.((0.6, -1)), T.((4, 0.2))
            block = PolylineShape(SVector{2, T}[(lo[1], lo[2]), (hi[1], lo[2]), (hi[1], hi[2]), (lo[1], hi[2])],
                                  loop; tags = tags .+ 4)
            fluid = PolylineShape(SVector{2, T}[(0, 0), (0.6, 0), (0.6, 0.2), (3, 0.2), (3, 1), (0, 1)],
                                  [(i, mod1(i + 1, 6)) for i in 1:6]; tags = [3, 5, 8, 2, 4, 1])
            ref = duct - Tagged(Cuboid(lo, hi), t -> t + 4)
            check_ghosts(ref, duct - block, T(0.025), Val(2))
            # Compare the selected faces. The CSG also approximates the distance
            # around corners shared by the duct and the step block.
            check_ghosts(ref, fluid, T(0.025), Val(2); distances = false)
            q = SVector(lo[1] + h, nextfloat(hi[2] - h, 4))
            @test boundary_tag(ref, q) == boundary_tag(duct - block, q) == boundary_tag(fluid, q) == 5
        end

        @testset "Rotated square ($T)" begin
            θ = T(π / 6)
            R = SMatrix{2, 2}(cos(θ), sin(θ), -sin(θ), cos(θ))
            rotated = Rotated(solid, θ)
            mesh = PolylineShape([R * p for p in corners], loop; tags)
            # Sample a rotated lattice on both sides. Shift its x coordinate by
            # a few ulps to exercise the incident-face tie at an exterior vertex.
            for j in -12:12, i in -12:12
                x = R * SVector(prevfloat(i * h, 4), j * h)
                dr, _, tr, _, nr = boundary_probe(rotated, x)
                dm, _, tm, _, nm = boundary_probe(mesh, x)
                # Boundary membership at the rounding scale is tested separately.
                h / 4 < abs(dr) < 3h || continue
                @test tm == tr && norm(nm - nr) <= 16eps(T)
                @test abs(dm - dr) <= 16eps(T)
                @test iszero(boundary_hessian(mesh, x))
            end
        end

        @testset "Triangulated cube edges and corners ($T)" begin
            lo, hi = (-a, -a, -a), (a, a, a)
            v, f, tags3 = _box_mesh(lo, hi)
            mesh = TriangleSurface{T}(v, f; tags = tags3)
            box = Cuboid(lo, hi)
            outer = Cuboid(T.((-0.32, -0.16, -0.24)), T.((0.32, 0.16, 0.24)))
            check_ghosts(outer - Tagged(box, t -> t + 6),
                         outer - TriangleSurface{T}(v, f; tags = tags3 .+ 6), h, Val(3))

            for y in (zero(T), a + h, a - h)
                # Edge and vertex probes with unequal rounded plane distances.
                q = SVector(prevfloat(a + h, 4), a + h, y)
                dr, nr, tr, _, nfr = boundary_probe(box, q)
                dm, nm, tm, _, nfm = boundary_probe(mesh, q)
                @test tm == tr && nfm ≈ nfr && nm ≈ nr && dm ≈ dr
                @test iszero(boundary_hessian(mesh, q))
            end
        end

        @testset "Analytic rims ($T)" begin
            cyl = Cylinder(T.((0, 0, 0)), T.((0, 0, 0.1)), a)
            ext = Extruded(Ball(T.((0, 0)), a), 3, zero(T), a; cap_tags = (2, 3))
            for r in (prevfloat(a + h), prevfloat(a - h)), shape in (cyl, ext)
                q = SVector(r, zero(T), r > a ? a + h : a - h)
                @test boundary_tag(shape, q) == 1
                @test boundary_face_normal(shape, q) == SVector{3, T}(1, 0, 0)
            end
        end
    end
end

@testset "WallPoint face selection at scaled mesh corners" begin
    v, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
    p = SVector{2, Float32}[(0, 0), (1, 0), (1, 1), (0, 1)]
    seg = [(1, 2), (2, 3), (3, 4), (4, 1)]
    for scale in (1f-6, 1f-3, 1f0, 1f6)
        m = TriangleSurface{Float32}(scale * v, f; tags)
        poly = PolylineShape(scale * p, seg)
        for shape in (m, poly)
            _check_wall_faces(shape, scale / 12, x -> x[1] < 0 && x[2] < 0)
        end
    end
end

@testset "CAD curvature belongs to the selected patch" begin
    hc = HyperCloudCore
    v, f, tags = _cylinder_mesh(64, 2)
    normals = [iszero(hypot(x, y)) ? SVector(0., 0., z > 0 ? 1. : -1.) : 2SVector(x, y, 0.) for (x, y, z) in v]
    H = [2t * t' for t in (2SVector(-y, x, 0.) for (x, y, _) in v)]
    m = TriangleSurface(v, f; tags, normals, curvatures = H)
    pg = ParticleGrid(GeometricDomain(m), (0.1, 0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    c = pg.core
    i = findfirst(j -> c.is_boundary[j] && c.tags[j] == 3 && c.positions[j][3] > 1 &&
                         hypot(c.positions[j][1], c.positions[j][2]) > 0.5, 1:pg.meta.N)
    @test i !== nothing
    if i !== nothing
        wall = hc._ghost_wall_point(i, c.positions, c.normals, c.wall_distances, c.wall_curvatures, hc.GhostMotion(Val(3), Float64))
        @test wall.normal == SVector(0., 0., 1.) && iszero(tr(wall.hessian))
    end
    @test tr(boundary_hessian(m, SVector(0.55, 0., 0.5))) ≈ 2

    p, seg = _disc_poly(16)
    poly = PolylineShape(p, seg; tags = 1:16, curvatures = ones(16))
    @test all(s -> tr(boundary_hessian(poly, (p[s[1]] + p[s[2]]) / 2)) ≈ 1, seg)
    square = SVector{2, Float64}[(0, 0), (1, 0), (1, 1), (0, 1)]
    box = PolylineShape(square, [(1, 2), (2, 3), (3, 4), (4, 1)]; curvatures = ones(4))
    @test iszero(boundary_hessian(box, SVector(0.5, 0.)))
end

@testset "Curvature per element corner" begin
    hc = HyperCloudCore
    rng = MersenneTwister(11)
    msg(f) = try f(); "" catch e; e isa MeshDefectError ? sprint(showerror, e) : rethrow() end
    corners(fs, value) = [value(f, c) for f in eachindex(fs) for c in 1:3]
    wall(m, x) = x - signed_distance(m, x) * boundary_normal(m, x)
    relerr(H, Ha) = norm(H - Ha) / norm(Ha)

    # Sphere: on a smooth mesh the corner values of the vertices are the per-vertex input (bit for bit), and match the
    # analytic Hessian at the wall to the mesh accuracy
    R = 0.5
    vs, fs = _icosphere(3; radius = R)
    Hs(x) = (n = normalize(x); (I - n * n') / R)
    sv = TriangleSurface(vs, fs; curvatures = Hs.(vs))
    sc = TriangleSurface(vs, fs; corner_curvatures = corners(fs, (f, c) -> Hs(vs[fs[f][c]])))
    @test sc.corner_curvatures isa Vector{SMatrix{3, 3, Float64, 9}} && length(sc.corner_curvatures) == 3length(fs) &&
          sc.curvatures === nothing && sv.corner_curvatures === nothing
    band = [normalize(randn(rng, SVector{3, Float64})) * R * (1 + 0.2 * (2rand(rng) - 1)) for _ in 1:500]
    @test all(x -> boundary_hessian(sc, x) == boundary_hessian(sv, x), band)
    @test maximum(x -> (p = wall(sc, x); relerr(boundary_hessian(sc, p), Hs(p))), band) < 0.05
    # Torus: both principal curvatures from the exact corner values
    Rt, rt = 1.0, 0.3
    tv, tf = _torus(48, 16; R = Rt, r = rt)
    function Ht(x)
        ρ = hypot(x[1], x[2]); er = SVector(x[1], x[2], 0.0) / ρ; eu = SVector(-x[2], x[1], 0.0) / ρ
        n = normalize(x - Rt * er)
        return (I - n * n' - eu * eu') / rt + (dot(n, er) / (Rt + rt * dot(n, er))) * (eu * eu')
    end
    tc = TriangleSurface(tv, tf; corner_curvatures = corners(tf, (f, c) -> Ht(tv[tf[f][c]])))
    tband = map(1:500) do _
        u, v, s = 2π * rand(rng), 2π * rand(rng), rt * (0.4 * rand(rng) - 0.2)
        SVector((Rt + (rt + s) * cos(v)) * cos(u), (Rt + (rt + s) * cos(v)) * sin(u), (rt + s) * sin(v))
    end
    terr = map(x -> (p = wall(tc, x); relerr(boundary_hessian(tc, p), Ht(p))), tband)
    @test sort(terr)[end ÷ 2] < 0.05 && maximum(terr) < 0.08      # (second order: 0.042 / 0.060 here, 0.011 / 0.015 at 96 × 32)

    # A flat face meeting a half cylinder at a tangent seam: one value per side. The flat side is exactly zero; one
    # value per vertex (the mean of the two sides, as a reader would have to give) puts half the curvature on it (shown in
    # the middle layers: a vertex on the crease of an end cap falls back to the fitted operator).
    a, r = 1.0, 0.5
    v, f, tags = _stadium_mesh(8, 8, 4; a, r)
    K = corners(f, (e, c) -> _stadium_corner(v[f[e][c]], tags[e]; a, r))
    m = TriangleSurface(v, f; tags, corner_curvatures = K)
    Hv = [sum(K[3(e - 1) + c] for e in eachindex(f), c in 1:3 if f[e][c] == i) / count(e -> i in e, f) for i in eachindex(v)]
    mv = TriangleSurface(v, f; tags, curvatures = Hv)
    flat = [SVector(a - 0.05 - 0.1rand(rng), 0.3 + 0.4rand(rng), s * (r + δ)) for s in (-1, 1) for δ in (0.02, -0.02) for _ in 1:20]
    @test all(x -> boundary_tag(m, x) == 1 && iszero(boundary_hessian(m, x)), flat)
    @test minimum(x -> norm(boundary_hessian(mv, x)), flat) > 0.1
    arc = [(θ = π * rand(rng); ρ = r * (1 + 0.04 * (2rand(rng) - 1)); SVector(a + ρ * sin(θ), 0.1 + 0.8rand(rng), ρ * cos(θ))) for _ in 1:200]
    # (the linear interpolation of n n' between corners 22.5° apart: sin²(11.25°) √2 = 0.054 at the midpoints)
    @test maximum(x -> (p = wall(m, x); relerr(boundary_hessian(m, p), _stadium_corner(p, 2; a, r))), arc) < 0.06
    @test all(x -> iszero(boundary_hessian(m, x)), [SVector(a + 0.3, y, 0.1) for y in (-0.05, 1.05)])   # (the end caps)
    # The corner values are used regardless of the crease angle, the CAD normals and `smooth_normals`: at a centroid
    # the Hessian is the mean of the corners
    cen = [sum(v[i] for i in t) / 3 + 0.01 * m.fnormal[e] for (e, t) in enumerate(f)]
    @test all(e -> boundary_hessian(m, cen[e]) ≈ (K[3e - 2] + K[3e - 1] + K[3e]) / 3, eachindex(f))
    normals = [i > length(v) - 2 ? SVector(0.0, 1.0, 0.0) : normalize(SVector(x - clamp(x, -a, a), 0.0, z)) for (i, (x, _, z)) in enumerate(v)]
    for kw in ((; crease_angle = 0), (; smooth_normals = false), (; normals))
        m2 = TriangleSurface(v, f; tags, corner_curvatures = K, kw...)
        @test all(x -> boundary_hessian(m2, x) == boundary_hessian(m, x), cen)
    end
    # A 3 × nt matrix of matrices is the same input
    @test TriangleSurface(v, f; tags, corner_curvatures = reshape(K, 3, :)).corner_curvatures == m.corner_curvatures
    # Float32
    m32 = TriangleSurface{Float32}(v, f; tags, corner_curvatures = K)
    @test m32.corner_curvatures isa Vector{SMatrix{3, 3, Float32, 9}}
    x32 = SVector{3, Float32}(arc[1])
    @test boundary_hessian(m32, x32) isa SMatrix{3, 3, Float32, 9} && isapprox(boundary_hessian(m32, x32), boundary_hessian(m, arc[1]); rtol = 1e-4)
    @test all(x -> iszero(boundary_hessian(m32, SVector{3, Float32}(x))), flat)
    # serial = threaded (the queries share no scratch), no allocation, input copied and never written
    pts = [flat; arc; cen]
    serial = [boundary_hessian(m, x) for x in pts]
    threaded = similar(serial)
    Threads.@threads for i in eachindex(pts)
        threaded[i] = boundary_hessian(m, pts[i])
    end
    @test threaded == serial
    @test _probe_alloc(m, arc[1]) == _probe_alloc(mv, arc[1]) && _probe_alloc(m32, x32) == _probe_alloc(TriangleSurface{Float32}(v, f; tags), x32)
    Base.JLOptions().check_bounds == 1 || @test _probe_alloc(m, arc[1]) == 0 && _probe_alloc(m32, x32) == 0   # (bounds checks keep the search stack on the heap)
    Kin = Matrix.(K)
    mi = TriangleSurface(v, f; tags, corner_curvatures = Kin)
    stored = copy(mi.corner_curvatures)
    foreach(k -> fill!(k, 7.0), Kin)
    @test [boundary_hessian(mi, x) for x in pts] == serial && mi.corner_curvatures == stored
    # An already typed input vector is copied too: replacing its entries afterwards changes nothing
    Kt = copy(K)
    @test Kt isa Vector{SMatrix{3, 3, Float64, 9}}
    mt = TriangleSurface(v, f; tags, corner_curvatures = Kt)
    fill!(Kt, SMatrix{3, 3}(7.0I))
    @test mt.corner_curvatures !== Kt && mt.corner_curvatures == K && [boundary_hessian(mt, x) for x in pts] == serial
    # Wall points of a cloud: zero curvature on the flats, about 1/r across the half cylinders (the stored curvature is
    # the selected wall Hessian projected into the tangent basis of the stored normal)
    pg = ParticleGrid(GeometricDomain(m), (0.1, 0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    c = pg.core
    motion = hc.GhostMotion(Val(3), Float64)
    wp(i) = hc._ghost_wall_point(i, c.positions, c.normals, c.wall_distances, c.wall_curvatures, motion)
    on(tag) = [i for i in 1:pg.meta.N if c.is_boundary[i] && c.tags[i] == tag]
    @test !isempty(on(1)) && all(i -> iszero(wp(i).hessian), on(1))
    @test !isempty(on(2)) && all(i -> isapprox(tr(wp(i).hessian), 1 / r; rtol = 0.1), on(2))

    # 2-D: the stadium outline, one number per segment end
    P, seg, stags = _stadium_outline(8, 8; a, r)
    κ = [Float64(stags[s] == 2) / r for s in eachindex(seg) for _ in 1:2]
    p2 = PolylineShape(P, seg; tags = stags, corner_curvatures = κ)
    @test p2.corner_curvatures == κ && p2.corner_curvatures !== κ && p2.ccurv[1] == (0.0, 0.0)
    @test PolylineShape(P, seg; tags = stags, corner_curvatures = reshape(κ, 2, :)).ccurv == p2.ccurv
    κv = [(Float64(stags[mod1(k - 1, length(seg))] == 2) + Float64(stags[k] == 2)) / 2r for k in eachindex(P)]
    pv2 = PolylineShape(P, seg; tags = stags, curvatures = κv)
    flat2 = [SVector(a - 0.05 - 0.1rand(rng), s * (r + δ)) for s in (-1, 1) for δ in (0.02, -0.02) for _ in 1:20]
    @test all(x -> iszero(boundary_hessian(p2, x)), flat2) && minimum(x -> norm(boundary_hessian(pv2, x)), flat2) > 0.1
    arc2 = [(θ = π * rand(rng); ρ = r * (1 + 0.04 * (2rand(rng) - 1)); SVector(a + ρ * sin(θ), ρ * cos(θ))) for _ in 1:200]
    @test all(x -> tr(boundary_hessian(p2, x)) ≈ 1 / r, arc2)
    @test all(x -> tr(boundary_hessian(PolylineShape(P, seg; tags = stags, corner_curvatures = κ, crease_angle = 0), x)) ≈ 1 / r, arc2[1:20])
    p32 = PolylineShape{Float32}(P, seg; tags = stags, corner_curvatures = κ)
    @test p32.corner_curvatures isa Vector{Float32} && boundary_hessian(p32, SVector{2, Float32}(arc2[1])) isa SMatrix{2, 2, Float32, 4}
    @test _probe_alloc(p2, arc2[1]) == _probe_alloc(pv2, arc2[1])
    Base.JLOptions().check_bounds == 1 || @test _probe_alloc(p2, arc2[1]) == 0 && _probe_alloc(p32, SVector{2, Float32}(arc2[1])) == 0
    # Distinct ends: the start of a segment at 2s - 1, its end at 2s. On the unit square (segment 1 from (0, 0) to
    # (1, 0) with 1 and 2) the Hessian at x = 0.25 is 1.25 (1.75 with the pair swapped); the shared vertex (1, 0) ends
    # segment 1 (tag 1, value 2) and starts segment 2 (tag 2, value 3), and each side interpolates its own value
    q = SVector{2, Float64}[(0, 0), (1, 0), (1, 1), (0, 1)]
    sq = PolylineShape(q, [(1, 2), (2, 3), (3, 4), (4, 1)]; tags = [1, 2, 3, 4], corner_curvatures = collect(1.0:8.0))
    for (x, tag, h) in ((SVector(0.25, -0.5), 1, 1.25), (SVector(0.75, -0.5), 1, 1.75), (SVector(0.95, 0.02), 1, 1.95),
                        (SVector(1.02, 0.05), 2, 3.05), (SVector(1.5, 0.25), 2, 3.25), (SVector(0.25, 1.5), 3, 5.75))
        @test boundary_tag(sq, x) == tag && tr(boundary_hessian(sq, x)) ≈ h
    end

    # Load checks: one of the two keywords, one finite (symmetric) value per corner
    @test occursin("give one of them, not both", msg(() -> TriangleSurface(v, f; tags, curvatures = Hv, corner_curvatures = K)))
    @test occursin("give one of them, not both", msg(() -> PolylineShape(P, seg; curvatures = κv, corner_curvatures = κ)))
    n3 = "one per element corner required (3 × $(length(f)) = $(3length(f)))"
    for bad in (K[2:end], reshape(K, :, 3), K[1], Dict(1 => K[1]))
        @test occursin(n3, msg(() -> TriangleSurface(v, f; tags, corner_curvatures = bad)))
    end
    @test occursin("one per element corner required (2 × $(length(seg))", msg(() -> PolylineShape(P, seg; corner_curvatures = κ[2:end])))
    bad = Any[K...]; bad[4] = fill(NaN, 3, 3); bad[5] = ones(2, 2); bad[7] = [0 1 0; 0 0 0; 0 0 0]
    report = msg(() -> TriangleSurface(v, f; tags, corner_curvatures = bad))
    @test occursin("2 invalid or non-finite CAD corner curvature(s) (element, corner): at (2.0, 1.0), (2.0, 2.0)", report) &&
          occursin("1 non-symmetric CAD corner curvature matrix/matrices (element, corner): at (3.0, 1.0)", report)
    @test occursin("1 invalid or non-finite CAD corner curvature(s) (element, corner): at (1.0, 2.0)",
                   msg(() -> PolylineShape(P, seg; corner_curvatures = [0.0; Inf; κ[3:end]])))
end

@testset "Mesh moments for used vertices and separated components" begin
    v, f, _ = _box_mesh((0., 0., 0.), (1., 1., 1.))
    p = SVector{2, Float64}[(0, 0), (1, 0), (1, 1), (0, 1)]
    seg = [(1, 2), (2, 3), (3, 4), (4, 1)]
    for (shape, points, elems) in ((TriangleSurface, v, f), (PolylineShape, p, seg))
        for T in (Float32, Float64)
            m = shape([T.(x) for x in points], elems)
            unused = shape([T.(x) for x in [points; [zero(points[1]) .+ 1e6]]], elems)
            @test (m.volume, m.centroid, m.second) == (unused.volume, unused.centroid, unused.second)
            @test diag(m.second) ≈ zero(m.centroid) .+ T(1 / 12)
        end
        # A separation along x leaves the transverse moments unchanged.
        shift = Base.setindex(zero(points[1]), 1e8, 1)
        m = shape([points; [x + shift for x in points]], [elems; [e .+ length(points) for e in elems]])
        @test m.volume ≈ 2
        @test m.centroid ≈ zero(shift) .+ 0.5 + shift / 2
        @test m.second[1, 1] ≈ 0.5e16 && all(x -> x ≈ 1 / 6, diag(m.second)[2:end])
        diagonal = zero(shift) .+ 1e8
        separated = shape([points; [x + diagonal for x in points]], [elems; [e .+ length(points) for e in elems]])
        @test separated.volume ≈ 2
        @test separated.second ≈ Diagonal(zero(shift) .+ 1 / 6) + diagonal * diagonal' / 2
    end
end

@testset "Static input arrays for surface meshes" begin
    v, f, _ = _box_mesh((0., 0., 0.), (1., 1., 1.))
    p = SVector{2, Float64}[(0, 0), (1, 0), (1, 1), (0, 1)]
    seg = [(1, 2), (2, 3), (3, 4), (4, 1)]
    for (shape, points, elems) in ((TriangleSurface, v, f), (PolylineShape, p, seg))
        D, n = length(first(points)), length(points)
        for (a, b) in ((SVector{n}(points), elems), (points, SVector{length(elems)}(elems)),
                       (SMatrix{D, n}(hcat(points...)), elems))
            m = shape(a, b)
            @test m.vertices isa Vector && m.vertices == points && shape_volume(m) ≈ 1
        end
    end
end

@testset "Angle-weighted mesh vertex pseudonormal" begin
    v, f, tags = _box_mesh((0., 0., 0.), (1., 1., 1.))
    a, b, c = first(f)
    # Split one triangle through its interior. The corner gains an incident
    # triangle on this side without changing the solid angle of any face.
    j = length(v) + 1
    push!(v, (v[a] + v[b] + v[c]) / 3)
    m = TriangleSurface(v, [(a, b, j), (b, c, j), (c, a, j), f[2:end]...]; tags = [fill(tags[1], 3); tags[2:end]])
    @test boundary_normal(m, SVector(0., 0., 0.)) ≈ normalize(SVector(-1., -1., -1.))
end
