# The public extension points of `AbstractShape` (`boundary_probe`, `boundary_face_normal`, `boundary_hessian`) and the
# `Cylinder` / `Extruded` primitives
using Test, HyperCloudCore, StaticArrays, LinearAlgebra, Random

# A shape that knows only its signed distance: everything else from the package's fallbacks (finite differences)
struct _SDFOnly{D, T, S} <: AbstractShape{D, T}
    shape::S
end
_SDFOnly(s::AbstractShape{D, T}) where {D, T} = _SDFOnly{D, T, typeof(s)}(s)
HyperCloudCore.signed_distance(s::_SDFOnly{D, T}, x::SVector{D, T}) where {D, T} = signed_distance(s.shape, x)
HyperCloudCore.bounding_box(s::_SDFOnly) = bounding_box(s.shape)

# A disc of radius 0.5 that supplies its own curvature (a marker: 7 / r instead of 1 / r) and its own probe
struct _CurvedDisc <: AbstractShape{2, Float64} end
HyperCloudCore.signed_distance(::_CurvedDisc, x::SVector{2, Float64}) = norm(x) - 0.5
HyperCloudCore.bounding_box(::_CurvedDisc) = (SVector(-0.5, -0.5), SVector(0.5, 0.5))
HyperCloudCore.boundary_hessian(::_CurvedDisc, x::SVector{2, Float64}) = (u = normalize(x); 7 * (I - u * u') / norm(x))
const _PROBES = Ref(0)
function HyperCloudCore.boundary_probe(::_CurvedDisc, x::SVector{2, Float64})
    _PROBES[] += 1
    return (norm(x) - 0.5, normalize(x), 1, nothing, normalize(x))
end

@testset "shape extension points" begin
    BCD = Dict{Int, AbstractBoundaryCondition}
    # The defaults: one probe of a leaf is its four functions; a composite takes its active piece's tuple
    box = Cuboid((0.0, 0.0), (1.0, 1.0))
    for x in (SVector(1.2, 1.3), SVector(0.5, 0.1), SVector(-0.2, 0.5))
        φ, n, tag, pc, nf = boundary_probe(box, x)
        @test (φ, n, tag, pc, nf) == (signed_distance(box, x), boundary_normal(box, x), boundary_tag(box, x), nothing,
                                      boundary_face_normal(box, x))
    end
    @test boundary_face_normal(box, SVector(1.2, 1.3)) == SVector(0.0, 1.0)            # behind the corner: the face of the tag
    @test boundary_normal(box, SVector(1.2, 1.3)) ≈ normalize(SVector(0.2, 0.3))
    diamond = Translated(Rotated(Cuboid((-0.1, -0.1), (0.1, 0.1)), π / 4), (0.5, 0.5))
    chan = box - Tagged(diamond, t -> t + 4)
    x = SVector(0.5, 0.5 + 0.1 * sqrt(2) + 0.05)                 # in front of the top corner of the diamond (inside the region)
    @test boundary_probe(chan, x)[3] >= 5 && boundary_face_normal(chan, x) == boundary_probe(chan, x)[5]
    @test boundary_face_normal(complement(box), SVector(1.2, 1.3)) == -boundary_face_normal(box, SVector(1.2, 1.3))
    @test boundary_hessian(box, SVector(0.5, 0.0)) == zero(SMatrix{2, 2, Float64, 4})
    @test boundary_hessian(Ball((0.0, 0.0), 0.5), SVector(0.5, 0.0)) ≈ SMatrix{2, 2}(0.0, 0.0, 0.0, 2.0)

    # A shape of your own: its probe is what the wall geometry uses, its curvature reaches `WallPoint.hessian`
    disc = _CurvedDisc()
    _PROBES[] = 0
    n, φ = wall_geometry(GeometricDomain(disc), SVector(0.3, 0.45))
    @test _PROBES[] > 0 && n == normalize(SVector(0.3, 0.45)) && φ == norm(SVector(0.3, 0.45)) - 0.5
    eq0 = LinearAdvection(((0.0,), (0.0,)), Float64)
    kt(eq, U, wall) = (tw = SVector(-wall.normal[2], wall.normal[1]); State{1, Float64}(tw' * wall.hessian * tw))
    for (shape, tag, κ) in ((Cuboid((-1.0, -1.0), (1.0, 1.0)) - Tagged(disc, 5), 5, -14.0),   # an obstacle: -7/r
                            (disc, 1, 14.0))                                                 # the region inside: +7/r
        bcs = BCD(t => MirrorBC(kt) for t in (tag == 5 ? (1:5) : (1:1)))
        pg  = ParticleGrid(GeometricDomain(shape; bc_map = bcs), (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
        buf = copy(pg.rhos)
        MirrorBC(kt)(pg, buf, tag, nothing, eq0, 0.0)
        ghosts = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] == tag]
        @test !isempty(ghosts) && maximum(i -> abs(buf[i][1] - κ), ghosts) < 1e-10
    end
    # (the package's own finite differences give the true 1/r of the same disc)
    @test boundary_hessian(_SDFOnly(Ball((0.0, 0.0), 0.5)), SVector(0.5, 0.0)) ≈ SMatrix{2, 2}(0.0, 0.0, 0.0, 2.0) atol = 1e-5

    # Cylinder: an arbitrary axis against its definition
    rng = MersenneTwister(4)
    a, k, L, R = SVector(0.1, -0.2, 0.3), normalize(SVector(1.0, 2.0, -0.5)), 1.5, 0.4
    cyl = Cylinder(Tuple(a), Tuple(a + L * k), R)
    function cyl_exact(x)                                       # signed distance, tag, face normal by the definition
        z  = dot(x - a, k); r = x - a - z * k; ρ = norm(r)
        qs, ql, qh = ρ - R, -z, z - L
        φ  = sqrt(max(qs, 0)^2 + max(max(ql, qh), 0)^2) + min(max(qs, ql, qh), 0)
        m  = max(qs, ql, qh)
        tag = m == qs ? 1 : m == ql ? 2 : 3
        return φ, tag, (tag == 1 ? r / ρ : tag == 2 ? -k : k), sum(abs2, r) <= R^2 && 0 <= z <= L
    end
    fd = _SDFOnly(cyl)
    nbad = zeros(Int, 5)
    for _ in 1:20_000
        x = a + 1.2 * L * (2 * rand(rng, SVector{3, Float64}) .- 0.5)
        φ, tag, nf, inside = cyl_exact(x)
        nbad[1] += !isapprox(signed_distance(cyl, x), φ; atol = 1e-14)
        nbad[2] += HyperCloudCore._inside(cyl, x) != inside
        nbad[3] += boundary_tag(cyl, x) != tag
        nbad[4] += !isapprox(boundary_face_normal(cyl, x), nf; atol = 1e-12)
        # the normal is the gradient of the distance (finite differences away from the rims and the axis)
        nbad[5] += abs(φ) > 0.02 && !isapprox(boundary_normal(cyl, x), boundary_normal(fd, x); atol = 1e-6) &&
                   norm(x - a - dot(x - a, k) * k) > 0.05 && abs(norm(x - a - dot(x - a, k) * k) - R) > 1e-3
    end
    @test nbad == zeros(Int, 5)
    @test shape_volume(cyl) ≈ π * R^2 * L
    @test isapprox(shape_volume(fd), shape_volume(cyl); rtol = 2e-3)                    # the lattice integration of the same region
    lo, hi = bounding_box(cyl)
    @test all(lo .<= min.(a, a + L * k)) && all(hi .>= max.(a, a + L * k))
    @test all(x -> !HyperCloudCore._inside(cyl, x) || all(lo .<= x .<= hi), (a + 1.2 * L * (2 * rand(rng, SVector{3, Float64}) .- 0.5) for _ in 1:5000))
    # curvature: 1/R across the axis on the mantle (concave seen from inside), zero along it and on the caps
    xm = a + 0.7 * k + R * normalize(cross(k, SVector(0.0, 0.0, 1.0)))
    H  = boundary_hessian(cyl, xm)
    u  = normalize(cross(k, SVector(0.0, 0.0, 1.0))); t = cross(k, u)
    @test t' * H * t ≈ 1 / R && abs(k' * H * k) < 1e-14 && abs(u' * H * u) < 1e-14
    @test boundary_hessian(cyl, a + 0.1 * u) == zero(SMatrix{3, 3, Float64, 9})
    @test boundary_hessian(complement(cyl), xm) ≈ -H
    # behind a rim: the face the point is farther outside of names the tag and the face normal (Cuboid's rule)
    ca = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5)
    @test boundary_probe(ca, SVector(0.7, 0.0, 1.1))[[3, 5]] == (1, SVector(1.0, 0.0, 0.0)) &&
          boundary_probe(ca, SVector(0.7, 0.0, 1.1))[1] ≈ sqrt(0.2^2 + 0.1^2)
    @test boundary_probe(ca, SVector(0.6, 0.0, 1.3))[[3, 5]] == (3, SVector(0.0, 0.0, 1.0))
    @test boundary_probe(ca, SVector(0.0, 0.6, -0.1))[3] == 1                             # a tie: the lowest tag
    @test boundary_normal(ca, SVector(0.7, 0.0, 1.1)) ≈ normalize(SVector(0.2, 0.0, 0.1))
    @test signed_distance(ca, SVector(0.0, 0.0, 0.5)) == -0.5 && signed_distance(ca, SVector(0.0, 0.0, 0.9)) ≈ -0.1
    @test_throws ArgumentError Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    @test_throws ArgumentError Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    # open: no caps, unbounded along the axis
    co = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5; open = true)
    @test signed_distance(co, SVector(0.1, 0.0, 7.0)) ≈ -0.4 && boundary_tag(co, SVector(0.0, 0.0, -3.0)) == 1
    @test bounding_box(co) == (SVector(-0.5, -0.5, -Inf), SVector(0.5, 0.5, Inf)) && shape_volume(co) == Inf
    # Float32
    c32 = Cylinder((0f0, 0f0, 0f0), (0f0, 0f0, 1f0), 0.5f0)
    @test c32 isa Cylinder{Float32} && boundary_probe(c32, SVector(0.7f0, 0f0, 0.5f0))[1] ≈ 0.2f0 &&
          boundary_hessian(c32, SVector(0.5f0, 0f0, 0.5f0)) isa SMatrix{3, 3, Float32}

    # Extruded: a 2-D box along z is the 3-D box (tags, normals and face normals; distances to round-off), also at the
    # lattice ties of the edges and corners
    e = Extruded(Cuboid((0.0, 0.0), (1.0, 1.0)), 3, 0.0, 1.0)
    b = Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    pts = vcat([3 * rand(rng, SVector{3, Float64}) .- 1 for _ in 1:20_000], vec([SVector(p) for p in Iterators.product(-0.5:0.25:1.5, -0.5:0.25:1.5, -0.5:0.25:1.5)]))
    @test all(x -> signed_distance(e, x) ≈ signed_distance(b, x) && boundary_tag(e, x) == boundary_tag(b, x) &&
                   boundary_normal(e, x) ≈ boundary_normal(b, x) && boundary_face_normal(e, x) == boundary_face_normal(b, x) &&
                   HyperCloudCore._inside(e, x) == HyperCloudCore._inside(b, x), pts)
    @test shape_volume(e) == 1.0 && bounding_box(e) == bounding_box(b)
    # ... a disc along each axis is the cylinder (2-D coordinates: the other axes in increasing order)
    for ax in 1:3
        ex = Extruded(Ball((0.2, -0.1), 0.5), ax, -0.3, 0.9; cap_tags = (2, 3))
        c0, c1 = ntuple(d -> d == ax ? -0.3 : (ax == 1 ? (0.2, -0.1)[d - 1] : d < ax ? (0.2, -0.1)[d] : (0.2, -0.1)[d - 1]), 3),
                 ntuple(d -> d == ax ? 0.9 : (ax == 1 ? (0.2, -0.1)[d - 1] : d < ax ? (0.2, -0.1)[d] : (0.2, -0.1)[d - 1]), 3)
        cx = Cylinder(c0, c1, 0.5)
        @test all(1:5000) do _
            x = 2 * rand(rng, SVector{3, Float64}) .- 0.8
            isapprox(signed_distance(ex, x), signed_distance(cx, x); atol = 1e-14) && boundary_tag(ex, x) == boundary_tag(cx, x) &&
                boundary_normal(ex, x) ≈ boundary_normal(cx, x) && boundary_face_normal(ex, x) ≈ boundary_face_normal(cx, x) &&
                isapprox(boundary_hessian(ex, x), boundary_hessian(cx, x); atol = 1e-12)
        end
        @test shape_volume(ex) ≈ shape_volume(cx)
    end
    # ... the curvature of the cross-section, also one the 2-D shape supplies itself; caps have none
    ec = Extruded(disc, 1, 0.0, 2.0)
    @test boundary_hessian(ec, SVector(1.0, 0.5, 0.0)) ≈ SMatrix{3, 3}(0.0, 0, 0, 0, 0, 0, 0, 0, 14.0)
    @test boundary_hessian(ec, SVector(0.01, 0.1, 0.0)) == zero(SMatrix{3, 3, Float64, 9})
    @test boundary_tag(ec, SVector(1.0, 0.0, 0.7)) == 1 && boundary_tag(ec, SVector(-0.1, 0.0, 0.1)) == 5 &&
          boundary_tag(ec, SVector(2.2, 0.0, 0.1)) == 6
    # ... unbounded (no caps), and the checks
    eo = Extruded(Ball((0.0, 0.0), 0.5), 3)
    @test signed_distance(eo, SVector(0.0, 0.1, 1e6)) ≈ -0.4 && shape_volume(eo) == Inf && bounding_box(eo)[2][3] == Inf
    @test_throws ArgumentError Extruded(box, 4, 0.0, 1.0)
    @test_throws ArgumentError Extruded(box, 3, 1.0, 0.0)
    @test_throws ArgumentError Extruded(box, 3, 0.0, 1.0; cap_tags = (0, 6))
    @test_throws ArgumentError Extruded(Moving(box, translating((1.0, 0.0))), 3, 0.0, 1.0)

    # In a grid: a cylinder in a box and the same region as an extruded disc give the same cloud, tags and wall data
    h  = 0.1
    wf = ExponentialWeightFunction(1.0, 2.5h)
    canvas = Cuboid((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))
    g1 = GeometricDomain(canvas - Tagged(Cylinder((0.0, 0.0, -1.0), (0.0, 0.0, 2.0), 0.3), 7))
    g2 = GeometricDomain(canvas - Tagged(Extruded(Ball((0.0, 0.0), 0.3), 3, -1.0, 2.0), 7))
    p1, p2 = ParticleGrid(g1, (h, h, h), wf, 1), ParticleGrid(g2, (h, h, h), wf, 1)
    N = p1.meta.N
    @test N == p2.meta.N && p1.core.positions[1:N] == p2.core.positions[1:N] && p1.core.tags[1:N] == p2.core.tags[1:N]
    @test maximum(i -> norm(p1.core.normals[i] - p2.core.normals[i]), 1:N) < 1e-12
    @test maximum(i -> norm(p1.core.wall_curvatures[i] - p2.core.wall_curvatures[i]), 1:N) < 1e-10
    ghosts7 = [i for i in 1:N if p1.core.tags[i] == 7 && 0 < p1.core.positions[i][3] < 1]   # (not behind the canvas too)
    @test !isempty(ghosts7) && all(ghosts7) do i
        n = p1.core.normals[i]
        Hs = HyperCloudCore._decode_curvature(p1.core.wall_curvatures[i], n)
        t  = normalize(cross(n, SVector(0.0, 0.0, 1.0)))
        t' * Hs * t ≈ -1 / 0.3                            # the obstacle is convex seen from the region
    end
end

@testset "Cylinder axis and transverse bounds" begin
    for T in (Float32, Float64), axis in ((2, 2, 2), (3, -2, 4), (5, 1, 0))
        c = Cylinder{T}((0, 0, 0), axis, 0.3)
        for t in (T(0.25), T(0.5), T(0.75))
            x = t * SVector{3, T}(axis)
            n, d = wall_geometry(GeometricDomain(c), x)
            @test d ≈ -T(0.3) && abs(dot(n, c.axis)) <= 8eps(T)
        end
    end
    for (T, tilt) in ((Float32, 1f-4), (Float64, 1e-9))
        c = Cylinder{T}((0, 0, 0), (1, tilt, 0), 1)
        p = normalize(SVector{3, T}(-tilt, 1, 0))
        @test all(bounding_box(c)[1] .<= p .<= bounding_box(c)[2])
    end
end

function _rim_wall_curvatures(shape, tag = 1)
    pg = ParticleGrid(GeometricDomain(shape), (0.1, 0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    c = pg.core
    motion = HyperCloudCore.GhostMotion(Val(3), Float64)
    return [tr(HyperCloudCore._ghost_wall_point(i, c.positions, c.normals, c.wall_distances, c.wall_curvatures, motion).hessian)
            for i in 1:pg.meta.N if c.is_boundary[i] && c.tags[i] == tag && !(0 < c.positions[i][3] < 1)]
end

@testset "WallPoint curvature at a prism rim" begin
    for shape in (Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5),
                  Extruded(Ball((0.0, 0.0), 0.5), 3, 0.0, 1.0))
        k = _rim_wall_curvatures(shape)
        @test !isempty(k) && all(h -> isapprox(h, 2.0; atol = 1e-10), k)
    end
end

include("shape_helpers.jl")

@testset "WallPoint face selection at scaled prism rims" begin
    for scale in (1f-6, 1f-4, 1f0, 1f6)
        for shape in (Cylinder{Float32}((0, 0, 0), (0, 0, scale), scale / 2),
                      Extruded(Ball((0f0, 0f0), scale / 2), 3, 0f0, scale))
            _check_wall_faces(shape, scale / 20, x -> x[3] > scale && hypot(x[1], x[2]) > scale / 2)
        end
    end
end

@testset "Cylinder parameters after conversion" begin
    for (a, b, r) in (((0, 0, 0), (0, 0, 1), Inf), ((0, 0, 0), (0, 0, Inf), 1),
                     ((NaN, 0, 0), (0, 0, 1), 1), ((0, 0, 0), (0, 0, 1), 1e-80),
                     ((0, 0, 0), (0, 0, 1), 1e80), ((0, 0, 0), (0, 0, 1e80), 1))
        @test_throws ArgumentError Cylinder{Float32}(a, b, r)
    end
end
