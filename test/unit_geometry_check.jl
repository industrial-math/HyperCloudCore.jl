# The rib/slot widths follow the measured stage 4 table (h = 1, R = 2.5).
# Shape generators _box_mesh and _disc_poly are shared with unit_surface_shapes.jl.
function _screen_rect(::Type{T}, lo, hi; tags = 1:4) where {T}
    a, b = lo
    c, d = hi
    return PolylineShape{T}([(a, b), (c, b), (c, d), (a, d)], [(1, 2), (2, 3), (3, 4), (4, 1)]; tags)
end

function _screen_box(lo, hi, tag_offset)
    v, f, tags = _box_mesh(lo, hi)
    return TriangleSurface(v, f; tags = tags .+ tag_offset)
end

_screen(shape, dx = 1, R = 2.5; kwargs...) = check_geometry(GeometricDomain(shape; volume = 1), dx, R; kwargs...)
_geometry_findings(report, code) = filter(f -> f.code == code, report.findings)
_geometry_warnings(report) = filter(f -> f.severity != :info, report.findings)

@testset "Bounded mesh first hit" begin
    for T in (Float32, Float64), D in (2, 3)
        lo, hi = ntuple(_ -> -2, D), ntuple(_ -> 2, D)
        box = Cuboid(T.(lo), T.(hi))
        mesh = if D == 2
            _screen_rect(T, lo, hi)
        else
            v, f, tags = _box_mesh(lo, hi)
            TriangleSurface{T}(v, f; tags)
        end
        origin = Space{D, T}(ntuple(d -> d == 1 ? -5 : T(0.3), D))
        n = Space{D, T}(ntuple(d -> T(d == 1), D))
        hit = HyperCloudCore._first_surface_hit(mesh, origin, n, T(3))
        @test hit.distance == signed_distance(box, origin)
        @test hit.normal_sign == -1
        @test hit.facet > 0
        @test HyperCloudCore._first_surface_hit(mesh, origin, n, T(2.99)) === nothing
        @test HyperCloudCore._first_surface_hit(mesh, origin, -n, T(8)) === nothing
        @test HyperCloudCore._first_surface_hit(mesh, origin, n, T(7); after = T(3)).distance == 7
        @test HyperCloudCore._first_surface_hit(mesh, origin + 3n, n, T(4); skip = hit.facet).normal_sign == 1
        @test HyperCloudCore._first_surface_hit(mesh, zero(origin), n, T(2)).distance == 2
        # A ray in the plane of a face, starting outside its transverse extent.
        tangent = Space{D, T}(ntuple(d -> d == 2 ? one(T) : zero(T), D))
        @test HyperCloudCore._first_surface_hit(mesh, origin, tangent, T(9)) === nothing
    end
end

@testset "Exposed geometry surface screen" begin
    for T in (Float32, Float64)
        canvas = Cuboid{2, T}((-30, -30), (30, 30))
        # Through the plate thickness the ray is in solid. Between the plates it is in fluid.
        a = Tagged(_screen_rect(T, (-4, -10), (-2, 10)), tag -> tag + 10)
        b = Tagged(_screen_rect(T, (0, -10), (4, 10)), tag -> tag + 20)
        report = @test_logs _screen(setdiff(canvas, union(a, b)), (T(0.8), T(1)), T(2.5))
        @test report isa GeometryReport{2, T}
        @test report.spacing == (T(0.8), T(1))
        @test report.coverage.status == :screened
        @test report.coverage.grid_pass == :pending
        direct = _geometry_findings(report, :thin_solid_direct)
        @test sort([f.final_tag for f in direct]) == [12, 14]
        @test all(f -> f.worst ≈ T(2) && f.limit == T(2.5), direct)
        shared = _geometry_findings(report, :thin_solid)
        @test sort([f.final_tag for f in shared]) == [12, 14, 22, 24]
        @test all(f -> f.severity == :info && f.limit == T(5), shared)
        gap = _geometry_findings(report, :fluid_gap)
        @test sort([f.final_tag for f in gap]) == [12, 24]
        @test all(f -> f.severity == :warning && f.worst ≈ T(2), gap)
        @test all(f -> 1 <= length(f.locations) <= 5 && f.count >= length(f.locations), gap)
        @test all(e -> e.facet > 0 && e.opposite_facet > 0 && abs(e.point[1]) <= 2, Iterators.flatten(f.locations for f in gap))
        @test sprint(show, MIME"text/plain"(), report) == sprint(show, MIME"text/plain"(), _screen(setdiff(canvas, union(a, b)), (T(0.8), T(1)), T(2.5)))
        @test occursin("thin_solid_direct", sprint(show, report))
        @test occursin("grid pass pending", sprint(show, MIME"text/plain"(), report))

        # Clipping hides the right facet (mapped tag 12), but keeps the left (14).
        cutter = Tagged(Cuboid{2, T}((-20, -20), (-3, 20)), tag -> tag + 100)
        cut = _screen(intersect(a, cutter))
        @test 12 ∉ [f.final_tag for f in cut.findings]
        @test all(f -> (f.leaf, f.leaf_tag) != (1, 2), cut.findings)
        @test cut.coverage.exposed_tags == [11, 13, 14, 102]
        @test any(f -> f.final_tag == 14 && f.leaf_tag == 4, cut.findings)
        @test any(f -> f.final_tag == 102 && f.code == :fluid_gap, cut.findings)

        v = [(0, 0), (12, 0), (12, 6), (6, 6), (6, 12), (0, 12)]
        step = PolylineShape{T}(v, [(i, mod1(i + 1, 6)) for i in 1:6])
        @test isempty(_geometry_warnings(_screen(step)))
        @test isempty(_geometry_findings(_screen(step), :small_radius))
        # An acute taper is outside the opposed-face angle criterion.
        taper = PolylineShape{T}([(0, 0), (1, 0), (9, 10), (0, 10)], [(1, 2), (2, 3), (3, 4), (4, 1)])
        @test isempty(_geometry_findings(_screen(taper), :fluid_gap))
        wedge = PolylineShape{T}([(0, 0), (2, 0), (0, 12)], [(1, 2), (2, 3), (3, 1)])
        @test isempty(_geometry_findings(_screen(wedge), :fluid_gap))

        rib = _screen_rect(T, (-1.25, -8), (1.25, 8))
        posed = Moving(Tagged(rib, tag -> tag + 20), t -> RigidMotion{2, T, 4}(Space{2, T}(7, 3),
            Rotated(rib, T(π / 6)).R, zero(Space{2, T}), zero(SMatrix{2, 2, T, 4})))
        rotated = _screen(setdiff(canvas, posed))
        @test sort([f.final_tag for f in _geometry_findings(rotated, :thin_solid_direct)]) == [22, 24]
        @test isempty(_geometry_findings(rotated, :fluid_gap))

        # An unsupported leaf can interrupt either material, so widths are unavailable.
        unsupported = _screen(setdiff(canvas, Ball((T(0), T(0)), T(2))))
        @test unsupported.coverage.status == :not_screened
        @test length(_geometry_findings(unsupported, :unsupported_shape)) == 1
        @test isempty(_geometry_findings(unsupported, :fluid_gap))
    end

    for w in (1, 2, 2.5, 3, 4, 4.5, 5, 5.01)
        canvas = Cuboid((-24., -28., -16.), (24., 28., 16.))
        plate = _screen_box((-16., -8., -8.), (16., 0., 8.), 10)
        rib = _screen_box((-w / 2, 0., -8.), (w / 2, 20., 8.), 20)
        r = _screen(setdiff(canvas, union(plate, rib)))
        @test any(f -> f.final_tag == 21 && f.worst ≈ w, _geometry_findings(r, :thin_solid)) == (w <= 5)
        @test any(f -> f.final_tag == 21 && f.worst ≈ w, _geometry_findings(r, :thin_solid_direct)) == (w <= 2.5)
        @test isempty(_geometry_findings(r, :fluid_gap))

        block = _screen_box((-16., -14., -8.), (16., 14., 8.), 10)
        cut = _screen_box((-w / 2, -6., -10.), (w / 2, 20., 10.), 20)
        slot = _screen(setdiff(canvas, setdiff(block, cut)))
        @test any(f -> f.final_tag == 21 && f.worst ≈ w && f.severity == (w <= 2.5 ? :warning : :info),
                  _geometry_findings(slot, :fluid_gap)) == (w <= 5)
        @test isempty(_geometry_findings(slot, :thin_solid_direct))
    end

    # December's rotated plate scaled to five spacings, and the same plate resolved.
    plate = Rotated(_screen_rect(Float64, (-0.25, -0.05), (0.25, 0.05)), π / 6)
    canvas = Cuboid((-1., -1.), (1., 1.))
    @test any(f -> f.worst ≈ 0.1, _geometry_findings(_screen(setdiff(canvas, plate), 0.02, 0.05), :thin_solid))
    @test isempty(_geometry_warnings(_screen(setdiff(canvas, plate), 0.01, 0.025)))

    # Same tag on the two disconnected loops. The tiny hole must be screened separately.
    outer = [(0., 0.), (12., 0.), (12., 12.), (0., 12.)]
    hole = [(6., 6.), (6., 6.1), (6.1, 6.1), (6.1, 6.)]
    contours = PolylineShape(vcat(outer, hole), [(1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5)])
    small_patches = _geometry_findings(_screen(contours), :small_patch)
    @test length(small_patches) == 1 && only(small_patches).worst ≈ 0.4

    for n in (16, 24, 32)
        v, s = _disc_poly(n; radius = 10.)
        circle = PolylineShape(v, s; corner_curvatures = fill(0.1, 2n))
        r = _screen(circle)
        @test !isempty(_geometry_findings(r, :chord_sag)) == (n == 16)
        @test only(_geometry_findings(r, :longest_edge)).worst ≈ 20sin(π/n)
        @test isempty(_geometry_findings(r, :small_radius))
    end
    for ρ in (1.25, 2., 2.5, 3., 3.1)
        v, s = _disc_poly(32; radius = ρ)
        r = _screen(PolylineShape(v, s; corner_curvatures = fill(inv(ρ), 64)), 1, 0.5)
        @test !isempty(_geometry_findings(r, :small_radius)) == (ρ < 3)
    end
    v, f, tags = _box_mesh((-2., -2., -2.), (2., 2., 2.))
    @test only(filter(f -> f.final_tag == 1,
        _geometry_findings(_screen(TriangleSurface{Float32}(v, f; tags)), :float32_conditioning))).limit == 512f0
    v, f, tags = _cylinder_mesh(32, 4; R = 2., L = 20.)
    @test only(_geometry_findings(_screen(TriangleSurface(v, f; tags)), :small_radius)).final_tag == 1

    box = GeometricDomain(Cuboid((0., 0.), (20., 20.)))
    for dx in (0, -1, Inf, NaN, (1,), (1, NaN), (1, -1))
        @test_throws ArgumentError check_geometry(box, dx, 2.5)
    end
    for R in (0, -1, Inf, NaN)
        @test_throws ArgumentError check_geometry(box, 1, R)
    end
    @test_throws ArgumentError GeometryOptions(opposing_cosine = -0.1)
    @test_throws ArgumentError GeometryOptions(sag_ratio = Inf)
    narrow_box = GeometricDomain(Cuboid((0., 0.), (4., 20.)))
    @test length(_geometry_findings(check_geometry(narrow_box, 1, 2.5), :fluid_gap)) == 2
    @test isempty(_geometry_findings(check_geometry(narrow_box, 1, 2.5; options = GeometryOptions(width_ratio = 1)), :fluid_gap))
    periodic = get_rectangular_domain(Float64, (0., 0.), (20., 4.); is_periodic = (true, false))
    @test check_geometry(periodic, 1, 2.5).coverage.width_pass == :within_periodic_window
    @test length(_geometry_findings(check_geometry(periodic, 1, 2.5), :fluid_gap)) == 2
    callback = GeometricDomain(:callback, SVector(0., 0.), SVector(1., 1.), SVector(false, false),
                               _ -> true, _ -> 0, Dict{Int, AbstractBoundaryCondition}())
    @test check_geometry(callback, 1, 2.5).coverage.status == :not_screened
end

@testset "Geometry screening regressions" begin
    for T in (Float32, Float64)
        for y in T.((0, 1e5, 1e6))
            gap(w) = _screen(Cuboid((zero(T), y - 20), (T(w), y + 20)))
            narrow = _geometry_findings(gap(2), :fluid_gap)
            @test length(narrow) == 2 && all(f -> f.worst == 2 && f.severity == :warning, narrow)
            wide = _geometry_findings(gap(2.5625), :fluid_gap)
            @test length(wide) == 2 && all(f -> f.worst == 2.5625 && f.severity == :info, wide)
            canvas = Cuboid((T(-30), y - 30), (T(30), y + 30))
            rib = _screen_rect(T, (T(0), y - 20), (T(2), y + 20); tags = 11:14)
            direct = _geometry_findings(_screen(setdiff(canvas, rib)), :thin_solid_direct)
            @test all(tag -> any(f -> f.leaf_tag == tag && f.final_tag == tag && f.worst == 2, direct), (12, 14))
        end
    end
    coarse = _screen(Cuboid((1f6, -20f0), (1f6 + 2f0, 20f0)))
    @test coarse.coverage.width_pass == :unresolved
    @test !isempty(_geometry_findings(coarse, :unresolved_probe))

    square = _screen_rect(Float64, (0., 0.), (10., 10.); tags = 11:14)
    @test _screen(square, (0.1, 1.)).coverage.samples == 404
    @test _screen(square, (1., 1.)).coverage.samples == 44
    clipped = setdiff(square, Cuboid((0.8, -1.), (9.2, 3.)))
    for (dx, measure) in (((0.1, 1.), 80 / 101), (1., 10 / 11))
        patches = filter(f -> f.final_tag == 11, _geometry_findings(_screen(clipped, dx), :small_patch))
        @test length(patches) == 1 && only(patches).count == 2 && only(patches).worst ≈ measure
    end
    cut = Cuboid((0.8, -1., -1.), (9.2, 11., 3.))
    for box in (Cuboid((0., 0., 0.), (10., 10., 10.)), _screen_box((0., 0., 0.), (10., 10., 10.), 0))
        patches = filter(f -> f.leaf == 1 && f.final_tag == 5,
                         _geometry_findings(_screen(setdiff(box, cut), (0.5, 0.5, 4.)), :small_patch))
        @test length(patches) == 1 && only(patches).count == 2 && 6.4 < only(patches).worst < 9.6
    end

    trapezoid = PolylineShape([(0., 0.), (1., 0.), (4., 10.), (0., 10.)], [(1, 2), (2, 3), (3, 4), (4, 1)])
    gaps(c) = _geometry_findings(_screen(trapezoid; options = GeometryOptions(opposing_cosine = c)), :fluid_gap)
    @test any(f -> f.severity == :warning, gaps(0.9))
    @test isempty(gaps(0.99))

    unit_box = Cuboid((0f0, 0f0, 0f0), (1f0, 1f0, 1f0))
    @test isempty(_geometry_findings(_screen(unit_box, (1, 1, 1f0 / 50), 0.1), :small_patch))

    skinny = _screen_box((0., 0., 0.), (128., 1., 1.), 0)
    limited = _screen(skinny)
    @test limited.coverage.samples < 20_000
    @test limited.coverage.status == :sampling_limited
    @test !isempty(_geometry_findings(limited, :sampling_limit))
end

@testset "Ray origin and corner ties" begin
    for (T, endpoint) in ((Float64, (8, 6)), (Float32, (14, 4)))
        mesh = PolylineShape{T}([(0, 0), endpoint, (0, 50)], [(1, 2), (2, 3), (3, 1)])
        origin = Space{2, T}(endpoint) / 2
        outward = HyperCloudCore._face_normal(mesh, 1)
        @test HyperCloudCore._first_surface_hit(mesh, origin, outward, T(60)) === nothing
        @test HyperCloudCore._first_surface_hit(mesh, origin, -outward, T(60)).normal_sign == 1
    end
    square = _screen_rect(Float64, (-1., -1.), (1., 1.))
    ray = normalize(SVector(1., 1.))
    hit = HyperCloudCore._first_surface_hit(square, SVector(-2., 0.), ray, 4.)
    @test hit.normal_sign == sign(dot(HyperCloudCore._face_normal(square, hit.facet), ray))
    @test HyperCloudCore._first_surface_hit(square, SVector(-2., 0.), ray, 4.; after = hit.distance) === nothing
end

@testset "Translated probe clearance and width limits" begin
    for (T, shift) in ((Float32, 1f4), (Float64, 5e12))
        for x in (zero(T), shift)
            rib = _screen_rect(T, (x + T(0.25), -5), (x + T(0.3125), 5); tags = 5:8)
            canvas = Cuboid{2, T}((x - 10, -12), (x + 10, 12))
            report = check_geometry(GeometricDomain(canvas - rib; volume = 479.375), 1, 2.5)
            @test all(in(report.coverage.exposed_tags), (6, 8))
            @test all(tag -> any(f -> f.final_tag == tag && f.worst == T(0.0625),
                                 _geometry_findings(report, :thin_solid_direct)), (6, 8))

            gap = _screen_rect(T, (x, -5), (x + T(2.53125), 5))
            widths = _geometry_findings(_screen(gap, 1, 2.5), :fluid_gap)
            @test length(widths) == 2 && all(f -> f.worst == T(2.53125) && f.severity === :info, widths)
            @test isempty(_geometry_findings(_screen(gap, 1, 2.5; options = GeometryOptions(width_ratio = 1)), :fluid_gap))
        end
    end
end

@testset "Containing boxes respect the sampling window" begin
    mesh = _screen_box((-5., -5., -5.), (5., 5., 5.), 10)
    report = check_geometry(GeometricDomain(mesh), 1., 2.5)
    for extent in (6., 50., 1e5)
        box = Cuboid(ntuple(_ -> -extent, 3), ntuple(_ -> extent, 3))
        geom = GeometricDomain(intersect(mesh, box); volume = 1000.)
        H = HyperCloudCore
        lo, hi = H._box_screen_bounds(box, geom, H.RigidMotion(Val(3), Float64))
        clipped = all(hi - lo .<= 10.)
        @test clipped
        # Keep the regression safe even when the box allocation bug is present.
        if clipped || extent <= 50
            r = check_geometry(geom, 1., 2.5)
            @test r.coverage.samples == report.coverage.samples
            @test r.coverage.exposed_samples == report.coverage.exposed_samples
        end
    end
end
