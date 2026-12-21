# The frozen flat rib and slot have the same topology and facet order as the
# stage 4 CAD measurements. Only the side planes move when changing the width.
function _grid_screen_rib(::Type{T}, width) where {T}
    v = [
        (-16, -8, -8), (-16, -8, 8), (-16, 0, -8), (-16, 0, 8),
        (16, -8, -8), (16, -8, 8), (16, 0, 8), (2, 0, 8),
        (2, 20, 8), (-2, 20, 8), (-2, 0, 8), (-2, 0, -8),
        (16, 0, -8), (2, 0, -8), (2, 20, -8), (-2, 20, -8)
    ]
    facets = [
        (4, 3, 1), (2, 4, 1), (6, 1, 5), (6, 2, 1),
        (11, 4, 2), (6, 11, 2), (6, 8, 11), (7, 8, 6),
        (9, 10, 11), (9, 11, 8), (11, 12, 3), (11, 3, 4),
        (12, 1, 3), (5, 1, 12), (5, 12, 14), (13, 5, 14),
        (15, 12, 16), (15, 14, 12), (7, 5, 13), (6, 5, 7),
        (7, 13, 14), (7, 14, 8), (12, 10, 16), (11, 10, 12),
        (9, 15, 16), (9, 16, 10), (14, 15, 9), (8, 14, 9)
    ]
    tags = [7, 7, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16]
    vertices = [Space{3, T}(abs(x) == 2 ? sign(x) * width / 2 : x, y, z) for (x, y, z) in v]
    return TriangleSurface{T}(vertices, facets; tags)
end

function _grid_screen_gap(::Type{T}, width) where {T}
    v = [
        (-16, -14, -8), (-16, -14, 8), (-16, 14, -8), (-16, 14, 8),
        (16, -14, -8), (16, -14, 8), (-2, 14, 8), (16, 14, 8),
        (2, 14, 8), (2, -6, 8), (-2, -6, 8), (-2, 14, -8),
        (16, 14, -8), (2, 14, -8), (2, -6, -8), (-2, -6, -8)
    ]
    facets = [
        (2, 3, 1), (2, 4, 3), (6, 1, 5), (6, 2, 1),
        (4, 2, 11), (6, 10, 11), (6, 11, 2), (7, 4, 11),
        (8, 9, 10), (8, 10, 6), (7, 12, 3), (7, 3, 4),
        (3, 16, 1), (5, 16, 15), (5, 1, 16), (12, 16, 3),
        (13, 15, 14), (13, 5, 15), (6, 5, 13), (6, 13, 8),
        (16, 12, 7), (11, 16, 7), (10, 15, 16), (10, 16, 11),
        (15, 9, 14), (10, 9, 15), (8, 13, 14), (8, 14, 9)
    ]
    tags = [7, 7, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16]
    vertices = [Space{3, T}(abs(x) == 2 ? sign(x) * width / 2 : x, y, z) for (x, y, z) in v]
    return TriangleSurface{T}(vertices, facets; tags)
end

function _cad_screen_grid(part::TriangleSurface{T}, shift; mirror = false) where {T}
    box = Cuboid{3, T}((-24 + shift, -28, -16), (24 + shift, 28, 16))
    bc = mirror ? Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 2) for t in 1:16) : Dict{Int, AbstractBoundaryCondition}()
    geom = GeometricDomain(box - part; bc_map = bc,
                           volume = T(48 * 56 * 32) - HyperCloudCore.shape_volume(part))
    return ParticleGrid(geom, (one(T), one(T), one(T)), ExponentialWeightFunction(one(T), T(2.5)), 1;
                        geometry_check = :off)
end

@testset "Snapped CAD cloud screening" begin
    aligned = check_geometry(_cad_screen_grid(_grid_screen_rib(Float64, 2), 0.))
    shifted = check_geometry(_cad_screen_grid(_grid_screen_rib(Float64, 1), 0.5))
    @test !isempty(_geometry_findings(aligned, :shared_ghost))
    @test !isempty(_geometry_findings(aligned, :direct_solid_link))
    direct = _geometry_findings(shifted, :direct_solid_link)
    @test !isempty(direct)
    @test all(l -> l.particle > 0 && l.other_particle > 0 && l.facet > 0 && l.opposite_facet > 0,
              Iterators.flatten(f.locations for f in direct))
    @test shifted.coverage.grid_pass == :screened
    @test shifted.ghost_counts[15].active == 0

    for T in (Float32, Float64)
        pg = _cad_screen_grid(_grid_screen_gap(T, 2), T(0.5); mirror = true)
        report = @test_logs check_geometry(pg)
        deficiency = _geometry_findings(report, :mirror_rank)
        @test any(f -> f.worst <= 9 && f.limit == 10, deficiency)
        @test any(f -> f.worst == 9 && f.limit == 10, deficiency)
        if T === Float64
            c = pg.core
            nb = pg.neighbor
            center = findall(i -> c.is_boundary[i] && c.tags[i] in (13, 15) && c.positions[i][2] == 7 &&
                                  iszero(c.positions[i][3]) && abs(c.positions[i][1]) <= 3.5 &&
                                  any(k -> !c.is_boundary[nb.indices[k]], nb.ranges[i]), 1:pg.meta.N)
            @test length(center) == 4
            for i in center
                v = -c.wall_distances[i] * c.normals[i]
                wall = c.positions[i] + v
                rank, terms, degree, _ = HyperCloudCore._mirror_geometry_fit(pg, i, pg.geometry.bc_map[c.tags[i]],
                                                                            wall, wall + v, Val(2))
                @test (rank, terms, degree) == (9, 10, 2)
            end
        end
        @test isempty(_geometry_findings(check_geometry(pg; options = GeometryOptions(fit_degree = 1)), :mirror_rank))
        @test sprint(show, MIME"text/plain"(), report) == sprint(show, MIME"text/plain"(), check_geometry(pg))
    end
    one_row = check_geometry(_cad_screen_grid(_grid_screen_gap(Float64, 1), 0.; mirror = true))
    @test any(f -> f.worst <= 6 && f.limit == 10, _geometry_findings(one_row, :mirror_rank))
    @test !isempty(_geometry_findings(one_row, :mirror_degree_fallback))
    @test !isempty(_geometry_findings(one_row, :mirror_crossing))
end

@testset "Construction modes and exposed tags" begin
    canvas = Cuboid((0., 0.), (20., 20.))
    # A sub-spacing hole with separate patch tags and a resolved region with a merged tag.
    v = [(4.1, 4.1), (4.2, 4.1), (4.2, 4.2), (4.1, 4.2)]
    hole = PolylineShape(v, [(i, mod1(i + 1, 4)) for i in 1:4]; tags = 9:12)
    geom = GeometricDomain(canvas - hole; bc_map = Dict{Int, AbstractBoundaryCondition}(9 => OutflowBC()))
    radius = ExponentialWeightFunction(1., 2.5)
    build(; kw...) = ParticleGrid(geom, (1., 1.), radius, 1; kw...)
    # No exposed tag that is missing and mapped also produces a redundant unused-BC finding.
    reports = GeometryReport[]
    @test_logs (:warn, r"Geometry check.*"s) build(; geometry_report_sink = r -> push!(reports, r))
    report = only(reports)
    @test all(t -> report.ghost_counts[t] == (carried = 0, active = 0), 9:12)
    @test Set(f.final_tag for f in _geometry_findings(report, :no_active_ghosts)) == Set(9:12)
    @test all(f -> f.final_tag != 9, _geometry_findings(report, :unused_boundary_condition))
    @test length(_geometry_findings(report, :small_patch)) == 4
    empty!(reports)
    @test_throws GeometryCheckError build(; geometry_check = :strict, geometry_report_sink = r -> push!(reports, r))
    @test length(reports) == 1
    @test_throws ArgumentError build(; geometry_check = :invalid)
    @test_throws ArgumentError GeometryOptions(fit_degree = -1)
    @test_logs (:warn, r"bc_map and boundary tags") build(; geometry_check = :off, geometry_report_sink = _ -> error("off"))

    shape = _screen_rect(Float64, (0., 0.), (10., 10.); tags = (7, 8, 7, 8))
    # Stable disjoint-owner advice, and a resolved mesh has no warnings.
    mapped = Dict{Int, AbstractBoundaryCondition}(t => OutflowBC() for t in (7, 8, 99))
    grid = @test_logs ParticleGrid(GeometricDomain(shape; bc_map = mapped), (1., 1.), radius, 1;
                                   geometry_check = :strict)
    r = check_geometry(grid)
    @test only(_geometry_findings(r, :unused_boundary_condition)).final_tag == 99
    @test isempty(_geometry_warnings(r))
    @test sort([f.final_tag for f in _geometry_findings(r, :ambiguous_merged_tag)]) == [7, 8]
    @test all(c -> c.active > 0 && c.carried >= c.active, values(r.ghost_counts))

    # A carried tag alone is insufficient. Suppress this tag's links to
    # isolate the active-ghost diagnostic from sampling lost patches.
    for i in 1:grid.meta.N
        grid.core.is_boundary[i] && grid.core.tags[i] == 7 && (grid.neighbor.ranges[i] = 1:0)
    end
    r = check_geometry(grid)
    @test r.ghost_counts[7].carried > 0 && r.ghost_counts[7].active == 0
    @test only(_geometry_findings(r, :no_active_ghosts)).final_tag == 7
end

@testset "Grid segment crossing a periodic seam" begin
    H = HyperCloudCore
    box = Cuboid((0., 0.), (10., 10.); open = (true, false))
    slab = _screen_rect(Float64, (0.25, 2.), (0.75, 8.); tags = 5:8)
    geom = GeometricDomain(box - slab; mins = (0., 0.), maxs = (10., 10.), is_periodic = (true, false),
                            volume = 97.)
    _, shape, leaves = H._screen_geometry(geom, 0.5, 1.25, GeometryOptions(), 0., nothing, nothing)
    x, n = SVector(9.75, 5.), SVector(1., 0.)
    tol = 1e-12
    a = H._first_grid_hit(geom, shape, leaves, x, n, 1.25, -tol, tol, Int[])
    @test (a.distance, a.tag, a.side) == (0.5, 8, 1)
    b = H._first_grid_hit(geom, shape, leaves, x, n, 1.25, a.distance + tol, tol, Int[])
    @test (b.distance, b.tag, b.side) == (1., 6, -1)
    on_wall = H._first_grid_hit(geom, shape, leaves, SVector(0.25, 5.), n, 1., -tol, tol, Int[])
    @test (on_wall.distance, on_wall.tag, on_wall.side) == (0., 8, 1)

    # Each slab half continues through a periodic end. Surface rays have
    # no opposing hit within their window, but snapped neighbour links wrap.
    halves = union(_screen_rect(Float64, (-2., 2.), (0.25, 8.); tags = 5:8),
                   _screen_rect(Float64, (9.75, 2.), (12., 8.); tags = 9:12))
    wrapped = GeometricDomain(box - halves; mins = (0., 0.), maxs = (10., 10.), is_periodic = (true, false),
                              volume = 97.)
    pg = ParticleGrid(wrapped, (0.5, 0.5), ExponentialWeightFunction(1., 1.25), 1; geometry_check = :off)
    r = check_geometry(pg)
    @test isempty(_geometry_findings(r, :thin_solid_direct))
    @test any(f -> f.worst ≈ 0.5, _geometry_findings(r, :direct_solid_link))
end

# A storage target that can only be adapted after the host report is available.
struct _GeometryTestStorage{T, N} <: AbstractArray{T, N}
    dims::NTuple{N, Int}
end
Base.size(a::_GeometryTestStorage) = a.dims
Base.getindex(::_GeometryTestStorage, args...) = error("geometry check scalar-indexed device storage")

const _GEOMETRY_TRANSFER_CONTEXT = Ref{Union{Nothing, Dict{Symbol, Any}}}(nothing)
function HyperCloudCore.Adapt.adapt_storage(::Type{_GeometryTestStorage}, a::Array{T, N}) where {T, N}
    _GEOMETRY_TRANSFER_CONTEXT[][:GeometryReport] isa GeometryReport || error("transfer started before check")
    return _GeometryTestStorage{T, N}(size(a))
end

@testset "Geometry report precedes device transfer" begin
    geom = GeometricDomain(_screen_rect(Float64, (0., 0.), (4., 4.)))
    ctx = Dict{Symbol, Any}(:T => Float64, :D => 2, :M => 1, :Domain => geom,
                            :WeightConf => Dict{Symbol, Any}(:name => :exponential, :alpha => 1.0, :range => 2.5),
                            :Storage => _GeometryTestStorage)
    pg = try
        _GEOMETRY_TRANSFER_CONTEXT[] = ctx
        @test_logs build_particle_grid(Dict{Symbol, Any}(:Ns => (8, 8)), ctx)
    finally
        _GEOMETRY_TRANSFER_CONTEXT[] = nothing
    end
    @test ctx[:GeometryReport].coverage.grid_pass == :screened
    @test parent(pg.core.positions) isa _GeometryTestStorage
    @test_throws ArgumentError check_geometry(pg)
end

@testset "Strict mode stops on unresolved exposure" begin
    x = 1f4
    hole = _screen_rect(Float32, (x + 0.25f0, x + 0.25f0), (x + 0.265625f0, x + 0.265625f0); tags = 5:8)
    canvas = Cuboid((x - 10, x - 12), (x + 10, x + 12))
    geom = GeometricDomain(canvas - hole; volume = 480 - 1 / 4096,
                           bc_map = Dict{Int, AbstractBoundaryCondition}(t => OutflowBC() for t in 1:8))
    r = check_geometry(geom, 1f0, 2.5f0)
    @test r.coverage.status === :unresolved
    @test Set(f.leaf_tag for f in _geometry_findings(r, :unresolved_probe)) == Set(5:8)
    @test_throws GeometryCheckError ParticleGrid(geom, (1f0, 1f0), ExponentialWeightFunction(1f0, 2.5f0), 1;
                                                 geometry_check = :strict)
end

_direct_link_count(r) = sum(f.count for f in _geometry_findings(r, :direct_solid_link); init = 0)

@testset "Direct crossings beside either outer wall" begin
    counts = Int[]
    for x in (1., 19.)
        lo, hi = (x - 0.5, 3.125), (x + 0.5, 16.875)
        rib = _screen_rect(Float64, lo, hi; tags = 5:8)
        geom = GeometricDomain(Cuboid((0., 0.), (20., 20.)) - rib; volume = 386.25)
        pg = ParticleGrid(geom, (1., 1.), ExponentialWeightFunction(1., 2.5), 1; geometry_check = :off)
        c, nb = pg.core, pg.neighbor
        # Count each segment through both long sides analytically from its
        # intersections with the two vertical planes. Include outer-wall
        # endpoints, where the ray also encounters a face at distance zero.
        expected = 0
        for i in 1:pg.meta.N
            a = c.positions[i]
            (c.is_boundary[i] || a[1] >= lo[1]) && continue
            for k in nb.ranges[i]
                j = nb.indices[k]
                b = c.positions[j]
                (c.is_boundary[j] || b[1] <= hi[1]) && continue
                at(plane) = a[2] + (plane - a[1]) * (b[2] - a[2]) / (b[1] - a[1])
                expected += lo[2] < at(lo[1]) < hi[2] && lo[2] < at(hi[1]) < hi[2]
            end
        end
        push!(counts, expected)
        @test expected > 30
        @test _direct_link_count(check_geometry(pg)) == expected
    end
    @test counts[1] == counts[2]
end

@testset "Translated periodic grid probes" begin
    for y in (0f0, 1f5, 1f6)
        canvas = Cuboid((-12f0, y - 16), (12f0, y + 16); open = (false, true))
        rib = _screen_rect(Float32, (-1f0, y - 20), (1f0, y + 20); tags = 5:8)
        geom = GeometricDomain(canvas - rib; volume = 704, mins = (-12f0, y - 16),
                               maxs = (12f0, y + 16), is_periodic = (false, true))
        pg = ParticleGrid(geom, (1f0, 1f0), ExponentialWeightFunction(1f0, 2.5f0), 1; geometry_check = :off)
        report = check_geometry(pg)
        if y <= 1f5
            @test report.coverage.grid_pass === :screened
            @test _direct_link_count(report) == 96
        else
            @test report.coverage.grid_pass === :unresolved
            @test any(f -> f.severity === :warning, _geometry_findings(report, :unresolved_grid_probe))
        end
    end
end
