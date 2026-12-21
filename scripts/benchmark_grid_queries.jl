using HyperCloudCore, StaticArrays, LinearAlgebra, Random, Serialization, Statistics

# A 4 × 1 × 1 channel with a through-cylinder of radius 1/8, bounded by 2760 triangles.
# The optional serialized input uses the same constructor fields as channel_mesh().
function channel_mesh()
    corners = (SVector(0., 0.), SVector(4., 0.), SVector(4., 1.), SVector(0., 1.))
    center = SVector(1., 0.5)
    counts = (138, 35, 138, 34)
    outer = [a + (k / n) * (b - a) for (a, b, n) in zip(corners, (corners[2:end]..., first(corners)), counts) for k in 0:n-1]
    inner = [center + normalize(p - center) / 8 for p in outer]
    vertices = [SVector(p[1], p[2], z) for z in (-0.5, 0.5) for ring in (outer, inner) for p in ring]
    n = length(outer)
    triangles, tags = NTuple{3, Int}[], Int[]
    function quad!(a, b, c, d, tag)
        push!(triangles, (a, b, c), (a, c, d))
        push!(tags, tag, tag)
    end
    for (edge, span) in enumerate((1:138, 139:173, 174:311, 312:n)), i in span
        j = mod1(i + 1, n)
        quad!(i, j, j + 2n, i + 2n, edge)
        quad!(j + n, i + n, i + 3n, j + 3n, 7)
        quad!(j, i, i + n, j + n, 5)
        quad!(i + 2n, j + 2n, j + 3n, i + 3n, 6)
    end
    return (; vertices, triangles, tags, normals = nothing, curvatures = nothing)
end

function make_domain(mesh)
    return GeometricDomain(TriangleSurface(mesh.vertices, mesh.triangles;
                           mesh.tags, mesh.normals, mesh.curvatures))
end

function build_grid(geom, h, mode)
    weights = ExponentialWeightFunction(1., 2.5h)
    args = (geom, (h, h, h), weights, 1)
    rng = MersenneTwister(732)
    if isdefined(HyperCloudCore, :check_geometry)
        return ParticleGrid(args...; rng, geometry_check = mode)
    end
    mode === :off || error("This checkout does not support geometry checks")
    return ParticleGrid(args...; rng)
end

function warm_median(f)
    elapsed = map(1:3) do _
        GC.gc()
        @elapsed f()
    end
    return median(elapsed)
end

function benchmark_grid_queries(n, mode, mesh)
    BLAS.set_num_threads(1)
    set_backend!(PolyesterBackend())
    println("threads=", Threads.nthreads(), " h=1/", n, " mode=", mode, " triangles=", length(mesh.triangles))
    geom = make_domain(mesh)
    domain_seconds = warm_median(() -> make_domain(mesh))
    domain_peak_rss_bytes = Int(Sys.maxrss())
    # Compile on the same shape and stencil at lower resolution to keep warm-up memory small.
    build_grid(geom, 1 / min(n, 32), mode)
    GC.gc()
    pg = build_grid(geom, 1 / n, mode)
    println("particles=", pg.meta.N, " slots=", length(get_neighbors(pg)),
            " slot_capacity=", length(parent(get_neighbors(pg))), " first_build_peak_rss_bytes=", Int(Sys.maxrss()))
    pg = nothing
    flush(stdout)
    build_seconds = warm_median(() -> build_grid(geom, 1 / n, mode))
    println("domain_median_seconds=", domain_seconds, " build_median_seconds=", build_seconds,
            " domain_peak_rss_bytes=", domain_peak_rss_bytes, " peak_rss_bytes=", Int(Sys.maxrss()))
end

n = parse(Int, ARGS[1])
mode = Symbol(ARGS[2])
mesh = length(ARGS) == 3 ? deserialize(ARGS[3]) : channel_mesh()
benchmark_grid_queries(n, mode, mesh)
