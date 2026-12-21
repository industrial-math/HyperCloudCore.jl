using HyperCloudCore, StaticArrays, LinearAlgebra, Random

# A 4 × 1 × 1 channel with a through-cylinder of radius 1/8, bounded by 2760 triangles.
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

function mesh_row(io, ::Type{T}, ::Val{N}) where {T, N}
    row = split(readline(io))
    length(row) == N || error("Expected $N values in mesh row, got $(length(row))")
    return ntuple(i -> parse(T, row[i]), Val(N))
end

function read_mesh(path)
    return open(path) do io
        header = split(readline(io))
        length(header) == 5 || error("Expected mesh header: precision vertices triangles normals curvatures")
        precision, vertices, triangles, normals, curvatures = header
        T = precision == "Float32" ? Float32 : precision == "Float64" ? Float64 :
            error("Mesh precision must be Float32 or Float64")
        return read_mesh(io, T, parse(Int, vertices), parse(Int, triangles),
                         parse(Bool, normals), parse(Bool, curvatures))
    end
end

function read_mesh(io, ::Type{T}, nv, nf, has_normals, has_curvatures) where {T}
    vertices = [SVector(mesh_row(io, T, Val(3))) for _ in 1:nv]
    faces = [mesh_row(io, Int, Val(4)) for _ in 1:nf]
    triangles = [(a, b, c) for (a, b, c, _) in faces]
    tags = last.(faces)
    normals = has_normals ? [SVector(mesh_row(io, T, Val(3))) for _ in 1:nv] : nothing
    curvatures = has_curvatures ? [SMatrix{3, 3}(mesh_row(io, T, Val(9))) for _ in 1:nv] : nothing
    all(line -> isempty(strip(line)), eachline(io)) || error("Unexpected data after mesh rows")
    return (; vertices, triangles, tags, normals, curvatures)
end

function make_domain(mesh)
    return GeometricDomain(TriangleSurface(mesh.vertices, mesh.triangles;
                           mesh.tags, mesh.normals, mesh.curvatures))
end

function build_grid(geom::GeometricDomain{G, D, T}, spacing, mode) where {G, D, T}
    h = T(spacing)
    weights = ExponentialWeightFunction(one(T), T(2.5) * h)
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
    return sort!(elapsed)[2]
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
mesh = length(ARGS) == 3 ? read_mesh(ARGS[3]) : channel_mesh()
benchmark_grid_queries(n, mode, mesh)
