using Test, HyperCloudCore, StaticArrays, Random

function _threaded_grid_snapshot(geom, dx::NTuple{D, T}, jitter, rng) where {D, T}
    H = HyperCloudCore
    cd = H.ComputationalDomain(geom, dx, T(2.5))
    empty!(_grid_query_worker_counts)
    points_rng = copy(rng)
    points = H.get_points(cd, geom; nominal_dx = dx, interp_range_factor = T(2.5),
                         randomness = jitter, rng = points_rng)
    @testset "$pass workers" for pass in (H._classify_lattice!, H._tag_and_wall!)
        counts = get(_grid_query_worker_counts, pass, Int[])
        if Threads.nthreads() > 1
            @test all(>(0), counts) && any(>(1), counts)
        else
            @test isempty(counts)
        end
    end
    report = Ref{GeometryReport{D, T}}()
    pg = H.Logging.with_logger(H.Logging.NullLogger()) do
        ParticleGrid(geom, dx, ExponentialWeightFunction(one(T), T(2.5) * maximum(dx)), 1;
                     randomness = jitter, rng, geometry_check = :warn,
                     geometry_report_sink = r -> (report[] = r))
    end
    n = 1:pg.meta.N
    core = pg.core
    grid = map(a -> collect(view(a, n)), (core.positions, core.tags, core.is_boundary, core.volumes,
                                         core.normals, core.wall_distances, core.wall_curvatures))
    return (; points, grid, report = report[], points_rng, grid_rng = copy(rng))
end

function _threaded_grid_fixtures()
    # Two periodic channels with an off-lattice obstacle, enough points to exercise
    # multiple chunks. The two RNGs cover jitter and draws with zero jitter amplitude.
    sections = map((Float32, Float64)) do T
        h = inv(T(128))
        vertices = [SVector{2, T}(0.37 + 0.17cospi(k / 8), 0.51 + 0.17sinpi(k / 8)) for k in 0:15]
        part = PolylineShape(vertices, [(k, mod1(k + 1, 16)) for k in 1:16]; tags = fill(5, 16))
        box = Cuboid{2, T}((0, 0), (1, 1); open = (true, false))
        geom = GeometricDomain(box - part; mins = (0, 0), maxs = (1, 1), is_periodic = (true, false),
                               volume = one(T) - HyperCloudCore.shape_volume(part))
        Random.seed!(732)
        rng = T === Float32 ? MersenneTwister(732) : Random.default_rng()
        _threaded_grid_snapshot(geom, (h, h), T === Float32 ? (h / 4, h / 4) : (zero(T), zero(T)), rng)
    end
    vertices = [(0.23, 0.27, 0.29), (0.73, 0.27, 0.29), (0.23, 0.73, 0.29), (0.23, 0.27, 0.73)]
    part = TriangleSurface(vertices, [(1, 3, 2), (1, 2, 4), (1, 4, 3), (2, 3, 4)]; tags = 7:10)
    box = Cuboid((0., 0., 0.), (1., 1., 1.))
    geom = GeometricDomain(box - part; volume = 1 - HyperCloudCore.shape_volume(part))
    mesh = _threaded_grid_snapshot(geom, (1/24, 1/24, 1/24), (1/96, 1/96, 1/96), MersenneTwister(732))
    return (; sections, mesh)
end

# The parent compares these files byte for byte. Write numeric arrays directly,
# and walk report and RNG fields to avoid padding, object addresses and Dict order.
_write_grid_snapshot(io, x::Number) = write(io, x)
_write_grid_snapshot(io, x::BigInt) = _write_grid_snapshot(io, string(x))
_write_grid_snapshot(io, x::AbstractString) = write(io, ncodeunits(x), x)
_write_grid_snapshot(io, x::Symbol) = _write_grid_snapshot(io, String(x))
_write_grid_snapshot(io, ::Nothing) = write(io, false)
_write_grid_snapshot(io, x::Union{Float32, Float64}) = write(io, true, x)
_write_grid_snapshot(io, x::SVector) = foreach(y -> write(io, y), x)
_write_grid_snapshot(io, x::Union{Tuple, NamedTuple}) =
    foreach(y -> _write_grid_snapshot(io, y), x)
_write_grid_snapshot(io, x::Vector{<:Union{Number, SVector}}) = write(io, length(x), x)

function _write_grid_snapshot(io, x::Vector)
    write(io, length(x))
    foreach(y -> _write_grid_snapshot(io, y), x)
end

function _write_grid_snapshot(io, x::Dict)
    write(io, length(x))
    for key in sort!(collect(keys(x)))
        _write_grid_snapshot(io, (key, x[key]))
    end
end

function _write_grid_snapshot(io, x::Union{
    GeometryReport, HyperCloudCore._GeometryCoverage, HyperCloudCore._GeometryFinding,
    HyperCloudCore._GeometryLocation, MersenneTwister, Random.DSFMT.DSFMT_state, Xoshiro,
})
    for field in fieldnames(typeof(x))
        _write_grid_snapshot(io, getfield(x, field))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    const _grid_query_worker_counts = Dict{Function, Vector{Int}}()

    # Instrument just these two launches in the snapshot subprocess. Use the real
    # ThreadsBackend and record which tasks actually ran the query body.
    function HyperCloudCore.foreach_particle(
        body::Union{typeof(HyperCloudCore._classify_lattice!), typeof(HyperCloudCore._tag_and_wall!)},
        backend::ThreadsBackend, n::Int, args::Tuple
    )
        caller = current_task()
        tasks = Vector{Task}(undef, n)
        function record_task(i, args...)
            tasks[i] = current_task()
            return body(i, args...)
        end
        invoke(HyperCloudCore.foreach_particle, Tuple{Any, ThreadsBackend, Int, Tuple},
               record_task, backend, n, args)
        workers = Set(tasks)
        delete!(workers, caller)
        push!(get!(Vector{Int}, _grid_query_worker_counts, body), length(workers))
        return nothing
    end

    fixtures = _threaded_grid_fixtures()
    open(only(ARGS), "w") do io
        _write_grid_snapshot(io, fixtures)
    end
else
    @testset "Seeded host queries at one and four threads" begin
        mktempdir() do dir
            snapshots = map((1, 4)) do n
                out = joinpath(dir, "grid-$n.bin")
                run(`$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$n $(@__FILE__) $out`)
                read(out)
            end
            @test first(snapshots) == last(snapshots)
        end
    end

    @testset "Grid callbacks run on the calling task" begin
        H = HyperCloudCore
        owner = current_task()
        inside(x) = (current_task() === owner || error("interior callback left caller"); all(0 .<= x .<= 1))
        tag(x) = (current_task() === owner || error("tag callback left caller"); inside(x) ? 0 : 1)
        lo, hi = SVector(0., 0.), SVector(1., 1.)
        bc = Dict{Int, AbstractBoundaryCondition}()
        callback = GeometricDomain(Val(:callback), lo, hi, SVector(false, false), inside, tag, bc)
        retag = Tagged(Cuboid(Tuple(lo), Tuple(hi)), _ ->
            (current_task() === owner || error("tag map left caller"); 1))
        for geom in (callback, GeometricDomain(retag))
            @test !H._threaded_grid_queries(geom, 20_000)
            dx = (1/64, 1/64)
            cd = H.ComputationalDomain(geom, dx, 2.5)
            _, boundary, tags = H.get_points(cd, geom; nominal_dx = dx, interp_range_factor = 2.5,
                                             rng = MersenneTwister(44))
            @test any(boundary)
            @test all(==(1), tags[boundary])
        end
    end
end
