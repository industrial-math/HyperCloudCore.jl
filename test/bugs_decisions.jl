@testset "Growable copies into a PermutedDimsArray" begin
    src = Growable([1, 2])
    dest = PermutedDimsArray(zeros(Int, 2), (1,))
    @test copyto!(dest, src) === dest
    @test parent(dest) == [1, 2]

    dense = zeros(Int, 3)
    @test copyto!(dense, src) === dense
    @test copyto!(dense, 2, src, 1, 2) === dense
    @test dense == [1, 1, 2]
end

struct DecisionsBulkCopyVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(src::DecisionsBulkCopyVector) = size(src.data)
Base.getindex(::DecisionsBulkCopyVector, ::Int) = error("scalar reads are disabled")
Base.copyto!(dest::Union{SubArray, Base.ReshapedArray}, src::DecisionsBulkCopyVector) = copyto!(dest, src.data)

@testset "Growable forwards bulk copies to host wrappers" begin
    src = Growable(DecisionsBulkCopyVector([1, 2]))
    dest_view = view(zeros(Int, 4), 2:3)
    dest_reshape = reshape(view(zeros(Int, 4), 2:3), 1, 2)
    @test copyto!(dest_view, src) === dest_view && parent(dest_view) == [0, 1, 2, 0]
    @test copyto!(dest_reshape, src) === dest_reshape && dest_reshape == [1 2]
end

@isdefined(block_pg_1d) || include("block_helpers.jl")

@testset "Sequential implicit block sources retain stiff relaxation" begin
    tau1, tau2 = 1e-6, 2e-6
    blocks = (BlockSourceTerm(MeanRelaxation(tau1)), BlockSourceTerm(MeanRelaxation(tau2)))
    reference = (MeanRelaxationFull(tau1 * tau2 / (tau1 + tau2)),)
    for backend in (PolyesterBackend(), KABackend(HyperCloudCore.KA.CPU()))
        # (two implicit sources warn once per stepper build in a `@test_logs` capture; a real session logs it once)
        dev = @test_logs (:warn, r"first order in the splitting") begin
            relaxation_runs(blocks, reference, IMEX_ARS222_Tableau(Float64); N = 25, tend = 0.1, backend)[1]
        end
        @test dev < 1e-5
    end
end

@testset "Several implicit sources warn once per pipeline" begin
    eq = LinearAdvection(((0.0,),), Float64)
    interp = CentralDivergence(Float64, 1, 1, 2)
    tab = IMEX_ARS222_Tableau(Float64)
    # standard stepper: not asymptotic preserving
    @test_logs (:warn, r"not asymptotic preserving") GeneralRKTimeStepper(eq, interp, MOOD(NoMOOD()),
        (MeanRelaxationFull(1e-6), MeanRelaxationFull(2e-6)), tab)
    # one implicit source (and none): no warning
    @test_logs GeneralRKTimeStepper(eq, interp, MOOD(NoMOOD()), (MeanRelaxationFull(1e-6),), tab)
    @test_logs GeneralRKTimeStepper(eq, interp, MOOD(NoMOOD()), (), tab)
    # block stepper: first order in the splitting; explicit sources do not count
    eqb = DiscreteTransport(Val(2), [(-1.5,), (-0.5,), (0.25,), (0.75,), (1.0,), (1.25,), (1.75,), (2.0,)])
    interpb = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
    @test_logs (:warn, r"first order in the splitting") BlockTimeStepper(eqb, interpb,
        (BlockSourceTerm(MeanRelaxation(1e-6)), BlockSourceTerm(MeanRelaxation(2e-6))), tab)
    @test_logs BlockTimeStepper(eqb, interpb, (BlockSourceTerm(MeanRelaxation(1e-6)), BlockSourceTerm(ExplicitMeanRelaxation(0.1))), tab)
end

struct DecisionsMover <: GridMover end
HyperCloudCore.grid_velocity(::DecisionsMover, eq, U, p, pg, t) = SVector(0.1 * U[1])

@testset "Block pipeline refuses custom grid movers" begin
    pg = make_pg_1d(16; mover = DecisionsMover())
    eq = Burgers()
    scheme = MUSCL(Float64, 1, 1, 2, MinmodLimiter(:hard), RusanovFlux())
    tableau = RK3_SSP_Tableau(Float64)
    ts = BlockTimeStepper(eq, scheme, tableau)
    bs = BlockState(eq, pg)
    set_block_states!((x, b) -> State{1, Float64}(1.0), bs, pg)
    @test_throws ArgumentError ts(eq, pg, bs, 0.0, 0.01)
    @test_throws ArgumentError BlockDevices(eq, [BlockPart(pg, ts, bs)])

    ctx = Dict{Symbol, Any}(:Grid => pg, :Equation => eq, :Scheme => scheme, :MOOD => MOOD(NoMOOD()), :Tableau => tableau)
    @test_throws ArgumentError build_block_timestepper(ctx, ())
end

@testset "Free-body clearance uses the prescribed wall's end pose" begin
    wall = Moving(Tagged(HalfSpace((0.8,), (1.0,)), 3), translating((-1.0,)))
    body = free_body(Tagged(Cuboid((0.5,), (0.7,)), 4); mass = 1.0, center = (0.6,), clearance = 0.1)
    geom = GeometricDomain(intersect(Cuboid((0.0,), (1.0,)), wall) - body; mins = (0.0,), maxs = (1.0,))
    pg = ParticleGrid(geom, (0.05,), ExponentialWeightFunction(1.0, 0.125), 1)
    dt = 0.01
    advance_bodies!(make_advection_1d(), pg, 0.0, dt, _ -> error("unexpected stress load"))
    right_face = body_state(body.motion, dt).center[1] + 0.1
    @test 0.8 - dt - right_face ≈ 0.1 atol = 1e-14
end

struct DecisionsWavyWall{T} <: AbstractShape{2, T}
    height::T
    amplitude::T
end
HyperCloudCore.signed_distance(w::DecisionsWavyWall{T}, x::Space{2, T}) where {T} =
    x[2] - (w.height + w.amplitude * sin(T(2π) * x[1]))
HyperCloudCore.bounding_box(::DecisionsWavyWall{T}) where {T} = (Space{2, T}(-Inf, -Inf), Space{2, T}(Inf, Inf))

@testset "Static obstacles at a periodic seam" begin
    channel = Cuboid((0.0, 0.0), (1.0, 1.0); open = (true, false))
    function grid(shape)
        geom = GeometricDomain(shape; is_periodic = (true, false), mins = (0.0, 0.0), maxs = (1.0, 1.0))
        return ParticleGrid(geom, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
    end
    obstacle(cx) = channel - Tagged(Ball((cx, 0.37), 0.12), 5)
    @test_throws ArgumentError grid(obstacle(0.0))
    @test_throws ArgumentError grid(obstacle(0.95))
    @test domain_volume(grid(obstacle(0.5))) ≈ 1 - π * 0.12^2 atol = 1e-4

    tilted = intersect(channel, Tagged(HalfSpace((0.0, 0.3), (0.2, -1.0)), 6))
    @test_throws ArgumentError grid(tilted)
    wavy = intersect(channel, Tagged(DecisionsWavyWall(0.25, 0.2), 5))
    @test grid(wavy).meta.N > 0
end

HyperCloudCore.build_limiter(::Val{:decisions_limiter}, conf::Dict, ctx::Dict) = MinmodLimiter(conf[:custom_mode])
HyperCloudCore.build_mover(::Val{:decisions_mover}, conf::Dict, ctx::Dict) = ScaledLagrangianMover(conf[:mover_factor])
HyperCloudCore.build_domain(::Val{:decisions_domain}, conf::Dict, ctx::Dict) = conf[:custom_range]

@testset "Built-in configuration values" begin
    ctx = Dict{Symbol, Any}(:D => 1, :T => Float64)
    for limiter in (:minmod, :superbee, :VK, :BJ)
        @test_throws ArgumentError build_limiter(Dict(:name => limiter, :mode => :haard), ctx)
        @test build_limiter(Dict(:name => limiter, :mode => :soft), ctx) isa AbstractSlopeLimiter
    end
    @test_throws ArgumentError build_limiter(Dict(:name => :BJ, :mode => "hard"), ctx)
    @test build_limiter(Dict(:name => :none, :mode => :none), ctx) isa NoLimiter
    @test build_limiter(Dict(:name => :decisions_limiter, :custom_mode => :hard), ctx) isa MinmodLimiter

    @test_throws ArgumentError build_mover(Dict(:moveer => :lagrangian), ctx)
    @test_throws ArgumentError build_mover(Dict(:mover => :lagrangain), ctx)
    @test build_mover(Dict(:mover => :none, :mover_amplitude => 0.1), ctx) isa NoGridMover
    @test build_mover(Dict(:mover => :lagrangian, :mover_alpha => 0.5), ctx) isa LagrangianMover
    @test_throws ArgumentError build_mover(Dict(:mover => :scaled_lagrangian, :mover_alpah => 0.5), ctx)
    @test_throws ArgumentError build_mover(Dict(:mover => :scaled_lagrangian, :mover_alpha => NaN), ctx)
    @test build_mover(Dict(:mover => :decisions_mover, :mover_factor => 0.5), ctx).alpha == 0.5

    for (mins, maxs) in (((-1.0, -99.0), (1.0, 99.0)), ((-1.0,), (1.0, 99.0)), ((-1.0,), (-2.0,)),
                         ((NaN,), (1.0,)), ((), (1.0,)))
        @test_throws ArgumentError build_domain(Dict(:domain => :spherical, :mins => mins, :maxs => maxs), ctx)
    end
    sphere = build_domain(Dict(:domain => :spherical, :mins => [-1.0], :maxs => (1.0,)), ctx)
    @test sphere.maxs == SVector(1.0)
    scalar_sphere = build_domain(Dict(:domain => :spherical, :mins => -1.0, :maxs => 1.0), ctx)
    @test scalar_sphere.mins == SVector(-1.0) && scalar_sphere.maxs == SVector(1.0)
    @test build_domain(Dict(:domain => :decisions_domain, :custom_range => 0:3), ctx) === 0:3
end

@testset "Domain objects under Grid keys" begin
    ctx = Dict{Symbol, Any}(:D => 1, :T => Float64)
    left = get_rectangular_domain(Float64, (0.0,), (1.0,))
    right = get_rectangular_domain(Float64, (0.0,), (2.0,))
    @test (@test_logs build_domain(Dict(:domain => left), ctx)) === left
    legacy = Dict{Symbol, Any}(:domain => :rectangular, :unknown => right)
    @test (@test_logs (:warn, r"Using :Grid_unknown.*:Grid_domain") begin
        build_domain(legacy, ctx)
        build_domain(legacy, ctx)
    end) === right

    both = Dict(:domain => left, :unknown => right)
    key = first(keys(both))
    warning = Regex("(?=.*:Grid_domain)(?=.*:Grid_unknown).*Using :Grid_$key")
    @test (@test_logs (:warn, warning) begin
        build_domain(both, ctx)
        build_domain(both, ctx)
    end) === both[key]

    another_legacy = Dict(:other => left)
    @test_logs (:warn, r"Using :Grid_unknown") (:warn, r"Using :Grid_other") begin
        build_domain(legacy, ctx)
        build_domain(another_legacy, ctx)
        build_domain(legacy, ctx)
        build_domain(another_legacy, ctx)
    end
end
