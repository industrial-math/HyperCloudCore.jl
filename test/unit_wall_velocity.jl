const _WV = HyperCloudCore

struct NonlinearWallVelocity end
@inline (::NonlinearWallVelocity)(x::Space{2, T}) where {T} =
    Space{2, T}(T(0.13) + T(0.16) * x[1]^2 + T(0.11) * x[2]^2, T(-0.2) + T(0.07) * x[1]^2)

# Use the existing kernel-table fixture for conservative emission as well as mirror fits.
_WV.wall_face(op::EmitWall, eq::TabledTransport) = _WV.wall_face(op, eq.eq)
_WV.wall_species(eq::TabledTransport) = _WV.wall_species(eq.eq)
@inline _WV.wall_local_face(face::EmitFace, eq::TabledTransport, w::Space) = _WV.wall_local_face(face, eq.eq, w)
@inline _WV.wall_emission(face::EmitFace, e::BlockOf{D, W, T, <:TabledTransport}, loc) where {D, W, T} =
    _WV.wall_emission(face, BlockOf(e.eq.eq, e.b), loc)
@inline _WV.wall_mass(e::BlockOf{D, W, T, <:TabledTransport}, U::State{W, T}) where {D, W, T} =
    _WV.wall_mass(BlockOf(e.eq.eq, e.b), U)

struct ConstantWallProbe end
const _constant_wall_checks = Ref(0)
_WV.wall_velocity_field(::ConstantWallProbe) = (_constant_wall_checks[] += 1; nothing)
_WV.closes_wall_pairs(::ConstantWallProbe) = true
_WV.wall_face(::ConstantWallProbe, ::DiscreteTransport) = EmitFace()

mutable struct ChangeableWallBC <: AbstractBoundaryCondition
    mirror::MirrorBC
    face::Any
end
(bc::ChangeableWallBC)(args...) = bc.mirror(args...)
_WV.wall_velocity_field(bc::ChangeableWallBC) = wall_velocity_field(bc.mirror)
_WV.closes_wall_pairs(bc::ChangeableWallBC) = closes_wall_pairs(bc.mirror)
_WV.wall_face_local(bc::ChangeableWallBC) = _WV.wall_face_local(bc.mirror)
_WV.wall_face(bc::ChangeableWallBC, ::DiscreteTransport) = bc.face
_WV.Adapt.adapt_structure(::_WV.KernelTables, bc::ChangeableWallBC) = bc.mirror.op

function wall_field_allocations(w, eq, pg, backend)
    step = @allocated _WV._check_wall_field_step!(w, eq, pg)
    refresh = @allocated _WV._refresh_wall_field!(w, pg, backend)
    return step, refresh
end

function block_boundary_allocations(parts, eq)
    ex = _WV._NoExchange()
    _WV._parts_apply_bcs!(ex, parts, eq, 1, 0.)
    return @allocated _WV._parts_apply_bcs!(ex, parts, eq, 1, 0.)
end

# Measure the same per-block boundary launches without the driver's field validation.
function apply_block_bcs_without_validation!(parts, eq, i::Int, t)
    pg = only(parts).pg
    N = pg.meta.N
    for (tag, bc) in pg.geometry.bc_map
        _WV._foreach_part(parts) do pt
            _WV._block_bc!(bc, pt.ts, pt.pg, _WV._part_stage(pt, i), tag, eq, t, N, _WV._num_local(pt.ts))
        end
    end
    return nothing
end
function block_launch_allocations(parts, eq)
    apply_block_bcs_without_validation!(parts, eq, 1, 0.)
    return @allocated apply_block_bcs_without_validation!(parts, eq, 1, 0.)
end

@testset "Prescribed wall velocities" begin
    @testset "Rotation parameters" begin
        for T in (Float32, Float64)
            center = (2.0, -3.0)
            x = Space{2, T}(3, -1)
            @test RigidWallRotation(center, 0.25)(x) === Space{2, T}(-0.5, 0.25)
            @test RigidWallRotation(center, -0.25)(x) === Space{2, T}(0.5, -0.25)
            @test iszero(RigidWallRotation(center, 0)(x))
            r = RigidWallRotation((3, -1, 2), (2, 4, 4), 3)
            @test isbits(r)
            p, a = Space{3, T}(4, 0, 3), Space{3, T}(2, 4, 4)
            expected = Space{3, T}(0, 1, -1)
            @test r(p) ≈ expected
            @test r(p + a) ≈ expected
            @test r(p) isa Space{3, T}
        end
        @test RigidWallRotation((0, 0, 0), (1e300, 1e300, 0), 1).axis ≈ normalize(SVector(1.0, 1.0, 0.0))
        @test_throws ArgumentError RigidWallRotation((0,), 1)
        @test_throws ArgumentError RigidWallRotation((0, Inf), 1)
        @test_throws ArgumentError RigidWallRotation((0, 0), NaN)
        @test_throws ArgumentError RigidWallRotation((0, 0, 0), (0, 0, 0), 1)
        @test_throws ArgumentError RigidWallRotation((0, 0, 0), (1, 0, Inf), 1)
        @test_throws ArgumentError RigidWallRotation((0, 0, 0), (1, 0), 1)
        @test wall_velocity_field(MirrorBC()) === nothing
        @test wall_velocity_field(MirrorBC(EmitWall(true, false, NonlinearWallVelocity()))) === NonlinearWallVelocity()
    end

    field = NonlinearWallVelocity()
    stationary = MirrorBC(EmitWall(true))
    bcs(f = field; local_face = false, closing = true) =
        Dict{Int, AbstractBoundaryCondition}(1 => stationary, 4 => MirrorBC(EmitWall(closing, local_face, f)))
    vertices = [SVector(0., 0.), SVector(1., 0.), SVector(1., 1.), SVector(0., 1.)]
    surface = PolylineShape(vertices, [(1, 2), (2, 3), (3, 4), (4, 1)]; tags = [1, 1, 4, 1], smooth_normals = false)
    function grid(W = 8; bc = bcs(), shape = surface)
        dom = GeometricDomain(shape; bc_map = bc)
        return ParticleGrid(dom, (0.125, 0.125), ExponentialWeightFunction(1.0, 0.32), W;
                            volume_estimator = MLSVolumes(2), randomness = (0.01, 0.01), rng = MersenneTwister(193))
    end
    v = [SVector(x, y) for x in (-1.0, 1.0) for y in (-1.5, -0.5, 0.5, 1.5)]
    eq_f = DiscreteTransport(Val(8), Tuple.(v))
    eq_b = DiscreteTransport(Val(2), Tuple.(v))
    inner = RusanovFlux()
    init(x, k) = 0.2 + exp(-40 * sum(abs2, x - SVector(0.2, 0.87))) * (1 + 0.1k)
    load_state = State{8, Float64}(Tuple(1 + 0.1 * y for (_, y) in v))
    function recipe(pg, j)
        x, n, φ = pg.core.positions[j], pg.core.normals[j], pg.core.wall_distances[j]
        p = x - φ * n
        independent = SVector(0.13 + 0.16 * p[1]^2 + 0.11 * p[2]^2, -0.2 + 0.07 * p[1]^2)
        tangent = SVector(-n[2], n[1])
        return pg.core.tags[j] == 4 ? dot(independent, tangent) * tangent : zero(x)
    end
    emission(pg, j) = State{8, Float64}(Tuple((1 + dot(u, recipe(pg, j))) / 8 for u in v))

    @testset "Field cache rejects incompatible conditions and equations" begin
        pg = grid()
        w = wall_faces(inner, eq_f, pg)
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
        fill!(parent(pg.rhos), load_state)
        prepare_geometry!(sc, pg)
        lid = pg.geometry.bc_map[4]
        rotating = MirrorBC(EmitWall(true, false, RigidWallRotation((0., 0.), 0.1)))
        # Keep the field itself unchanged while replacing the closing condition.
        pg.geometry.bc_map[4] = MirrorBC(EmitWall(false, false, field))
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        pg.geometry.bc_map[4] = MirrorBC(EmitWall(true, true, field))
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        # Either bulk edit can replace the condition without a geometry change.
        d = pg.geometry.bc_map
        version = pg.meta.geometry_version
        d[4] = lid
        prepare_geometry!(sc, pg)
        map!(bc -> bc === lid ? rotating : bc, values(d))
        @test d[4] === rotating && pg.meta.geometry_version == version
        @test_throws ["tag 4", "Rebuild"] ts(eq_f, pg, 0., 0.001)
        d[4] = lid
        prepare_geometry!(sc, pg)
        mergewith!((_, new) -> new, d, Dict(4 => rotating))
        @test d[4] === rotating && pg.meta.geometry_version == version
        @test_throws ["tag 4", "Rebuild"] ts(eq_f, pg, 0., 0.)
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        pg.neighbor(pg)
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        pg.geometry.bc_map[4] = stationary
        @test_throws ["tag 4", "Rebuild"] ts(eq_f, pg, 0., 0.001)
        pg.geometry.bc_map[4] = lid
        pg.geometry.bc_map[1] = rotating
        @test_throws ["tag 1", "Rebuild"] ts(eq_f, pg, 0., 0.001)
        # A separately constructed map with the same insertion history can have different values.
        first_grid = grid()
        reused = MUSCL(Float64, 2, 8, 2, NoLimiter(), wall_faces(inner, eq_f, first_grid))
        prepare_geometry!(reused, first_grid)
        second = grid(bc = bcs(RigidWallRotation((0., 0.), 0.1)))
        @test first_grid.geometry.bc_map !== second.geometry.bc_map
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(reused, second)
        pg.geometry.bc_map[1] = stationary
        prepare_geometry!(sc, pg)
        # An extra tag must be checked even when every saved pair is unchanged.
        d[5] = rotating
        @test_throws ["tag 5", "Rebuild"] prepare_geometry!(sc, pg)
        delete!(d, 5)
        empty!(d)
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
        d[1] = stationary
        d[4] = lid

        # Installation must also be detected when construction did not allocate a field cache.
        constant = grid(bc = bcs(nothing))
        sc0 = MUSCL(Float64, 2, 8, 2, NoLimiter(), wall_faces(inner, eq_f, constant))
        prepare_geometry!(sc0, constant)
        mergewith!((_, new) -> new, constant.geometry.bc_map, Dict(4 => rotating))
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc0, constant)
        # A cached closing face cannot become a mirror-only field either.
        constant.geometry.bc_map[4] = stationary
        prepare_geometry!(sc0, constant)
        mirror_only = MirrorBC(EmitWall(false, false, field))
        mergewith!((_, new) -> new, constant.geometry.bc_map, Dict(4 => mirror_only))
        @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc0, constant)

        mixed = grid(bc = bcs(closing = false), shape = Cuboid((0., 0.), (1., 1.)))
        @test wall_faces(inner, eq_f, mixed).static_field === nothing
        @test_throws ["shared_wall_tags", "velocity field"] wall_faces(inner, eq_f, mixed; shared_wall_tags = (1,))
        mixed.geometry.bc_map[4] = MirrorBC(EmitWall(false))
        shared = wall_faces(inner, eq_f, mixed; shared_wall_tags = (1,))
        sc_shared = MUSCL(Float64, 2, 8, 2, NoLimiter(), shared)
        prepare_geometry!(sc_shared, mixed)
        map!(bc -> bc === stationary ? bc : mirror_only, values(mixed.geometry.bc_map))
        @test_throws ["shared_wall_tags", "tag 4", "Rebuild"] prepare_geometry!(sc_shared, mixed)

        v2 = [SVector((abs(u[2]) < 1 ? 0.7 : 1.0) * u[1], u[2]) for u in v]
        eq_alt = DiscreteTransport(Val(2), Tuple.(v2))
        eq_alt_f = DiscreteTransport(Val(8), Tuple.(v2))
        pg.geometry.bc_map[1] = stationary
        @test_throws ["equation", "Rebuild"] ts(eq_alt_f, pg, 0., 0.001)
        function block_run(eq, cloud = grid(2); exact = true)
            exact && _WV._exact_sizes!(cloud)
            faces = wall_faces(inner, eq, cloud)
            scheme = MUSCL(Float64, 2, 2, 2, NoLimiter(), faces)
            stepper = BlockTimeStepper(eq, scheme, MOOD(EPD1(), MOODu1(1e-3)), (), RK3_SSP_Tableau(Float64))
            state = BlockState(eq, cloud)
            set_block_states!((x, b) -> State{2, Float64}(init(x, 2b - 1), init(x, 2b)), state, cloud)
            return cloud, faces, scheme, stepper, state
        end
        pgb, wb, scb, tsb, bs = block_run(eq_b)
        @test wb.static_field.params.exact && wb.static_field.halves.exact
        @test length(wb.static_field.params) == length(wb.static_field.halves) == pgb.meta.N
        before = checkpoint_state(pgb, bs).blocks
        @test_throws ["equation", "Rebuild"] tsb(eq_alt, pgb, bs, 0., 0.001)
        @test isequal(checkpoint_state(pgb, bs).blocks, before)
        mergewith!((_, new) -> new, pgb.geometry.bc_map, Dict(4 => rotating))
        @test_throws ["tag 4", "Rebuild"] tsb(eq_b, pgb, bs, 0., 0.)
        pgb.geometry.bc_map[4] = lid
        pa, _, _, ta, ba = block_run(eq_alt)
        ta(eq_alt, pa, ba, 0., 0.001)
        @test all(block -> all(U -> all(isfinite, U), block), checkpoint_state(pa, ba).blocks)
        tsb(eq_b, pgb, bs, 0., 0.001)
        estimate = memory_estimate(pgb, tsb, scb, bs)
        @test estimate.allocated == estimate.bytes

        shape = Tagged(Cuboid((0., 0.), (1., 1.)), 4) -
                Moving(Tagged(Ball((0.47, 0.52), 0.13), 1), translating((1., 0.)))
        moving = grid(8; shape)
        fill!(parent(moving.rhos), load_state)
        scheme = MUSCL(Float64, 2, 8, 2, NoLimiter(), wall_faces(inner, eq_f, moving))
        stepper = GeneralRKTimeStepper(eq_f, scheme, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
        before_moving = checkpoint_state(moving)
        @test_throws ["equation", "Rebuild"] stepper(eq_alt_f, moving, 0.07, 0.001)
        @test isequal(checkpoint_state(moving), before_moving)

        pm, _, _, tm, bm = block_run(eq_b, grid(2; shape); exact = false)
        before_blocks = checkpoint_state(pm, bm)
        @test_throws ["equation", "Rebuild"] tm(eq_alt, pm, bm, 0.07, 0.001)
        @test isequal(checkpoint_state(pm, bm), before_blocks)
    end

    @testset "Wall velocity on a moving tag is rejected before synchronization" begin
        shape = Tagged(Cuboid((0., 0.), (1., 1.)), 1) -
                Moving(Tagged(Ball((0.47, 0.52), 0.13), 4), translating((1., 0.)))
        # The same conditions matched the snapshot on the stationary grid.
        a = grid()
        b = grid(; shape)
        w = wall_faces(inner, eq_f, a)
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
        fill!(parent(b.rhos), load_state)
        before = checkpoint_state(b)
        time = b.meta.boundary_time
        @test_throws ["tag 4", "Moving"] prepare_geometry!(sc, b)
        @test_throws ["tag 4", "Moving"] ts(eq_f, b, 0.07, 0.001)
        @test b.meta.boundary_time == time
        @test isequal(checkpoint_state(b), before)

        # A newly installed field on a mirror-only tag also has to be rejected at entry.
        c = grid(; shape, bc = bcs(nothing; closing = false))
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), wall_faces(inner, eq_f, c))
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
        c.geometry.bc_map[4] = MirrorBC(EmitWall(false, false, field))
        fill!(parent(c.rhos), load_state)
        before = checkpoint_state(c)
        time = c.meta.boundary_time
        @test_throws ["tag 4", "Moving"] ts(eq_f, c, 0.07, 0.001)
        @test c.meta.boundary_time == time
        @test isequal(checkpoint_state(c), before)
        plain = MUSCL(Float64, 2, 8, 2, NoLimiter(), inner)
        @test_throws ["tag 4", "Moving"] prepare_geometry!(plain, c)

        parts = map((1:2, 3:4)) do blocks
            pg = grid(2; shape, bc = bcs(nothing; closing = false))
            sc = MUSCL(Float64, 2, 2, 2, NoLimiter(), inner)
            ts = BlockTimeStepper(eq_b, sc, RK2_SSP_Tableau(Float64); blocks)
            bs = BlockState(eq_b, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(0.9, 1.1), bs, pg)
            return BlockPart(pg, ts, bs)
        end
        split = BlockDevices(eq_b, collect(parts))
        before_split = map(pt -> checkpoint_state(pt.pg, pt.bs), parts)
        for pt in parts
            pt.pg.geometry.bc_map[4] = MirrorBC(EmitWall(false, false, field))
        end
        @test_throws ["tag 4", "Moving"] split(0.07, 0.001)
        @test all(pt -> iszero(pt.pg.meta.boundary_time), parts)
        @test isequal(map(pt -> checkpoint_state(pt.pg, pt.bs), parts), before_split)
    end

    @testset "Exact trim invalidates field data before preparing the smaller grid" begin
        a = grid()
        b = ParticleGrid(GeometricDomain(surface; bc_map = bcs()), (0.25, 0.25),
                         ExponentialWeightFunction(1., 0.64), 8; volume_estimator = MLSVolumes(2))
        @test b.meta.N < a.meta.N
        w = wall_faces(inner, eq_f, a)
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        ghosts = findall(j -> a.core.is_boundary[j] && a.core.tags[j] == 4, 1:a.meta.N)
        params = parent(w.static_field.params)[ghosts]
        halves = parent(w.static_field.halves)[ghosts]
        for regrow in (false, true)
            _WV._exact_sizes!(b, sc)
            @test length(w.static_field.params) == length(w.static_field.halves) == b.meta.N
            if regrow
                _WV.ensure_capacity!(w.static_field.params, a.meta.N)
                _WV.ensure_capacity!(w.static_field.halves, a.meta.N)
                fill!(w.static_field.params, zero(eltype(w.static_field.params)))
                fill!(w.static_field.halves, zero(eltype(w.static_field.halves)))
            end
            prepare_geometry!(sc, a)
            @test length(w.static_field.params) == length(w.static_field.halves) == a.meta.N
            @test checkbounds(Bool, w.static_field.params, ghosts) && parent(w.static_field.params)[ghosts] == params
            @test checkbounds(Bool, w.static_field.halves, ghosts) && parent(w.static_field.halves)[ghosts] == halves
        end
    end

    @testset "Mutable conditions revalidate sampled fields and conservative faces" begin
        for closing in (false, true)
            bc = ChangeableWallBC(MirrorBC(EmitWall(closing, false, field)), EmitFace())
            d = bcs()
            d[4] = bc
            pg = grid(; bc = d)
            w = wall_faces(inner, eq_f, pg)
            if closing
                sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
                prepare_geometry!(sc, pg)
                bc.mirror = MirrorBC(EmitWall(true, true, field))
                @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
                bc.mirror = MirrorBC(EmitWall(true, false, field))
                bc.face = nothing
                @test_throws ["tag 4", "Rebuild"] prepare_geometry!(sc, pg)
                bc.face = EmitFace()
                @test prepare_geometry!(sc, pg) === nothing
            else
                bc.mirror = MirrorBC(EmitWall(false, false, x -> (NaN, 0.)))
                @test_throws ["invalid wall velocity", "tag 4"] wall_faces(inner, eq_f, pg)
            end
        end
    end

    @testset "Failed field refresh preserves reuse across grids" begin
        a = grid()
        w = wall_faces(inner, eq_f, a)
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        prepare_geometry!(sc, a)
        ghosts = findall(j -> a.core.is_boundary[j] && a.core.tags[j] == 4, 1:a.meta.N)
        params = parent(w.static_field.params)[ghosts]
        halves = parent(w.static_field.halves)[ghosts]
        shifted = PolylineShape([x + SVector(0.8, 0.) for x in vertices],
                                [(1, 2), (2, 3), (3, 4), (4, 1)]; tags = [1, 1, 4, 1], smooth_normals = false)
        b = grid(shape = shifted)
        @test_throws ["unrealizable wall emission", "tag 4"] prepare_geometry!(sc, b)
        prepare_geometry!(sc, a)
        @test parent(w.static_field.params)[ghosts] == params
        @test parent(w.static_field.halves)[ghosts] == halves
    end

    @testset "Warm field checks allocate no memory" begin
        for f in (nothing, field, RigidWallRotation((0., 0.), 0.1))
            pg = grid(bc = bcs(f))
            w = wall_faces(inner, eq_f, pg)
            backend = _WV.get_backend()
            wall_field_allocations(w, eq_f, pg, backend)
            alloc = wall_field_allocations(w, eq_f, pg, backend)
            @test alloc == (0, 0)
        end
        bc = bcs(nothing)
        bc[4] = MirrorBC(ConstantWallProbe())
        pg = grid(; bc)
        w = wall_faces(inner, eq_f, pg)
        checks = _constant_wall_checks[]
        wall_field_allocations(w, eq_f, pg, _WV.get_backend())
        @test _constant_wall_checks[] == checks
    end

    @testset "Warm block boundary stage bounds field validation overhead" begin
        dirichlet = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 4 => FixedDirichlet())
        for bc in (dirichlet, bcs(nothing), bcs(), bcs(RigidWallRotation((0., 0.), 0.1)))
            pg = grid(2; bc)
            sc = MUSCL(Float64, 2, 2, 2, NoLimiter(), inner)
            ts = BlockTimeStepper(eq_b, sc, MOOD(), (), RK2_SSP_Tableau(Float64))
            bs = BlockState(eq_b, pg)
            set_block_states!((x, b) -> State{2, Float64}(0.9, 1.1), bs, pg)
            pt = _WV._OnePart(pg, ts, bs)
            _WV._part_begin!(pt, eq_b, 0., 0.001)
            copyto!(parent(_WV._part_stage(pt, 1)), 1, _WV._part_state(pt), 1, num_blocks(eq_b) * pg.meta.N)
            parts = (pt,)
            block_boundary_allocations(parts, eq_b)
            block_launch_allocations(parts, eq_b)
            # Allow the driver's tag and hook dispatch overhead in addition to the launches.
            @test block_boundary_allocations(parts, eq_b) <= block_launch_allocations(parts, eq_b) + 1024
        end
    end

    @testset "Budget includes field setup's equation tables" begin
        eq = TabledTransport(eq_b)
        pg = grid(2)
        w = wall_faces(inner, eq, pg)
        plain = wall_faces(inner, eq, grid(2; bc = bcs(nothing)))
        estimate = memory_estimate(pg, MUSCL(Float64, 2, 2, 2, NoLimiter(), w))
        constant = memory_estimate(pg, MUSCL(Float64, 2, 2, 2, NoLimiter(), plain))
        @test estimate.fixed - constant.fixed == length(w.static_field.tags) + length(v) * sizeof(first(v))
    end

    @testset "Split conservative parts each cache the full field emission" begin
        function field_part(blocks; bc = bcs())
            pg = grid(2; bc)
            w = wall_faces(inner, eq_b, pg; first_block = first(blocks))
            sc = MUSCL(Float64, 2, 2, 2, NoLimiter(), w)
            ts = BlockTimeStepper(eq_b, sc, MOOD(), (), RK3_SSP_Tableau(Float64); blocks)
            bs = BlockState(eq_b, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(init(x, 2b - 1), init(x, 2b)), bs, pg)
            return BlockPart(pg, ts, bs)
        end
        previous = get_backend()
        try
            for backend in (PolyesterBackend(), KABackend(_WV.KA.CPU()))
                set_backend!(backend)
                whole = field_part(1:4)
                expected = BlockDevices(eq_b, [whole])
                parts = [field_part(1:1), field_part(2:4)]
                changed = bcs(RigidWallRotation((0., 0.), 0.1))
                @test_throws "same conservative wall velocity fields" BlockDevices(eq_b, [first(parts), field_part(2:4; bc = changed)])
                split = BlockDevices(eq_b, parts)
                full_cache = _WV._part_wall_faces(whole).static_field
                caches = map(pt -> _WV._part_wall_faces(pt).static_field, parts)
                ghosts = findall(j -> whole.pg.core.is_boundary[j] && whole.pg.core.tags[j] == 4, 1:whole.pg.meta.N)
                @test !isempty(ghosts)
                @test caches[1].params !== caches[2].params && caches[1].halves !== caches[2].halves
                for (pt, cache) in zip(parts, caches)
                    @test all(j -> cache.params[j] ≈ recipe(pt.pg, j), ghosts)
                    @test parent(cache.halves)[ghosts] == parent(full_cache.halves)[ghosts]
                    estimate(p) = memory_estimate(p.pg, p.ts, p.bs, p.ts.stages.divergence_interpolator)
                    budget = estimate(pt)
                    constant = estimate(field_part(pt.bs.blocks; bc = bcs(nothing)))
                    table = _WV._part_wall_faces(pt).host.field_setup.table
                    table_bytes = table === nothing ? 0 : length(table) * sizeof(eltype(table))
                    @test budget.per_particle - constant.per_particle == sizeof(eltype(cache.params)) + sizeof(eltype(cache.halves))
                    @test budget.fixed - constant.fixed == length(cache.tags) + table_bytes
                end
                dt = 0.001
                for t in (0., dt, 2dt)
                    expected(t, dt)
                    split(t, dt)
                end
                before = host_state(split)
                @test before ≈ host_state(expected) rtol = 5e-14
                for pt in parts
                    pt.pg.geometry.bc_map[4] = changed[4]
                end
                @test_throws ["tag 4", "Rebuild"] split(3dt, 0.)
                @test isequal(host_state(split), before)
            end
        finally
            set_backend!(previous)
        end
    end

    @testset "Tagged ghost feet drive the slot closure and hand-back" begin
        pg = grid(8)
        w = wall_faces(inner, eq_f, pg)
        sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        _WV.prepare_geometry!(sc, pg)
        @test w.host.field_setup.version[] == pg.meta.geometry_version
        @test !any(w.loctag)
        plain = wall_faces(inner, eq_f, grid(bc = bcs(nothing)))
        estimate = memory_estimate(pg, sc)
        constant = memory_estimate(pg, MUSCL(Float64, 2, 8, 2, NoLimiter(), plain))
        @test estimate.per_particle - constant.per_particle == sizeof(SVector{6, Float64})
        @test estimate.fixed - constant.fixed == length(w.static_field.tags)
        counts = p -> count(k -> _WV._closing_tag(w, pg, pg.neighbor.indices[k]) == 4, pg.neighbor.ranges[p])
        p = first(p for p in interior_indices(pg) if counts(p) >= 2 &&
                  any(k -> _WV._closing_tag(w, pg, pg.neighbor.indices[k]) == 1, pg.neighbor.ranges[p]))
        nb = pg.neighbor.ranges[p]
        field_ghosts = [j for k in nb for j in (pg.neighbor.indices[k],) if _WV._closing_tag(w, pg, j) == 4]
        @test length(unique(recipe(pg, j) for j in field_ghosts)) >= 2
        for j in field_ghosts
            E = emission(pg, j)
            @test w.static_field.params[j] ≈ recipe(pg, j)
            @test sum(E) ≈ 1
            @test sum(E[k] * v[k] for k in eachindex(v)) ≈ SVector(1, 1.25) .* recipe(pg, j)
        end
        # Independently form the Rusanov flux, close each mass flux in the lab
        # frame and form the summed increments of the regular and return passes.
        U = load_state
        z = zero(U)
        m = SVector(0.0)
        μ = 0.27
        w.mu[p] = SVector(μ)
        w.half[p] = _WV._halves(inner, eq_f, eq_f, U, Val(1))
        pair, returned, residual = z, z, 0.0
        for k in nb
            j = pg.neighbor.indices[k]
            _WV._closing_tag(w, pg, j) == 0 && continue
            c = sc.dweights[k]
            dir = _WV._dissipation_direction(w.inner, c, _WV.get_distances(pg)[k], false)
            fv = (L, R, d) -> (SVector{8}(u[d] for u in v) .* (L + R) + maximum(u -> abs(u[d]), v) * (L - R)) / 2
            flux_sum = (I, G) -> sum(c[d] * (dir[d] > 0 ? fv(I, G, d) : fv(G, I, d)) for d in 1:2)
            E = emission(pg, j)
            a, b = sum(flux_sum(U, z)), sum(flux_sum(z, E))
            λ = a > 0 && b < 0 ? -a / b : 0.0
            c′, λ′, _, _, _ = _WV._wall_slot_closure(_WV.CachedWeights(), w, sc, pg, p, j, pg.core.tags[j], nb,
                                                    c, dir, nothing, false)
            @test c′ == c
            @test only(λ′) ≈ λ rtol = 2e-14 atol = 2e-15
            if !iszero(λ)
                @test abs(sum(flux_sum(U, λ * E))) < 3e-15
            else
                residual += 2 * pg.core.volumes[p] * sum(flux_sum(U, U))
            end
            pair = pair + flux_sum(U, iszero(λ) ? U : λ * E) - flux_sum(U, U)
            returned += flux_sum(z, λ * μ * E)
        end
        @test norm(returned) > 0.01
        Y = fill(U, pg.meta.N)
        actual, r, _ = _WV._wall_pair_slots(_WV.CachedWeights(), w, sc, eq_f, Y, p, nb, pg, (z, m, m))
        @test actual ≈ pair
        @test only(r) ≈ residual atol = 2e-15
        @test _WV._wall_emit_slots(_WV.CachedWeights(), w, sc, eq_f, p, nb, pg, z) ≈ returned
        @test_throws ["shared_wall_tags", "velocity field"] wall_faces(inner, eq_f, grid(shape = Cuboid((0., 0.), (1., 1.))), shared_wall_tags = (4,))
        @test_throws ["tag 4", "prescribed temperature"] wall_faces(inner, eq_f, grid(bc = bcs(; local_face = true)))
        @test_throws ["invalid wall velocity", "tag 4"] wall_faces(inner, eq_f, grid(bc = bcs(x -> (NaN, 0.0))))
        @test_throws ["invalid wall velocity", "tag 4"] wall_faces(inner, eq_f, grid(bc = bcs(x -> (1.0,))))
        @test_throws ["unrealizable wall emission", "tag 4"] wall_faces(inner, eq_f, grid(bc = bcs(x -> (1.5, 0.0))))
        moving = Moving(Tagged(Cuboid((0., 0.), (1., 1.)), 4), translating((0.1, 0.)))
        @test_throws ["tag 4", "Moving or free-body"] wall_faces(inner, eq_f, grid(bc = bcs(), shape = moving))
    end

    @testset "Conservative passes, MOOD and restore" begin
        function standard(backend)
            set_backend!(backend)
            pg = grid(8)
            for i in 1:pg.meta.N
                pg.rhos[i] = State{8, Float64}(ntuple(k -> init(pg.core.positions[i], k), 8))
            end
            w = wall_faces(inner, eq_f, pg)
            sc = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
            ts = GeneralRKTimeStepper(eq_f, sc, MOOD(EPD1(), MOODu1(1e-3)), RK3_SSP_Tableau(Float64))
            return pg, w, ts
        end
        mass(pg, states) = sum(pg.core.volumes[i] * sum(states[i]) for i in interior_indices(pg))
        dt = 0.018
        previous = _WV.get_backend()
        try
            pg, w, ts = standard(PolyesterBackend())
            m0 = mass(pg, pg.rhos)
            ts(eq_f, pg, 0., dt)
            ck = checkpoint_state(pg)
            @test any(mood_flags(ts))
            @test abs(mass(pg, pg.rhos) - m0) < 3e-13
            ts(eq_f, pg, dt, dt)
            expected = checkpoint_state(pg).rhos
            old_version = w.host.field_setup.version[]
            restore_checkpoint!(pg, ck)
            @test old_version != pg.meta.geometry_version
            # Poison the derived data to ensure same-cloud restart actually rebuilds.
            fill!(parent(w.static_field.params), SVector(NaN, NaN))
            ts(eq_f, pg, dt, dt)
            @test w.host.field_setup.version[] == pg.meta.geometry_version
            @test isequal(checkpoint_state(pg).rhos, expected)
            pka, wka, ska = standard(KABackend(_WV.KA.CPU()))
            ska(eq_f, pka, 0., dt)
            ska(eq_f, pka, dt, dt)
            @test checkpoint_state(pka).rhos ≈ expected rtol = 5e-14
            @test any(mood_flags(ska))
            pgb = grid(2)
            wb = wall_faces(inner, eq_b, pgb)
            tsb = BlockTimeStepper(eq_b, MUSCL(Float64, 2, 2, 2, NoLimiter(), wb), MOOD(EPD1(), MOODu1(1e-3)), (), RK3_SSP_Tableau(Float64))
            bs = BlockState(eq_b, pgb)
            set_block_states!((x, b) -> State{2, Float64}(init(x, 2b - 1), init(x, 2b)), bs, pgb)
            tsb(eq_b, pgb, bs, 0., dt)
            tsb(eq_b, pgb, bs, dt, dt)
            @test block_vs_full(bs, expected) < 5e-13
            @test any(mood_flags(tsb))
        finally
            set_backend!(previous)
        end
    end

    @testset "Traction sees velocity at each facet quadrature point" begin
        pg = grid(8)
        fill!(parent(pg.rhos), load_state)
        facets = [(SVector(0.3, 1.), SVector(0., 1.), 0.3), (SVector(0.8, 1.), SVector(0., 1.), 0.7)]
        center = SVector(0.4, 0.15)
        patch = PatchLoad(4, facets; center, reference_pressure = 2.)
        load = patch_load(eq_f, pg, patch)
        force, torque = zero(center), 0.0
        for (x, n, weight) in facets
            w = SVector(0.24 + 0.16 * x[1]^2, 0.)
            f = weight * (sum(load_state[k] * dot(v[k], n) * (v[k] - w) for k in eachindex(v)) - 2 * n)
            force += f
            torque += (x[1] - center[1]) * f[2] - (x[2] - center[2]) * f[1]
        end
        @test load.force ≈ force
        @test only(load.torque) ≈ torque
    end

    @testset "3-D field reaches the static-face cache" begin
        r = RigidWallRotation((0.3, 0.5, 0.), (0, 0, 4), 0.18)
        points = [SVector(x, y, z) for z in (0., 1.) for (x, y) in ((0., 0.), (1., 0.), (1., 1.), (0., 1.))]
        triangles = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5),
                     (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]
        tags = [1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 1, 1]
        geom = GeometricDomain(TriangleSurface(points, triangles; tags, smooth_normals = false); bc_map = bcs(r))
        pg = ParticleGrid(geom, (0.25, 0.25, 0.25), ExponentialWeightFunction(1., 0.64), 8)
        eq = DiscreteTransport(Val(8), [(x, y, z) for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
        w = wall_faces(inner, eq, pg)
        ghosts = [i for i in 1:pg.meta.N if pg.core.is_boundary[i] && pg.core.tags[i] == 4]
        @test !isempty(ghosts)
        for i in ghosts
            n = pg.core.normals[i]
            x = pg.core.positions[i] - pg.core.wall_distances[i] * n
            raw = 0.18 * SVector(0.5 - x[2], x[1] - 0.3, 0.)
            @test w.static_field.params[i] ≈ raw - dot(raw, n) * n
        end
    end
end

# A discrete two-species mirror operator with Gaussian emission and independent
# half-range mass balance for each species. Partial sums drop the exp(-|w|²/2θ)
# factor, which the finalizer restores before applying the full Gaussian.
struct SlidingGhostWall{F}
    field::F
end
_WV.wall_velocity_field(op::SlidingGhostWall) = op.field
@inline _slide(op, wall) = _WV._wall_sliding_velocity(op.field, wall)
@inline _wall_theta(s) = s == 1 ? 1.0 : 0.6
@inline _wall_group_index(b, nb) = b <= nb ÷ 2 ? 1 : 2
_WV.wall_reduction_type(::SlidingGhostWall, ::TabledTransport) = SVector{2, Float64}
_WV.wall_partial_type(::SlidingGhostWall, ::TabledTransport) = SVector{4, Float64}
_WV.wall_apply_reads_blocks(::SlidingGhostWall, eq) = false
_WV.wall_velocity_valid(::SlidingGhostWall, eq, w::Space) = norm(w) < 0.6

struct WallSelectorProbe end
(::WallSelectorProbe)(x) = NonlinearWallVelocity()(x)
const _wall_selector = Threads.Atomic{Int}(0)
const _wall_validation_selectors = Threads.Atomic{Int}(0)
function _WV.wall_velocity_valid(::SlidingGhostWall{WallSelectorProbe}, ::TabledTransport, w::Space)
    Threads.atomic_or!(_wall_validation_selectors, 1 << _wall_selector[])
    return norm(w) < 0.6
end

@inline function _WV.block_wall_partial(op::SlidingGhostWall, eq::TabledTransport{D, W}, U::State, b, wall) where {D, W}
    w = _slide(op, wall)
    s = _wall_group_index(b, _WV.num_blocks(eq))
    θ = _wall_theta(s)
    a, e = 0.0, 0.0
    @inbounds for k in 1:W
        v = _tspeed(eq, (b - 1) * W + k)
        c = dot(v - w, wall.normal)
        a += max(c, 0.0) * U[k]
        e -= min(c, 0.0) * exp((2dot(w, v) - sum(abs2, v)) / (2θ))
    end
    return s == 1 ? SVector(a, e, 0.0, 0.0) : SVector(0.0, 0.0, a, e)
end

@inline function _WV.block_wall_finalize(op::SlidingGhostWall, eq::TabledTransport, q, wall)
    w = _slide(op, wall)
    return SVector(ntuple(@inline(s -> q[2s - 1] / (q[2s] * exp(-sum(abs2, w) / (2 * _wall_theta(s))))), Val(2)))
end

@inline function _WV.block_wall_reduce(op::SlidingGhostWall, eq::TabledTransport, Y, N, nb, g, wall)
    q = zero(SVector{4, Float64})
    @inbounds for b in 1:nb
        q += _WV.block_wall_partial(op, eq, Y[(b - 1) * N + g], b, wall)
    end
    return _WV.block_wall_finalize(op, eq, q, wall)
end

@inline function _WV.block_wall_apply(op::SlidingGhostWall, eq::TabledTransport{D, W}, U::State, b, ρ, wall, ::Nothing, N, nb, g) where {D, W}
    w = _slide(op, wall)
    s = _wall_group_index(b, nb)
    return State{W, Float64}(ntuple(Val(W)) do k
        @inline
        c = _tspeed(eq, (b - 1) * W + k) - w
        dot(c, wall.normal) >= 0 ? U[k] : ρ[s] * exp(-sum(abs2, c) / (2 * _wall_theta(s)))
    end)
end

@inline function (op::SlidingGhostWall)(eq::DiscreteTransport{2, 8}, U::State{8, Float64}, wall)
    w = _slide(op, wall)
    return State{8, Float64}(ntuple(Val(8)) do k
        @inline
        s = k <= 4 ? 1 : 2
        c = eq.speeds[k] - w
        dot(c, wall.normal) >= 0 && return U[k]
        a, e = 0.0, 0.0
        for j in (s == 1 ? (1:4) : (5:8))
            v = eq.speeds[j] - w
            cn = dot(v, wall.normal)
            a += max(cn, 0.0) * U[j]
            e -= min(cn, 0.0) * exp(-sum(abs2, v) / (2 * _wall_theta(s)))
        end
        a / e * exp(-sum(abs2, c) / (2 * _wall_theta(s)))
    end)
end

@testset "Prescribed mirror walls on standard and split block states" begin
    v = [SVector(x, y) for _ in 1:2 for y in (-1.0, 1.0) for x in (-1.2, 1.2)]
    U = State{8, Float64}(0.7, 0.8, 1.1, 1.2, 0.4, 0.3, 0.6, 0.7)
    eq_b = TabledTransport(DiscreteTransport(Val(2), Tuple.(v)))
    eq_f = DiscreteTransport(Val(8), Tuple.(v))
    lid = MirrorBC(SlidingGhostWall(NonlinearWallVelocity()); degree = 0)
    function ghost_grid(W, bc = lid)
        conditions = Dict{Int, AbstractBoundaryCondition}(tag => FixedDirichlet() for tag in 1:3)
        conditions[4] = bc
        dom = get_rectangular_domain(Float64, (0., 0.), (1., 1.); bc_map = conditions)
        return ParticleGrid(dom, (0.125, 0.125), ExponentialWeightFunction(1., 0.32), W)
    end
    dt = 1e-8
    previous = _WV.get_backend()
    try
        for backend in (PolyesterBackend(), KABackend(_WV.KA.CPU()))
            set_backend!(backend)
            pg = ghost_grid(8)
            fill!(parent(pg.rhos), U)
            ts = GeneralRKTimeStepper(eq_f, MUSCL(Float64, 2, 8, 2, NoLimiter(), RusanovFlux()), MOOD(), RK2_SSP_Tableau(Float64))
            ts(eq_f, pg, 0., dt)
            function part(r, pgb = ghost_grid(2); activate = nothing)
                _WV._exact_sizes!(pgb)
                bs = BlockState(eq_b, pgb; blocks = r)
                set_block_states!((x, b) -> State{2, Float64}(U[2b - 1], U[2b]), bs, pgb)
                tsb = BlockTimeStepper(eq_b, MUSCL(Float64, 2, 2, 2, NoLimiter(), RusanovFlux()), RK2_SSP_Tableau(Float64); blocks = r)
                return BlockPart(pgb, tsb, bs; activate)
            end
            full = part(1:4)
            full.ts(eq_b, full.pg, full.bs, 0., dt)
            split = BlockDevices(eq_b, [part(1:2), part(3:4)])
            split(0., dt)
            cache = full.ts.ghost_fit_cache
            @test cache.version == full.pg.meta.geometry_version
            fits = cache.rows
            @test first(fits) > 0
            ts(eq_f, pg, dt, dt)
            full.ts(eq_b, full.pg, full.bs, dt, dt)
            split(dt, dt)
            @test cache.version == full.pg.meta.geometry_version && cache.rows == fits
            @test block_vs_full(full.bs, view(pg.rhos, 1:pg.meta.N)) < 5e-14
            @test host_state(split) ≈ checkpoint_state(full.pg, full.bs).blocks rtol = 5e-14
            @test haskey(first(split.parts).rows, (:sums, SVector{4, Float64}))
            for j in 1:pg.meta.N
                pg.core.tags[j] == 4 && pg.core.is_boundary[j] || continue
                xg = pg.core.positions[j]
                @test pg.core.normals[j] == SVector(0., 1.)
                w = 0.24 + 0.16 * xg[1]^2
                for (s, r) in enumerate((1:4, 5:8))
                    e = [exp(-sum(abs2, v[k] - SVector(w, 0.)) / (2 * _wall_theta(s))) for k in r]
                    ρ = sum(U[k] for k in r if v[k][2] > 0) / sum(e[k - first(r) + 1] for k in r if v[k][2] < 0)
                    expected = [v[k][2] > 0 ? U[k] : ρ * e[k - first(r) + 1] for k in r]
                    @test pg.rhos[j][SVector{4}(r)] ≈ expected atol = 2e-7
                    @test abs(sum(pg.rhos[j][k] * v[k][2] for k in r)) < 2e-7
                end
            end
            # Validate an invalid emission in the mirror-only path before the operator runs.
            bad = ghost_grid(8, MirrorBC(SlidingGhostWall(x -> (1., 0.)); degree = 0))
            @test_throws ["unrealizable wall emission", "tag 4"] ts(eq_f, bad, 0., dt)

            if backend isa PolyesterBackend
                owner = current_task()
                function selected_part(r)
                    bc = MirrorBC(SlidingGhostWall(WallSelectorProbe()); degree = 0)
                    pgb = ghost_grid(2, bc)
                    pgb.geometry.bc_map[3] = bc
                    # The selector models the device context of the task driving the step.
                    return part(r, pgb; activate = () -> (current_task() === owner && (_wall_selector[] = first(r))))
                end
                selected = BlockDevices(eq_b, [selected_part(1:2), selected_part(3:4)])
                _wall_selector[] = 3
                _wall_validation_selectors[] = 0
                selected(0., dt)
                @test _wall_validation_selectors[] == 1 << 1
                @test all(tag -> haskey(first(selected.parts).pg.meta.wall_velocity_checks, tag), (3, 4))
            end
        end
    finally
        set_backend!(previous)
    end
end
