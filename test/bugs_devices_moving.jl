@isdefined(block_pg_1d) || include("block_helpers.jl")

# Moving boundary pieces and free bodies on a block state split over parts (`BlockDevices`, host parts): every part holds
# the whole cloud and sweeps it in lockstep with its own blocks, the load on a free body is the sum of the parts' partial
# stress moments. The reference is the single block stepper.

const _MV_SYM = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
const _MV_H = 0.025
const _MV_DT = 0.3 * _MV_H / 2.0                                   # (a piston at 0.5 moves 0.075 h per step)
const _MV_RANGES = ([1:2, 3:4], [1:1, 2:2, 3:3, 4:4])
# a tube closed by a piston: the half space x > 1, prescribed or a free body
_mv_face() = Tagged(HalfSpace((1.0,), (1.0,)), 2)
_mv_piston(v) = () -> Moving(_mv_face(), translating((v,)))
_mv_free(; mass = 20.0, velocity = (0.0,)) = free_body(_mv_face(); mass, velocity, center = (1.0,))
_mv_geometry(piece, op = ReflectOp()) =
    GeometricDomain(intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), piece); mins = (0.0,), maxs = (1.5,),
                    bc_map = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(op), 2 => MirrorBC(op)))
_mv_grid(geom) = ParticleGrid(geom, (_MV_H,), ExponentialWeightFunction(1.0, 2.5_MV_H), 2)
_mv_tube(piece) = () -> _mv_grid(_mv_geometry(piece()))
_mv_ic(x, b) = State{2, Float64}(1 + 0.2b * exp(-20 * (x[1] - 0.5)^2), 1.0 + 0.1b)
_mv_scheme() = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
# The reflection and the load for the transport with the cross-block admissibility
struct _GuardedReflect end
HyperCloudCore.wall_reduction_type(::_GuardedReflect, g::GuardedTransport) = HyperCloudCore.wall_reduction_type(ReflectOp(), g.eq)
@inline HyperCloudCore.block_wall_reduce(::_GuardedReflect, g::GuardedTransport, args...) = HyperCloudCore.block_wall_reduce(ReflectOp(), g.eq, args...)
@inline HyperCloudCore.block_wall_apply(::_GuardedReflect, g::GuardedTransport, args...) = HyperCloudCore.block_wall_apply(ReflectOp(), g.eq, args...)
@inline HyperCloudCore.block_stress_moments(g::GuardedTransport, U::State, b::Int) = HyperCloudCore.block_stress_moments(g.eq, U, b)
@inline HyperCloudCore.wall_traction(g::GuardedTransport, m, wall) = HyperCloudCore.wall_traction(g.eq, m, wall)
_mv_stepper(eq; kw...) = BlockTimeStepper(eq, _mv_scheme(), RK2_SSP_Tableau(Float64); kw...)

# The single block stepper's run and the split over `ranges`: `grid()` makes a grid (one per part), `stepper(eq; blocks)`
# a stepper, `ic(x, b)` the state of block `b`
function _mv_single(eq, grid, stepper, ic)
    pg = grid()
    bs = BlockState(eq, pg)
    set_block_states!(ic, bs, pg)
    return (; pg, ts = stepper(eq), bs)
end
function _mv_split(eq, grid, stepper, ic, ranges; activate = nothing)
    return BlockDevices(eq, map(ranges) do r
        pg = grid()
        bs = BlockState(eq, pg; blocks = r)
        set_block_states!(ic, bs, pg)
        BlockPart(pg, stepper(eq; blocks = r), bs; activate)
    end)
end
_mv_steps(tend, dt) = (n = ceil(Int, tend / dt - 1e-9); [((k - 1) * dt, k == n ? tend - (n - 1) * dt : dt) for k in 1:n])
_mv_run!(devs::BlockDevices, steps) = foreach(((t, d),) -> devs(t, d), steps)
_mv_cloud(pg) = (c = pg.core; map(a -> a[1:pg.meta.N], (c.tags, c.is_boundary, c.positions, c.volumes)))
_mv_maxdiff(a, b) = maximum(maximum(abs, x - y) for (x, y) in zip(a, b))
_mv_state_diff(devs, s) = _mv_maxdiff(host_state(devs), parent(s.bs.data)[1:(s.bs.nb * s.bs.N[])])
_mv_history(pg) = body_history(only(free_bodies(pg)))

# The splits next to the single stepper over `steps`, the clouds compared after every step. `parts_equal`: bitwise the
# same cloud on every part; `set_equal`: the particles of the single stepper (counts, tags, flags); `cloud_diff`: the
# largest difference of a position or volume from the single one's; `removed`, `inserted`: the interior particles the
# sweeps took and added (the interior of the cloud does not move, so a position that goes or comes is an event); `flagged`,
# `flags_equal`: the particles MOOD flagged in the steps, and whether every part flagged the same ones.
function _mv_compare(eq, grid, stepper, ic, steps; ranges = _MV_RANGES)
    s = _mv_single(eq, grid, stepper, ic)
    splits = [_mv_split(eq, grid, stepper, ic, r) for r in ranges]
    interior() = Set(s.pg.core.positions[interior_indices(s.pg)])
    removed = inserted = flagged = 0
    parts_equal = set_equal = flags_equal = true
    cloud_diff = 0.0
    for (t, dt) in steps
        before = interior()
        N0 = s.pg.meta.N                                                        # (the flags are those of the step, before its sweep)
        s.ts(eq, s.pg, s.bs, t, dt)
        flags = mood_flags(s.ts)[1:N0]
        flagged += count(flags)
        after = interior()
        removed  += length(setdiff(before, after))
        inserted += length(setdiff(after, before))
        ref = _mv_cloud(s.pg)
        for devs in splits
            devs(t, dt)
            # (a run that has diverged may hold fewer particles: a failed test, not a bounds error)
            flags_equal &= all(pt -> (f = mood_flags(pt.ts); length(f) >= N0 && f[1:N0] == flags), devs.parts)
            cloud = _mv_cloud(first(devs.parts).pg)
            parts_equal &= all(pt -> _mv_cloud(pt.pg) == cloud && pt.bs.N[] == length(cloud[1]), devs.parts)
            same = cloud[1:2] == ref[1:2]
            set_equal &= same
            same && (cloud_diff = max(cloud_diff, _mv_maxdiff(cloud[3], ref[3]), _mv_maxdiff(cloud[4], ref[4])))
        end
    end
    return (; s, splits, removed, inserted, parts_equal, set_equal, cloud_diff, flagged, flags_equal)
end
# The trajectory of the body on every part next to the reference: one entry per step, the centres and forces to round-off
function _mv_check_body(devs, ref; tol = 1e-13)
    for pt in devs.parts
        h = _mv_history(pt.pg)
        @test h.time == ref.time
        @test _mv_maxdiff(h.center, ref.center) <= tol && _mv_maxdiff(h.force, ref.force) <= 100tol
        @test h.center == _mv_history(first(devs.parts).pg).center
    end
end

# A smooth displacement that vanishes before and after the sixth sub-interval of the delayed start.
function _mv_transient(amplitude)
    function motion(t)
        z = (t - 6/128) * 128
        bump = max(0.0, 1 - z*z)
        m = RigidMotion(1)
        return RigidMotion(SVector(-0.5t + amplitude * bump^2), m.R,
                           SVector(-0.5 - 4*128*amplitude*z*bump), m.Ω)
    end
    return Moving(_mv_face(), motion)
end

@testset "Moving pieces and free bodies on a split state" begin
    eq = DiscreteTransport(Val(2), _MV_SYM)                                     # 4 blocks

    @testset "1-D: prescribed pistons and a free one against the single block stepper" begin
        for (v, tend) in ((-0.5, 0.2), (0.5, 0.2))
            r = _mv_compare(eq, _mv_tube(_mv_piston(v)), _mv_stepper, _mv_ic, _mv_steps(tend, _MV_DT))
            @test (v < 0 ? r.removed : r.inserted) > 1
            # (the sweep reads no state for its decisions, and no reduction the states depend on is split here: bitwise)
            @test r.parts_equal && r.set_equal && r.cloud_diff == 0
            @test all(devs -> _mv_state_diff(devs, r.s) == 0, r.splits)
        end
        r = _mv_compare(eq, _mv_tube(_mv_free), _mv_stepper, _mv_ic, _mv_steps(0.3, _MV_DT))
        ref = _mv_history(r.s.pg)
        @test ref.center[end][1] > 1.02 && r.inserted > 1                       # (pushed out, the cloud followed)
        @test r.parts_equal && r.set_equal && r.cloud_diff <= 1e-13
        for devs in r.splits
            @test _mv_state_diff(devs, r.s) <= 1e-13
            _mv_check_body(devs, ref)
        end
    end

    @testset "MOOD across the blocks and an implicit source next to a free piston moving in" begin
        # (the body's load, the source's parameters, the admissibility and the flags exchanged on a cloud that changes)
        g = GuardedTransport(eq)
        stepper(eq; kw...) = BlockTimeStepper(eq, MUSCL(Float64, 1, 2, 2, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-3)), (BlockSourceTerm(MeanRelaxation(0.05)),),
                                              IMEX_ARS222_Tableau(Float64); kw...)
        grid() = _mv_grid(_mv_geometry(_mv_free(mass = 200.0, velocity = (-0.5,)), _GuardedReflect()))
        ic(x, b) = State{2, Float64}(1.6 + (0.3 < x[1] < 0.8 ? 0.5b : 0.0), 1.6)
        r = _mv_compare(g, grid, stepper, ic, _mv_steps(0.2, _MV_DT); ranges = ([1:3, 4:4],))
        devs = only(r.splits)
        @test r.removed > 1 && r.parts_equal && r.set_equal && r.cloud_diff <= 1e-13
        @test _mv_state_diff(devs, r.s) <= 1e-12
        _mv_check_body(devs, _mv_history(r.s.pg))
        @test r.flagged > 0 && r.flags_equal
        prescribed() = _mv_grid(_mv_geometry(_mv_piston(-0.5)(), _GuardedReflect()))
        r = _mv_compare(g, prescribed, stepper, _mv_ic, _mv_steps(0.2, _MV_DT); ranges = ([1:2, 3:4],))
        @test r.parts_equal && r.set_equal && r.cloud_diff == 0
        @test _mv_state_diff(only(r.splits), r.s) <= 1e-12

    end

    @testset "2-D: a rotating bar and a falling ball in a cavity" begin
        s   = sqrt(0.5)
        eq2 = DiscreteTransport(Val(2), [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (s, s), (-s, -s), (s, -s), (-s, s)])
        h   = 1 / 20
        # the static walls apply their parameters alone (each part gathers the rows of its ghosts); the bar's condition gets
        # the rows of all blocks, the ball's only its own
        grid(piece, op) = () -> ParticleGrid(
            GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - piece(); mins = (0.0, 0.0), maxs = (1.0, 1.0),
                            bc_map = Dict{Int, AbstractBoundaryCondition}((k => MirrorBC(WallSumLocal()) for k in 1:4)..., 5 => MirrorBC(op))),
            (h, h), ExponentialWeightFunction(1.0, 3.5h), 2)
        stepper(eq; kw...) = BlockTimeStepper(eq, MUSCL(Float64, 2, 2, 2, BarthJespersenLimiter(:hard), RusanovFlux()), RK2_SSP_Tableau(Float64); kw...)
        ic(x, b) = State{2, Float64}(1 + 0.2 * exp(-20 * sum(abs2, x - SVector(0.7, 0.3))) * b, 1.0 + 0.05b)
        bar()  = Moving(Tagged(Cuboid((0.3, 0.45), (0.7, 0.55)), 5), rotating(3.0; center = (0.5, 0.5)))
        # Place the ball off the symmetry line of the cavity.
        ball() = free_body(Tagged(Ball((0.513, 0.6), 0.15), 5); density = 2.0, gravity = (0.0, -5.0))
        r = _mv_compare(eq2, grid(bar, WallSumOp()), stepper, ic, _mv_steps(0.15, 0.3h))
        @test r.removed > 0 && r.inserted > 0
        @test r.parts_equal && r.set_equal && r.cloud_diff == 0
        @test all(devs -> _mv_state_diff(devs, r.s) == 0, r.splits)
        r = _mv_compare(eq2, grid(ball, WallSumLocal()), stepper, ic, _mv_steps(0.2, 0.3h))
        ref = _mv_history(r.s.pg)
        @test ref.center[end][2] < 0.6 && r.removed > 0 && r.inserted > 0
        @test r.parts_equal && r.set_equal && r.cloud_diff <= 1e-13
        for devs in r.splits
            @test _mv_state_diff(devs, r.s) <= 1e-12
            _mv_check_body(devs, ref)
        end
    end

    @testset "Parts that share the geometry, run in tasks, and the KernelAbstractions CPU backend" begin
        steps = _mv_steps(0.15, _MV_DT)
        ref = _mv_split(eq, _mv_tube(_mv_free), _mv_stepper, _mv_ic, [1:2, 3:4])
        _mv_run!(ref, steps)
        # the parts of a `device_grid` share the geometry object and with it the body, and step in one task per part
        for backend in (PolyesterBackend(), KABackend(HyperCloudCore.KA.CPU()))
            set_backend!(backend)
            try
                geom = _mv_geometry(_mv_free())
                devs = _mv_split(eq, () -> _mv_grid(geom), _mv_stepper, _mv_ic, [1:2, 3:4]; activate = () -> nothing)
                @test devs.parts[1].pg.geometry === devs.parts[2].pg.geometry
                _mv_run!(devs, steps)
                tol = backend isa KABackend ? 1e-12 : 0.0
                @test _mv_cloud(devs.parts[1].pg) == _mv_cloud(devs.parts[2].pg)
                @test _mv_cloud(devs.parts[1].pg)[1:2] == _mv_cloud(ref.parts[1].pg)[1:2]
                @test _mv_maxdiff(host_state(devs), host_state(ref)) <= tol
                _mv_check_body(devs, _mv_history(ref.parts[1].pg); tol)
                @test length(_mv_history(devs.parts[2].pg).time) == length(steps)   # (advanced once per step)
            finally
                set_backend!(PolyesterBackend())
            end
        end
    end

    @testset "The comparison of the clouds" begin
        checksum = HyperCloudCore._cloud_checksum
        for T in (Float32, Float64)
            pg = block_pg_1d(20, 2; T)
            c0 = checksum(pg)
            @test checksum(deepcopy(pg)) == c0
            c = pg.core
            changes = (() -> (c.positions[3] = nextfloat.(c.positions[3])), () -> (c.volumes[7] = nextfloat(c.volumes[7])),
                       () -> (c.tags[5] += 1), () -> (c.is_boundary[2] = !c.is_boundary[2]),
                       () -> ((c.positions[4], c.positions[9]) = (c.positions[9], c.positions[4])))
            sums = [(f(); checksum(pg)) for f in changes]
            @test allunique([c0; sums])
            set_backend!(KABackend(HyperCloudCore.KA.CPU()))
            try
                @test checksum(pg) == last(sums)                                # (the same number on every backend)
            finally
                set_backend!(PolyesterBackend())
            end
        end

        steps = _mv_steps(0.1, _MV_DT)
        devs = _mv_split(eq, _mv_tube(_mv_piston(-0.5)), _mv_stepper, _mv_ic, [1:2, 3:3, 4:4])
        _mv_run!(devs, steps[1:3])
        before = host_state(devs)
        pg = devs.parts[3].pg
        k  = first(interior_indices(pg))
        pg.core.volumes[k] *= 1 + 1e-12
        # stopped before the step touches the state, the message names the part, the array and the particle
        @test_throws ["clouds differ after the sync", "volumes of parts 1 and 3", "particle $k of"] devs(steps[4]...)
        @test host_state(devs) == before
        # Wall geometry is used by the boundary fits even when the particle positions agree.
        for (field, perturb) in ((:wall_distances, x -> x / 4), (:normals, -), (:wall_curvatures, x -> x .+ 1))
            devs = _mv_split(eq, _mv_tube(_mv_piston(-0.5)), _mv_stepper, _mv_ic, [1:2, 3:4])
            pg = devs.parts[2].pg
            k = findfirst(i -> pg.core.tags[i] == 2, 1:pg.meta.N)
            a = getproperty(pg.core, field)
            a[k] = perturb(a[k])
            @test_throws ["clouds differ after the sync", "$field of parts 1 and 2", "particle $k of"] devs(0.0, _MV_DT)
        end
        # another number of particles
        devs = _mv_split(eq, _mv_tube(_mv_piston(-0.5)), _mv_stepper, _mv_ic, [1:2, 3:4])
        devs.parts[2].pg.meta.N -= 1
        @test_throws "part 1 holds" HyperCloudCore._check_same_cloud(devs, "test", 0.0)
        # (and a state of another particle count than its grid is refused before the sync)
        @test_throws "was set for" devs(0.0, _MV_DT)
    end

    @testset "What a split state refuses with moving pieces" begin
        mixed(pieces) = (grids = [_mv_tube(p) for p in pieces]; _mv_split(eq, () -> popfirst!(grids)(), _mv_stepper, _mv_ic, [1:2, 3:4]))
        @test_throws ArgumentError mixed((_mv_piston(-0.5), _mv_face))          # (a static wall there: another cloud)
        @test_throws "the same moving pieces and free bodies" mixed((_mv_piston(-0.5), _mv_free))
        @test_throws "same prescribed motion and parameters" mixed((_mv_piston(-0.5), _mv_piston(0.5)))
        @test_throws "same rigid-body `mass`" mixed((_mv_free, () -> _mv_free(mass = 21.0)))
        @test_throws "same rigid-body `V0`" mixed((_mv_free, () -> _mv_free(velocity = (0.25,))))
        free(; kw...) = free_body(_mv_face(); mass = 20.0, center = (1.0,), kw...)
        @test_throws "same rigid-body `translate`" mixed((_mv_free, () -> free(translate = false)))
        @test_throws "same rigid-body `clearance`" mixed((_mv_free, () -> free(clearance = 0.1)))
        @test_throws "same rigid-body `rotate`" mixed((_mv_free, () -> free(rotate = false)))
        b = _mv_free()
        @test_throws "shares a rigid body already owned" _mv_split(eq, () -> _mv_grid(_mv_geometry(b)), _mv_stepper, _mv_ic, [1:2, 3:4])
        function accelerated()
            piece = _mv_free()
            piece.motion.acc[1] = SVector(1.0)
            return piece
        end
        @test_throws "same rigid-body `acc`" mixed((_mv_free, accelerated))

        full_search = [false, true]
        configured(eq; kw...) = _mv_stepper(eq; full_search_per_stage = popfirst!(full_search), kw...)
        @test_throws "same `full_search_per_stage`" _mv_split(eq, _mv_tube(_mv_free), configured, _mv_ic, [1:2, 3:4])
        diagnosed(eq; kw...) = BlockTimeStepper(eq, _mv_scheme(), MOOD(EPD1(), MOODu1(1e-3); diagnostics = true), (), RK2_SSP_Tableau(Float64); kw...)
        @test_throws "the MOOD diagnostics are not available" _mv_split(eq, _mv_tube(_mv_free), diagnosed, _mv_ic, [1:2, 3:4])
        # a grid mover with moving pieces is refused as on one device, before anything changes
        moved() = ParticleGrid(_mv_geometry(_mv_piston(-0.5)()), (_MV_H,), ExponentialWeightFunction(1.0, 2.5_MV_H), 2; mover = LagrangianMover())
        @test_throws "static interior cloud (NoGridMover)" _mv_split(eq, moved, _mv_stepper, _mv_ic, [1:2, 3:4])

        movers = (ScaledLagrangianMover(0.5), ScaledLagrangianMover(0.75))
        function static_grid(mover)
            pg = block_pg_1d(40, 2)
            return ParticleGrid(pg.geometry, Tuple(pg.meta.dx), pg.neighbor.weight_func, 2; mover)
        end
        grids = [static_grid(m) for m in movers]
        @test_throws "same grid mover and parameters" _mv_split(eq, () -> popfirst!(grids), _mv_stepper, _mv_ic, [1:2, 3:4])
    end

    @testset "Each delayed-start sweep is checked" begin
        # Inject a different part after construction to exercise the runtime guard independently of preflight.
        make(a) = _mv_split(eq, _mv_tube(() -> _mv_transient(a)), _mv_stepper, _mv_ic, [1:2, 3:4])
        devs = make(0.0)
        ref = _mv_single(eq, _mv_tube(() -> _mv_transient(0.0)), _mv_stepper, _mv_ic)
        ref.ts(eq, ref.pg, ref.bs, 0.25, _MV_DT)
        devs(0.25, _MV_DT)
        @test _mv_state_diff(devs, ref) == 0
        devs = make(0.0)
        devs.parts[2] = make(2.0^-15).parts[2]
        @test all(pt -> HyperCloudCore._sync_substeps(pt.pg, 0.0, 0.25) == 32, devs.parts)
        @test_throws ["clouds differ after the sync", "at t = 0.046875", "positions of parts 1 and 2"] devs(0.25, _MV_DT)
        @test all(pt -> pt.pg.meta.sweep_time == 6/128 && pt.bs.N[] == pt.pg.meta.N, devs.parts)
    end

    @testset "Remapped blocks are reused with a fresh host grid" begin
        pg = _mv_tube(_mv_piston(-0.5))()
        copied = deepcopy(pg)
        block = copy(parent(pg.rhos))
        make_calls = Ref(0)
        states = HyperCloudCore._LazyStates(() -> (make_calls[] += 1; [block]))
        @test HyperCloudCore._states_now(states, pg)[1] === pg.rhos
        arrays = HyperCloudCore._states_now(states, copied)
        @test arrays[1] === copied.rhos && arrays[2] === block && make_calls[] == 1
    end

    @testset "Partial stress moments are summed in part order" begin
        devs = _mv_split(eq, _mv_tube(_mv_free), _mv_stepper, _mv_ic, [1:1, 2:2, 3:3, 4:4])
        pg = first(devs.parts).pg
        # In Float64, ((2^54 + 1) - 2^54) + 2 = 2. In reverse order the sum is 4.
        partials = (2.0^54, 1.0, -2.0^54, 2.0)
        moments!(out, ids, n, pt, _) = fill!(view(out, 1:n), SVector(0.0, 0.0, partials[first(pt.bs.blocks)]))
        N, c = pg.meta.N, pg.core
        expected, _ = body_load(eq, pg, only(pg.geometry.pieces), fill(SVector(0.0, 0.0, 2.0), N),
                                c.positions, c.is_boundary, 0.0)
        @test !iszero(expected)
        HyperCloudCore._advance_bodies_from_load!(devs, devs.parts, eq, 0.0, _MV_DT, moments!)
        @test [only(_mv_history(pt.pg).force) for pt in devs.parts] == fill(expected, 4)
    end

    @testset "Checkpoints: the same split bit for bit, other splits and a single state to round-off" begin
        steps = _mv_steps(0.2, _MV_DT)
        for piece in (_mv_piston(-0.5), _mv_free)
            make(ranges) = _mv_split(eq, _mv_tube(piece), _mv_stepper, _mv_ic, ranges)
            a = make([1:2, 3:4])
            _mv_run!(a, steps[1:20])
            ck = checkpoint_state(a)
            n  = a.parts[1].pg.meta.N
            _mv_run!(a, steps[21:end])
            @test a.parts[1].pg.meta.N != n                                     # (the sweeps go on after the restart)
            final, cloud = host_state(a), _mv_cloud(a.parts[1].pg)
            for ranges in ([1:2, 3:4], [1:1, 2:2, 3:3, 4:4], [1:4])
                b = restore_checkpoint!(make(ranges), ck)
                _mv_run!(b, steps[21:end])
                tol = length(ranges) == 2 ? 0.0 : 1e-13
                @test _mv_maxdiff(host_state(b), final) <= tol
                @test all(pt -> _mv_cloud(pt.pg)[1:2] == cloud[1:2] && _mv_maxdiff(_mv_cloud(pt.pg)[3], cloud[3]) <= tol, b.parts)
                piece === _mv_free && _mv_check_body(b, _mv_history(a.parts[1].pg); tol)
            end
            # a single block state continues the split's checkpoint, and a split continues the single one's
            s = _mv_single(eq, _mv_tube(piece), _mv_stepper, _mv_ic)
            restore_checkpoint!(s.pg, s.bs, ck)
            foreach(((t, d),) -> s.ts(eq, s.pg, s.bs, t, d), steps[21:30])
            b = restore_checkpoint!(make([1:1, 2:4]), checkpoint_state(s.pg, s.bs))
            foreach(((t, d),) -> s.ts(eq, s.pg, s.bs, t, d), steps[31:end])
            _mv_run!(b, steps[31:end])
            @test _mv_state_diff(a, s) <= 1e-13 && _mv_state_diff(b, s) <= 1e-13
            @test _mv_cloud(s.pg)[1:2] == cloud[1:2] == _mv_cloud(b.parts[2].pg)[1:2]
        end
    end
end

@testset "Split patch diagnostics validate the live cloud and state" begin
    eq = DiscreteTransport(Val(2), _MV_SYM)
    bc = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(ReflectOp()) for t in (1, 2))
    grid() = block_pg_1d(40, 2; bc)
    patch = PatchLoad(1, [((-1.0,), (-1.0,), 1.0)])
    single = _mv_single(eq, grid, _mv_stepper, _mv_ic)
    devs = _mv_split(eq, grid, _mv_stepper, _mv_ic, [1:1, 2:4])
    expected = patch_load(eq, single.pg, patch, single.bs)
    @test patch_load(eq, single.pg, patch, single.bs; timestepper = single.ts) == expected
    split = patch_load(devs, patch)
    @test split.force ≈ expected.force
    donors = split.ghost_donors + split.interior_donors
    @test split.host_bytes == expected.host_bytes + donors * sizeof(stress_moments_type(eq)) + 2sizeof(Int)
    pt = devs.parts[2]
    pt.bs.N[] -= 1
    @test_throws ["part 2", "particles"] patch_load(devs, patch)
    pt.bs.N[] += 1
    # Change entry order without changing counts or the set of positions.
    x = pt.pg.core.positions
    x[1], x[2] = x[2], x[1]
    @test_throws ["clouds differ", "positions of parts 1 and 2"] patch_load(devs, patch)
end
