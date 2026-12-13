@isdefined(block_pg_1d) || include("block_helpers.jl")

# Moving boundary pieces and free bodies on a block state split over parts (`BlockDevices`, host parts): every part
# holds the whole cloud and sweeps it in lockstep with its own blocks, the load on a free body is the sum of the parts'
# partial stress moments. A split run is the single block stepper to round-off (the partial sums are added in part
# order), and the clouds are bitwise those of the single stepper on every part, through every removal and insertion.

# The single block stepper and splits over `ranges` of one set-up: `grid()` makes a fresh grid (a copy per part), `ic(x, b)`
# the state of block `b`; the steps `(t, dt)` of `steps` on all of them. After every step the clouds of all parts are
# compared with the single stepper's (bitwise), and the interior particles removed and inserted are counted (the interior
# of a static cloud does not move: a position that comes or goes is an event). Returns the single run, the splits and the
# counts.
function _split_moving_runs(eq_b, grid, ic, scheme, tableau, ranges_list, steps)
    pg1 = grid()
    ts1 = BlockTimeStepper(eq_b, scheme(), tableau)
    bs1 = BlockState(eq_b, pg1)
    set_block_states!(ic, bs1, pg1)
    splits = map(ranges_list) do ranges
        parts = map(ranges) do r
            pg = grid()
            bs = BlockState(eq_b, pg; blocks = r)
            set_block_states!(ic, bs, pg)
            BlockPart(pg, BlockTimeStepper(eq_b, scheme(), tableau; blocks = r), bs)
        end
        BlockDevices(eq_b, parts)
    end
    interior(pg) = Set(pg.core.positions[i] for i in 1:pg.meta.N if !pg.core.is_boundary[i])
    removed = inserted = 0
    same_parts = same_single = true                 # the clouds of the parts bitwise equal, and equal to the single one
    same_set = true                                 # the same particles as the single stepper (count, flags, tags)
    pos_dev = 0.0                                   # the largest distance of a part's particle from the single one's
    for (t, dt) in steps
        before = interior(pg1)
        ts1(eq_b, pg1, bs1, t, dt)
        foreach(devs -> devs(t, dt), splits)
        after = interior(pg1)
        removed += length(setdiff(before, after))
        inserted += length(setdiff(after, before))
        N = pg1.meta.N
        cloud(pg) = (view(pg.core.positions, 1:N), view(pg.core.volumes, 1:N), view(pg.core.tags, 1:N), view(pg.core.is_boundary, 1:N))
        for devs in splits
            c1 = cloud(first(devs.parts).pg)
            for pt in devs.parts
                same_parts &= pt.pg.meta.N == N && pt.bs.N[] == N && cloud(pt.pg) == c1
            end
            same_set &= first(devs.parts).pg.meta.N == N && c1[3:4] == cloud(pg1)[3:4]
            same_set || continue
            same_single &= c1 == cloud(pg1)
            pos_dev = max(pos_dev, maximum(norm(a - b) for (a, b) in zip(c1[1], cloud(pg1)[1])))
        end
    end
    return (; pg1, bs1, splits, removed, inserted, same_parts, same_single, same_set, pos_dev)
end
_fixed_steps(tend, dt) = (n = ceil(Int, tend / dt - 1e-9); [((k - 1) * dt, k == n ? tend - (n - 1) * dt : dt) for k in 1:n])
# The largest difference of a split state from the single one (the same particles, block-major)
_split_dev(devs, bs1) = maximum(maximum(abs.(a - b)) for (a, b) in zip(host_state(devs), view(parent(bs1.data), 1:(bs1.nb * bs1.N[]))))

@testset "Moving pieces and free bodies on a split state: the single block stepper to round-off, one cloud on every part" begin
    sym  = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq_b = DiscreteTransport(Val(2), sym)                                       # 4 blocks
    scheme1() = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
    h   = 0.025
    bcm() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp()))
    icp(x, k) = 1 + 0.2 * (1 + 0.1k) * exp(-20 * (x - 0.5)^2)
    ic1(x, b) = State{2, Float64}(icp(x[1], 2b - 1), icp(x[1], 2b))
    tube(piston) = () -> ParticleGrid(GeometricDomain(intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), piston()); mins = (0.0,), maxs = (1.5,), bc_map = bcm()),
                                      (h,), ExponentialWeightFunction(1.0, 2.5h), 2)
    dt = 0.3 * h / 2.0                                                          # a piston at 0.5 moves 0.075 h per step
    ranges = ([1:2, 3:4], [1:1, 2:2, 3:3, 4:4])
    I1, Z1 = SMatrix{1, 1, Float64, 1}(1.0), SMatrix{1, 1, Float64, 1}(0.0)
    osc(t) = RigidMotion(SVector(-0.03 * (1 - cos(2π * t / 0.15))), I1, SVector(-0.03 * (2π / 0.15) * sin(2π * t / 0.15)), Z1)
    pistons = (("in", () -> Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((-0.5,))), 0.2),
               ("out", () -> Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((0.5,))), 0.2),
               ("oscillating", () -> Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), osc), 0.15))
    for (name, piston, tend) in pistons
        r = _split_moving_runs(eq_b, tube(piston), ic1, scheme1, RK2_SSP_Tableau(Float64), ranges, _fixed_steps(tend, dt))
        @testset "1-D piston $name" begin
            name == "in"  && @test r.removed > 0
            name == "out" && @test r.inserted > 0
            name == "oscillating" && @test r.removed > 0 && r.inserted > 0
            @test r.same_parts && r.same_single                                 # every step, every part
            # (measured: 0 for both splits; nothing is summed over the parts but the reflection's unused wall sum)
            @test all(devs -> _split_dev(devs, r.bs1) <= 1e-13, r.splits)
        end
    end

    # a free piston (the unit_block set-up): its load from the parts' partial stress moments, summed
    free = () -> free_body(Tagged(HalfSpace((1.0,), (1.0,)), 2); mass = 20.0, center = (1.0,))
    icf(x, b) = State{2, Float64}(1.0 + 0.1b, 1.0)
    r = _split_moving_runs(eq_b, tube(free), icf, scheme1, RK2_SSP_Tableau(Float64), ranges, _fixed_steps(0.3, dt))
    @testset "1-D free piston" begin
        h1 = body_history(only(free_bodies(r.pg1)))
        @test h1.center[end][1] > 1.02 && r.inserted > 0                        # pushed out, the cloud followed
        # (the body's force is a sum over the parts: its ghosts within round-off of the single stepper's; measured: the
        # same bits here, states and trajectory included)
        @test r.same_parts && r.same_set && r.pos_dev <= 1e-13
        for devs in r.splits
            @test _split_dev(devs, r.bs1) <= 1e-13
            for pt in devs.parts                                                # (host parts: a record per part, advanced alike)
                hp = body_history(only(free_bodies(pt.pg)))
                @test hp.time == h1.time
                @test maximum(norm(a - b) for (a, b) in zip(hp.center, h1.center)) <= 1e-13
                @test maximum(norm(a - b) for (a, b) in zip(hp.force, h1.force)) <= 1e-12
                @test hp.center == body_history(only(free_bodies(first(devs.parts).pg))).center
            end
        end
    end

    # 2-D: a cavity (walls that reduce the wall-point rows of all blocks: the share path, `WallSumLocal`) with a bar
    # translating or rotating (its own condition reads the mirrored rows of all blocks: the row path, `WallSumOp`), and a
    # free ball that falls
    s = sqrt(0.5)
    eq2 = DiscreteTransport(Val(2), [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (s, s), (-s, -s), (s, -s), (-s, s)])
    scheme2() = MUSCL(Float64, 2, 2, 2, BarthJespersenLimiter(:hard), RusanovFlux())
    h2 = 1 / 20
    bc2() = Dict{Int, AbstractBoundaryCondition}((k => MirrorBC(WallSumLocal()) for k in 1:4)..., 5 => MirrorBC(WallSumOp()))
    cavity(piece) = () -> ParticleGrid(GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - piece(); mins = (0.0, 0.0), maxs = (1.0, 1.0), bc_map = bc2()),
                                       (h2, h2), ExponentialWeightFunction(1.0, 3.5h2), 2)
    ic2(x, b) = State{2, Float64}(1 + 0.2 * exp(-20 * sum(abs2, x - SVector(0.7, 0.3))) * b, 1.0 + 0.05b)
    dt2 = 0.3 * h2
    bars = (("translating", () -> Moving(Tagged(Cuboid((0.2, 0.4), (0.4, 0.6)), 5), translating((0.5, 0.0))), 0.15),
            ("rotating", () -> Moving(Tagged(Cuboid((0.3, 0.45), (0.7, 0.55)), 5), rotating(3.0; center = (0.5, 0.5))), 0.15),
            ("free ball", () -> free_body(Tagged(Ball((0.5, 0.6), 0.15), 5); density = 2.0, gravity = (0.0, -5.0)), 0.2))
    for (name, piece, tend) in bars
        r = _split_moving_runs(eq2, cavity(piece), ic2, scheme2, RK2_SSP_Tableau(Float64), ranges, _fixed_steps(tend, dt2))
        @testset "2-D $name" begin
            @test r.removed > 0 && r.inserted > 0
            @test r.same_parts && r.same_set && r.pos_dev <= 1e-13
            name == "free ball" || @test r.same_single
            # (measured: 0 for the bars; the free ball 1.3e-15 in the state (≈ 1.2), 2.2e-16 in the positions)
            @test all(devs -> _split_dev(devs, r.bs1) <= 1e-13, r.splits)
            if name == "free ball"
                h1 = body_history(only(free_bodies(r.pg1)))
                @test h1.center[end][2] < 0.6
                for devs in r.splits, pt in devs.parts
                    hp = body_history(only(free_bodies(pt.pg)))
                    @test hp.time == h1.time
                    @test maximum(norm(a - b) for (a, b) in zip(hp.center, h1.center)) <= 1e-13
                    @test maximum(norm(a - b) for (a, b) in zip(hp.force, h1.force)) <= 1e-12
                end
            end
        end
    end
end

@testset "Moving pieces on a split state: the guard of the lockstep, the refusals, a checkpoint" begin
    sym  = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq_b = DiscreteTransport(Val(2), sym)
    h = 0.025
    bcm() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp()))
    tube(piece) = ParticleGrid(GeometricDomain(intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), piece); mins = (0.0,), maxs = (1.5,), bc_map = bcm()),
                               (h,), ExponentialWeightFunction(1.0, 2.5h), 2)
    piston() = Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((-0.5,)))
    free() = free_body(Tagged(HalfSpace((1.0,), (1.0,)), 2); mass = 20.0, center = (1.0,))
    ic(x, b) = State{2, Float64}(1 + 0.2b * exp(-20 * (x[1] - 0.5)^2), 1.0)
    function split(piece, ranges = [1:2, 3:4]; grids = [tube(piece()) for _ in ranges])
        parts = map(zip(ranges, grids)) do (r, pg)
            bs = BlockState(eq_b, pg; blocks = r)
            set_block_states!(ic, bs, pg)
            BlockPart(pg, BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux()), RK2_SSP_Tableau(Float64); blocks = r), bs)
        end
        return BlockDevices(eq_b, parts)
    end
    dt = 0.3 * h / 2.0
    steps = _fixed_steps(0.12, dt)

    # the guard: a part whose cloud differs from the others' after a sweep stops the run (here a volume changed on part 2:
    # its sweep would go on with another region)
    devs = split(piston)
    foreach(((t, d),) -> devs(t, d), steps[1:3])
    pg2 = devs.parts[2].pg
    k = findfirst(i -> !pg2.core.is_boundary[i], 1:pg2.meta.N)
    pg2.core.volumes[k] *= 1 + 1e-12
    err = try
        devs(steps[4]...)
        nothing
    catch e
        e
    end
    @test err isa ErrorException && occursin("clouds differ", err.msg) && occursin("part 2", err.msg)
    @test HyperCloudCore._check_same_cloud(split(piston), 0.0, "a test") === nothing

    # parts with different moving pieces are refused (copies of one cloud only)
    @test_throws ArgumentError split(piston; grids = [tube(piston()), tube(Tagged(HalfSpace((1.0,), (1.0,)), 2))])
    @test_throws ArgumentError split(piston; grids = [tube(piston()), tube(free())])
    # (pistons that move differently pass the constructor, and the guard stops the first step)
    devd = split(piston; grids = [tube(piston()), tube(Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((0.5,))))])
    @test_throws ErrorException devd(0.0, dt)

    # a checkpoint of a split run with a moving piece and with a free body resumes it bit for bit (the cloud, the blocks of
    # all parts, the body's record; restored into a new split of other ranges as well)
    for piece in (piston, free)
        a = split(piece)
        m = 4
        foreach(((t, d),) -> a(t, d), steps[1:m])
        ck = checkpoint_state(a)
        foreach(((t, d),) -> a(t, d), steps[(m + 1):end])
        for ranges in ([1:2, 3:4], [1:1, 2:4])
            b = split(piece, ranges)
            restore_checkpoint!(b, ck)
            foreach(((t, d),) -> b(t, d), steps[(m + 1):end])
            ranges == [1:2, 3:4] ? (@test host_state(b) == host_state(a)) : (@test maximum(maximum(abs.(x - y)) for (x, y) in zip(host_state(b), host_state(a))) <= 1e-13)
            N = a.parts[1].pg.meta.N
            @test all(pt -> pt.pg.meta.N == N && view(pt.pg.core.positions, 1:N) == view(a.parts[1].pg.core.positions, 1:N), b.parts)
            if piece === free
                ha, hb = body_history(only(free_bodies(a.parts[1].pg))), body_history(only(free_bodies(b.parts[2].pg)))
                @test hb.time == ha.time
                ranges == [1:2, 3:4] ? (@test hb.center == ha.center) : (@test maximum(norm(x - y) for (x, y) in zip(hb.center, ha.center)) <= 1e-13)
            end
        end
    end
end
