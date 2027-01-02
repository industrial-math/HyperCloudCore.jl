# =========================================================================
# BLOCK PIPELINE, second part (MOOD on blocks, diagnostics, step checks, launches, split states, wall hooks):
# split from unit_block.jl so that the two halves run in different test groups (see runtests.jl)
# =========================================================================

@isdefined(block_pg_1d) || include("block_helpers.jl")

struct _IndexWallOp end
HyperCloudCore.wall_reduction_type(::_IndexWallOp, eq) = Float64
@inline HyperCloudCore.block_wall_reduce(::_IndexWallOp, eq, Y, N, nb, g, wall) = Float64(g)
@inline HyperCloudCore.block_wall_apply(::_IndexWallOp, eq, U, b, param, wall, Y, N, nb, g) = SVector(param, Float64(N))

@testset "Block pipeline (2)" begin
    @testset "MOODu2 on blocks and the per-block reductions" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq_f = DiscreteTransport(Val(8), sym)
        eq_b = DiscreteTransport(Val(2), sym)
        # MOODu2 (the plateau and the curvature test need the block's own gradients): the same particles drop as in the standard run
        dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(eq_f, eq_b, MOOD(EPD1(), MOODu2(1e-3)), RK3_SSP_Tableau(Float64))
        @test dev < 1e-12
        @test any(mood_flags(ts_b)) && mood_flags(ts_b) == mood_flags(ts_f)
        @test pg_b.core.particle_orders[1:pg_b.meta.N] == pg_f.core.particle_orders[1:pg_f.meta.N]
        # MOODu3 on a jittered cloud (its second differences take the block's own gradients, which only matter off a
        # lattice): the same particles drop as in the standard run
        dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(eq_f, eq_b, MOOD(EPD1(), MOODu3(1e-3)), RK3_SSP_Tableau(Float64); jitter = 0.05)
        @test pg_b.core.positions[1:pg_b.meta.N] == pg_f.core.positions[1:pg_f.meta.N]
        @test dev < 1e-12
        @test any(mood_flags(ts_b)) && mood_flags(ts_b) == mood_flags(ts_f)
        @test pg_b.core.particle_orders[1:pg_b.meta.N] == pg_f.core.particle_orders[1:pg_f.meta.N]
        # the per-block reductions: the source's reduction is the finalized sum of its blocks' contributions, the moments
        # of the equation the sum of the blocks' moments (in block order), also read from the block state on the host
        pg = block_pg_1d(10, 2)
        bs0 = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(1 + x[1] + 0.1b, 2 - x[1] + 0.2b), bs0, pg)
        Y = parent(bs0.data)
        parts = [HyperCloudCore.block_partial(MeanRelaxation(0.1), eq_b, Y[(b - 1) * 10 + 3], b) for b in 1:4]
        @test HyperCloudCore.block_reduce(MeanRelaxation(0.1), eq_b, Y, 10, 4, 0.01, 3, pg, 0.0) == foldl(+, parts) |> m -> m[1] / m[2]
        @test HyperCloudCore.block_reduce(MeanRelaxation(0.1), eq_b, Y, 10, 4, 0.01, 3, pg, 0.0) ≈ sum(sum, Y[3:10:40]) / 8
        m3 = block_moments(eq_b, Y, 10, 4, 3)
        @test m3 == block_moments(eq_b, bs0, 3) && m3 ≈ SVector(sum(sum, Y[3:10:40]), sum(b -> sum(Y[(b - 1) * 10 + 3] .* first.(eq_b.speeds[2b - 1:2b])), 1:4))
        @test block_fluid_velocity(eq_b, Y, 10, 4, 3) == finalize_fluid_velocity(eq_b, m3) && block_admissible(eq_b, Y, 10, 4, 3)
        @test block_moments(SpeedTransport(eq_b), Y, 10, 4, 3) === nothing && block_admissible(SpeedTransport(eq_b), Y, 10, 4, 3)
    end

    @testset "MOODk on blocks: the scale over all blocks, the implicit increment, a split state" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq_f = DiscreteTransport(Val(8), sym)
        eq_b = DiscreteTransport(Val(2), sym)
        imex = (; sources_b = (BlockSourceTerm(MeanRelaxation(0.05)),), sources_f = (MeanRelaxationFull(0.05),))
        mood = MOOD(EPD1(), MOODk(1e-3))
        # a box under transport and relaxation (ARS222) on a jittered cloud: every component is judged on its own, against
        # the scale of all eight, so the same particles drop as in the standard run whatever the block width
        dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(eq_f, eq_b, mood, IMEX_ARS222_Tableau(Float64); jitter = 0.05, imex...)
        N = pg_b.meta.N
        @test pg_b.core.positions[1:N] == pg_f.core.positions[1:N]
        @test dev < 1e-12
        @test any(mood_flags(ts_b)) && mood_flags(ts_b) == mood_flags(ts_f)
        @test pg_b.core.particle_orders[1:N] == pg_f.core.particle_orders[1:N]
        @test any(<(3), view(pg_b.core.particle_orders, 1:N)) && any(==(3), view(pg_b.core.particle_orders, 1:N))
        sc_b, sc_f = parent(ts_b.stages.work.scale), parent(ts_f.work.scale)
        @test all(i -> isapprox(sc_b[i], sc_f[i]; rtol = 1e-12), 1:N) && all(i -> 1 <= sc_b[i] <= 2.9, 1:N)
        @test ts_f.work.scale !== nothing && GeneralRKTimeStepper(eq_f, MUSCL(Float64, 1, 8, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-3)), (), RK3_SSP_Tableau(Float64)).work.scale === nothing
        # as device kernels (KernelAbstractions CPU): the scales and the increment per block inside the launch
        set_backend!(KABackend(HyperCloudCore.KA.CPU()))
        try
            devk, ts_fk, ts_bk, _, pg_fk, pg_bk = mood_runs(eq_f, eq_b, mood, IMEX_ARS222_Tableau(Float64); jitter = 0.05, imex...)
            @test devk < 1e-12 && mood_flags(ts_bk) == mood_flags(ts_fk)
            @test pg_bk.core.particle_orders[1:N] == pg_fk.core.particle_orders[1:N] == pg_f.core.particle_orders[1:N]
        finally
            set_backend!(PolyesterBackend())
        end
        # the memory budget prices the scale (one real per particle)
        pgm = block_pg_1d(40, 2)
        mk(crit) = BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), crit), (), RK3_SSP_Tableau(Float64))
        @test memory_estimate(pgm, mk(MOODk(1e-3)); particles = 1000).per_particle - memory_estimate(pgm, mk(MOODu1(1e-3)); particles = 1000).per_particle == 8
        # a state split over parts: the scale is the maximum over the blocks of all parts (exchanged before the flag
        # passes), the implicit increment that of every part's blocks; flags, orders and states as the single stepper's
        mk_part(r) = begin
            pg = block_pg_1d(60, 2; jitter = 0.05)
            ts = BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), mood, (BlockSourceTerm(MeanRelaxation(0.05)),), IMEX_ARS222_Tableau(Float64); blocks = r)
            bsp = BlockState(eq_b, pg; blocks = r)
            set_block_states!((x, b) -> State{2, Float64}(1 + (abs(x[1]) < 0.3) * (1 + 0.1 * (2b - 1)), 1 + (abs(x[1]) < 0.3) * (1 + 0.1 * 2b)), bsp, pg)
            BlockPart(pg, ts, bsp)
        end
        devs = BlockDevices(eq_b, [mk_part(1:1), mk_part(2:4)])
        one  = mk_part(1:4)
        dt   = 0.3 * (2 / 60) / 2.0
        advance!((t, d) -> (devs(t, d); one.ts(eq_b, one.pg, one.bs, t, d)), 0.2, dt)
        Y1 = view(parent(one.bs.data), 1:(4 * one.bs.N[]))
        @test maximum(maximum(abs.(u - v)) for (u, v) in zip(host_state(devs), Y1)) < 1e-12
        @test any(mood_flags(one.ts)) && all(pt -> mood_flags(pt.ts) == mood_flags(one.ts), devs.parts)
        @test all(pt -> pt.pg.core.particle_orders[1:60] == one.pg.core.particle_orders[1:60], devs.parts)
        @test any(<(3), view(one.pg.core.particle_orders, 1:60))
        sc1 = parent(one.ts.stages.work.scale)
        @test all(pt -> all(i -> isapprox(parent(pt.ts.stages.work.scale)[i], sc1[i]; rtol = 1e-12), 1:60), devs.parts)
        @test maximum(view(sc1, 1:60)) > 2                                         # (the largest component of all blocks, on every part)
    end
    @testset "Criteria from the literature on blocks: NAD, the check before the implicit solve" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq_f = DiscreteTransport(Val(8), sym)
        eq_b = DiscreteTransport(Val(2), sym)
        imex = (; sources_b = (BlockSourceTerm(MeanRelaxation(0.05)),), sources_f = (MeanRelaxationFull(0.05),))
        # a box under transport and relaxation (ARS222): the same particles drop as in the standard run. Around MOODk
        # the wrapper reads the block's own gradients on a jittered cloud (the regather is asked for through the
        # trait), its scales and the implicit increment per block
        for (crit, jitter) in ((MOODNAD(1e-6; epsilon = 1e-4), 0), (BeforeImplicit(MOODu1(1e-3)), 0), (BeforeImplicit(MOODk(1e-3)), 0.05))
            # (two steps: the box is still sharp, so the transport alone leaves the range and the last step drops particles)
            dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(eq_f, eq_b, MOOD(EPD1(), crit), IMEX_ARS222_Tableau(Float64); jitter, tend = 0.0075, imex...)
            N = pg_b.meta.N
            @test dev < 1e-11
            @test any(mood_flags(ts_b))
            @test mood_flags(ts_b) == mood_flags(ts_f)
            @test pg_b.core.particle_orders[1:N] == pg_f.core.particle_orders[1:N]
            @test (ts_b.stages.work.scale !== nothing) == (crit isa BeforeImplicit{<:MOODk})
        end
        # as device kernels (KernelAbstractions CPU): the nested argument of the wrapper, cut per block inside the launch
        set_backend!(KABackend(HyperCloudCore.KA.CPU()))
        try
            devk, ts_fk, ts_bk, _, pg_fk, pg_bk = mood_runs(eq_f, eq_b, MOOD(EPD1(), BeforeImplicit(MOODk(1e-3))), IMEX_ARS222_Tableau(Float64);
                                                            jitter = 0.05, tend = 0.02, imex...)
            @test devk < 1e-11 && mood_flags(ts_bk) == mood_flags(ts_fk)
            @test pg_bk.core.particle_orders[1:pg_bk.meta.N] == pg_fk.core.particle_orders[1:pg_fk.meta.N]
        finally
            set_backend!(PolyesterBackend())
        end
        # a state split over parts: every part subtracts the implicit terms of its own blocks; flags, orders and states as the
        # single stepper's
        pre = MOOD(EPD1(), BeforeImplicit(MOODu1(1e-3)))
        mk_part(r) = begin
            pg = block_pg_1d(60, 2)
            ts = BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), pre, (BlockSourceTerm(MeanRelaxation(0.05)),), IMEX_ARS222_Tableau(Float64); blocks = r)
            bsp = BlockState(eq_b, pg; blocks = r)
            set_block_states!((x, b) -> State{2, Float64}(1 + (abs(x[1]) < 0.3) * (1 + 0.1 * (2b - 1)), 1 + (abs(x[1]) < 0.3) * (1 + 0.1 * 2b)), bsp, pg)
            BlockPart(pg, ts, bsp)
        end
        devs = BlockDevices(eq_b, [mk_part(1:1), mk_part(2:4)])
        one  = mk_part(1:4)
        advance!((t, d) -> (devs(t, d); one.ts(eq_b, one.pg, one.bs, t, d)), 0.01, 0.3 * (2 / 60) / 2.0)      # (two steps, as above)
        Y1 = view(parent(one.bs.data), 1:(4 * one.bs.N[]))
        @test maximum(maximum(abs.(u - v)) for (u, v) in zip(host_state(devs), Y1)) < 1e-12
        @test any(mood_flags(one.ts))
        @test all(pt -> mood_flags(pt.ts) == mood_flags(one.ts), devs.parts)
        @test all(pt -> pt.pg.core.particle_orders[1:60] == one.pg.core.particle_orders[1:60], devs.parts)
        # the criteria that read the whole state of a particle are refused on blocks
        for crit in (MOODsmin(), MOODsprod(1.0), ShockOnly(MOODu1(1e-3)), BeforeImplicit(MOODsmin()), MOODNAD(1e-6; primitive = true),
                     OnComponents(MOODu1(1e-3), 1), BeforeImplicit(OnComponents(MOODNAD(1e-6), 1)))
            @test_throws ArgumentError BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), crit), (), RK3_SSP_Tableau(Float64))
        end
    end
    @testset "MOOD diagnostics: what was rejected and why, the same in both pipelines" begin
        speeds = [(-1.5,), (-0.5,), (0.25,), (0.75,), (1.0,), (1.25,), (1.75,), (2.0,)]
        eq_f = DiscreteTransport(Val(8), speeds)
        eq_b = DiscreteTransport(Val(2), speeds)
        R    = mood_reasons()
        imex = (; sources_b = (BlockSourceTerm(MeanRelaxation(0.05)),), sources_f = (MeanRelaxationFull(0.05),))
        states(bs) = copy(view(parent(bs.data), 1:(bs.nb * bs.N[])))
        function same(a, b)
            a isa AbstractVector{<:AbstractFloat} || return a == b
            return all(i -> isequal(a[i], b[i]) || isapprox(a[i], b[i]; rtol = 1e-9, atol = 1e-13), eachindex(a))
        end
        # a box under transport and relaxation (ARS222): the stage candidates carry an implicit increment
        mood = MOOD(EPD2(), MOODu1(1e-3); diagnostics = true)
        dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(eq_f, eq_b, mood, IMEX_ARS222_Tableau(Float64); imex...)
        df, db = mood_diagnostics(ts_f), mood_diagnostics(ts_b)
        @test df isa MOODDiagnostics{Float64} && db isa MOODDiagnostics{Float64} && dev < 1e-12
        @test df.steps[] == db.steps[] == 80 && df.checks[] == db.checks[] > 3 * 80
        ff, fb = mood_diagnostic_fields(df), mood_diagnostic_fields(db)
        N = pg_f.meta.N
        # the same in both pipelines, up to the count of rejections (per block there)
        for k in keys(ff)
            k === :rejections && continue
            @test same(ff[k], fb[k])
        end
        @test all(fb.rejections .>= ff.rejections) && sum(fb.rejections) > sum(ff.rejections)
        @test mood_component_rejections(df) == mood_component_rejections(db) && length(mood_component_rejections(db)) == 8
        @test all(c -> mood_component_field(df, c) == mood_component_field(db, c), 1:8)
        @test sum(mood_component_field(db, 8)) == mood_component_rejections(db)[8] > 0
        @test_throws ArgumentError mood_component_field(db, 9)
        # consistency: every rejected check drops an order or meets order 1; the worst rejection belongs to a rejected particle
        @test ff.rejections == ff.drops .+ ff.floor_rejections && sum(ff.drops) > 0 && sum(ff.floor_rejections) > 0
        @test all(i -> (ff.rejections[i] > 0) == (ff.component[i] > 0) == (ff.reasons[i] != 0), 1:N)
        @test all(i -> ff.component[i] == 0 || (ff.violation[i] > 1e-3 && 1 <= ff.component[i] <= 8 && ff.tolerance[i] == 0), 1:N)
        @test all(i -> ff.reasons[i] == 0 || ff.reasons[i] & ~(R.transport | R.relaxation) == R.dmp | R.no_tolerance | R.extremum_off, 1:N)
        # the candidate without its implicit increment: known wherever a stage candidate was the worst, and both cases occur
        @test any(isfinite, ff.transport) && all(i -> isnan(ff.transport[i]) || ff.transport[i] >= 0, 1:N)
        @test any(i -> ff.reasons[i] & R.transport != 0, 1:N) && any(i -> ff.reasons[i] & R.relaxation != 0, 1:N)
        @test all(i -> ff.reasons[i] & R.transport == 0 || ff.component[i] > 0, 1:N)
        # the edges: a dropped particle lowers its own, and with EPD2 those two hops away
        @test all(ff.lowered_steps .>= ff.dropped_steps) && all(ff.dropped_steps .<= 80)
        @test count(>(0), ff.lowered_steps) > count(>(0), ff.dropped_steps) > 0
        @test all(i -> 0 <= ff.lowered_edges[i] <= ff.lowered_steps[i] + 1e-12, 1:N)
        # recording changes nothing: the same run without diagnostics
        dev0, ts_f0, ts_b0, bs0, pg_f0, pg_b0 = mood_runs(eq_f, eq_b, MOOD(EPD2(), MOODu1(1e-3)), IMEX_ARS222_Tableau(Float64); imex...)
        @test mood_diagnostics(ts_f0) === nothing && mood_diagnostics(ts_b0) === nothing
        @test states(bs0) == states(bs) && pg_f0.rhos[1:N] == pg_f.rhos[1:N]
        # a reset, and a change of the particle count (the entries belong to particle indices)
        crb = copy(mood_component_rejections(db))                                      # (compared with the device kernels below)
        reset_mood_diagnostics!(ts_b)
        @test db.steps[] == 0 && db.checks[] == 0 && all(iszero, mood_diagnostic_fields(db).rejections) && all(iszero, mood_component_rejections(db))
        @test all(isnan, mood_diagnostic_fields(db).transport)
        HyperCloudCore.update_size!(df, N + 1, 1)
        @test df.steps[] == 0 && length(mood_diagnostic_fields(df).drops) == N + 1 && all(iszero, mood_diagnostic_fields(df).drops)
        reset_mood_diagnostics!(ts_f0)                                                 # (nothing to do without diagnostics)
        # as device kernels (KernelAbstractions CPU): the record is cut per block inside the launch
        set_backend!(KABackend(HyperCloudCore.KA.CPU()))
        try
            devk, _, ts_k, bsk, _, _ = mood_runs(eq_f, eq_b, mood, IMEX_ARS222_Tableau(Float64); imex...)
            fk = mood_diagnostic_fields(mood_diagnostics(ts_k))
            @test devk < 1e-12 && all(k -> same(fk[k], fb[k]), keys(fb))
            @test mood_component_rejections(mood_diagnostics(ts_k)) == crb                # (the per-component counts as on Polyester)
        finally
            set_backend!(PolyesterBackend())
        end
        # the cross-block admissibility (the moments of all blocks) against the admissibility of the full state
        g_f, g_b = GuardedTransport(eq_f), GuardedTransport(eq_b)
        dev, ts_f, ts_b, bs, pg_f, pg_b = mood_runs(g_f, g_b, MOOD(EPD1(), MOODPAD(); diagnostics = true), RK2_SSP_Tableau(Float64); tend = 0.05)
        ff, fb = mood_diagnostic_fields(mood_diagnostics(ts_f)), mood_diagnostic_fields(mood_diagnostics(ts_b))
        outside = [i for i in 1:pg_b.meta.N if abs(pg_b.core.positions[i][1]) > 0.35]
        @test all(i -> ff.reasons[i] == R.inadmissible && fb.reasons[i] == R.inadmissible_cross, outside)
        @test ff.drops == fb.drops && ff.floor_rejections == fb.floor_rejections && all(iszero, fb.component)
        @test ff.rejections == ff.drops .+ ff.floor_rejections && all(iszero, fb.rejections)   # (no block of its own is inadmissible)
        # the memory budget prices the record (per particle, block and component)
        pgm = block_pg_1d(40, 2)
        mk(diag) = BlockTimeStepper(eq_b, MUSCL(Float64, 1, 2, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-3); diagnostics = diag), (), RK3_SSP_Tableau(Float64))
        m0, m1 = memory_estimate(pgm, mk(false); particles = 1000).per_particle, memory_estimate(pgm, mk(true); particles = 1000).per_particle
        # per particle: 4 blocks with 2 Int32, a UInt16 and 5 Float64 each, 8 counts per component, 4 Int32 and a Float64
        @test m1 - m0 == 4 * (2 * 4 + 2 + 5 * 8) + 8 * 4 + 4 * 4 + 8
    end
    @testset "Checks of the step, the storage of the sources, the memory budget" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq_b = DiscreteTransport(Val(2), sym)
        interp() = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
        # a MirrorBC operator written for the equation itself is refused before any kernel runs (it failed inside the
        # kernel: a MethodError, a crash under Polyester); one written for the block equation runs
        struct EqScale end
        @inline (::EqScale)(eq::DiscreteTransport, U::State, wall) = 0.9 * U
        struct BlockScale end
        @inline (::BlockScale)(w::BlockOf, U::State, wall) = 0.9 * U
        for (op, ok) in ((EqScale(), false), (BlockScale(), true))
            pg = block_pg_1d(40, 2; bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(op), 2 => MirrorBC(op)))
            bs = BlockState(eq_b, pg)
            set_block_states!((x, b) -> State{2, Float64}(1.0, 1.0 + 0.1b), bs, pg)
            ts = BlockTimeStepper(eq_b, interp(), RK2_SSP_Tableau(Float64))
            if ok
                ts(eq_b, pg, bs, 0.0, 0.01)
                @test all(i -> all(isfinite, block_view(bs, 4)[i]), 1:pg.meta.N)
            else
                @test_throws ArgumentError ts(eq_b, pg, bs, 0.0, 0.01)
            end
        end
        # a state set for another particle count is refused by the step (before the sweep of moving pieces, which
        # rewrote it) and by the time step; block indices are checked
        pg = block_pg_1d(40, 2)
        bs_other = BlockState(eq_b, block_pg_1d(30, 2))
        ts = BlockTimeStepper(eq_b, interp(), RK2_SSP_Tableau(Float64))
        @test_throws ArgumentError ts(eq_b, pg, bs_other, 0.0, 0.01)
        @test bs_other.N[] == 30
        # with a moving piece the check comes before the sync of the pieces (which remaps the state it is given)
        tube = intersect(Tagged(Cuboid((0.0,), (1.5,)), 1), Moving(Tagged(HalfSpace((1.0,), (1.0,)), 2), translating((-0.5,))))
        gp = GeometricDomain(tube; mins = (0.0,), maxs = (1.5,), bc_map = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(), 2 => MirrorBC()))
        pgp = ParticleGrid(gp, (0.025,), ExponentialWeightFunction(1.0, 2.5 * 0.025), 2)
        bsp = BlockState(eq_b, block_pg_1d(30, 2))
        set_block_states!((x, b) -> State{2, Float64}(1.0, 2.0), bsp, block_pg_1d(30, 2))
        data0 = copy(parent(bsp.data))
        tsp = BlockTimeStepper(eq_b, interp(), RK2_SSP_Tableau(Float64))
        @test_throws ArgumentError tsp(eq_b, pgp, bsp, 0.1, 0.01)            # (t = 0.1: the sync would sweep)
        @test bsp.N[] == 30 && view(parent(bsp.data), 1:(4 * 30)) == view(data0, 1:(4 * 30))     # (the used part: the headroom is uninitialised)
        @test_throws ArgumentError get_time_step(pg, eq_b, ts.stages.divergence_interpolator, bs_other)
        @test_throws BoundsError block_view(bs_other, 5)
        # the parameter arrays of the sources follow the stage buffers' storage (a source built with the default
        # `storage = Array` for a device stepper failed at the first launch)
        struct TagVector{T} <: AbstractVector{T}
            v::Vector{T}
        end
        TagVector{T}(::UndefInitializer, n::Int) where {T} = TagVector{T}(Vector{T}(undef, n))
        Base.size(a::TagVector) = size(a.v)
        Base.getindex(a::TagVector, i::Int) = a.v[i]
        bst = BlockSourceTerm(MeanRelaxation(0.1))
        @test HyperCloudCore._on_storage(bst, Array) === bst
        @test parent(HyperCloudCore._on_storage(bst, TagVector).params) isa TagVector
        ts = BlockTimeStepper(eq_b, interp(), (bst,), IMEX_ARS222_Tableau(Float64))
        @test parent(ts.implicit_sources[1].params) isa Vector
        # the memory budget prices the block-major arrays nb times per particle, and a reservation of the block stepper
        # and the state holds the run (the inner stepper's reservation alone failed at the first step)
        pg = block_pg_1d(60, 2)
        bs = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(1 + 0.2 * sinpi(x[1]), 1.0 + 0.1b), bs, pg)
        sc = interp()
        ts = BlockTimeStepper(eq_b, sc, (BlockSourceTerm(MeanRelaxation(0.1)),), IMEX_ARS222_Tableau(Float64))
        e1 = memory_estimate(pg, ts.stages, sc)
        e4 = memory_estimate(pg, ts, bs, sc)
        # (the storage plan of ARS222: `Y_1`, `Y_2` and the last stage's predictor; `K_E[1]`, `Y_3` and the final combination;
        # `K_I[2]`, `K_I[3]`; `K_E[2]`; `rho_n` is the state)
        nstate = 4
        @test length(HyperCloudCore._state_buffers(ts.stages, true)) == nstate
        @test e4.per_particle - e1.per_particle >= (4 - 1) * nstate * sizeof(State{2, Float64}) + 4 * sizeof(State{2, Float64})
        r = reserve!(pg, ts, bs, sc; limit = 2 * e4.bytes)
        @test length(parent(ts.stages.rho_cand)) == 4 * r.particles && length(parent(ts.stages.work.dirty)) == r.particles
        @test length(parent(bs.data)) == 4 * r.particles
        dt = 0.2 * (2 / 60) / 2.0
        advance!((t, d) -> ts(eq_b, pg, bs, t, d), 0.1, dt)
        @test all(i -> all(isfinite, block_view(bs, 2)[i]), 1:pg.meta.N)
        @test length(parent(ts.stages.rho_cand)) == 4 * r.particles   # nothing grew
        # with kinetic walls the mirrored scratch (block-major) and the wall parameters are reserved as well
        bcw() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp()))
        pg = block_pg_1d(60, 2; bc = bcw())
        bs = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(1 + 0.5 * exp(-30 * x[1]^2), 1.0 + 0.1b), bs, pg)
        sc = interp()
        ts = BlockTimeStepper(eq_b, sc, RK2_SSP_Tableau(Float64))
        ew = memory_estimate(pg, ts, bs, sc)
        @test sort(collect(keys(ts.wall_params))) == [1, 2]
        # (the mirrored scratch holds the rows of the ghosts only: 4 blocks of the ghosts' share of the particles)
        ng = count(view(pg.core.is_boundary, 1:pg.meta.N))
        @test ew.per_particle >= memory_estimate(pg, ts.stages, sc).per_particle + 4 * sizeof(State{2, Float64}) +
                                 cld(4 * ng * sizeof(State{2, Float64}), pg.meta.N)
        r = reserve!(pg, ts, bs, sc; limit = 2 * ew.bytes)
        @test ts.ghost_scratch.fixed && all(g -> g.fixed, values(ts.wall_params))
        advance!((t, d) -> ts(eq_b, pg, bs, t, d), 0.3, dt)
        @test length(parent(ts.ghost_scratch)) == 4 * cld(r.particles * ng, pg.meta.N)
        @test all(i -> all(isfinite, block_view(bs, 3)[i]), 1:pg.meta.N)
        @test isempty(ts.ghost_geom.wt_w) && ts.ghost_geom.wt_w.fixed
        pg.geometry.bc_map[1] = MirrorBC(WallProbe())
        @test_throws CapacityError ts(eq_b, pg, bs, 0.3, dt)
        @test isempty(ts.ghost_geom.wt_w)
        # a run that cannot grow (`_exact_sizes!`: a static grid without adaptivity): the state and the buffers of the
        # stepper and the scheme use exact capacities, including the scheme's first CFL calculation.
        pg = block_pg_1d(60, 2; bc = bcw())
        HyperCloudCore._exact_sizes!(pg)
        bs = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(1 + 0.5 * exp(-30 * x[1]^2), 1.0 + 0.1b), bs, pg)
        sc = interp()
        ts = BlockTimeStepper(eq_b, sc, (BlockSourceTerm(MeanRelaxation(0.1)),), IMEX_ARS222_Tableau(Float64))
        get_time_step(pg, eq_b, sc, bs)
        @test length(sc.dweights) == HyperCloudCore._slots_needed(pg)
        ts(eq_b, pg, bs, 0.0, 0.0)
        @test isempty(ts.stages.rho_n) && parent(ts.stages.rho_n) !== parent(bs.data)
        advance!((t, d) -> ts(eq_b, pg, bs, t, d), 0.1, dt)
        est = memory_estimate(pg, ts, bs, sc)
        @test est.allocated == est.bytes
        _g(b) = b isa Growable ? b : b.g
        # (no buffer holds more than its price: the tag lists and an unused CFL buffer hold less; the state-sized ones
        # exactly theirs)
        @test all(b -> sizeof(parent(_g(b))) <= HyperCloudCore._element_bytes(b) * est.particles,
                  collect(Iterators.flatten(HyperCloudCore.particle_buffers(o, false) for o in (pg, ts, bs, sc))))
        @test all(g -> length(parent(g)) == 4 * pg.meta.N, (bs.data, HyperCloudCore._state_buffers(ts.stages, true)...))
        @test sum(b -> sizeof(parent(_g(b))), unique(_g, collect(Iterators.flatten(HyperCloudCore.slot_buffers(o) for o in (pg, ts, bs, sc))))) ==
              est.slots * est.per_slot
        ng = count(view(pg.core.is_boundary, 1:pg.meta.N))
        @test length(parent(ts.ghost_scratch)) == 4 * ng && length(parent(bs.data)) == 4 * pg.meta.N
        @test length(ts.ghost_geom.wt) == ng * (pg.meta.max_nb + 1)  # grouped walls
        @test isempty(ts.ghost_geom.wt_w)
        @test all(i -> all(isfinite, block_view(bs, 3)[i]), 1:pg.meta.N)
        # A fractional ghost share rounds to a whole row of each block when reserving just one more particle.
        n = pg.meta.N + 1
        slots = ceil(Int, n * HyperCloudCore._slots_per_particle(pg))
        limit = memory_estimate(pg, ts, bs, sc; particles = n, slots).bytes
        r = reserve!(pg, ts, bs, sc; limit, tolerance = 0)
        objs = (pg, ts, bs, sc)
        function registered_bytes(objs, moving)
            buffers = [first(objs).neighbor.ranges, (_g(b) for o in objs for b in HyperCloudCore.particle_buffers(o, moving))...,
                       (_g(b) for o in objs for b in HyperCloudCore.slot_buffers(o))...,
                       (g for o in objs for (g, _) in HyperCloudCore.fixed_buffers(o))...]
            return sum(g -> sizeof(parent(g)), unique(objectid, buffers)) +
                   sum(sizeof, Iterators.flatten(HyperCloudCore.fixed_arrays(o) for o in objs))
        end
        @test registered_bytes(objs, false) == r.bytes == limit && r.particles == n
        @test memory_estimate(objs...; particles = r.particles, slots = r.slots).allocated == r.bytes
        # MOODu2 with a scheme without a gradient cache: the flag pass runs over all blocks at once, and so do its plateau
        # ranges (they were written into a buffer of one launch's blocks)
        pgu = block_pg_1d(60, 2)
        bsu = BlockState(eq_b, pgu)
        set_block_states!((x, b) -> State{2, Float64}(1 + (abs(x[1]) < 0.3 ? 1.0 : 0.0), 1.0 + 0.1b), bsu, pgu)
        tsu = BlockTimeStepper(eq_b, CentralDivergence(Float64, 1, 2, 2), MOOD(EPD1(), MOODu2(1e-3)), (), RK3_SSP_Tableau(Float64); blocks_per_launch = 1)
        tsu(eq_b, pgu, bsu, 0.0, 0.005)
        @test all(i -> all(isfinite, block_view(bsu, 4)[i]), 1:pgu.meta.N)
        # a neighbour search per stage on a compressing grid (the slots grow within a step): every chunking gives the same
        # run (the interaction buffer was resized for one block's slots, the last slots of a launch ran past it)
        mkc() = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = Dict{Int, AbstractBoundaryCondition}(1 => OutflowBC(), 2 => OutflowBC())),
                             (2 / 60,), ExponentialWeightFunction(1.0, 2.5 * 2 / 60), 2; mover = PrescribedMover((x, t) -> SVector(-3.0 * x[1])))
        function runc(bpl)
            pgc = mkc()
            bsc = BlockState(eq_b, pgc)
            set_block_states!((x, b) -> State{2, Float64}(1 + 0.3 * sinpi(x[1] + 0.2b), 1.0), bsc, pgc)
            tsc = BlockTimeStepper(eq_b, interp(), MOOD(NoMOOD()), (), RK3_SSP_Tableau(Float64); blocks_per_launch = bpl, full_search_per_stage = true)
            M0 = length(pgc.neighbor.indices)
            t = 0.0
            for _ in 1:4
                tsc(eq_b, pgc, bsc, t, 0.04)
                t += 0.04
            end
            return copy(view(parent(bsc.data), 1:(4 * pgc.meta.N))), length(pgc.neighbor.indices) > M0
        end
        r0, grew = runc(0)
        r1, _ = runc(1)
        @test grew && r0 == r1

        # A growing stencil within a reservation. The target fit runs on both tags and the wall-point
        # fit runs only for WallSumOp. The linear compression increases the interior neighbour counts.
        bcf = Dict{Int, AbstractBoundaryCondition}(1 => ExtrapolationBC(), 2 => MirrorBC(WallSumOp()))
        pgf = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bcf),
                          (2 / 60,), ExponentialWeightFunction(1.0, 2.5 * 2 / 60), 2;
                          mover = PrescribedMover((x, t) -> SVector(-3.0 * x[1])))
        bsf = BlockState(eq_b, pgf)
        set_block_states!((x, b) -> State{2, Float64}(1 + 0.3 * sinpi(x[1] + 0.2b), 1.0), bsf, pgf)
        scf = interp()
        tsf = BlockTimeStepper(eq_b, scf, RK3_SSP_Tableau(Float64); full_search_per_stage = true)
        objs = (pgf, tsf, bsf, scf)
        nbf = pgf.meta.max_nb
        spp = 3 * HyperCloudCore._slots_per_particle(pgf)
        limit = memory_estimate(objs...; particles = pgf.meta.N + 12, slots = ceil(Int, (pgf.meta.N + 12) * spp)).bytes
        r = reserve!(objs...; limit, tolerance = 0, slots_per_particle = spp)
        advance!((t, d) -> tsf(eq_b, pgf, bsf, t, d), 0.08, 0.02)
        @test pgf.meta.max_nb > nbf
        @test memory_estimate(objs...; particles = r.particles, slots = r.slots).allocated == registered_bytes(objs, true) == r.bytes <= limit
        for g in (tsf.ghost_geom.wt, tsf.ghost_geom.wt_w)
            @test g.fixed
            @test_throws CapacityError HyperCloudCore.ensure_capacity!(g, length(g) + 1)
        end
        # A later reservation for conditions that use only the target fit releases the old wall weights.
        pgf.geometry.bc_map[2] = MirrorBC()
        reserve!(objs...; limit, tolerance = 0, slots_per_particle = spp)
        @test isempty(tsf.ghost_geom.wt_w) && tsf.ghost_geom.wt_w.fixed
    end

    @testset "Static block ghost fits survive stages and rebuild after restore" begin
        hc = HyperCloudCore
        eq = DiscreteTransport(Val(2), [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)])
        function fit_conditions()
            bc = Dict{Int, AbstractBoundaryCondition}(1 => ExtrapolationBC(), 2 => ExtrapolationBC())
            # Run the target-only fit first so the wall-point and target weights have different offsets.
            bc[last(collect(keys(bc)))] = MirrorBC(WallProbe(); bounded = false)
            return bc
        end
        function build_fit_test(criterion = NoMOOD(); exact = true, bc = fit_conditions(), blocks = 1:4)
            pg = block_pg_1d(40, 2; bc, jitter = 0.05)
            exact && hc._exact_sizes!(pg)
            bs = BlockState(eq, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(1 + 0.2 * sinpi(x[1]) + 0.1b, 1 + 0.3 * cospi(x[1]) + 0.2b), bs, pg)
            sc = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
            ts = BlockTimeStepper(eq, sc, MOOD(EPD1(), criterion), (), RK2_SSP_Tableau(Float64); blocks)
            return (; ts, pg, bs, sc)
        end
        function fit_step(run, t)
            GHOST_GEOMETRY_LAUNCHES[] = 0
            run.ts(eq, run.pg, run.bs, t, 0.01)
            return GHOST_GEOMETRY_LAUNCHES[]
        end
        state_bits(r) = reinterpret(UInt64, checkpoint_state(r.pg, r.bs).blocks)
        same_state(a, b) = state_bits(a) == state_bits(b)
        backend = get_backend()
        reuse = hc._REUSE_GHOST_FITS[]
        set_backend!(CountingBackend())
        try
            hc._REUSE_GHOST_FITS[] = true
            run = build_fit_test()
            ref = build_fit_test()
            objs = (run.pg, run.ts, run.bs, run.sc)
            bytes = memory_estimate(objs...).bytes
            reserve!(objs...; limit = bytes, tolerance = 0)
            wall_tag = only(tag for (tag, bc) in run.pg.geometry.bc_map if bc isa MirrorBC)
            stride = run.pg.meta.max_nb + 1
            @test length(run.ts.ghost_geom.wt) == run.pg.meta.N_ghost * stride
            @test length(run.ts.ghost_geom.wt_w) == run.ts.ghost_lists[wall_tag][3] * stride
            @test fit_step(run, 0.0) == 2
            target_offset, wall_offset = run.ts.ghost_fit_cache.offsets[run.ts.ghost_lists[wall_tag][2]]
            @test target_offset > wall_offset == 0
            ck = checkpoint_state(run.pg, run.bs)
            @test fit_step(run, 0.01) == 0
            # The single-state boundary path sums the fit directly, bypassing the block weight writer.
            pg = run.pg
            ghosts = findall(i -> pg.core.is_boundary[i] && pg.core.tags[i] == wall_tag, 1:pg.meta.N)
            @test !isempty(ghosts)
            for b in 1:4
                actual = block_view(run.bs, b)
                expected = copy(actual)
                pg.geometry.bc_map[wall_tag](pg, expected, wall_tag, nothing, BlockOf(eq, b), 0.02)
                @test all(i -> isapprox(actual[i], expected[i]; rtol = 1e-12), ghosts)
            end
            hc._REUSE_GHOST_FITS[] = false
            @test fit_step(ref, 0.0) == fit_step(ref, 0.01) == 6
            @test same_state(run, ref)
            hc._REUSE_GHOST_FITS[] = true
            restore_checkpoint!(run.pg, run.bs, ck)
            @test fit_step(run, 0.01) == 2
            @test same_state(run, ref)
            @test fit_step(run, 0.02) == 0
            hc._REUSE_GHOST_FITS[] = false
            fit_step(ref, 0.02)
            run.pg.neighbor(run.pg; wrap = false)
            ref.pg.neighbor(ref.pg; wrap = false)
            fit_step(ref, 0.03)
            hc._REUSE_GHOST_FITS[] = true
            @test fit_step(run, 0.03) == 2
            # Changing the fit degree leaves the geometry version untouched.
            for r in (run, ref)
                r.pg.geometry.bc_map[wall_tag] = MirrorBC(WallProbe(); degree = 0, bounded = false)
            end
            @test fit_step(run, 0.04) == 2
            hc._REUSE_GHOST_FITS[] = false
            fit_step(ref, 0.04)
            @test same_state(run, ref)
            hc._REUSE_GHOST_FITS[] = true
            reserve!(objs...; limit = bytes, tolerance = 0)
            @test fit_step(run, 0.05) == 2
            @test fit_step(build_fit_test(; exact = false), 0.0) == 6
            @test fit_step(build_fit_test(MOODu1(1e-3)), 0.0) >= 6

            @testset "Regrouped walls require a reserved list" begin
                bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(WallSumOp(); degree = 2), 2 => MirrorBC(WallSumOp()))
                r = build_fit_test(; bc)
                objs = (r.pg, r.ts, r.bs, r.sc)
                reserve!(objs...; limit = memory_estimate(objs...).bytes, tolerance = 0)
                @test fit_step(r, 0.0) == 2
                r.pg.geometry.bc_map[1] = r.pg.geometry.bc_map[2]
                @test_throws CapacityError fit_step(r, 0.01)
                @test !haskey(r.ts.ghost_lists, (1, 2))
                budget = memory_estimate(objs...)
                @test_throws CapacityError fit_step(r, 0.01)
                reserve!(objs...; limit = budget.bytes, tolerance = 0)
                @test fit_step(r, 0.01) == 1
            end

            @testset "Warm split rejects a changed map on just one part" begin
                function map_check_allocations(parts)
                    HyperCloudCore._check_split_bc_maps(parts)
                    return @allocated HyperCloudCore._check_split_bc_maps(parts)
                end
                for replacement in (MirrorBC(; degree = 0), MirrorBC(WallProbe()))
                    parts = map((1:2, 3:4)) do blocks
                        bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(), 2 => OutflowBC())
                        r = build_fit_test(; bc, blocks)
                        BlockPart(r.pg, r.ts, r.bs)
                    end
                    d = BlockDevices(eq, collect(parts))
                    GHOST_GEOMETRY_LAUNCHES[] = 0
                    d(0.0, 0.01)
                    @test GHOST_GEOMETRY_LAUNCHES[] == 2
                    @test map_check_allocations(d.parts) == 0
                    @test map_check_allocations(BlockPart[d.parts...]) == 0
                    before = host_state(d)
                    d.parts[1].pg.geometry.bc_map[1] = replacement
                    @test_throws ArgumentError d(0.01, 0.01)
                    @test isequal(host_state(d), before)
                    d.parts[2].pg.geometry.bc_map[1] = replacement
                    GHOST_GEOMETRY_LAUNCHES[] = 0
                    d(0.01, 0.01)
                    @test GHOST_GEOMETRY_LAUNCHES[] == 2
                end
            end
        finally
            hc._REUSE_GHOST_FITS[] = reuse
            set_backend!(backend)
        end
    end

    @testset "One launch per pass over the (particle, block) pairs: launch counts, chunks, the package's conditions" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq8 = DiscreteTransport(Val(8), sym)
        eq4 = DiscreteTransport(Val(4), sym)                                     # 2 blocks
        eq2 = DiscreteTransport(Val(2), sym)                                     # 4 blocks
        box(x, k) = 1 + (abs(x) < 0.3 ? 1.0 : 0.0) * (1 + 0.1k)
        bc() = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => OutflowBC())
        function block_run(eq_b, W; blocks_per_launch, mood = MOOD(EPD1(), MOODu1(1e-3)), N = 60, tend = 0.2, bc = bc(), count = false,
                           limiter = MinmodLimiter(:hard))
            pg = block_pg_1d(N, W; bc = bc)
            bs = BlockState(eq_b, pg)
            set_block_states!((x, b) -> State{W, Float64}(ntuple(k -> box(x[1], (b - 1) * W + k), W)), bs, pg)
            ts = BlockTimeStepper(eq_b, MUSCL(Float64, 1, W, 3, limiter, RusanovFlux()), mood, (), RK3_SSP_Tableau(Float64);
                                  blocks_per_launch = blocks_per_launch)
            dt = 0.3 * (2 / N) / 2.0
            count && set_backend!(CountingBackend())
            try
                advance!((t, d) -> ts(eq_b, pg, bs, t, d), tend, dt)
            finally
                set_backend!(PolyesterBackend())
            end
            return bs, pg, ts
        end
        function standard_run(; N = 60, tend = 0.2, bc = bc(), mood = MOOD(EPD1(), MOODu1(1e-3)), limiter = MinmodLimiter(:hard))
            pg = block_pg_1d(N, 8; bc = bc)
            for i in 1:pg.meta.N
                x = pg.core.positions[i][1]
                pg.rhos[i] = State{8, Float64}(ntuple(k -> box(x, k), 8))
            end
            ts = GeneralRKTimeStepper(eq8, MUSCL(Float64, 1, 8, 3, limiter, RusanovFlux()), mood, RK3_SSP_Tableau(Float64))
            dt = 0.3 * (2 / 60) / 2.0
            advance!((t, d) -> ts(eq8, pg, t, d), tend, dt)
            return pg
        end
        # the number of launches of a step does not depend on the number of blocks (every pass is one launch over the
        # pairs; with `blocks_per_launch = 1` the passes with scratch run block by block and the count grows)
        launches(eq_b, W, bpl) = (LAUNCHES[] = 0; block_run(eq_b, W; blocks_per_launch = bpl, count = true, tend = 0.05); LAUNCHES[])
        n2 = launches(eq4, 4, 0)
        n4 = launches(eq2, 2, 0)
        @test n2 == n4
        @test launches(eq2, 2, 1) > n4
        # every chunking gives the same run bit for bit, and the standard run to round-off (the separately compiled flux
        # pass of the standard stepper differs by ulps at third order): with MOOD u1 and the inflow/outflow conditions,
        # with MOODu2 (its pre-pass and plateau ranges per chunk: 4 blocks in chunks of 3, flagged particles), and with
        # the extrapolation condition fitted over the (ghost, block) pairs
        states(bs) = copy(view(parent(bs.data), 1:(bs.nb * bs.N[])))
        bce() = Dict{Int, AbstractBoundaryCondition}(1 => ExtrapolationBC(2), 2 => ExtrapolationBC(2))
        for (mood, bcs, limiter) in ((MOOD(EPD1(), MOODu1(1e-3)), bc, MinmodLimiter(:hard)),
                                     (MOOD(EPD1(), MOODu2(1e-3)), bc, NoLimiter()),
                                     (MOOD(NoMOOD()), bce, MinmodLimiter(:hard)))
            pg_f = standard_run(; mood = mood, bc = bcs(), limiter = limiter)
            runs = [block_run(eq2, 2; blocks_per_launch = bpl, mood = mood, bc = bcs(), limiter = limiter) for bpl in (0, 1, 3)]
            @test all(r -> states(r[1]) == states(runs[1][1]), runs)
            # (relative: the ulps of the flux pass, which the one-sided extrapolation of the ghost fits amplifies to ~7e-13
            # here; the fits themselves are the same weights in both pipelines)
            scale = maximum(maximum(abs.(u)) for u in view(pg_f.rhos, 1:pg_f.meta.N))
            @test all(r -> block_vs_full(r[1], view(pg_f.rhos, 1:pg_f.meta.N)) < 1e-12 * scale, runs)
            mood.criterion isa MOODu2 && @test any(mood_flags(runs[3][3])) && all(i -> all(isfinite, block_view(runs[3][1], 1)[i]), 1:runs[3][1].N[])
        end
        # the memory budget prices the scheme's scratch once per block of a launch, and the reservation holds a step
        pg = block_pg_1d(60, 2; bc = bc())
        bs = BlockState(eq2, pg)
        set_block_states!((x, b) -> State{2, Float64}(box(x[1], 2b - 1), box(x[1], 2b)), bs, pg)
        sc = MUSCL(Float64, 1, 2, 3, MinmodLimiter(:hard), RusanovFlux())
        ts2 = BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64); blocks_per_launch = 2)
        ts1 = BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64); blocks_per_launch = 1)
        e2 = memory_estimate(pg, ts2, bs, sc)
        e1 = memory_estimate(pg, ts1, bs, sc)
        @test e2.per_slot == 2 * e1.per_slot - memory_estimate(pg, sc).per_slot
        @test e2.per_particle - e1.per_particle == sizeof(eltype(sc.gradients))
        @test all(g -> isempty(parent(g)) && !g.fixed, HyperCloudCore._scratch_buffers(ts2.ghost_geom))
        r = reserve!(pg, ts2, bs, sc; limit = 2 * e2.bytes)
        @test ts2.grad_scratch.fixed && length(parent(ts2.grad_scratch)) == 2 * r.particles
        advance!((t, d) -> ts2(eq2, pg, bs, t, d), 0.1, 0.3 * (2 / 60) / 2.0)
        @test all(i -> all(isfinite, block_view(bs, 4)[i]), 1:pg.meta.N)
        @test_throws ArgumentError BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64); blocks_per_launch = -1)
        @test_throws ArgumentError BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64); blocks_per_launch = :all)
        @test BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64)).blocks_per_launch == num_blocks(eq2)
        # the ghost fits' per-ghost geometry (the donor and the degree), priced by the budget, and the CFL buffer of the
        # state (nb per particle)
        pg_g = block_pg_1d(60, 2; bc = bce())
        bs_g = BlockState(eq2, pg_g)
        set_block_states!((x, b) -> State{2, Float64}(box(x[1], 2b - 1), box(x[1], 2b)), bs_g, pg_g)
        ts_g = BlockTimeStepper(eq2, sc, RK3_SSP_Tableau(Float64))
        e_g = memory_estimate(pg_g, ts_g, bs_g, sc)
        gsc = HyperCloudCore._scratch_buffers(ts_g.ghost_geom)
        @test all(g -> !isempty(parent(g)), gsc)
        @test sum(g -> sizeof(eltype(parent(g))), gsc) == 2 * sizeof(Int)
        @test memory_estimate(pg_g, bs_g).per_particle - memory_estimate(pg_g).per_particle == 4 * (sizeof(State{2, Float64}) + 8)
        @test get_time_step(pg_g, eq2, sc, bs_g) == minimum(get_time_step(pg_g, BlockOf(eq2, b), sc; U = block_view(bs_g, b)) for b in 1:4)
        r_g = reserve!(pg_g, ts_g, bs_g, sc; limit = 2 * e_g.bytes)
        @test all(g -> g.fixed && length(parent(g)) == r_g.particles, gsc) && bs_g.cfl.fixed && length(parent(bs_g.cfl)) == 4 * r_g.particles
        advance!((t, d) -> ts_g(eq2, pg_g, bs_g, t, d), 0.1, 0.3 * (2 / 60) / 2.0)
        @test all(i -> all(isfinite, block_view(bs_g, 2)[i]), 1:pg_g.meta.N)
    end

    @testset "A block state split over devices: host parts in lockstep agree with the single stepper" begin
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq8 = DiscreteTransport(Val(8), sym)
        eq2 = DiscreteTransport(Val(2), sym)                                       # 4 blocks
        box(x, k) = 1 + (abs(x) < 0.3 ? 1.0 : 0.0) * (1 + 0.1k)
        wave(x, k) = 1 + 0.3 * sin(π * x + 0.4k)
        bc() = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => OutflowBC())
        # the grid of a run: a copy per part (every part moves its own positions and orders)
        grid(N, W; periodic = false, mover = NoGridMover(), bcs = bc()) =
            periodic ? ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = true), (2 / N,), ExponentialWeightFunction(1.0, 2.5 * 2 / N), W; mover = mover) :
                       block_pg_1d(N, W; bc = bcs)
        interp(W; order = 2, limiter = MinmodLimiter(:hard)) = MUSCL(Float64, 1, W, order, limiter, RusanovFlux())
        # the split state: parts over `ranges` (host parts, no device to activate)
        function split(eq_b, ranges, make_grid, ic; mood = MOOD(NoMOOD()), sources = () -> (), tableau = RK3_SSP_Tableau(Float64), order = 2, limiter = MinmodLimiter(:hard),
                       activate = nothing)
            parts = map(ranges) do r
                pg = make_grid()
                ts = BlockTimeStepper(eq_b, interp(2; order, limiter), mood, sources(), tableau; blocks = r)
                bs = BlockState(eq_b, pg; blocks = r)
                set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
                BlockPart(pg, ts, bs; activate)
            end
            return BlockDevices(eq_b, parts)
        end
        function single(eq_b, make_grid, ic; mood = MOOD(NoMOOD()), sources = () -> (), tableau = RK3_SSP_Tableau(Float64), order = 2, limiter = MinmodLimiter(:hard))
            pg = make_grid()
            ts = BlockTimeStepper(eq_b, interp(2; order, limiter), mood, sources(), tableau)
            bs = BlockState(eq_b, pg)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
            return ts, pg, bs
        end
        function full_run(eq_f, make_grid, ic; mood = MOOD(NoMOOD()), sources = () -> (), tableau = RK3_SSP_Tableau(Float64), order = 2, limiter = MinmodLimiter(:hard), tend = 0.2, dt = 0.3 * (2 / 60) / 2.0)
            pg = make_grid()
            for i in 1:pg.meta.N
                x = pg.core.positions[i][1]
                pg.rhos[i] = State{8, Float64}(ntuple(k -> ic(x, k), 8))
            end
            ts = GeneralRKTimeStepper(eq_f, interp(8; order, limiter), mood, sources(), tableau)
            advance!((t, d) -> ts(eq_f, pg, t, d), tend, dt)
            return pg
        end
        dev(devs, bs) = maximum(abs.(host_state(devs) .- view(parent(bs.data), 1:(bs.nb * bs.N[])))) |> x -> maximum(x)
        # (the MOOD diagnostics are per stepper: refused on a split state)
        @test_throws ArgumentError split(eq2, [1:2, 3:4], () -> grid(40, 2), box; mood = MOOD(EPD1(), MOODu1(1e-3); diagnostics = true))
        maxdiff(a, b) = maximum(maximum(abs.(u - v)) for (u, v) in zip(a, b))
        N  = 60
        dt = 0.3 * (2 / N) / 2.0

        # 1. transport with inflow/outflow, the implicit mean relaxation (ARS222; its per-block sums exchanged): two and three parts
        for ranges in ([1:1, 2:4], [1:2, 3:4], [1:1, 2:2, 3:4])
            devs = split(eq2, ranges, () -> grid(N, 2), box; sources = () -> (BlockSourceTerm(MeanRelaxation(0.05)),), tableau = IMEX_ARS222_Tableau(Float64))
            ts1, pg1, bs1 = single(eq2, () -> grid(N, 2), box; sources = () -> (BlockSourceTerm(MeanRelaxation(0.05)),), tableau = IMEX_ARS222_Tableau(Float64))
            advance!((t, d) -> (devs(t, d); ts1(eq2, pg1, bs1, t, d)), 0.2, dt)
            @test maxdiff(host_state(devs), view(parent(bs1.data), 1:(4 * bs1.N[]))) < 1e-12
            @test all(((pt, r),) -> pt.bs.blocks == r && pt.ts.blocks == r, zip(devs.parts, ranges))
            @test get_time_step(devs) == get_time_step(pg1, eq2, ts1.stages.divergence_interpolator, bs1)
        end
        # against the eight-component standard run as well (the single block stepper is within 1e-13 of it)
        devs = split(eq2, [1:1, 2:4], () -> grid(N, 2), box; sources = () -> (BlockSourceTerm(MeanRelaxation(0.05)),), tableau = IMEX_ARS222_Tableau(Float64))
        advance!((t, d) -> devs(t, d), 0.2, dt)
        pg_f = full_run(eq8, () -> grid(N, 8), box; sources = () -> (MeanRelaxationFull(0.05),), tableau = IMEX_ARS222_Tableau(Float64))
        Yd = host_state(devs)
        Nt = pg_f.meta.N                                                           # (the grid's particles, ghosts included: the stride of the layout)
        @test maximum(maximum(abs(Yd[(b - 1) * Nt + i][k] - pg_f.rhos[i][(b - 1) * 2 + k]) for b in 1:4, k in 1:2) for i in 1:Nt) < 1e-12

        # 2. MOOD u1 with the cross-block admissibility from the exchanged moments (the guarded equation): the same flags and
        #    orders on every part as in the single stepper, states to round-off
        g2 = GuardedTransport(eq2)
        mood = MOOD(EPD1(), MOODu1(1e-3))
        devs = split(g2, [1:2, 3:4], () -> grid(N, 2; periodic = true), box; mood, order = 3, limiter = NoLimiter())
        ts1, pg1, bs1 = single(g2, () -> grid(N, 2; periodic = true), box; mood, order = 3, limiter = NoLimiter())
        advance!((t, d) -> (devs(t, d); ts1(g2, pg1, bs1, t, d)), 0.2, dt)
        @test maxdiff(host_state(devs), view(parent(bs1.data), 1:(4 * bs1.N[]))) < 1e-12
        @test any(mood_flags(ts1))
        @test all(pt -> mood_flags(pt.ts) == mood_flags(ts1), devs.parts)
        @test all(pt -> pt.pg.core.particle_orders[1:pg1.meta.N] == pg1.core.particle_orders[1:pg1.meta.N], devs.parts)
        @test mood_inadmissible(first(devs.parts).ts) == mood_inadmissible(ts1)
        # the same with a (no-op) device per part: the parts' phases run concurrently, one task per part (with several
        # threads; in sequence the devices never overlapped), bit for bit the sequential split
        devc = split(g2, [1:2, 3:4], () -> grid(N, 2; periodic = true), box; mood, order = 3, limiter = NoLimiter(), activate = () -> nothing)
        devq = split(g2, [1:2, 3:4], () -> grid(N, 2; periodic = true), box; mood, order = 3, limiter = NoLimiter())
        advance!((t, d) -> (devc(t, d); devq(t, d)), 0.2, dt)
        @test host_state(devc) == host_state(devq)
        @test all(pt -> mood_flags(pt.ts) == mood_flags(first(devq.parts).ts), devc.parts)

        # Explicit sources with MOOD keep the original split phases. The constant state needs no MOOD retries.
        activations = Threads.Atomic{Int}(0)
        source_devs = split(eq2, [1:2, 3:4], () -> block_pg_1d(40, 2), (x, k) -> 1.0; mood,
                            sources = () -> (BlockSourceTerm(ExplicitMeanRelaxation(0.1)),),
                            activate = () -> Threads.atomic_add!(activations, 1))
        activations[] = 0
        source_devs(0.0, dt)
        @test activations[] == 98  # 92 synchronized activations and 6 for the MOOD drop passes

        # parts sharing a grid are refused (every part's drop pass lowered the shared orders again: 0.09 off, silently)
        pgs = grid(N, 2; periodic = true)
        sh = map([1:2, 3:4]) do r
            tsr = BlockTimeStepper(g2, interp(2; order = 3, limiter = NoLimiter()), mood, (), RK3_SSP_Tableau(Float64); blocks = r)
            BlockPart(pgs, tsr, BlockState(g2, pgs; blocks = r))
        end
        @test_throws ArgumentError BlockDevices(g2, sh)

        # 3. a Lagrangian mover: the frame velocity from the exchanged moments (density and momentum)
        devs = split(eq2, [1:3, 4:4], () -> grid(N, 2; periodic = true, mover = LagrangianMover()), wave)
        ts1, pg1, bs1 = single(eq2, () -> grid(N, 2; periodic = true, mover = LagrangianMover()), wave)
        advance!((t, d) -> (devs(t, d); ts1(eq2, pg1, bs1, t, d)), 0.2, dt)
        @test maxdiff(host_state(devs), view(parent(bs1.data), 1:(4 * bs1.N[]))) < 1e-12
        @test all(pt -> maximum(norm, pt.pg.core.positions[1:pg1.meta.N] .- pg1.core.positions[1:pg1.meta.N]) < 1e-12, devs.parts)

        # 4. reflecting walls whose operator reads the mirror partner's block from another part: the reduction and the
        #    application run on the gathered ghost rows, bit for bit the single stepper (no sources: nothing else is summed)
        bcw() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp()))
        devs = split(eq2, [1:1, 2:3, 4:4], () -> grid(N, 2; bcs = bcw()), box)
        ts1, pg1, bs1 = single(eq2, () -> grid(N, 2; bcs = bcw()), box)
        advance!((t, d) -> (devs(t, d); ts1(eq2, pg1, bs1, t, d)), 0.3, dt)
        @test host_state(devs) == collect(view(parent(bs1.data), 1:(4 * bs1.N[])))
        @test all(i -> all(isfinite, host_state(devs)[i]), 1:(4 * bs1.N[]))
        # The custom operator exposes the particle index and stride supplied to both wall callbacks.
        idx_bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(_IndexWallOp()), 2 => MirrorBC(_IndexWallOp()))
        idx_grid() = grid(N, 2; bcs = idx_bc)
        idx_devs = split(eq2, [1:1, 2:4], idx_grid, box)
        idx_ts, idx_pg, idx_bs = single(eq2, idx_grid, box)
        idx_ts(eq2, idx_pg, idx_bs, 0.0, dt)
        idx_devs(0.0, dt)
        @test host_state(idx_devs) == checkpoint_state(idx_pg, idx_bs).blocks
        @test all(g -> idx_bs.data[g] == SVector(Float64(g), Float64(idx_pg.meta.N)),
                  findall(idx_pg.core.is_boundary[1:idx_pg.meta.N]))
        # the host reduction of a user's per-block contribution: the sum of the components of every particle
        tot = host_reduction((U, b) -> sum(U), devs)
        @test all(i -> tot[i] ≈ sum(b -> sum(bs1.data[(b - 1) * bs1.N[] + i]), 1:4), 1:bs1.N[])
        # (the two walls are one condition (equal immutable objects): one wall pass over the ghosts of both tags on the
        # split state too, the ghost rows gathered for the group, bit for bit the single stepper above)
        @test haskey(devs.ghosts, (1, 2)) && !haskey(devs.ghosts, 1)
        # walls of two conditions: each tag runs alone (an `Int` tag; its row gather was a method ambiguity)
        bcv() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(ReflectOp()), 2 => MirrorBC(ReflectOp(); bounded = false))
        devv = split(eq2, [1:2, 3:4], () -> grid(N, 2; bcs = bcv()), box)
        tsv, pgv, bsv = single(eq2, () -> grid(N, 2; bcs = bcv()), box)
        advance!((t, d) -> (devv(t, d); tsv(eq2, pgv, bsv, t, d)), 0.1, dt)
        @test host_state(devv) == collect(view(parent(bsv.data), 1:(4 * bsv.N[])))
        @test haskey(devv.ghosts, 1) && haskey(devv.ghosts, 2)
        # the stage buffers of a stepper, and the builder of a block stepper
        @test ts1.stages isa HyperCloudCore.StageBuffers && !hasproperty(ts1, :inner)
        ctx = Dict{Symbol, Any}(:Equation => eq2, :Scheme => interp(2), :MOOD => MOOD(NoMOOD()), :Tableau => RK3_SSP_Tableau(Float64))
        tsb = build_block_timestepper(ctx, (); time_conf = Dict{Symbol, Any}(:full_search_per_stage => true), blocks_per_launch = 2, blocks = 2:3)
        @test tsb isa BlockTimeStepper && tsb.blocks == 2:3 && tsb.blocks_per_launch == 2 && tsb.stages.full_search_per_stage
        # (the removed `reset_orders_per_stage` is refused here as in `build_timestepper`)
        @test_throws ArgumentError build_block_timestepper(ctx, (); time_conf = Dict{Symbol, Any}(:reset_orders_per_stage => true))

        # 5. the refusals: parts that do not cover the blocks, a Lagrangian mover for an equation without moments
        parts2 = devs.parts
        @test_throws ArgumentError BlockDevices(eq2, parts2[1:2])
        @test_throws ArgumentError BlockDevices(eq2, [parts2[1], parts2[3]])
        @test_throws ArgumentError BlockState(eq2, grid(N, 2); blocks = 2:5)
        @test_throws ArgumentError BlockTimeStepper(eq2, interp(2), RK3_SSP_Tableau(Float64); blocks = 0:2)
        @test_throws ArgumentError split(SpeedTransport(eq2), [1:2, 3:4], () -> grid(N, 2; periodic = true, mover = LagrangianMover()), wave)
        # parts with other MOOD settings (the first part without MOOD skipped it on the others; mixed substep checks
        # crashed the compiler) and a part without blocks (a later "step cannot be zero")
        mkp(r, md; kw...) = (pg = grid(N, 2); BlockPart(pg, BlockTimeStepper(eq2, interp(2), md, (), RK3_SSP_Tableau(Float64); blocks = r, kw...),
                                                         BlockState(eq2, pg; blocks = r)))
        u1 = MOOD(EPD1(), MOODu1(1e-3))
        @test_throws ArgumentError BlockDevices(eq2, [mkp(1:2, MOOD(NoMOOD())), mkp(3:4, u1)])
        @test_throws ArgumentError BlockDevices(eq2, [mkp(1:2, u1), mkp(3:4, u1; mood_substeps = false)])
        @test_throws ArgumentError BlockDevices(eq2, [mkp(1:2, u1), mkp(3:2, u1), mkp(3:4, u1)])
        @test BlockDevices(eq2, [mkp(1:2, u1), mkp(3:4, u1)]) isa BlockDevices
        validate = HyperCloudCore._validate_split_options
        off = MOOD(NoStrategy(), NoMOOD(); diagnostics = true)
        on = MOOD(EPD1(), MOODu1(1e-3); diagnostics = true)
        @test isnothing(validate(off; wall_faces = false, moving_pieces = false, free_bodies = false))
        off_parts = [mkp(1:2, off), mkp(3:4, off)]
        @test all(pt -> isnothing(mood_diagnostics(pt.ts)), off_parts)
        @test BlockDevices(eq2, off_parts) isa BlockDevices
        @test_throws "the MOOD diagnostics are not available" validate(on; wall_faces = false, moving_pieces = false, free_bodies = false)
        @test_throws "the MOOD diagnostics are not available" BlockDevices(eq2, [mkp(1:2, on), mkp(3:4, on)])

        # Moving pieces and free bodies run on a split state (the keywords of 0.11.1 are still taken).
        @test isnothing(validate(off; wall_faces = false)) && isnothing(validate(off; wall_faces = false, moving_pieces = true, free_bodies = true))

        # reserved stage buffers (sized for one block) are refused when the block stepper is built
        inner_r = GeneralRKTimeStepper(BlockOf(eq2, 1), interp(2), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        reserve!(grid(N, 2), inner_r; limit = 10^9)
        @test_throws ArgumentError BlockTimeStepper(eq2, inner_r.stages, ())
        # a stepper of a block range does not step on its own
        pt = first(parts2)
        @test_throws ArgumentError pt.ts(eq2, pt.pg, pt.bs, 0.0, dt)
    end

    @testset "Parameter-consuming split wall hooks" begin
        function check_wall_path(op, backend)
            speeds = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
            eq = DiscreteTransport(Val(2), speeds)
            field(x, b) = State{2, Float64}(1 + 0.2 * x[1] + 0.1b, 1 + 0.3 * x[1] + 0.2b)
            function part(r; activate = nothing, right = OutflowBC())
                bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(op; bounded = false), 2 => right)
                pg = block_pg_1d(40, 2; bc)
                sc = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
                ts = BlockTimeStepper(eq, sc, RK2_SSP_Tableau(Float64); blocks = r)
                bs = BlockState(eq, pg; blocks = r)
                set_block_states!(field, bs, pg)
                return BlockPart(pg, ts, bs; activate)
            end
            devices(P) = BlockDevices(eq, [part((div((k - 1) * 4, P) + 1):div(k * 4, P); activate = () -> nothing) for k in 1:P])
            previous = HyperCloudCore.get_backend()
            set_backend!(backend)
            try
                ref = part(1:4)
                dt = 1e-3
                ref.ts(eq, ref.pg, ref.bs, 0.0, dt)
                ck = checkpoint_state(ref.pg, ref.bs)
                ref.ts(eq, ref.pg, ref.bs, dt, dt)
                continued = checkpoint_state(ref.pg, ref.bs)
                for P in 1:4
                    d = devices(P)
                    @test allunique(pt -> pt.ts.stages.divergence_interpolator, d.parts)
                    d(0.0, dt)
                    @test isequal(host_state(d), ck.blocks)
                    if P > 1
                        shares = [pt.rows[(:share, 1)].r for pt in d.parts]
                        ng = length(d.ghosts[1][1])
                        @test collect(Iterators.flatten(shares)) == collect(1:ng)
                        P == 4 && @test any(isempty, shares)
                        if op isa WallSumLocal
                            @test all(pt -> isempty(pt.rows[1][1]), d.parts)
                        else
                            @test all(pt -> length(pt.rows[1][1]) >= 4 * ng, d.parts)
                        end
                    else
                        @test isempty(only(d.parts).rows)
                    end
                    restarted = devices(5 - P)
                    restore_checkpoint!(restarted, checkpoint_state(d))
                    @test isequal(host_state(restarted), ck.blocks)
                    restarted(dt, dt)
                    @test isequal(host_state(restarted), continued.blocks)
                end

                # Both walls contribute ghosts to one group. Reusing the first part keeps its geometry version
                # when the three parts become two, but the first part then reduces a larger share of the ghosts.
                mirror_part(r) = part(r; right = MirrorBC(op; bounded = false))
                first_part, last_part = mirror_part(1:2), mirror_part(3:4)
                old = BlockDevices(eq, [first_part, mirror_part(3:3), mirror_part(4:4)])
                old(0.0, dt)
                warm = BlockDevices(eq, [mirror_part(1:2), last_part])
                warm(0.0, dt)
                reused = BlockDevices(eq, [first_part, last_part])
                set_block_states!(field, reused)
                fresh = BlockDevices(eq, [mirror_part(1:2), mirror_part(3:4)])
                @test isequal(host_state(reused), host_state(fresh))
                reused(0.0, dt)
                fresh(0.0, dt)
                @test isequal(host_state(reused), host_state(fresh))
            finally
                set_backend!(previous)
            end
        end
        for backend in (PolyesterBackend(), KABackend(HyperCloudCore.KA.CPU()))
            check_wall_path(WallSumLocal(), backend)
            check_wall_path(WallSumApply{true}(), backend)
        end
    end

    @testset "A wall operator that takes the state at the wall point (uses_wall_state): the same fit, evaluated at the wall" begin
        # a linear field on [-1, 1] with walls at both ends: the mirror value is the field at the mirror point, the wall-point
        # value the field at the wall, exactly (a degree-1 fit reproduces linear data)
        field(x) = 2.0 + 0.5 * x
        N  = 40
        bcp() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(WallProbe()), 2 => MirrorBC(WallProbe()))
        pg = block_pg_1d(N, 1; bc = bcp())
        # the block pipeline accepts it without a reduction: its method takes the wall-point state (the check asked for
        # the three-argument form only and refused it)
        @test HyperCloudCore._check_block_bcs(block_pg_1d(N, 2; bc = bcp()), DiscreteTransport(Val(2), [(-1.0,), (1.0,), (-0.5,), (0.5,)])) === nothing
        for i in 1:pg.meta.N
            pg.rhos[i] = State{1, Float64}(field(pg.core.positions[i][1]))
        end
        eq  = Burgers()
        buf = copy(pg.rhos)
        probe = MirrorBC(WallProbe(); bounded = false)
        mirror = MirrorBC(; bounded = false)
        for tag in (1, 2)
            probe(pg, buf, tag, nothing, eq, 0.0)
        end
        for i in 1:pg.meta.N
            pg.core.is_boundary[i] || continue
            x_w = pg.core.positions[i][1] - pg.core.wall_distances[i] * pg.core.normals[i][1]
            @test abs(buf[i][1] - field(x_w)) < 1e-12
            @test abs(x_w) ≈ 1.0 atol = 1e-12
        end
        # the plain mirror (no operator) gives the field at the mirror point instead
        buf2 = copy(pg.rhos)
        mirror(pg, buf2, 1, nothing, eq, 0.0)
        g1 = findfirst(i -> pg.core.is_boundary[i] && pg.core.tags[i] == 1, 1:pg.meta.N)
        x_m = pg.core.positions[g1][1] - 2 * pg.core.wall_distances[g1] * pg.core.normals[g1][1]
        @test abs(buf2[g1][1] - field(x_m)) < 1e-12 && abs(field(x_m) - field(-1.0)) > 1e-3
        # the block pipeline's fit pass writes the wall-point states into the second scratch
        gs  = HyperCloudCore._ghost_scratch(Float64, Array)
        out = copy(pg.rhos); outw = copy(pg.rhos)
        right_ghosts = findall(i -> pg.core.is_boundary[i] && pg.core.tags[i] == 2, 1:pg.meta.N)
        HyperCloudCore._launch_ghost_fit_blocks!(pg, pg.rhos, out, 2, eq, 0.0, Val(1), HyperCloudCore._WallOp(nothing),
                                                Val(true), Val(false), 1:1, gs; out_w = outw, list = (right_ghosts, length(right_ghosts)))
        for i in 1:pg.meta.N
            (pg.core.is_boundary[i] && pg.core.tags[i] == 2) || continue
            x_w = pg.core.positions[i][1] - pg.core.wall_distances[i] * pg.core.normals[i][1]
            x_m = pg.core.positions[i][1] - 2 * pg.core.wall_distances[i] * pg.core.normals[i][1]
            @test abs(outw[i][1] - field(x_w)) < 1e-12 && abs(out[i][1] - field(x_m)) < 1e-12
        end
        # the standard condition is the block fit with one block: the same weights summed in the same order, bit for bit
        buf3 = copy(pg.rhos)
        mirror(pg, buf3, 2, nothing, eq, 0.0)
        @test all(i -> !(pg.core.is_boundary[i] && pg.core.tags[i] == 2) || buf3[i] == out[i], 1:pg.meta.N)
        # a block wall with a reduction that takes the wall-point states: the stepper fills the second scratch and prices it
        # (unbounded fits: the clamp of `bounded` would hold the outermost ghost's wall value, 3 Δx from its mirror point,
        # inside its donor's data range)
        sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
        eq2 = DiscreteTransport(Val(2), sym)
        bcw() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(WallSumOp(); bounded = false), 2 => MirrorBC(WallSumOp(); bounded = false))
        pgw = block_pg_1d(60, 2; bc = bcw())
        bsw = BlockState(eq2, pgw)
        set_block_states!((x, b) -> State{2, Float64}(1 + 0.2 * x[1] + 0.1b, 1 + 0.3 * x[1] + 0.2b), bsw, pgw)
        scheme() = MUSCL(Float64, 1, 2, 2, MinmodLimiter(:hard), RusanovFlux())
        sc  = scheme()
        tsw = BlockTimeStepper(eq2, sc, RK2_SSP_Tableau(Float64))
        e_w = memory_estimate(pgw, tsw, bsw, sc)
        @test length(parent(tsw.ghost_scratch_w)) >= 1                                 # made by the budget
        tsw(eq2, pgw, bsw, 0.0, 1e-8)
        ng = pgw.meta.N_ghost
        fit_entries = ng * (pgw.meta.max_nb + 1)
        @test length(tsw.ghost_geom.wt) == length(tsw.ghost_geom.wt_w) == ceil(Int, fit_entries * HyperCloudCore.GROWTH_HEADROOM)
        # the reduction saw the wall-point sums (the parameters of the last stage, whose state is the initial field up to
        # O(dt)): for the linear fields, every ghost's parameter is the sum of the fields at the wall, Σ_b (2 + 0.5 x_w + 0.3 b)
        # at x_w = -1, and not the sum at its mirror point
        prm = parent(tsw.wall_params[1])
        for i in 1:pgw.meta.N
            (pgw.core.is_boundary[i] && pgw.core.tags[i] == 1) || continue
            x_m = pgw.core.positions[i][1] - 2 * pgw.core.wall_distances[i] * pgw.core.normals[i][1]
            @test abs(prm[i] - (8 + 0.5 * 4 * (-1.0) + 0.3 * 10)) < 1e-6
            @test abs(prm[i] - (8 + 0.5 * 4 * x_m + 0.3 * 10)) > 1e-3
        end
        @test all(i -> all(isfinite, block_view(bsw, 1)[i]), 1:pgw.meta.N)
        # Split over host parts: gathering the wall-point and mirrored rows gives the single stepper's reduction bit for bit.
        field2(x, b) = State{2, Float64}(1 + 0.2 * x[1] + 0.1b, 1 + 0.3 * x[1] + 0.2b)
        parts = map([1:1, 2:3, 4:4]) do r
            pgp = block_pg_1d(60, 2; bc = bcw())
            tsp = BlockTimeStepper(eq2, scheme(), RK2_SSP_Tableau(Float64); blocks = r)
            bsp = BlockState(eq2, pgp; blocks = r)
            set_block_states!(field2, bsp, pgp)
            BlockPart(pgp, tsp, bsp)
        end
        devs = BlockDevices(eq2, parts)
        pg1 = block_pg_1d(60, 2; bc = bcw())
        ts1 = BlockTimeStepper(eq2, scheme(), RK2_SSP_Tableau(Float64))
        bs1 = BlockState(eq2, pg1)
        set_block_states!(field2, bs1, pg1)
        for k in 0:4
            devs(k * 1e-3, 1e-3)
            ts1(eq2, pg1, bs1, k * 1e-3, 1e-3)
        end
        gl = [i for i in 1:pg1.meta.N if pg1.core.is_boundary[i] && pg1.core.tags[i] == 1]
        @test all(pt -> parent(pt.ts.wall_params[1])[gl] == parent(ts1.wall_params[1])[gl], devs.parts)
        @test host_state(devs) == collect(view(parent(bs1.data), 1:(4 * bs1.N[])))
        @test all(pt -> haskey(pt.rows, (:share, (1, 2))), devs.parts)
        # the kernels get the operator in its kernel form (`kernel_tables`), on a whole and on a split state; the host-side
        # hooks the operator itself
        bch() = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(WallSumHost(); bounded = false), 2 => MirrorBC(WallSumHost(); bounded = false))
        pgh = block_pg_1d(60, 2; bc = bch())
        tsh = BlockTimeStepper(eq2, scheme(), RK2_SSP_Tableau(Float64))
        bsh = BlockState(eq2, pgh)
        set_block_states!(field2, bsh, pgh)
        pg2 = block_pg_1d(60, 2; bc = bcw())
        ts2 = BlockTimeStepper(eq2, scheme(), RK2_SSP_Tableau(Float64))
        bs2 = BlockState(eq2, pg2)
        set_block_states!(field2, bs2, pg2)
        partsh = map([1:1, 2:3, 4:4]) do r
            pgp = block_pg_1d(60, 2; bc = bch())
            tsp = BlockTimeStepper(eq2, scheme(), RK2_SSP_Tableau(Float64); blocks = r)
            bsp = BlockState(eq2, pgp; blocks = r)
            set_block_states!(field2, bsp, pgp)
            BlockPart(pgp, tsp, bsp)
        end
        devsh = BlockDevices(eq2, partsh)
        for k in 0:2
            tsh(eq2, pgh, bsh, k * 1e-3, 1e-3); ts2(eq2, pg2, bs2, k * 1e-3, 1e-3); devsh(k * 1e-3, 1e-3)
        end
        @test view(parent(bsh.data), 1:(4 * bs2.N[])) == view(parent(bs2.data), 1:(4 * bs2.N[])) && parent(tsh.wall_params[1])[gl] == parent(ts2.wall_params[1])[gl]
        @test host_state(devsh) == collect(view(parent(bs2.data), 1:(4 * bs2.N[])))
        # the standard ghost fit: the form returns the wall-point value
        b0 = [State{2, Float64}(1 + 0.2 * pgw.core.positions[i][1], 2.0) for i in 1:pgw.meta.N]
        bp = copy(b0); bh = copy(b0)
        MirrorBC(WallProbe(); bounded = false)(pgw, bp, 1, nothing, eq2, 0.0)
        MirrorBC(WallProbeHost(); bounded = false)(pgw, bh, 1, nothing, eq2, 0.0)
        @test bp == bh && bp != b0
        @test_throws "uses_wall_state" MirrorBC(BadFormOp())(pgw, bh, 1, nothing, eq2, 0.0)
        @test HyperCloudCore._kernel_op(Array, ReflectOp()) === ReflectOp() && HyperCloudCore._kernel_op(Array, nothing) === nothing
    end
end
