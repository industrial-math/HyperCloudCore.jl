# Regressions of the conservative walls (`WallFaces`, group `walls`, after unit_wallfaces.jl: its test wall `EmitWall`,
# which emits a uniform distribution whatever the wall's velocity, and the transport of the block tests). Right-hand
# sides only (`compute_explicit_rhs!`): no full-step specialisation of their own.

@isdefined(EmitWall) || include("unit_wallfaces.jl")

@testset "Conservative walls: regressions" begin
    sp2 = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
    eq2 = DiscreteTransport(Val(8), sp2)
    pulse(x, k) = 1 + 0.5 * exp(-30 * sum(abs2, x .- (0.5, 0.8))) * (1 + 0.1k)
    # The box [0, 1] × [0, 1.5] closed at y = 1 by a lid (tag 7): a `Moving` piece sliding along itself with (wl, 0), or a
    # wall at rest
    function lid_grid(wl; locally = false)
        lid = Tagged(Cuboid((-10.0, 1.0), (10.0, 2.0)), 7)
        shape = Cuboid((0.0, 0.0), (1.0, 1.5)) - (wl === nothing ? lid : Moving(lid, translating((wl, 0.0))))
        bcm = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(EmitWall(true, locally && t == 7)) for t in 1:8)
        return ParticleGrid(GeometricDomain(shape; bc_map = bcm, mins = (0.0, 0.0), maxs = (1.0, 1.5)), (1 / 16, 1 / 16),
                            ExponentialWeightFunction(1.0, 2.5 / 16), 8; volume_estimator = MLSVolumes(2))
    end
    # The right-hand side of a state and the content rate Σ V K / Σ V U (MUSCL2, the moving-grid path for moving pieces)
    function lid_rhs(pg, state)
        N = pg.meta.N
        for i in 1:N
            pg.rhos[i] = State{8, Float64}(ntuple(k -> state(pg.core.positions[i], k), 8))
        end
        m  = MUSCL(Float64, 2, 8, 2, BarthJespersenLimiter(:hard), wall_faces(RusanovFlux(), eq2, pg))
        ts = GeneralRKTimeStepper(eq2, m, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        HyperCloudCore.update_size!(ts, N, length(pg.neighbor.indices), HyperCloudCore._is_moving(pg))
        HyperCloudCore.update_size!(m, N)
        fill!(view(pg.core.particle_orders, 1:N), 2)
        HyperCloudCore.compute_explicit_rhs!(ts, eq2, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1], pg.rhos, 0.0, true)
        K = parent(ts.K_E_stages[1])[1:N]
        I = [i for i in 1:N if !pg.core.is_boundary[i]]
        return K, sum(pg.core.volumes[i] * sum(K[i]) for i in I) / sum(pg.core.volumes[i] * sum(pg.rhos[i]) for i in I)
    end

    @testset "I-1: a wall that slides along itself is the wall at rest (the pairs carry only its normal motion)" begin
        # The pairs of a moving wall were closed in the frame of its whole velocity: a pair whose face vector is not normal
        # then carried the tangential motion, and a gas at rest gained 5.6 %/time under a lid sliding with 0.5 (6.4 %/time
        # with MUSCL3, as much with HyperCloud's BGK flux). Now the frame is that of the normal motion (w ⋅ ν) ν and the
        # residual leaves out (w ⋅ ν) ν n*: for the test wall, whose emission does not move with the wall, the right-hand
        # side is that of the wall standing still, bit for bit, whatever its tangential velocity
        Ks = Dict(wl => lid_rhs(lid_grid(wl), (x, k) -> 1.0) for wl in (0.0, 0.5, -0.5))
        @test all(wl -> abs(Ks[wl][2]) < 1e-14, keys(Ks))                              # (base: 5.6e-2 for ±0.5)
        Kp = Dict(wl => lid_rhs(lid_grid(wl), pulse) for wl in (0.0, 0.5))
        @test Kp[0.5][1] == Kp[0.0][1]
    end

    @testset "S-1: a wall at rest whose faces are made per particle is the plain wall, bit for bit" begin
        # (the zero-velocity `Moving` lid of the finder has another particle set by design: lattice points within half a
        # spacing of a moving piece become its ghosts. Its content rate, 4.9e-7, is the interior's, see the report)
        Kplain, rp = lid_rhs(lid_grid(nothing), pulse)
        Klocal, rl = lid_rhs(lid_grid(nothing; locally = true), pulse)
        @test Klocal == Kplain && abs(rp) < 1e-14
    end

    @testset "M01: a partial pass marks the layer particles whose emission it changed" begin
        # A wall's emission into a layer particle depends on the residuals of the band around it (the factor μ), which a
        # partial pass of MOOD changes next to the particles it recomputes: the right-hand side of a layer particle outside
        # the dirty mask changed (0.148 at x = 0.986 for a one-order drop at x = 0.758) and MOOD did not check it again
        # (final states 8.4e-4 off a run with a wider check). The finder's cloud: jittered, stencil radius 3.5, MUSCL3.
        bcw = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(EmitWall(true)), 2 => MirrorBC(EmitWall(true)))
        pg = block_pg_1d(60, 8; bc = bcw, range = 3.5, jitter = 0.05)
        eq1 = DiscreteTransport(Val(8), [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)])
        N = pg.meta.N
        for p in 1:N
            pg.rhos[p] = State{8, Float64}(ntuple(k -> 1 + 0.5 * exp(-30 * (pg.core.positions[p][1] - 0.7)^2) * (1 + 0.1k), 8))
        end
        g  = MUSCL(Float64, 1, 8, 3, NoLimiter(), wall_faces(RusanovFlux(), eq1, pg))
        ts = GeneralRKTimeStepper(eq1, g, MOOD(MOODPAD()), RK1_Euler_Tableau(Float64))
        HyperCloudCore.update_size!(ts, N, length(pg.neighbor.indices), false); HyperCloudCore.update_size!(g, N)
        fill!(view(pg.core.particle_orders, 1:N), 3)
        rhs!(full) = HyperCloudCore.compute_explicit_rhs!(ts, eq1, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1],
                                                          pg.rhos, 0.0, full)
        rhs!(true)
        K0 = copy(parent(ts.K_E_stages[1])[1:N])
        changed, dirty = parent(ts.work.changed), parent(ts.work.dirty)
        p = argmin(i -> pg.core.is_boundary[i] ? Inf : abs(pg.core.positions[i][1] - 0.758), 1:N)
        pg.core.particle_orders[p] = 2
        fill!(changed, false); changed[p] = true
        copyto!(dirty, 1, changed, 1, N)
        HyperCloudCore.expand_mask!(dirty, parent(ts.work.scratch), pg, HyperCloudCore.order_reach(g, EPD1()))
        before = copy(dirty[1:N])
        rhs!(false)
        K1 = parent(ts.K_E_stages[1])[1:N]
        moved = [i for i in 1:N if maximum(abs, K1[i] - K0[i]) > 1e-10]
        @test any(i -> !before[i], moved)                         # (the emission reaches beyond the orders' reach)
        @test all(i -> dirty[i], moved)                           # (base: the particle at 0.986 and two more not in the mask)
        @test all(i -> dirty[i] == before[i] || HyperCloudCore._scheme_flux(g).role[i] == 0x02, 1:N)   # (only layer particles join)
    end
end
