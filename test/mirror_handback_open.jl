# Hand-back walls next to open faces: FixedDirichlet and OutflowBC ghosts stay ordinary boundary fluxes, so the
# integrated MLS mass changes exactly by the flux through their ghost slots.
const HB_OPEN_SIDES = (FixedDirichlet(), FixedDirichlet())
const HB_REST = Space(0.0, 0.0)
handback_open_ramp(x, b, u) = (1 + 0.9x[1] + 0.05sin(9x[2])) * u
handback_open_box(gas; sides = HB_OPEN_SIDES, kwargs...) = handback_channel(gas; sides, jitter = 0.08, kwargs...)

# The fixture's open faces are its side tags 1 and 2 (independent of the selection under test).
const HB_OPEN_TAGS = (1, 2)

# Independent mass rate through the open ghost slots of a stage with state `Y`: -2 V_p m(c ⋅ F*) of each slot of an
# interior row with an open ghost, with F* the axis-upwind flux of the states reconstructed with the scheme's
# current gradients (as `audit_handback_slots`). Re-gather the gradients of `Y` first (`handback_open_gather!`).
function handback_open_slot_rate(s, Y)
    pg = s.pg
    dw, grads = s.scheme.dweights, s.scheme.gradients
    nb, V = pg.neighbor, pg.core.volumes
    states = [SVector{9}(handback_data(s, Y, p)) for p in 1:pg.meta.N]
    massflux(f, g, d, positive) = sum(v[d] * ((v[d] > 0) == positive ? f[l] : g[l]) for (l, v) in enumerate(s.gas.nodes))
    rate = scale = 0.0
    nslots = 0
    for p in handback_interior(s), k in nb.ranges[p]
        j = nb.indices[k]
        pg.core.is_boundary[j] && pg.core.tags[j] in HB_OPEN_TAGS || continue
        c, x = dw[k], nb.distances[k]
        basis = HB.build_basis(Val(1), x / 2)
        f = states[p] + sum(grads[p] .* basis)
        g = states[j] - sum(grads[j] .* basis)
        for d in 1:2
            positive = (iszero(x[d]) ? x[findfirst(!iszero, x)] : x[d]) > 0
            amount = -2V[p] * c[d] * massflux(f, g, d, positive)
            rate += amount
            scale += abs(amount)
        end
        nslots += 1
    end
    return rate, scale, nslots
end
handback_open_gather!(s, Y) = HB._explicit_gather!(s.ts, s.pg, Y, true)

# Steps SSP-RK2 and checks, for both stages of every step, the stage RHS mass rate against the independent open-slot
# rate of the stage state (the gradients re-gathered per stage), and the mass increment of the step against
# dt/2 times the sum of the two independent rates. Block states (no standard gradients) collect their stage RHS for a
# componentwise comparison instead. Returns the per-stage RHS of every step and the smallest relative open-slot rate.
function handback_open_steps!(s; steps = 3, dt = 0.001)
    handback_init!(s, handback_open_ramp)
    mass = handback_rate(s, handback_state(s))
    rhs = []
    weight = Inf
    for i in 1:steps
        handback_step!(s, (i - 1) * dt, dt)
        stage = handback_stages(s)
        new_mass = handback_rate(s, handback_state(s))
        push!(rhs, [[SVector{9}(handback_data(s, K, p)) for p in 1:s.pg.meta.N] for K in stage.K_E_stages])
        s.bs === nothing || continue
        increment = scale = 0.0
        for (Y, K) in zip(stage.Y_stages, stage.K_E_stages)
            handback_open_gather!(s, Y)
            rate, rscale, nslots = handback_open_slot_rate(s, Y)
            @test nslots > 0
            @test abs(handback_rate(s, K) - rate) <= 64eps(Float64) * rscale
            weight = min(weight, abs(rate) / rscale)
            increment += dt / 2 * rate
            scale += dt / 2 * rscale
        end
        # SSP-RK2: the step adds dt/2 of both stage rates.
        @test abs(new_mass - mass - increment) <= 64eps(Float64) * (scale + new_mass)
        mass = new_mass
    end
    return rhs, weight
end

@testset "Mirror hand-back with open faces" begin
    gas = HandbackGas(Val(9), HANDBACK_NODES)
    wall(mode; kwargs...) = HandbackWall(HB_REST, mode; kwargs...)

    @testset "Selection accepts FixedDirichlet and OutflowBC faces" begin
        s = handback_open_box(gas)
        setup = s.w.host.handback_setup
        @test setup.tags == [3, 4]
        @test setup.open_tags == [1, 2]
        @test Array(s.w.closing) == [false, false, true, true]
        s = handback_open_box(gas; sides = (FixedDirichlet(), OutflowBC()))
        @test s.w.host.handback_setup.open_tags == [1, 2]
        # A closed grid has no open tags.
        @test isempty(handback_channel(gas).w.host.handback_setup.open_tags)
    end

    @testset "Selection still refuses other conditions next to hand-back walls" begin
        refuse(side) = handback_open_box(gas; sides = (FixedDirichlet(), side))
        @test_throws "tag 2 has a pairwise-closure wall" refuse(wall(:pairwise))
        @test_throws "tag 2 has a mirror-only wall" refuse(wall(:none))
        @test_throws "tag 2 has a mirror-only wall" refuse(MirrorBC())
        @test_throws "tag 2 has no boundary condition" refuse(nothing)
        @test_throws "the unsupported condition ExtrapolationBC" refuse(ExtrapolationBC())
        @test_throws "FixedDirichlet or OutflowBC" refuse(wall(:pairwise))
        @test_throws "Pairwise closure, mirror-only and gas-temperature walls" refuse(wall(:none))
        @test_throws "tag 2 requires a fixed wall temperature" refuse(wall(:mirror_handback; temperature = NaN))
    end

    @testset "Emission skips open ghosts and still flags a wall ghost without a closing tag" begin
        s = handback_open_box(gas)
        pg, w = s.pg, s.w
        prepare!() = (w.host.handback_setup.version[] = -1; HB._prepare_handback_emission!(w.handback, w, pg, get_backend()))
        j = findfirst(i -> pg.core.is_boundary[i] && pg.core.tags[i] == 3, 1:pg.meta.N)
        try
            pg.core.tags[j] = 7          # neither a hand-back wall nor an open face
            @test_throws "ghost $j: missing wall tag" prepare!()
            pg.core.tags[j] = 2          # an open face: skipped
            @test prepare!() === nothing
        finally
            pg.core.tags[j] = 3
        end
        @test prepare!() === nothing
        @test all(i -> !pg.core.is_boundary[i] || pg.core.tags[i] in (1, 2) || w.handback.B[i] < 0, 1:pg.meta.N)
    end

    @testset "A sparse open tag id needs no mask of its size" begin
        big = 1_000_000_000
        h = inv(24.0)
        bcs = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), big => OutflowBC(),
                                                   3 => MirrorBC(wall(:mirror_handback)),
                                                   4 => MirrorBC(HandbackWall(Space(0.04, 0.0), :mirror_handback)))
        box = Tagged(Cuboid{2, Float64}((0.0, 0.0), (8h, 12h)), t -> t == 2 ? big : t)
        dom = GeometricDomain(box; bc_map = bcs, mins = (0.0, 0.0), maxs = (8h, 12h))
        s = handback_setup(gas, dom, h; jitter = 0.08)
        pg, w = s.pg, s.w
        setup = w.host.handback_setup
        @test setup.open_tags == [1, big] && setup.tags == [3, 4]
        @test HB._handback_open_ids(setup.open_tags) == [1, big]
        prepare!() = (setup.version[] = -1; HB._prepare_handback_emission!(w.handback, w, pg, get_backend()))
        prepare!()
        @test @allocated(prepare!()) < 10^7          # (a dense mask had taken 10^9 bytes)
        @test all(i -> !pg.core.is_boundary[i] || pg.core.tags[i] in (1, big) || w.handback.B[i] < 0, 1:pg.meta.N)
        handback_init!(s, handback_open_ramp)
        handback_step!(s, 0.0, 0.001)
        @test all(K -> isfinite(handback_rate(s, K)), handback_stages(s).K_E_stages)
    end

    @testset "MLS mass changes by the open ghost-slot flux ($(nameof(typeof(right))))" for right in (FixedDirichlet(), OutflowBC())
        s = handback_open_box(gas; sides = (FixedDirichlet(), right), field = HANDBACK_ILLUMINATED)
        _, weight = handback_open_steps!(s)
        @test weight > 0.01          # (in every stage the open flux is not negligible against its slot terms)
        @test 0x02 in s.w.role[1:s.pg.meta.N]
    end

    @testset "Block states match the standard state componentwise with open faces" begin
        ref = handback_open_box(gas; field = HANDBACK_ILLUMINATED)
        ref_rhs, _ = handback_open_steps!(ref)
        s = handback_open_box(HandbackGas(Val(3), HANDBACK_NODES); field = HANDBACK_ILLUMINATED)
        rhs, _ = handback_open_steps!(s)
        ix = handback_interior(s)
        @test length(rhs) == length(ref_rhs) == 3 && all(r -> length(r) == 2, rhs)
        for (step, ref_step) in zip(rhs, ref_rhs), (K, Kref) in zip(step, ref_step)
            @test maximum(p -> maximum(abs, K[p] - Kref[p]), ix) <= 1e-13
        end
        state = [SVector{9}(handback_data(s, handback_state(s), p)) for p in ix]
        @test maximum(maximum.(abs, state .- [ref.pg.rhos[p] for p in ix])) <= 1e-15
    end

    # The exact free-molecular Couette state of the discrete gas between a wall at rest and a lid sliding at 0.04 is
    # uniform: the walls emit what the field holds. Integrated over the half next to each wall, the stage RHS has no
    # mass, tangential or normal momentum (the operator test of hyperclouddev-T212 §1b, on the unjittered lattice it
    # used), also with Dirichlet faces holding the same state. (Pointwise, the hand-back still moves mass inside the wall
    # layer next to the open faces, where the wall stencils lose their mirror symmetry, as on a jittered closed cloud.)
    # Pairwise closure takes extra wall drag in the same field.
    function handback_couette!(s)
        lid = Space(0.04, 0.0)
        Eb, Et = (handback_eqpop(s.gas, 1, handback_face(s.gas, u, 1.0)) for u in (HB_REST, lid))
        up = sum(v[2] * Eb[l] for (l, v) in enumerate(s.gas.nodes) if v[2] > 0)
        down = -sum(v[2] * Et[l] for (l, v) in enumerate(s.gas.nodes) if v[2] < 0)
        f = map(enumerate(s.gas.nodes)) do (l, v)
            v[2] > 0 ? Eb[l] : v[2] < 0 ? up / down * Et[l] : (Eb[l] + up / down * Et[l]) / 2
        end
        handback_init!(s, (x, b, u) -> SVector{9}(f))
        handback_step!(s, 0.0, 1e-3)
        nodes, pg = s.gas.nodes, s.pg
        tau = abs(sum(v[1] * v[2] * f[l] for (l, v) in enumerate(nodes)))
        pyy = sum(v[2]^2 * f[l] for (l, v) in enumerate(nodes))
        ymid = maximum(p -> pg.core.positions[p][2], handback_interior(s)) / 2
        K = first(handback_stages(s).K_E_stages)    # (the step moves mass inside the wall layer: test stage 1)
        residuals = map((<(ymid), >=(ymid))) do half
            rows = filter(p -> half(pg.core.positions[p][2]), handback_interior(s))
            moment(g) = sum(pg.core.volumes[p] * sum(g(v) * K[p][l] for (l, v) in enumerate(nodes)) for p in rows)
            return (moment(v -> 1) / up, moment(v -> v[1]) / tau, moment(v -> v[2]) / pyy)
        end
        return maximum(h -> maximum(abs, h), residuals)
    end

    @testset "Exact Couette state with Dirichlet faces" begin
        @test handback_couette!(handback_channel(gas; sides = HB_OPEN_SIDES)) < 1e-14   # (the fixture's lid slides at 0.04)
        @test handback_couette!(handback_channel(gas; sides = HB_OPEN_SIDES, mode = :pairwise)) > 1e-2
    end

    @testset "KernelAbstractions CPU with open faces" begin
        ref = handback_open_box(gas; field = HANDBACK_ILLUMINATED)
        ref_rhs, _ = handback_open_steps!(ref; steps = 1)
        backend = get_backend()
        set_backend!(KABackend(HB.KA.CPU()))
        try
            s = handback_open_box(gas; field = HANDBACK_ILLUMINATED, slot_major = true)
            @test s.w.host.handback_setup.open_tags == [1, 2]
            rhs, _ = handback_open_steps!(s; steps = 1)     # (both stages against the open-slot flux)
            for (K, expected) in zip(only(rhs), only(ref_rhs))
                @test maximum(p -> maximum(abs, K[p] - expected[p]), handback_interior(s)) < 4e-13
            end
            @test handback_couette!(handback_channel(gas; sides = HB_OPEN_SIDES, slot_major = true)) < 1e-14
        finally
            set_backend!(backend)
        end
    end
end
