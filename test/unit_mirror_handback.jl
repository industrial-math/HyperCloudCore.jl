using Test, HyperCloudCore, StaticArrays, LinearAlgebra, Random
include("mirror_handback_fixture.jl")

const HB = HandbackCore
const HANDBACK_NODES = [Space(vx, vy) for vy in (-1.0, 0.0, 1.0) for vx in (-1.0, 0.0, 1.0)]
const HANDBACK_ILLUMINATED = HandbackSlide(0.06, 0.12)

handback_data(s, data, p) = [data[p + (b-1)*s.pg.meta.N][k] for b in 1:num_blocks(s.gas)
                            for k in 1:length(data[p])]
handback_stages(s) = s.bs === nothing ? s.ts : s.ts.stages
handback_state(s) = s.bs === nothing ? s.pg.rhos : s.bs.data
handback_interior(s) = findall(!, s.pg.core.is_boundary[1:s.pg.meta.N])
function handback_rate(s, data)
    sum(s.pg.core.volumes[p] * sum(handback_data(s, data, p)) for p in handback_interior(s))
end
handback_pulse(x, b, u) = (1 + 0.08sin(6x[1] + 9x[2])) * u

function check_jittered_handback(s)
    handback_init!(s, handback_pulse)
    mass0 = handback_rate(s, handback_state(s))
    dt = 0.001
    for i in 1:24
        handback_step!(s, (i-1)*dt, dt)
        for rhs in handback_stages(s).K_E_stages
            @test abs(handback_rate(s, rhs)) <= 64eps(Float64) * mass0
        end
    end
    @test abs(handback_rate(s, handback_state(s)) - mass0) <= 64eps(Float64) * mass0
    return nothing
end

# Independent standard-state audit. Use the retained gradient and mirror state, but form
# each axis-upwind flux, raw mass ledger and entering correction directly.
function audit_handback(s; require_ineligible = false, require_corner = false)
    pg, w = s.pg, s.w
    stage = handback_stages(s)
    Y = stage.Y_stages[2]
    dt_rhs = stage.K_E_stages[2]
    V = pg.core.volumes
    indices, rows = pg.neighbor.indices, pg.neighbor.ranges
    dw, grads = s.scheme.dweights, s.scheme.gradients
    nodes = s.gas.nodes
    ixs = handback_interior(s)
    residuals = zeros(pg.meta.N)
    receiving = zeros(pg.meta.N)
    max_base = max_ledger = max_gamma = max_deposit_error = max_rhs_error = 0.0
    ineligible = grazing = seen_field = seen_corner = false
    for p in ixs
        Ui = Y[p]
        plain = zero(Ui)
        corr = zero(Ui)
        ledger = 0.0
        capacity = 0.0
        receiving_normals = Dict{Int, Space{2,Float64}}()
        for (q, k) in enumerate(rows[p])
            j = indices[k]
            c = dw[k]
            offset = pg.neighbor.distances[k]
            basis = HB.build_basis(Val(1), offset / 2)
            fij = Ui + sum(grads[p] .* basis)
            fji = Y[j] - sum(grads[j] .* basis)
            untied = findfirst(!iszero, offset)
            dir = map(x -> iszero(x) ? offset[untied] : x, offset)
            Fn = Flux{2, 9, Float64}(ntuple(d -> State{9, Float64}(
                [v[d] * ((v[d] > 0) == (dir[d] > 0) ? fij[l] : fji[l]) for (l,v) in enumerate(nodes)]), 2))
            raw = c[1] * Fn[1] + c[2] * Fn[2]
            plain -= 2(raw - Ui .* SVector{9}(map(v -> dot(c,v), nodes)))
            if pg.core.is_boundary[j]
                n = pg.core.normals[j]
                cn = dot(c,n)
                tag = pg.core.tags[j]
                op = pg.geometry.bc_map[tag].op
                slide = op.field === nothing ? op.velocity : op.field(pg.core.positions[j] - pg.core.wall_distances[j]*n)
                slide -= dot(slide,n)*n
                E = map(v -> exp(-sum(abs2,v-slide)/(2op.temperature)), nodes)
                E ./= sum(E)
                vn = map(v -> dot(v,n), nodes)
                A = sum(max(vn[l], 0) * Ui[l] for l in eachindex(vn))
                B = sum(min(vn[l], 0) * E[l] for l in eachindex(vn))
                g = cn > 0 && A > 0 && B < 0 ? -cn*A/B : 0.0
                ix = w.host.rev_start[p] + (q-1)*w.host.rev_stride
                max_gamma = max(max_gamma, abs(g - w.handback.gamma[ix]), abs(B - w.handback.B[j]))
                capacity -= g * B
                corr -= 2only(w.mu[p])*g*SVector{9}(min.(vn, 0) .* E)
                ledger += 2V[p]*sum(raw)
                ineligible |= cn <= 0 && abs(sum(raw)) > 1e-8
                grazing |= any(iszero, vn)
                if g > 0 && abs(only(w.mu[p])) > 1e-8
                    seen_field |= op.field !== nothing
                    receiving_normals[tag] = n
                end
            elseif w.role[p] != 0
                reverse = only(filter(l -> indices[l] == p, rows[j]))
                partner = dw[reverse]
                pair = w.role[j] == 0 ? 2V[p]*c + 2V[j]*partner : V[p]*c + V[j]*partner
                ledger += sum(pair[1]*Fn[1] + pair[2]*Fn[2])
            end
        end
        if require_corner
            seen_corner |= any(receiving_normals) do (tag, n)
                op = pg.geometry.bc_map[tag].op
                op.field === nothing && return false
                any(receiving_normals) do (other, m)
                    abs(dot(n,m)) < 0.1 && op.temperature != pg.geometry.bc_map[other].op.temperature
                end
            end
        end
        max_rhs_error = max(max_rhs_error, maximum(abs, dt_rhs[p] - plain - corr))
        if w.role[p] != 0
            max_ledger = max(max_ledger, abs(only(w.resid[p]) - ledger))
            max_base = max(max_base, abs(ledger))
        end
        w.role[p] == 2 && (max_deposit_error = max(max_deposit_error, abs(capacity - only(w.out[p]))))
        residuals[p] = ledger
        receiving[p] = 2V[p]*capacity
    end
    @test max_base > 1e-5 && grazing && seen_field
    require_ineligible && @test ineligible
    require_corner && @test seen_corner
    @test max_ledger < 2e-15
    @test max_gamma < 4e-14
    @test max_deposit_error < 4e-14
    @test max_rhs_error < 3e-13
    # Scatter the ledger independently through the two rings, then divide by the
    # receiving capacity in each layer row's neighbourhood.
    neighbors(p, role) = [indices[k] for k in rows[p] if w.role[indices[k]] == role]
    redistributed = copy(residuals)
    for p in ixs
        w.role[p] == 3 || continue
        band = neighbors(p, 1)
        for q in band
            redistributed[q] += residuals[p] / length(band)
        end
    end
    for p in ixs
        w.role[p] == 1 || continue
        layer = neighbors(p, 2)
        Z = sum(receiving[q] for q in layer; init = 0.0)
        for q in layer
            fraction = Z > 0 ? receiving[q]/Z : inv(length(layer))
            redistributed[q] += redistributed[p] * fraction
        end
    end
    expected_mu = zeros(pg.meta.N)
    for p in ixs
        w.role[p] == 2 || continue
        layer = [p; neighbors(p, 2)]
        Z = sum(receiving[q] for q in layer)
        Z > 0 || continue
        for q in layer
            receiving[q] > 0 && (expected_mu[q] += redistributed[p]/Z)
        end
    end
    @test maximum(abs(expected_mu[p] - only(w.mu[p])) for p in ixs if w.role[p] == 2) < 3e-13
    base = sum(only(w.resid[p]) for p in ixs)
    returned = sum(2V[p] * only(w.mu[p]) * only(w.out[p]) for p in ixs if w.role[p] == 2)
    @test abs(base) > 1e-7
    @test abs(base - returned) < 3e-16
    @test maximum(abs(handback_rate(s, k)) for k in stage.K_E_stages) < 64eps(Float64)
    return (; base, returned, max_ledger, max_gamma, max_rhs_error, ineligible)
end


@testset "Mirror hand-back wall closure" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES); field = HANDBACK_ILLUMINATED,
                         limiter = BarthJespersenLimiter(), jitter = 0.08, rows = 24)
    handback_init!(s, handback_pulse)
    mass0 = handback_rate(s, handback_state(s))
    handback_step!(s, 0.0, 0.001)
    @test 0x03 in s.w.role[1:s.pg.meta.N] && 0x01 in s.w.role[1:s.pg.meta.N]
    audit = audit_handback(s)
    get(ENV, "T189_AUDIT", "") == "true" && println(audit)
    @test abs(handback_rate(s, handback_state(s)) / mass0 - 1) < 5e-13

    @testset "Projected row sums on jittered clouds" begin
        # The grid takes absolute jitter. Use 20% of its spacing and a seed
        # that exposes the projection's early stopping on both 2-D clouds.
        jitter = 0.2 / 24
        nodes3 = [Space(0.0,0.0,0.0), Space(1.0,0.0,0.0), Space(-1.0,0.0,0.0),
                  Space(0.0,1.0,0.0), Space(0.0,-1.0,0.0), Space(0.0,0.0,1.0),
                  Space(0.0,0.0,-1.0), Space(1.0,1.0,1.0), Space(-1.0,-1.0,-1.0)]
        for width in (Val(9), Val(3))
            channel = handback_channel(HandbackGas(width, HANDBACK_NODES); cols = 16, rows = 64, jitter, seed = 1, chunk = 2)
            cavity = handback_cavity(HandbackGas(width, HANDBACK_NODES), (64,64); jitter, seed = 1, chunk = 2)
            box = handback_cavity(HandbackGas(width, nodes3), (16,16,16); jitter, seed = 1, chunk = 2)
            for sim in (channel, cavity, box)
                check_jittered_handback(sim)
            end

            pg, w, dw = channel.pg, channel.w, channel.scheme.dweights
            @test any(p -> iszero(w.role[p]), handback_interior(channel))
            # Use a plain-to-band coefficient, which has no opposing-pair check.
            rows, indices = pg.neighbor.ranges, pg.neighbor.indices
            k = argmax(k -> abs(dw[k][1]), (k for p in handback_interior(channel) if iszero(w.role[p])
                                           for k in rows[p] if !iszero(w.role[indices[k]])))
            original = dw[k]
            for relative in (1e-9, 1e-12)
                dw[k] = setindex(original, (1 + relative)*original[1], 1)
                @test_throws "do not sum to zero" HB._prepare_handback_weights!(w.handback, w, pg, dw)
            end
            dw[k] = original
            @test HB._prepare_handback_weights!(w.handback, w, pg, dw) === nothing
        end
    end

    @testset "Thin-channel divergence row certification" begin
        gas = HandbackGas(Val(9), HANDBACK_NODES)
        options = (; rows = 2, cols = 16, seed = 10, jitter = 0.3 / 24)
        thin = handback_channel(gas; options..., support = 1.25)
        interior = handback_interior(thin)
        @test any(p -> length(thin.pg.neighbor.ranges[p]) == 3, interior)
        # The three-slot fit is close enough to the limit that the row sum
        # can pass or fail at different compiler optimization levels.
        prepared = try
            HB.prepare_geometry!(thin.scheme, thin.pg)
            true
        catch err
            @test err isa ArgumentError
            message = sprint(showerror, err)
            @test all(fragment -> occursin(fragment, message),
                      ("(3 slots)", "do not sum to zero", "residual/limit by axis", "Try wider support or more rows"))
            false
        end
        # A row with zero MLS volume can pass geometry but have no receiving capacity.
        if prepared && all(p -> thin.pg.core.volumes[p] > 0, interior)
            check_jittered_handback(thin)
        end

        wider = handback_channel(gas; options..., support = 1.30)
        check_jittered_handback(wider)
        pg, w, dw = wider.pg, wider.w, wider.scheme.dweights
        p, k = argmax(slot -> abs(dw[slot[2]][2]),
                      ((p, k) for p in handback_interior(wider) if w.role[p] == 2
                       for k in pg.neighbor.ranges[p] if pg.core.is_boundary[pg.neighbor.indices[k]]))
        original = dw[k]
        dw[k] = setindex(original, (1 + 1e-7)*original[2], 2)
        slots = length(pg.neighbor.ranges[p])
        @test_throws ["at row $p ($slots slots)", "do not sum to zero", "residual/limit by axis",
                      "Try wider support or more rows"] HB._prepare_handback_weights!(w.handback, w, pg, dw)
        dw[k] = original
    end

    @testset "Full standard and chunked block RHS agree" begin
        for (backend, width, chunk) in ((PolyesterBackend(), 3, 1), (PolyesterBackend(), 1, 4),
                                        (KABackend(HB.KA.CPU()), 3, 2))
            set_backend!(backend)
            try
                b = handback_channel(HandbackGas(Val(width), HANDBACK_NODES); field = HANDBACK_ILLUMINATED,
                                     limiter = BarthJespersenLimiter(), jitter = 0.08, rows = 24, chunk,
                                     slot_major = backend isa KABackend)
                handback_init!(b, handback_pulse)
                handback_step!(b, 0.0, 0.001)
                @test b.w.host.rev_stride == (backend isa KABackend ? count(!iszero, b.w.role[1:b.pg.meta.N]) : 1)
                for i in eachindex(handback_stages(b).K_E_stages)
                    K = handback_stages(b).K_E_stages[i]
                    @test abs(handback_rate(b, K)) < 64eps(Float64)
                    deviation = maximum(maximum(abs, handback_data(b, K, p) - handback_stages(s).K_E_stages[i][p])
                                        for p in handback_interior(b))
                    @test deviation < 4e-13
                end
            finally
                set_backend!(PolyesterBackend())
            end
        end
    end

    @testset "A stencil with two physical tags and auxiliary velocity populations" begin
        gas = HandbackGas(Val(3), vcat(HANDBACK_NODES, HANDBACK_NODES), length(HANDBACK_NODES))
        b = handback_channel(gas; rows = 2, chunk = 2, field = HANDBACK_ILLUMINATED)
        handback_init!(b, handback_pulse)
        handback_step!(b, 0.0, 0.001)
        pg = b.pg
        @test any(handback_interior(b)) do p
            tags = Set(pg.core.tags[pg.neighbor.indices[k]] for k in pg.neighbor.ranges[p]
                       if pg.core.is_boundary[pg.neighbor.indices[k]])
            tags == Set((3,4))
        end
        for rhs in b.ts.stages.K_E_stages
            mass = sum(pg.core.volumes[p]*sum(sum(rhs[p + (j-1)*pg.meta.N]) for j in 1:3)
                       for p in handback_interior(b))
            @test abs(mass) <= 64eps(Float64)
        end
    end

    @testset "Raw flux in an ineligible slot and stage refresh" begin
        pg, w = s.pg, s.w
        ws = s.scheme.dweights
        ix = findfirst(handback_interior(s)) do p
            count(k -> pg.core.is_boundary[pg.neighbor.indices[k]], pg.neighbor.ranges[p]) >= 2
        end
        p = handback_interior(s)[ix]
        k, other = filter(k -> pg.core.is_boundary[pg.neighbor.indices[k]], collect(pg.neighbor.ranges[p]))[1:2]
        n = pg.core.normals[pg.neighbor.indices[k]]
        ix = w.host.rev_start[p] + k - first(pg.neighbor.ranges[p])
        w.handback.gamma[ix] = 100.0        # poison a coefficient that must be overwritten with zero
        delta = (dot(ws[k],n) + 1) * n
        ws[k] -= delta
        ws[other] += delta
        handback_step!(s, 0.001, 0.001)
        @test iszero(w.handback.gamma[ix])
        audit_handback(s; require_ineligible = true)
    end

    @testset "Failure diagnostics and stage state validation" begin
        ts = s.ts
        @test_throws "partial RHS" HB.compute_explicit_rhs!(ts, s.gas, s.pg, ts.K_E_stages[1], ts.K_X_stages[1],
                                                           ts.K_V_stages[1], ts.V_stages[1], ts.Y_stages[1], 0.0, false)
        @test_throws "active MOOD" GeneralRKTimeStepper(s.gas, s.scheme, MOOD(HB.OnlyMOOD()), RK2_SSP_Tableau(Float64))
        @test_throws "grid movers" handback_channel(s.gas; mover = LagrangianMover())
        @test wall_faces(AlignedRusanovFlux(), s.gas, s.pg).inner isa AlignedRusanovFlux
        @test_throws "requires RusanovFlux or AlignedRusanovFlux" wall_faces(UpwindFlux(), s.gas, s.pg)
        @test_throws "single device" wall_faces(RusanovFlux(),s.gas,s.pg; first_block=2)
        @test_throws "adaptivity" HB.build_adaptivity(Dict(:enabled=>true), Dict(:Grid=>s.pg))
        @test_throws "entire stage RHS" HB._check_handback_rhs(s.w, true, :chunk_predictor)
        @test_throws "shared_wall_tags" handback_channel(s.gas; shared = (3,))
        @test_throws "MLSVolumes" handback_channel(s.gas; volumes = ShepardVolumes())
        @test_throws "streamed MUSCL2" handback_channel(s.gas; streamed = false, project = false)
        top(mode; kwargs...) = HandbackWall(Space(0.04, 0.0), mode; kwargs...)
        @test_throws "has a pairwise-closure wall" handback_channel(s.gas; top = top(:pairwise))
        @test_throws "unknown wall closure mode" handback_channel(s.gas; top = top(:unknown))
        @test_throws "partial accommodation" handback_channel(s.gas; top = top(:mirror_handback; accommodation = 0.5))
        @test_throws "fixed wall temperature" handback_channel(s.gas; top = top(:mirror_handback; temperature = NaN))
        @test_throws "non-tangential constant velocity" handback_channel(s.gas;
            top = HandbackWall(Space(0.0, 0.04), :mirror_handback))
        @test_throws "adaptivity" adapt_particles!(s.pg, ParticleAdaptivity(Float64), 2)
        @test_throws "opposing volume-weighted coefficients" begin
            unprojected = handback_channel(s.gas; project = false, jitter = 0.08, rows = 24)
            HB.prepare_geometry!(unprojected.scheme, unprojected.pg)
        end

        w, pg = s.w, s.pg
        rows = handback_interior(s)
        @testset "Zero capacity, unreceived residual and clipping" begin
            for a in (w.resid, w.r2, w.out)
                fill!(a, SVector(0.0))
            end
            p = first(p for p in rows if w.role[p] == 2)
            w.resid[p] = SVector(eps(Float64)*pg.core.volumes[p])
            @test HB._wall_factors!(w, pg, UInt(2), nothing, true) === nothing
            @test iszero(only(w.mu[p]))
            w.resid[p] = SVector(1.0)
            @test_throws "explicit stage 2" HB._wall_factors!(w, pg, UInt(2), nothing, true)
            @test_throws "no receiving capacity" HB._wall_factors!(w, pg, UInt(2), nothing, true)
            w.out[p] = SVector(0.01)
            @test_throws "would clip" HB._wall_factors!(w, pg, UInt(2), nothing, true)
            # The message names the factor, the interval and the violated bound (hand-back never clips).
            @test_throws r"row \d+: emission factor would clip: μ = [0-9.e+]+ is outside the allowed interval \[-1, 4\.0\], above the upper bound" HB._wall_factors!(w, pg, UInt(2), nothing, true)
            w.resid[p] = SVector(-1.0)
            @test_throws "would clip" HB._wall_factors!(w, pg, UInt(2), nothing, true)
            @test_throws r"μ = -[0-9.e+]+ is outside the allowed interval \[-1, 4\.0\], below the lower bound -1" HB._wall_factors!(w, pg, UInt(2), nothing, true)

            # A layer row without capacity can still send to a layer neighbour.
            w.resid[p] = SVector(0.0)
            q = first(pg.neighbor.indices[k] for k in pg.neighbor.ranges[p] if w.role[pg.neighbor.indices[k]] == 2)
            w.out[p] = SVector(0.25)
            w.resid[q] = SVector(0.1 * 2pg.core.volumes[p] * only(w.out[p]))
            @test HB._wall_factors!(w, pg, UInt(2), nothing, true) === nothing
            @test only(w.mu[p]) ≈ 0.1 atol=2eps(Float64)
            @test iszero(only(w.mu[q]))
        end
    end

    @testset "Exact sizing, restore and stationary distributions" begin
        for T in (Float32, Float64)
            gas = HandbackGas(Val(9), Space{2,T}.(HANDBACK_NODES))
            z = zero(T)
            a = handback_channel(gas; velocity = z, rows = 12)
            handback_init!(a, (x,b,u) -> u)
            pg, ts, sc, w = a.pg, a.ts, a.scheme, a.w
            HB._exact_sizes!(pg, ts, sc)
            e = memory_estimate(pg, ts, sc)
            reservation = reserve!(pg, ts, sc; limit = e.bytes, tolerance = 0)
            @test reservation.bytes == e.bytes
            @test length(w.handback.B) == pg.meta.N
            @test length(w.handback.gamma) == w.host.rev_slots
            @test w.handback.speeds in HB.fixed_arrays(w)
            @test w.mtab in HB.fixed_arrays(w)
            ck = checkpoint_state(pg)
            for i in 1:32
                handback_step!(a, T(i-1)/1000, T(0.001))
                @test maximum(abs(handback_rate(a, k)) for k in ts.K_E_stages) <= 64eps(T)
            end
            state = copy(pg.rhos[1:pg.meta.N])
            @test maximum(norm(state[p] - ck.rhos[p], Inf) for p in handback_interior(a)) <= 32eps(T)
            restore_checkpoint!(pg, ck)
            fill!(w.handback.B, T(NaN))
            handback_step!(a, z, T(0.001))
            @test w.host.handback_setup.version[] == pg.meta.geometry_version
            @test all(isfinite(w.handback.B[j]) for j in 1:pg.meta.N if pg.core.is_boundary[j])
        end
    end

    @testset "Matching tangential equilibrium" begin
        for jitter in (0.0, 0.04)
            speed = 0.04
            flat = handback_channel(s.gas; velocity = speed, lower_velocity = speed, jitter)
            handback_init!(flat, (x,b,u) -> u; velocity = Space(speed, 0.0))
            handback_step!(flat, 0.0, 1e-3)
            rhs = flat.ts.K_E_stages[1]
            peak = maximum(p -> maximum(abs, rhs[p]), handback_interior(flat))
            @test abs(handback_rate(flat, rhs)) <= 64eps(Float64)
            if iszero(jitter)
                @test peak < 2e-14
            end
            get(ENV, "T189_AUDIT", "") == "true" && println((; matching_jitter = jitter, max_rhs = peak))
        end
    end

    @testset "Fixed curved walls with a rotating emission field" begin
        c = (0.0,0.0)
        inner = Tagged(Ball(c,1.0),1)
        outer = Tagged(Ball(c,1.5),2)
        rotation = RigidWallRotation(c,0.04)
        walls = Dict{Int,AbstractBoundaryCondition}(
            1 => MirrorBC(HandbackWall(Space(0.0,0.0),:mirror_handback; field=rotation)),
            2 => MirrorBC(HandbackWall(Space(0.0,0.0),:mirror_handback)))
        geom = GeometricDomain(outer-inner; mins=(-1.5,-1.5), maxs=(1.5,1.5), bc_map=walls)
        pg = ParticleGrid(geom,(0.1,0.1),ExponentialWeightFunction(1.0,0.25),9; volume_estimator=MLSVolumes(2))
        w = wall_faces(RusanovFlux(),s.gas,pg)
        scheme = MUSCL(Float64,2,9,2,NoLimiter(),w; streamed=true,conservative_plain_weights=true)
        ts = GeneralRKTimeStepper(s.gas,scheme,MOOD(),RK2_SSP_Tableau(Float64))
        curved = (; gas = s.gas, pg, w, scheme, ts, bs = nothing)
        handback_init!(curved, (x,b,u) -> (1+0.005cos(2x[1]))*u)
        m0 = handback_rate(curved, pg.rhos)
        for i in 1:8
            handback_step!(curved,(i-1)*0.0005,0.0005)
            @test maximum(abs(handback_rate(curved, rhs)) for rhs in ts.K_E_stages) <= 64eps(Float64)*m0
        end
        ghosts = [j for j in 1:pg.meta.N if pg.core.is_boundary[j] && pg.core.tags[j] == 1]
        @test length(ghosts) >= 8
        field_error = maximum(ghosts) do j
            n = pg.core.normals[j]
            foot = pg.core.positions[j] - pg.core.wall_distances[j]*n
            max(abs(dot(n,w.static_field.params[j].velocity)), norm(w.static_field.params[j].velocity - rotation(foot)))
        end
        half_error = maximum(ghosts) do j
            n = pg.core.normals[j]
            emission = handback_eqpop(s.gas,1,w.static_field.params[j])
            B = sum(min(dot(n,v),0)*e for (v,e) in zip(s.gas.nodes,emission))
            abs(w.handback.B[j]-B)
        end
        @test field_error <= 4eps(Float64)
        @test half_error <= 4eps(Float64)
        @test abs(handback_rate(curved,pg.rhos)/m0-1) < 5e-13

        @testset "Block stages with rotation after checkpoint restore" begin
            gas = HandbackGas(Val(3), HANDBACK_NODES)
            block_grid = ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 3;
                                      volume_estimator = MLSVolumes(2))
            faces = wall_faces(RusanovFlux(), gas, block_grid)
            muscl = MUSCL(Float64, 2, 3, 2, NoLimiter(), faces;
                          streamed = true, conservative_plain_weights = true)
            stepper = BlockTimeStepper(gas, muscl, MOOD(), (), RK2_SSP_Tableau(Float64); blocks_per_launch = 2)
            bs = BlockState(gas, block_grid)
            sim = (; gas, pg = block_grid, w = faces, scheme = muscl, ts = stepper, bs)
            handback_init!(sim, (x, b, u) -> (1 + 0.005cos(2x[1])) * u)
            ck = checkpoint_state(block_grid, bs)
            mass = handback_rate(sim, bs.data)
            dt = 0.0005
            handback_step!(sim, 0.0, dt)

            restore_checkpoint!(block_grid, bs, ck)
            fill!(faces.static_field.params, handback_face(gas, Space(0.0, 0.0), 1.0))
            fill!(faces.handback.B, NaN)
            fill!(faces.handback.gamma, NaN)
            for i in 1:4
                handback_step!(sim, (i - 1) * dt, dt)
                for rhs in stepper.stages.K_E_stages
                    @test abs(handback_rate(sim, rhs)) <= 64eps(Float64) * mass
                end
            end
            for j in 1:block_grid.meta.N
                block_grid.core.is_boundary[j] && block_grid.core.tags[j] == 1 || continue
                n = block_grid.core.normals[j]
                foot = block_grid.core.positions[j] - block_grid.core.wall_distances[j] * n
                slide = rotation(foot)
                face = handback_face(gas, slide - dot(slide, n) * n, 1.0)
                expected_B = sum(sum(min(dot(n, gas.nodes[(b - 1) * 3 + k]), 0.0) * e
                                     for (k, e) in enumerate(handback_eqpop(gas, b, face)))
                                 for b in 1:num_blocks(gas))
                @test faces.static_field.params[j].velocity ≈ face.velocity atol=4eps(Float64)
                @test faces.handback.B[j] ≈ expected_B atol=4eps(Float64)
            end
            @test abs(handback_rate(sim, bs.data) - mass) <= 64eps(Float64) * mass
        end

        moving = GeometricDomain(outer-Moving(inner,translating((1e-3,0.0)));
                                 mins=(-1.5,-1.5), maxs=(1.5,1.5), bc_map=walls)
        moving_pg = ParticleGrid(pg.meta,moving,pg.domain,pg.core,pg.shared,pg.neighbor,pg.reorder,pg.bins,pg.mover,pg.rhos)
        @test_throws "moving and free boundary geometry" wall_faces(RusanovFlux(),s.gas,moving_pg)
    end

    @testset "Physical normal split on rotated discrete velocities" begin
        n = Space(0.0, 1.0)
        t = Space(1.0, 0.0)
        c = Space(0.4, 1.3)
        R = @SMatrix [1.0 -1.0; 1.0 1.0]
        rot = R / sqrt(2)
        face = handback_face(s.gas, 0.04t, 1.0)
        E = handback_eqpop(s.gas, 1, face)
        vn = HB._normal_speeds(s.gas, n)
        rotated = HandbackGas(Val(9), map(v -> rot*v, HANDBACK_NODES))
        vn_rot = HB._normal_speeds(rotated, rot*n)
        @test vn_rot ≈ vn atol=6e-16
        shear(v, gas, n, t, c) = dot(c,n) * sum(min.(v, 0) .* E .* map(x -> dot(t,x), gas.nodes))
        @test shear(vn, s.gas, n, t, c) ≈ shear(vn_rot, rotated, rot*n, rot*t, rot*c) atol=1e-16
        @test abs(shear(vn, s.gas, n, t, c)) > 0.005

        function slot(gas, n, t, c)
            # One oblique stencil slot with a tangential coefficient and a varying
            # field's emission at the selected ghost. Its displacement differs from n.
            w = s.w
            w.handback.speeds[1] = SVector(HB.transport_speeds(gas,1),HB.transport_speeds(gas,2))
            field = w.static_field
            field.params[1] = handback_face(gas, -0.07t, 1.0)
            field.params[2] = handback_face(gas, 0.04t, 1.0)
            core = (; is_boundary = [false, true], tags = [0,4], normals = [zero(n),n])
            neighbor = (; ranges = [1:1, 2:1], indices = [2], distances = [n + 0.8t])
            pg = (; core, neighbor, meta = (; N = 2))
            band = HB._BandFaces(w, [1,0], 1)
            flags = zeros(Int, 2)
            HB._handback_emission_body!(2, w, pg, w.handback.B, flags, gas, nothing, Val(false), fill(zero(n),4), Int[])
            @test iszero(flags[2])
            Ui = State{9,Float64}(0.08,0.10,0.12,0.13,0.12,0.05,0.12,0.16,0.12)
            out = HB._handback_capacity_slots!(HB.CachedWeights(), 1, 1:1, band, (; dweights = [c]),
                                               gas, nothing, pg, [Ui, Ui], 1, Val(false))
            @test out > 0.1
            w.mu[1] = SVector(0.23)
            rhs = [zero(Ui)]
            HB._handback_emit_body!(1, gas, rhs, band, pg)
            v = [dot(x,n) for x in gas.nodes]
            emitted = handback_eqpop(gas, 1, field.params[2])
            A = sum(max.(v,0) .* Ui)
            B = sum(min.(v,0) .* emitted)
            @test w.handback.B[2] ≈ B atol=1e-15
            @test w.handback.gamma[1] ≈ -dot(c,n)*A/B atol=1e-15
            @test only(rhs) ≈ 2*0.23*dot(c,n)*A/B .* min.(v,0) .* emitted atol=1e-15
            @test all(iszero(only(rhs)[k]) for k in eachindex(v) if abs(v[k]) < 1e-15 || v[k] > 0)
            return sum(only(rhs) .* [dot(x,t) for x in gas.nodes])
        end
        a = slot(s.gas, n, t, c)
        b = slot(rotated, rot*n, rot*t, rot*c)
        @test abs(a) > 1e-3
        @test a ≈ b atol=1e-15

        fixed_shear = Float64[]
        for Nv in (24, 96)
            dv = 10 / Nv
            abscissae = [-5 + (j-0.5)*dv for j in 1:Nv]
            nodes = [Space(vx,vy) for vy in abscissae for vx in abscissae]
            gas = HandbackGas(Val(16), nodes)
            nr, tr = rot*n, rot*t
            emission = handback_face(gas, 0.04tr, 1.0)
            normal_flux, tangential_flux = 0.0, 0.0
            for b in 1:num_blocks(gas)
                e = BlockOf(gas,b)
                vn = HB._normal_speeds(e,nr)
                vt = HB._normal_speeds(e,tr)
                population = min.(vn,0) .* HB.wall_emission(emission,e,nothing)
                normal_flux += sum(population)
                tangential_flux += sum(vt .* population)
            end
            reference = [exp(-sum(abs2,v - 0.04tr)/2) for v in nodes]
            reference ./= sum(reference)
            incoming = [min(dot(nr,v),0) for v in nodes]
            # Blockwise and vector reductions sum up to 9,216 populations in different orders.
            @test normal_flux ≈ sum(incoming .* reference) atol=32eps(Float64)
            @test tangential_flux ≈ sum(incoming .* reference .* map(v -> dot(tr,v),nodes)) atol=32eps(Float64)
            push!(fixed_shear, -tangential_flux)
        end
        continuum = 0.04/sqrt(2π)
        @test abs(last(fixed_shear) - continuum) < abs(first(fixed_shear) - continuum)
        get(ENV, "T189_AUDIT", "") == "true" && println((; fixed_node_rotated_shear = fixed_shear, continuum))
    end
end

@testset "The wall mass trace refuses hand-back walls" begin
    s = handback_channel(HandbackGas(Val(9), HANDBACK_NODES))
    @test_throws "pairwise closure only" wall_mass_trace!(identity, s.w)
end

include("mirror_handback_regressions.jl")
include("mirror_handback_open.jl")
include("mirror_handback_tolerance.jl")
