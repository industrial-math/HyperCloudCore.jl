# Wall faces (`WallFaces`): the pairs of an interior particle with the ghosts of a wall closed by themselves, and the
# closure for the pair defects next to the wall. The test physics: the discrete transport of the block tests with a wall
# that emits a uniform distribution. Its numerical flux is the generic Rusanov flux with the largest speed a of all
# velocities, F* = ½ (v + a) f_L + ½ (v − a) f_R per component: linear in the states, so the faces close the pairs with
# it (the half fluxes of a state are Σ_k ½ (v_k ± a) f_k).

@isdefined(block_pg_1d) || include("block_helpers.jl")      # (the transport, `advance!`, `block_vs_full` of the block tests)

struct ForeignBackend <: HyperCloudCore.KA.Backend end

struct EmitWall{F}
    closing::Bool
    locally::Bool                # the emission made per particle (as for a wall whose face depends on the gas)
    field::F
end
EmitWall(closing::Bool, locally::Bool = false) = EmitWall(closing, locally, nothing)
HyperCloudCore.wall_velocity_field(w::EmitWall) = w.field
HyperCloudCore.wall_face_local(w::EmitWall) = w.locally
# (the ghost fill: the even reflection, block by block in the block pipeline too)
@inline (::EmitWall)(eq::Union{DiscreteTransport, BlockOf}, U::State, wall) = U
HyperCloudCore.closes_wall_pairs(w::EmitWall) = w.closing

struct EmitFace end
HyperCloudCore.wall_species(::DiscreteTransport) = 1
HyperCloudCore.wall_face(::EmitWall, eq::DiscreteTransport) = EmitFace()
# The emission: unit mass, uniform over all velocities (the block `b` holds its share)
_emit_L(::DiscreteTransport{D, W, T, NB, L}) where {D, W, T, NB, L} = L
@inline HyperCloudCore.wall_emission(::EmitFace, eq::DiscreteTransport{D, W, T}, loc) where {D, W, T} = State{W, T}(ntuple(_ -> one(T) / _emit_L(eq), Val(W)))
@inline HyperCloudCore.wall_emission(::EmitFace, w::BlockOf{D, W, T, <:DiscreteTransport}, loc) where {D, W, T} =
    State{W, T}(ntuple(_ -> one(T) / _emit_L(w.eq), Val(W)))
# A manufactured unit-mass equilibrium on symmetric velocities, with linear
# momentum in w. The zero state models unrealizability on this velocity grid.
@inline HyperCloudCore.wall_local_face(::EmitFace, eq::DiscreteTransport, w::Space) = w
@inline function _sliding_emission(eq::DiscreteTransport{D, W, T, NB, L}, off, w) where {D, W, T, NB, L}
    maximum(abs, w) < T(0.65) || return zero(State{W, T})
    return State{W, T}(ntuple(@inline(k -> (one(T) + dot(w, @inbounds(eq.speeds[off + k]))) / L), Val(W)))
end
@inline HyperCloudCore.wall_emission(::EmitFace, eq::DiscreteTransport, w::Space) = _sliding_emission(eq, 0, w)
@inline HyperCloudCore.wall_emission(::EmitFace, e::BlockOf{D, W, T, <:DiscreteTransport}, w::Space) where {D, W, T} =
    _sliding_emission(e.eq, (e.b - 1) * W, w)
@inline HyperCloudCore.wall_mass(::DiscreteTransport{D, W, T, 1}, U::State{W, T}) where {D, W, T} = SVector{1, T}(sum(U))
@inline HyperCloudCore.wall_mass(::BlockOf{D, W, T, <:DiscreteTransport}, U::State{W, T}) where {D, W, T} = sum(U)
# A wall that moves: the same emission (it does not move with the wall); the pairs are closed in the frame of the wall,
# with the Rusanov flux of `ALEFrame(eq, w)`. The emission needs nothing of the particle: the local face is the wall's
# velocity.
@inline HyperCloudCore.wall_local_face(::EmitFace, eq::DiscreteTransport{D, W, T}, Ui::State{W, T}, w) where {D, W, T} = (; geometry_velocity = w)
@inline HyperCloudCore.wall_local_face(::EmitFace, eq::DiscreteTransport{D, W, T}, Y, N::Int, nb::Int, p::Int, w) where {D, W, T} = (; geometry_velocity = w)
# (the same wall on Burgers' equation, whose flux is not linear: refused)
HyperCloudCore.wall_face(::EmitWall, ::Burgers) = EmitFace()
HyperCloudCore.wall_species(::Burgers) = 1
HyperCloudCore.wall_emission(::EmitFace, ::Burgers{T}, loc) where {T} = State{1, T}(one(T))
HyperCloudCore.wall_mass(::Burgers{T}, U::State{1, T}) where {T} = SVector{1, T}(U[1])

struct WallTraceMassSource <: AbstractExplicitBlockSource end
HyperCloudCore.reduction_type(::WallTraceMassSource) = Float64
HyperCloudCore.finalize_reduction(::WallTraceMassSource, m, dt_coeff, p, pg, t) = 0.0
HyperCloudCore.block_source(::WallTraceMassSource, U, b, m, p, pg, t) = zero(U) .+ 0.001

HyperCloudCore.build_scheme(::Val{:WallTestScheme}, conf::Dict, context::Dict) =
    CentralDivergence(Float64, 2, 8, 1)

@testset "Wall faces" begin
    sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq_f = DiscreteTransport(Val(8), sym)
    eq_b = DiscreteTransport(Val(2), sym)
    ic(x, k) = 1 + 0.5 * exp(-30 * (x - 0.5)^2) * (1 + 0.1k)                  # a pulse next to the right wall
    bc(closing) = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(EmitWall(closing)), 2 => MirrorBC(EmitWall(closing)))
    N = 60
    dx = 2 / N
    dt = 0.3 * dx / 2.0
    # (volumes that are a quadrature up to the wall: the content they measure is what the closure conserves)
    grid(W, closing; volumes = MLSVolumes(2)) = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bc(closing)), (dx,),
                                                             ExponentialWeightFunction(1.0, 2.5dx), W; volume_estimator = volumes)
    function full_grid(closing; kw...)
        pg = grid(8, closing; kw...)
        for i in 1:pg.meta.N
            pg.rhos[i] = State{8, Float64}(ntuple(k -> ic(pg.core.positions[i][1], k), 8))
        end
        return pg
    end
    content(pg) = sum(pg.core.volumes[i] * sum(pg.rhos[i]) for i in 1:pg.meta.N if !pg.core.is_boundary[i])
    content(pg, bs) = sum(pg.core.volumes[i] * sum(block_view(bs, b)[i]) for b in 1:bs.nb, i in 1:pg.meta.N if !pg.core.is_boundary[i])
    scheme(M, flux) = MUSCL(Float64, 1, M, 2, MinmodLimiter(:hard), flux)

    @testset "The flux of a grid: wrapped only where a condition closes its pairs" begin
        pg = full_grid(false)
        @test wall_faces(RusanovFlux(), eq_f, pg) === RusanovFlux()
        @test !closes_wall_pairs(MirrorBC()) && !closes_wall_pairs(OutflowBC()) && closes_wall_pairs(MirrorBC(EmitWall(true)))
        pg = full_grid(true)
        w = wall_faces(AlignedRusanovFlux(), eq_f, pg)
        @test w isa WallFaces && w.inner === AlignedRusanovFlux()
        @test HyperCloudCore._aligned_dissipation(w) && HyperCloudCore._per_slot_weights(w) && !HyperCloudCore._per_slot_weights(RusanovFlux())
        @test Array(w.closing) == [true, true] && w.faces[1] isa EmitFace
        @test_throws ArgumentError wall_faces(w, eq_f, pg)
        # the wrapped flux is the flux
        fL = Flux{1, 8, Float64}((State{8, Float64}(ntuple(k -> 1.0 + 0.1k, 8)),)); fR = Flux{1, 8, Float64}((State{8, Float64}(ntuple(k -> 2.0 - 0.1k, 8)),))
        FL = flux(eq_f, fL[1]); FR = flux(eq_f, fR[1])
        @test w(fL, fR, FL, FR, eq_f) == AlignedRusanovFlux()(fL, fR, FL, FR, eq_f)
        # Upwind keeps the wrapped flux. The stepper refuses it because Upwind has no closure pass.
        ctx = Dict{Symbol, Any}(:T => Float64, :D => 1, :M => 8, :Flux => w)
        conf = Dict{Symbol, Any}(:name => :Upwind, :order => 1, :upwind_alg_nd => :Classic)
        upwind = @test_logs build_scheme(conf, ctx)
        @test upwind isa UpwindDivergence && upwind.flux === w
        message = "wall faces (`wall_faces`, conservative walls) need a MUSCL scheme: the closure runs in its flux pass; got UpwindDivergence"
        @test_throws ArgumentError(message) GeneralRKTimeStepper(eq_f, upwind, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        # MUSCL with a plain flux warns on a grid whose conditions close their pairs.
        plain = scheme(8, RusanovFlux())
        @test_logs (:warn, r"no wall faces") match_mode = :any prepare_geometry!(plain, full_grid(true))
        # the closure of a pair from the run's flux: the ghost side returns what the particle sends, a weight against the
        # sorting direction sends nothing (no exchange); the half fluxes of the emission per tag
        Ui = State{8, Float64}(ntuple(k -> 1.0 + 0.1k, 8))
        E  = HyperCloudCore.wall_emission(EmitFace(), eq_f, nothing)
        @test Array(w.ehalf)[1] == HyperCloudCore._halves(AlignedRusanovFlux(), eq_f, eq_f, E, Val(1)) && Array(w.ehalf)[1][1] > 0 > Array(w.ehalf)[1][2]
        for (c, dir) in ((SVector(0.7), SVector(1.0)), (SVector(-0.4), SVector(-1.0)))
            g, λ, a = HyperCloudCore._wall_pair_ghost(RusanovFlux(), eq_f, EmitFace(), Ui, c, dir)
            fL, fR = dir[1] > 0 ? (Ui, g) : (g, Ui)
            F = RusanovFlux()(Flux{1, 8, Float64}((fL,)), Flux{1, 8, Float64}((fR,)), flux(eq_f, fL), flux(eq_f, fR), eq_f)
            @test abs(c[1] * sum(F[1])) < 1e-14 && g ≈ λ[1] * E && a[1] > 0
        end
        g, λ, a = HyperCloudCore._wall_pair_ghost(RusanovFlux(), eq_f, EmitFace(), Ui, SVector(-0.7), SVector(1.0))
        @test g == Ui && iszero(λ) && iszero(a)
        # a flux that is not linear in the states is refused (Burgers' Rusanov flux: its wave speed is that of the state)
        bpg = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(EmitWall(true)))),
                           (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1)
        @test_throws ArgumentError wall_faces(RusanovFlux(), Burgers(), bpg)
        # the pipeline: the block forms for an equation of several blocks; faces built for the block pipeline in a standard
        # stepper are refused at the first pass
        @test wall_faces(RusanovFlux(), eq_b, grid(2, true)).host.blocks && !w.host.blocks
        wb = wall_faces(RusanovFlux(), eq_f, pg; blocks = true)
        @test wb.host.blocks && Array(wb.ehalf) == Array(w.ehalf)
        @test_throws ArgumentError GeneralRKTimeStepper(eq_f, scheme(8, wb), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))(eq_f, pg, 0.0, dt)
    end

    @testset "Schemes that ignore a wall-face flux warn once" begin
        conf = Dict{Symbol, Any}(:order => 2)
        schemes = (:Central, :WENO)
        context = Dict{Symbol, Any}(:T => Float64, :D => 1, :M => 1, :Flux => RusanovFlux(), :Grid => grid(1, false))
        @test_logs for name in schemes
            build_scheme(Val(name), conf, context)
        end
        context[:Grid] = grid(1, true)
        @test_logs (:warn, r"Central scheme uses ordinary ghost walls") (:warn, r"WENO scheme uses ordinary ghost walls") begin
            for _ in 1:2, name in schemes
                build_scheme(Val(name), conf, context)
            end
        end
        flux = wall_faces(RusanovFlux(), eq_f, full_grid(true))
        delete!(context, :Grid)
        context[:Flux] = flux
        @test_logs (:warn, r"Central scheme uses ordinary ghost walls") (:warn, r"WENO scheme uses ordinary ghost walls") begin
            for name in schemes
                build_scheme(Val(name), conf, context)
            end
        end
    end

    @testset "A wall pair opens when its density overflows" begin
        for T in (Float32, Float64)
            z, u = zero(T), one(T)
            tiny = nextfloat(z)
            axis = SVector(u)
            open_pair = (z, u, z)
            @test HyperCloudCore._face_closure_q((u, z), (z, -tiny), axis, axis, 1) === open_pair
            @test HyperCloudCore._face_closure_q((T(Inf), z), (z, -T(Inf)), axis, axis, 1) === open_pair
            @test HyperCloudCore._face_closure_q((T(3), z), (z, -T(2)), axis, axis, 1) === (T(1.5), z, T(3))
            @test HyperCloudCore._face_closure_q((tiny, z), (z, -T(2)), axis, axis, 1) === (z, z, tiny)
        end
    end

    @testset "The content of a closed tube: to round-off with the faces and the closure, standard pipeline" begin
        # the mirrored ghosts alone: the walls leak
        pg0 = full_grid(false)
        ts0 = GeneralRKTimeStepper(eq_f, scheme(8, wall_faces(RusanovFlux(), eq_f, pg0)), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        m0 = content(pg0)
        advance!((t, d) -> ts0(eq_f, pg0, t, d), 1.0, dt)
        leak = content(pg0) / m0 - 1
        @test abs(leak) > 1e-4
        # the faces: every pair with a ghost returns what the particle sends, the pair defects go back through the emission
        pg = full_grid(true)
        w = wall_faces(RusanovFlux(), eq_f, pg)
        ts = GeneralRKTimeStepper(eq_f, scheme(8, w), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        m = content(pg)
        advance!((t, d) -> ts(eq_f, pg, t, d), 1.0, dt)
        @test abs(content(pg) / m - 1) < 1e-12
        @test all(i -> all(isfinite, pg.rhos[i]) && minimum(pg.rhos[i]) > 0, 1:pg.meta.N)
        # the roles: the particles with a ghost in the stencil, and those next to them
        role = Array(w.role)[1:pg.meta.N]
        isb = pg.core.is_boundary
        has_ghost(i) = any(k -> isb[pg.neighbor.indices[k]], pg.neighbor.ranges[i])
        @test all(i -> (role[i] == 0x02) == (!isb[i] && has_ghost(i)), 1:pg.meta.N)
        @test count(==(0x01), role) > 0 && all(i -> role[i] != 0x01 || any(k -> role[pg.neighbor.indices[k]] == 0x02, pg.neighbor.ranges[i]), 1:pg.meta.N)
        @test w.host.passes > 0
        # the flux pass runs in two launches (the particles away from the walls with the plain flux, those next to them, band
        # and layer, with the residual only and without the wall pairs): every particle in exactly one, the ghosts in the
        # first; the wall pairs of the layer in a pass of their own
        lists = HyperCloudCore._wall_split_lists!(w, pg)
        seen = vcat((Array(parent(l[1]))[1:l[2]] for l in (lists.plain, lists.near))...)
        @test sort(seen) == collect(1:pg.meta.N)
        layer = Array(parent(lists.layer[1]))[1:lists.layer[2]]
        @test all(i -> role[i] == 0x00, Array(parent(lists.plain[1]))[1:lists.plain[2]]) &&
              all(i -> role[i] != 0x00, Array(parent(lists.near[1]))[1:lists.near[2]]) && lists.layer[2] == count(==(0x02), role) &&
              all(i -> role[i] == 0x02, layer)
        @test Array(parent(lists.plain_interior[1]))[1:lists.plain_interior[2]] == [i for i in 1:pg.meta.N if role[i] == 0x00 && !isb[i]]
        # the factors are small corrections
        μ = maximum(abs(x[1]) for x in Array(w.host.applied[1])[1:pg.meta.N])
        @test 0 < μ < 0.5
        # A divergence fit of degree 3 (MUSCL3, MUSCL4): the far ghost of a stencil has a weight against its offset, so its
        # pair cannot be closed and what it carries goes to the residual; the outermost layer particle sees no other ghost
        # and sends nothing, and the band particles behind it hand their residuals on through it in equal parts. (The
        # review of 0.9.16 measured 9e-4 and 1.4e-3 lost here; with the unclosed pairs in the residual 1e-4 was left.)
        for (order, Rf) in ((3, 3.5), (4, 3.5), (4, 2.5))
            pg3 = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bc(true)), (dx,), ExponentialWeightFunction(1.0, Rf * dx), 8;
                               volume_estimator = MLSVolumes(2))
            for i in 1:pg3.meta.N
                pg3.rhos[i] = State{8, Float64}(ntuple(k -> ic(pg3.core.positions[i][1], k), 8))
            end
            w3 = wall_faces(RusanovFlux(), eq_f, pg3)
            ts3 = GeneralRKTimeStepper(eq_f, MUSCL(Float64, 1, 8, order, MinmodLimiter(:hard), w3), MOOD(NoMOOD()),
                                       RK3_SSP_Tableau(Float64))
            failed_pairs = Ref(0)
            if (order, Rf) == (3, 3.5)
                wall_mass_trace!(r -> (failed_pairs[] = max(failed_pairs[], sum(only, r.pairs.failed_by_patch))), w3)
            end
            m3 = content(pg3)
            advance!((t, d) -> ts3(eq_f, pg3, t, d), 1.0, dt)
            @test abs(content(pg3) / m3 - 1) < 1e-12
            if (order, Rf) == (3, 3.5)
                @test failed_pairs[] > 0
            end
        end
        # Shepard volumes: their content is conserved as well (it is not the mass: a particle on the wall gets a whole cell)
        pgs = full_grid(true; volumes = ShepardVolumes())
        tss = GeneralRKTimeStepper(eq_f, scheme(8, wall_faces(RusanovFlux(), eq_f, pgs)), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        ms = content(pgs)
        advance!((t, d) -> tss(eq_f, pgs, t, d), 1.0, dt)
        @test abs(content(pgs) / ms - 1) < 1e-12
    end

    @testset "The block pipeline gives the standard run; MOOD's partial passes keep the content" begin
        function both(mood_f, mood_b; tend = 1.0)
            pg_f = full_grid(true)
            ts_f = GeneralRKTimeStepper(eq_f, scheme(8, wall_faces(RusanovFlux(), eq_f, pg_f)), mood_f, (), RK3_SSP_Tableau(Float64))
            pg_b = grid(2, true)
            bs = BlockState(eq_b, pg_b)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg_b)
            wb = wall_faces(RusanovFlux(), eq_b, pg_b)
            ts_b = BlockTimeStepper(eq_b, scheme(2, wb), mood_b, (), RK3_SSP_Tableau(Float64))
            mf, mb = content(pg_f), content(pg_b, bs)
            trace = Dict{UInt, Any}()
            wall_mass_trace!(r -> (trace[r.stage] = r), wb; patch_moments = true)
            retries = inherited_retries = 0
            mass_error = patch_error = emission_error = plain_error = 0.0
            advance!(tend, dt) do t, d
                empty!(trace)
                before = content(pg_b, bs)
                ts_f(eq_f, pg_f, t, d)
                ts_b(eq_b, pg_b, bs, t, d)
                after = content(pg_b, bs)
                retries += count(r -> !r.full, values(trace))
                measured = sum(i -> ts_b.stages.tableau.b_t[i] * only(trace[i].total), keys(trace))
                mass_error = max(mass_error, abs(after - before - d * measured))
                patch_error = max(patch_error, maximum(r -> abs(sum(first, r.patches.emission) - only(r.applied)), values(trace)))
                for r in values(trace)
                    if !r.full && abs(only(r.applied - r.increment)) > 1e-8
                        inherited_retries += 1
                        emission = sum(first, r.patches.emission)
                        emission_error = max(emission_error, abs(only(r.emission) - emission))
                        plain_error = max(plain_error, abs(only(r.plain) - (only(r.total - r.band) - emission)))
                    end
                end
            end
            @test mass_error < 2e-13
            @test patch_error < 2e-13
            @test (mood_b.criterion isa NoMOOD) == iszero(retries)
            @test (mood_b.criterion isa NoMOOD) == iszero(inherited_retries)
            @test emission_error < 2e-13
            @test plain_error < 2e-13
            return block_vs_full(bs, view(pg_f.rhos, 1:pg_f.meta.N)), content(pg_f) / mf - 1, content(pg_b, bs) / mb - 1, ts_f, ts_b
        end
        dev, cf, cb, _, _ = both(MOOD(NoMOOD()), MOOD(NoMOOD()))
        @test dev < 1e-12 && abs(cf) < 1e-12 && abs(cb) < 1e-12
        # MOOD lowers orders next to the pulse and the walls: the fluxes of the dirty particles are recomputed, the
        # factors of the others corrected by the difference
        dev, cf, cb, ts_f, ts_b = both(MOOD(EPD1(), MOODu1(1e-3)), MOOD(EPD1(), MOODu1(1e-3)))
        @test any(mood_flags(ts_f)) && mood_flags(ts_b) == mood_flags(ts_f)
        @test dev < 1e-12 && abs(cf) < 1e-12 && abs(cb) < 1e-12
    end

    @testset "Conservative faces share halves and band correction across block parts" begin
        tb = RK3_SSP_Tableau(Float64)
        function part(blocks, mood; first_block = first(blocks), pg = grid(2, true))
            walls = wall_faces(RusanovFlux(), eq_b, pg; first_block)
            ts = BlockTimeStepper(eq_b, scheme(2, walls), mood, (), tb; blocks)
            bs = BlockState(eq_b, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
            return BlockPart(pg, ts, bs)
        end
        core = HyperCloudCore
        plain = MOOD(NoMOOD())
        @test_throws "first_block = 2" BlockDevices(eq_b, [part(1:1, plain), part(2:4, plain; first_block = 1)])
        # (the opt-in mass trace needs the whole state on one device: a split run refuses it at its first flux pass)
        traced = BlockDevices(eq_b, [part(1:2, plain), part(3:4, plain)])
        wall_mass_trace!(identity, core._part_wall_faces(first(traced.parts)))
        @test_throws "single-device block state" traced(0.0, dt)
        @testset "Mismatched closing tags" begin
            pg = grid(2, true)
            pg.geometry.bc_map[1] = MirrorBC(EmitWall(false))
            first_part = part(1:2, plain)
            parts = [first_part, part(3:4, plain; pg)]
            Devices = typeof(BlockDevices(eq_b, [first_part, part(3:4, plain)]))
            @test_throws "same conservative closing tags" BlockDevices(eq_b, parts)
            @test_throws "same conservative closing tags" Devices(eq_b, parts)
            @test_throws MethodError BlockDevices(eq_b, parts, Dict(), Dict())
            @test_throws MethodError Devices(eq_b, parts, Dict(), Dict())
        end
        @testset "Mismatched compact face lists" begin
            function prepared_split()
                devs = BlockDevices(eq_b, [part(1:2, plain), part(3:4, plain)])
                for pt in devs.parts
                    prepare_geometry!(pt.ts.stages.divergence_interpolator, pt.pg)
                    w = core._part_wall_faces(pt)
                    fill!(w.half, zero(eltype(w.half)))
                end
                return devs
            end
            function change_roles!(pt, change)
                w = core._part_wall_faces(pt)
                change(view(w.role, 1:pt.pg.meta.N))
                w.host.layer = nothing
                w.host.split = nothing
            end
            reduce_halves!(devs) = core._reduce_face_list!(devs, devs.parts, :half, :layer,
                                                          eltype(core._part_wall_faces(first(devs.parts)).half))

            unequal = prepared_split()
            change_roles!(first(unequal.parts), role -> role[findfirst(==(0x02), role)] = 0x01)
            @test_throws "same ordered conservative wall layer indices" reduce_halves!(unequal)

            rebuilt = prepared_split()
            @test all(iszero, reduce_halves!(rebuilt))
            # Keep both counts and all layer indices intact. One band entry moves to a plain interior particle.
            change_roles!(last(rebuilt.parts), role -> begin
                band = findfirst(==(0x01), role)
                interior = first(filter(p -> role[p] == 0x00, interior_indices(last(rebuilt.parts).pg)))
                role[band], role[interior] = role[interior], role[band]
            end)
            @test_throws "same ordered conservative wall band indices" reduce_halves!(rebuilt)
        end
        for md in (plain, MOOD(EPD1(), MOODu1(1e-3)))
            whole = part(1:4, md)
            expected = BlockDevices(eq_b, [whole])
            split = BlockDevices(eq_b, [part(1:1, md), part(2:3, md), part(4:4, md)])
            p1, p2 = split.parts
            w, w1, w2 = core._part_wall_faces(whole), core._part_wall_faces(p1), core._part_wall_faces(p2)
            init = content(whole.pg, whole.bs)
            max_error = 0.0
            partial_pass = false
            for step in 1:ceil(Int, 1 / dt)
                t = (step - 1) * dt
                expected(t, dt)
                split(t, dt)
                deviation = maximum(u -> maximum(abs, u), host_state(split) - host_state(expected))
                max_error = max(max_error, deviation)
                partial_pass = w1.host.passes > step * size(tb.a, 1)
                step >= 5 && (md === plain || partial_pass) && break
            end
            @test max_error < 1e-12
            @test abs(sum(content(pt.pg, pt.bs) for pt in split.parts) / init - 1) < 1e-12
            @test w1.host.passes == w.host.passes && w2.host.passes == 0
            md === plain || @test partial_pass
            layer = findall(==(0x02), view(w.role, 1:whole.pg.meta.N))
            halves_match = all(p -> w1.half[p] ≈ w.half[p] && w1.half[p] == w2.half[p], layer)
            correction_matches = all(p -> isapprox(w1.mu[p], w.mu[p]; atol = 1e-13) && w1.mu[p] == w2.mu[p], layer)
            @test halves_match
            @test correction_matches
            @test any(p -> !iszero(w1.mu[p]), layer)
        end
    end

    @testset "A split order drop exchanges newly dirty wall particles" begin
        core = HyperCloudCore
        # Same order drop as bugs_walls.jl, partitioned unevenly across the velocity blocks.
        function drop_part(blocks)
            pg = block_pg_1d(60, 2; bc = bc(true), range = 3.5, jitter = 0.05)
            w = wall_faces(RusanovFlux(), eq_b, pg; first_block = first(blocks))
            g = MUSCL(Float64, 1, 2, 3, NoLimiter(), w)
            ts = BlockTimeStepper(eq_b, g, MOOD(MOODPAD()), (), RK1_Euler_Tableau(Float64); blocks)
            bs = BlockState(eq_b, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1] - 0.2, 2b - 1), ic(x[1] - 0.2, 2b)), bs, pg)
            return BlockPart(pg, ts, bs)
        end
        devs = BlockDevices(eq_b, [drop_part(1:1), drop_part(2:3), drop_part(4:4)])
        parts = devs.parts
        leader = first(parts)
        N = leader.pg.meta.N
        for pt in parts
            core._part_begin!(pt, eq_b, 0.0, dt)
        end
        core._parts_form_candidate!(devs, parts, eq_b, 1, dt, 0.0)
        faces = core._part_wall_faces(leader)
        rhs!(full) = core._parts_flux!(devs, parts, eq_b, 1, 0.0, full, N, faces)
        rhs!(true)
        rhs(pt) = reshape(view(parent(pt.ts.stages.K_E_stages[1]), 1:(N * pt.bs.nb)), N, pt.bs.nb)
        initial = [copy(rhs(pt)) for pt in parts]
        p = argmin(i -> leader.pg.core.is_boundary[i] ? Inf : abs(leader.pg.core.positions[i][1] - 0.758), 1:N)
        for pt in parts
            stages = pt.ts.stages
            pt.pg.core.particle_orders[p] = 2
            dirty = parent(stages.work.dirty)
            fill!(dirty, false)
            dirty[p] = true
            core.expand_mask!(dirty, parent(stages.work.scratch), pt.pg, order_reach(stages.divergence_interpolator, EPD1()))
        end
        before = copy(parent(leader.ts.stages.work.dirty)[1:N])
        rhs!(false)
        moved = [i for i in 1:N if !before[i] &&
                 any(maximum(abs, rhs(pt)[i, b] - K[i, b]) > 1e-10 for (pt, K) in zip(parts, initial) for b in 1:pt.bs.nb)]
        @test !isempty(moved) && all(i -> faces.role[i] == 0x02, moved)
        after = view(parent(leader.ts.stages.work.dirty), 1:N)
        @test all(i -> after[i], moved)
        for pt in parts
            dirty = view(parent(pt.ts.stages.work.dirty), 1:N)
            @test dirty == after
            @test all(i -> dirty[i], moved)
        end
    end

    @testset "A partial pass adds the explicit block sources once on the wall-added particles" begin
        # The order drop above with an explicit block source: the flux pass of MOOD's partial pass marks the layer
        # particles whose wall factor changed as dirty (`_wall_mu_body!`), but only their emission difference is applied
        # there. The sources of the partial pass go to the particles whose fluxes were recomputed: added to the
        # wall-added ones too, they held the source twice (0.119, 0.083, 0.075 at the three of this fixture).
        core = HyperCloudCore
        function src_part(blocks)
            pg = block_pg_1d(60, 2; bc = bc(true), range = 3.5, jitter = 0.05)
            w = wall_faces(RusanovFlux(), eq_b, pg; first_block = first(blocks))
            g = MUSCL(Float64, 1, 2, 3, NoLimiter(), w)
            ts = BlockTimeStepper(eq_b, g, MOOD(MOODPAD()), (BlockSourceTerm(ExplicitMeanRelaxation(0.2)),), RK1_Euler_Tableau(Float64); blocks)
            bs = BlockState(eq_b, pg; blocks)
            set_block_states!((x, b) -> State{2, Float64}(ic(x[1] - 0.2, 2b - 1), ic(x[1] - 0.2, 2b)), bs, pg)
            return BlockPart(pg, ts, bs)
        end
        function partial_vs_full(split, backend)
            set_backend!(backend)
            try
                devs = BlockDevices(eq_b, split ? [src_part(1:2), src_part(3:4)] : [src_part(1:4)])
                parts = devs.parts
                leader = first(parts)
                N = leader.pg.meta.N
                for pt in parts
                    core._part_begin!(pt, eq_b, 0.0, dt)
                end
                core._parts_form_candidate!(devs, parts, eq_b, 1, dt, 0.0)
                rhs!(full) = core._parts_rhs!(devs, parts, eq_b, 1, 0.0, full)
                rhs(pt) = Array(reshape(view(parent(pt.ts.stages.K_E_stages[1]), 1:(N * pt.bs.nb)), N, pt.bs.nb))
                rhs!(true)
                isb = Array(view(leader.pg.core.is_boundary, 1:N))
                x = [q[1] for q in Array(view(leader.pg.core.positions, 1:N))]
                p = argmin(i -> isb[i] ? Inf : abs(x[i] - 0.758), 1:N)
                for pt in parts
                    stages = pt.ts.stages
                    orders = Array(pt.pg.core.particle_orders); orders[p] = 2
                    copyto!(pt.pg.core.particle_orders, orders)
                    mask = zeros(Bool, length(parent(stages.work.dirty))); mask[p] = true
                    copyto!(parent(stages.work.dirty), mask)
                    core.expand_mask!(parent(stages.work.dirty), parent(stages.work.scratch), pt.pg, order_reach(stages.divergence_interpolator, EPD1()))
                    # (the last expansion hop leaves a copy of the mask in the scratch: clear it, so that the partial pass
                    # has to take its own snapshot of the mask)
                    fill!(parent(stages.work.scratch), false)
                end
                before = Array(view(parent(leader.ts.stages.work.dirty), 1:N))
                rhs!(false)                                   # MOOD's partial pass
                after = Array(view(parent(leader.ts.stages.work.dirty), 1:N))
                partial = [rhs(pt) for pt in parts]
                rhs!(true)                                    # the same orders, everything recomputed
                ref = [rhs(pt) for pt in parts]
                added = [i for i in 1:N if after[i] && !before[i]]
                err(i) = maximum(maximum(abs, Kp[i, b] - Kf[i, b]) for (Kp, Kf) in zip(partial, ref) for b in axes(Kp, 2))
                return added, maximum(err(i) for i in 1:N if !isb[i])
            finally
                set_backend!(PolyesterBackend())
            end
        end
        for split in (false, true), backend in (PolyesterBackend(), KABackend(HyperCloudCore.KA.CPU()))
            added, e = partial_vs_full(split, backend)
            @test length(added) == 3                          # (the wall-added entries: still re-checked by MOOD)
            @test e < 1e-13                                   # (measured 0.119 before the fix)
        end
    end

    @testset "Opt-in wall trace closes the measured stage budget" begin
        function apply_trace(backend, enabled; tableau = RK3_SSP_Tableau(Float64), low_storage = false)
            set_backend!(backend)
            try
                pg = full_grid(true)
                # Restrict the emission on purpose so the test observes a nonzero clipping residual.
                w = wall_faces(RusanovFlux(), eq_f, pg; cap = -0.5)
                ts = GeneralRKTimeStepper(eq_f, scheme(8, w), MOOD(NoMOOD()), tableau; low_storage)
                reports = Dict{Int, Any}()
                wall_mass_trace!(r -> (reports[r.stage] = r), w)
                enabled || wall_mass_trace!(nothing, w)
                initial = content(pg)
                ts(eq_f, pg, 0.0, dt)
                return copy(view(pg.rhos, 1:pg.meta.N)), content(pg) - initial, reports, ts.tableau.b_t
            finally
                set_backend!(PolyesterBackend())
            end
        end
        a, dm, trace, weights = apply_trace(PolyesterBackend(), true)
        b, _, disabled, _ = apply_trace(PolyesterBackend(), false)
        @test a == b
        @test isempty(disabled)
        @test !isempty(trace) && any(r -> only(r.clips.upper) > 0, values(trace))
        @test abs(dm) > 1e-8
        @test dm ≈ dt * sum(i -> weights[i] * only(trace[i].total), keys(trace)) atol = 2e-13
        for r in values(trace)
            @test r.total ≈ r.plain + r.band + r.emission atol = 2e-14
            @test r.band + r.emission ≈ r.handover + r.receiving + r.clipping + r.return_error atol = 2e-14
            @test sum(r.geometry.onesided) == 0
            @test sum(r.pairs.by_patch) > 0
            @test sum(only, r.sums.positive) > 0
            @test abs(only(r.return_error)) < 2e-13
        end
        c, dk, ka_trace, _ = apply_trace(KABackend(HyperCloudCore.KA.CPU()), true)
        @test c ≈ a
        @test dk ≈ dm atol = 2e-13
        @test all(i -> ka_trace[i].total ≈ trace[i].total, keys(trace))

        _, dm, ars, weights = apply_trace(PolyesterBackend(), true; tableau = IMEX_ARS222_Tableau(Float64), low_storage = true)
        @test sort!(collect(keys(ars))) == [1, 2, 3]
        @test abs(dm - dt * sum(i -> weights[i] * only(ars[i].total), keys(ars))) < 1e-14

        pg = full_grid(true)
        @test isempty(unmatched_wall_mirrors(pg, 1))
        inside = findall(!, view(pg.core.is_boundary, 1:pg.meta.N))
        exact = [i for i in inside if all(j -> pg.core.positions[j][1] ≠ -pg.core.positions[i][1], inside)]
        @test unmatched_wall_mirrors(pg, 1; atol = 1e-20) == exact
        p, q = extrema(i -> pg.core.positions[i][1], inside)
        i = only(filter(j -> pg.core.positions[j][1] == p, inside))
        j = only(filter(k -> pg.core.positions[k][1] == q, inside))
        pg.core.positions[i] += SVector(dx / 10)
        @test sort(unmatched_wall_mirrors(pg, 1)) == sort([i, j])

        # With a small nonzero centre, rounding the intermediate difference loses the exact mirror.
        for T in (Float32, Float64)
            pair = block_pg_1d(40, 2; T)
            pair.core.is_boundary[1:pair.meta.N] .= true
            pair.core.is_boundary[1:2] .= false
            pair.core.positions[1] = SVector(one(T))
            pair.core.positions[2] = SVector(-prevfloat(one(T)))
            center = eps(T) / 4
            for atol in (eps(T) / 16, eps(T) / 10000)
                @test isempty(unmatched_wall_mirrors(pair, 1; center, atol))
            end
        end
    end

    @testset "Trace geometry follows the derivative weights" begin
        pg = full_grid(true)
        pg.core.volumes[div(pg.meta.N, 2)] *= 1.01
        w = wall_faces(RusanovFlux(), eq_f, pg)
        samples = Float64[]
        wall_mass_trace!(r -> push!(samples, r.geometry.plain.face_l1), w)
        for conservative_plain_weights in (false, true)
            sc = MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), w; streamed = true, conservative_plain_weights)
            ts = GeneralRKTimeStepper(eq_f, sc, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
            ts(eq_f, pg, 0.0, dt)
        end
        @test first(samples) > 1e-3
        @test last(samples) < 1e-13
    end

    @testset "Stationary tube patch impulse and counts" begin
        spacing = 2 / 12
        pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bc(true)), (spacing,),
                          ExponentialWeightFunction(1.0, 2.5spacing), 2; volume_estimator = MLSVolumes(2))
        bs = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(1.0, 1.0), bs, pg)
        w = wall_faces(RusanovFlux(), eq_b, pg)
        sc = scheme(2, w)
        ts = BlockTimeStepper(eq_b, sc, MOOD(NoMOOD()), (), RK3_SSP_Tableau(Float64))
        reports = Any[]
        wall_mass_trace!(r -> push!(reports, r), w; patch_moments = true)
        ts(eq_b, pg, bs, 0.0, dt)
        r = first(reports)
        # Both sides of a closing slot have the same constant state. The momentum flux is
        # therefore the sum of squared velocities times the signed face coefficient.
        for tag in (1, 2)
            slots = [(p, k) for p in interior_indices(pg) for k in pg.neighbor.ranges[p]
                     if pg.core.is_boundary[pg.neighbor.indices[k]] && pg.core.tags[pg.neighbor.indices[k]] == tag]
            momentum = -sum(v -> abs2(only(v)), sym) * sum(2pg.core.volumes[p] * only(sc.dweights[k]) for (p, k) in slots)
            @test (tag == 1 ? momentum : -momentum) > 1
            @test r.patches.base[tag] ≈ SVector(0.0, momentum) atol = 1e-13
        end
        @test r.pairs.by_patch == [3, 3]
        @test all(iszero, r.pairs.failed_by_patch)
        @test only.(r.sums.positive) == [0, 4, 4, 0]
        @test only.(r.sums.fallback) == [0, 0, 0, 4]
        @test all(iszero, r.sums.absent)
    end

    @testset "Explicit mass source stays out of MOOD retry transport" begin
        pg = grid(2, true)
        bs = BlockState(eq_b, pg)
        set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
        w = wall_faces(RusanovFlux(), eq_b, pg)
        source = BlockSourceTerm(WallTraceMassSource())
        ts = BlockTimeStepper(eq_b, scheme(2, w), MOOD(EPD1(), MOODu1(1e-3)), (source,), RK3_SSP_Tableau(Float64))
        retries = 0
        transport = plain = 0.0
        wall_mass_trace!(w) do r
            retries += !r.full
            transport = max(transport, abs(only(r.total)))
            plain = max(plain, abs(only(r.plain)))
        end
        initial = content(pg, bs)
        advance!((t, d) -> ts(eq_b, pg, bs, t, d), 1.0, dt)
        @test retries > 0
        @test content(pg, bs) - initial ≈ 0.016 atol = 2e-13
        @test transport < 2e-13
        @test plain < 2e-13
    end

    @testset "The KernelAbstractions CPU backend runs the same kernels" begin
        function run(backend)
            set_backend!(backend)
            try
                HC = HyperCloudCore
                pg = full_grid(true)
                if backend isa KABackend
                    nd = HC.with_slot_layout(pg.neighbor, pg.meta.N, HC.SlotMajorSlots)
                    pg = ParticleGrid(pg.meta, pg.geometry, pg.domain, pg.core, pg.shared, nd, pg.reorder, pg.bins, pg.mover, pg.rhos)
                end
                w = wall_faces(RusanovFlux(), eq_f, pg)
                sc = scheme(8, w)
                ts = GeneralRKTimeStepper(eq_f, sc, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
                HC._exact_sizes!(pg, sc)
                m = content(pg)
                advance!((t, d) -> ts(eq_f, pg, t, d), 0.3, dt)
                if backend isa KABackend
                    N = pg.meta.N
                    active = count(!iszero, @view w.role[1:N])
                    @test 0 < active < N
                    @test length(w.rev) == active * pg.meta.max_nb
                    @test w.host.rev_start[findall(!iszero, @view w.role[1:N])] == 1:active
                end
                return [pg.rhos[i] for i in 1:pg.meta.N], content(pg) / m - 1
            finally
                set_backend!(PolyesterBackend())
            end
        end
        up, cp = run(PolyesterBackend())
        uk, ck = run(KABackend(HyperCloudCore.KA.CPU()))
        @test maximum(maximum(abs.(a - b)) for (a, b) in zip(up, uk)) < 1e-12
        @test abs(cp) < 1e-12 && abs(ck) < 1e-12
    end

    @testset "The memory budget counts the faces' arrays; a reserved run stays inside it" begin
        # standard pipeline
        HC = HyperCloudCore
        pg = full_grid(true)
        sc0 = scheme(8, RusanovFlux())
        w = wall_faces(RusanovFlux(), eq_f, pg)
        sc = scheme(8, w)
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        ts0 = GeneralRKTimeStepper(eq_f, sc0, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        e0 = memory_estimate(pg, ts0, sc0; particles = 1000, slots = 5000)
        e1 = memory_estimate(pg, ts, sc; particles = 1000, slots = 5000)
        # role, the tag of the moving wall, the half fluxes, the (empty) half fluxes in a wall's frame and local face, five
        # vectors of one number and one factor array per stage; the partners' face vectors per slot
        row_bytes = 1 + 4 + sizeof(Int) + 2 * 8 + 1 + 1 + 5 * 8 + 3 * 8
        rev_bytes = 2 * 8
        @test e1.per_particle - e0.per_particle == row_bytes
        @test e1.per_slot - e0.per_slot == rev_bytes
        @test e1.bytes - e0.bytes == 1000 * row_bytes + 5000 * rev_bytes
        N = pg.meta.N
        active_slots = sum(length(pg.neighbor.ranges[i]) for i in 1:N if !iszero(w.role[i]))
        @test 0 < active_slots < HC._slots_needed(pg)
        @test memory_estimate(pg, ts, sc).bytes - memory_estimate(pg, ts0, sc0).bytes == N * row_bytes + active_slots * rev_bytes
        HC._exact_sizes!(pg, sc)
        @test (length(w.role), length(w.wtag), length(w.host.rev_start)) == (N, N, N)
        reservation = reserve!(pg, ts, sc; limit = 2 * memory_estimate(pg, ts, sc).bytes)
        @test reservation.bytes == memory_estimate(pg, ts, sc; reservation.particles, reservation.slots).bytes
        @test w.rev.fixed && length(w.rev) == active_slots
        @test w.host.rev_start.fixed && length(w.host.rev_start) == reservation.particles
        function row_starts(pg, w)
            starts = zeros(Int, pg.meta.N)
            next = 1
            for i in eachindex(starts)
                iszero(w.role[i]) && continue
                starts[i] = next
                next += length(pg.neighbor.ranges[i])
            end
            return starts
        end
        m = content(pg)
        @test w.host.rev_start[1:N] == row_starts(pg, w)
        advance!((t, d) -> ts(eq_f, pg, t, d), 0.2, dt)                     # (a fixed buffer that had to grow throws)
        @test abs(content(pg) / m - 1) < 1e-12 && w.role.fixed && w.rev.fixed && all(a -> a.fixed, w.host.applied)
        w.closing[1] = false
        pg.neighbor(pg)
        prepare_geometry!(sc, pg)
        @test 0 < w.host.rev_slots < active_slots
        @test w.host.rev_start[1:N] == row_starts(pg, w)
        # block pipeline: the residuals of a launch's blocks as well
        pg_b = grid(2, true)
        bs = BlockState(eq_b, pg_b)
        set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg_b)
        wb = wall_faces(RusanovFlux(), eq_b, pg_b)
        scb = scheme(2, wb)
        ts_b = BlockTimeStepper(eq_b, scb, RK3_SSP_Tableau(Float64))
        eb = memory_estimate(pg_b, ts_b, bs, scb)
        rb = reserve!(pg_b, ts_b, bs, scb; limit = 2 * eb.bytes)
        @test wb.rev.fixed && length(wb.rev) == rb.slots
        mb = content(pg_b, bs)
        advance!((t, d) -> ts_b(eq_b, pg_b, bs, t, d), 0.2, dt)
        @test abs(content(pg_b, bs) / mb - 1) < 1e-12 && wb.slot.fixed
    end

    @testset "Host preflight and retained wall-slot capacity" begin
        HC = HyperCloudCore
        pg = full_grid(true)
        w = wall_faces(RusanovFlux(), eq_f, pg)
        sc = scheme(8, w)
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        particles, slots = pg.meta.N, HC._slots_needed(pg)
        previous = get_backend()
        e, r = try
            set_backend!(ForeignBackend())
            e = memory_estimate(pg, ts, sc)
            limit = memory_estimate(pg, ts, sc; particles, slots).bytes
            e, reserve!(pg, ts, sc; limit, tolerance = 0, slots_per_particle = slots // particles)
        finally
            set_backend!(previous)
        end
        @test (r.particles, r.slots) == (particles, slots)
        ts(eq_f, pg, 0.0, dt)
        live = memory_estimate(pg, ts, sc)
        @test live.bytes == e.bytes < live.allocated == r.bytes
        @test live.allocated - live.bytes == (length(w.rev) - w.host.rev_slots) * sizeof(eltype(w.rev))
    end

    @testset "A wall at rest whose emission is made per particle: the run of the wall at rest" begin
        # (a wall whose face depends on the gas, `wall_face_local`: the emission with the local face, the pairs closed in
        # the frame of the wall's velocity, zero here; for the test wall that is what the wall at rest gives)
        local_bc = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(EmitWall(true, true)), 2 => MirrorBC(EmitWall(true)))
        @test HyperCloudCore.wall_face_local(MirrorBC(EmitWall(true, true))) && !HyperCloudCore.wall_face_local(MirrorBC(EmitWall(true))) &&
              !HyperCloudCore.wall_face_local(OutflowBC())
        function local_run(bcs)
            pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bcs), (dx,), ExponentialWeightFunction(1.0, 2.5dx), 8;
                              volume_estimator = MLSVolumes(2))
            for i in 1:pg.meta.N
                pg.rhos[i] = State{8, Float64}(ntuple(k -> ic(pg.core.positions[i][1], k), 8))
            end
            w  = wall_faces(RusanovFlux(), eq_f, pg)
            ts = GeneralRKTimeStepper(eq_f, scheme(8, w), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
            m  = content(pg)
            advance!((t, d) -> ts(eq_f, pg, t, d), 0.5, dt)
            return pg, w, content(pg) / m - 1
        end
        pgl, wl, cl = local_run(local_bc)
        pgs, ws, cs = local_run(bc(true))
        @test wl isa WallFaces{RusanovFlux, false, true} && ws isa WallFaces{RusanovFlux, false, false} && Array(wl.loctag) == [true, false]
        @test abs(cl) < 1e-12 && abs(cs) < 1e-12
        @test maximum(maximum(abs.(pgl.rhos[i] - pgs.rhos[i])) for i in 1:pgs.meta.N) < 1e-12
        # (the band of the wall with local faces carries its tag; its motion is zero: no moving piece)
        @test all(in((0, 1)), Array(wl.wtag)[1:pgl.meta.N]) && any(==(1), Array(wl.wtag)[1:pgl.meta.N]) && all(iszero, Array(wl.motion))
    end

    @testset "A moving wall: the pairs closed in the frame of the wall" begin
        # A piston closing the tube from the right (the wall at x = 0.6 moves with −0.2 into a gas at rest): its pairs
        # carry the flux of its motion, c ⋅ w n, and the gas in front of it is compressed by what the piston sweeps.
        # The mass is measured by the trapezoid rule up to the walls (the sweep's volumes follow the region in steps).
        wp = 0.2
        function piston_grid(W)
            shape = Cuboid((-1.0,), (1.0,)) - Moving(Tagged(Cuboid((0.6,), (2.0,)), 2), translating((-wp,)))
            geom = GeometricDomain(shape; bc_map = bc(true), mins = (-1.0,), maxs = (1.0,))
            return ParticleGrid(geom, (dx,), ExponentialWeightFunction(1.0, 2.5dx), W; volume_estimator = MLSVolumes(2))
        end
        function mass(xs, ns, t)
            o = sortperm(xs)
            return sum((ns[o[i]] + ns[o[i + 1]]) / 2 * (xs[o[i + 1]] - xs[o[i]]) for i in 1:length(o) - 1) + ns[o[1]] * (xs[o[1]] + 1) +
                   ns[o[end]] * (0.6 - wp * t - xs[o[end]])
        end
        interior(pg) = [i for i in 1:pg.meta.N if !pg.core.is_boundary[i]]
        function run_full(backend = PolyesterBackend(); tend = 1.0)
            set_backend!(backend)
            try
                pg = piston_grid(8)
                for i in 1:pg.meta.N; pg.rhos[i] = State{8, Float64}(ntuple(_ -> 1.0, 8)); end
                w  = wall_faces(RusanovFlux(), eq_f, pg)
                ts = GeneralRKTimeStepper(eq_f, scheme(8, w), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
                advance!((t, d) -> ts(eq_f, pg, t, d), tend, dt)
                I = interior(pg)
                return pg, w, [pg.core.positions[i][1] for i in I], [sum(pg.rhos[i]) for i in I]
            finally
                set_backend!(PolyesterBackend())
            end
        end
        pg, w, xs, ns = run_full()
        @test w isa WallFaces{RusanovFlux, false, true} && Array(w.loctag) == [false, true]
        @test Array(w.motion)[2][1] ≈ -wp && iszero(Array(w.motion)[1])                    # (the piece's velocity; the end wall is at rest)
        @test maximum(xs) < 0.6 - wp * 1.0 && length(xs) < 48                              # the piston has swept particles away
        m1 = mass(xs, ns, 1.0) / (8 * 1.6) - 1
        @test maximum(ns) > 8.5 && minimum(ns) > 7.99                                      # compressed in front of the piston
        # (measured −2.3e-3, and −2.9e-3 at every finer resolution: the emission of the test wall does not move with the
        # wall, so the gas at the wall is not right in the limit. HyperCloud's diffuse wall emits the Maxwellian at the
        # wall's velocity and converges. For the Rusanov flux of the test the frame gives the closure c ⋅ w n_i of the
        # particle's density that the hooks of 0.9 had here: the same run to the last digit)
        @test abs(m1) < 5e-3
        # the tags of the band next to the moving wall: its layer and the particles next to it
        role, wtag = Array(w.role)[1:pg.meta.N], Array(w.wtag)[1:pg.meta.N]
        @test all(i -> wtag[i] in (0, 2), 1:pg.meta.N) && count(==(2), wtag) > count(i -> role[i] == 0x02 && wtag[i] == 2, 1:pg.meta.N) > 0
        @test all(i -> wtag[i] == 0 || role[i] != 0x00, 1:pg.meta.N)
        # the block pipeline: the same run
        pg_b = piston_grid(2)
        bs = BlockState(eq_b, pg_b)
        set_block_states!((x, b) -> State{2, Float64}(1.0, 1.0), bs, pg_b)
        ts_b = BlockTimeStepper(eq_b, scheme(2, wall_faces(RusanovFlux(), eq_b, pg_b)), MOOD(NoMOOD()), (), RK3_SSP_Tableau(Float64))
        advance!((t, d) -> ts_b(eq_b, pg_b, bs, t, d), 1.0, dt)
        Ib = interior(pg_b)
        nb_ = [sum(sum(block_view(bs, b)[i]) for b in 1:bs.nb) for i in Ib]
        @test [pg_b.core.positions[i][1] for i in Ib] == xs && maximum(abs.(nb_ .- ns)) < 1e-10
        # the KernelAbstractions CPU backend
        _, _, xk, nk = run_full(KABackend(HyperCloudCore.KA.CPU()); tend = 0.3)
        _, _, xp, np_ = run_full(; tend = 0.3)
        @test xk == xp && maximum(abs.(nk .- np_)) < 1e-10
        # (a moving grid: the frame's branch of the flux pass leaves the pairs as they are, and the faces refuse the grid)
        pgl = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bc(true)), (dx,), ExponentialWeightFunction(1.0, 2.5dx), 8;
                           mover = LagrangianMover())
        @test_throws ArgumentError wall_faces(RusanovFlux(), eq_f, pgl)
    end

    @testset "A closed vessel in 2-D: the outer ring and the tied axes close the budget" begin
        # A disc and a box whose walls cut a lattice: the MLS volumes vary over a stencil's depth from the wall, beyond the
        # band, and the lattice's pairs along an axis tie the other one (both slots took the partner's state as the left one
        # there). Up to 0.12 the content changed by -2.3e-5 (disc), -7.6e-6 (box) and +2.2e-3 (MUSCL3 with MOOD) in these
        # steps; without the outer ring the box lost 8.6e-6, with the tied axes sorted as before the disc lost 2.3e-5, and
        # without the own face vector of a reduced order MUSCL3 gained 2.2e-3.
        sp2 = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
        eq2, eq2b = DiscreteTransport(Val(8), sp2), DiscreteTransport(Val(4), sp2)
        ic2(x, k) = 1 + 0.5 * exp(-40 * ((x[1] - 0.35)^2 + (x[2] - 0.55)^2)) * (1 + 0.1k)
        wall = MirrorBC(EmitWall(true))
        closed(shape) = GeometricDomain(shape; bc_map = Dict{Int, AbstractBoundaryCondition}(1 => wall), mins = (0.0, 0.0), maxs = (1.0, 1.0))
        function vessel(W, geom, h)
            return ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), W; volume_estimator = MLSVolumes(2))
        end
        function vessel_run(geom; n = 12, order = 2, mood = MOOD(NoMOOD()), inner = RusanovFlux(), correction = false, project = false, streamed = project, jitter = 0.0)
            local pg, w, ts, m      # (not the testset's)
            h = 1 / n
            dt = 0.3 * h
            pg = iszero(jitter) ? vessel(8, geom, h) :
                ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 8;
                             randomness = (jitter * h, jitter * h), rng = MersenneTwister(42), volume_estimator = MLSVolumes(2))
            for i in 1:pg.meta.N
                pg.rhos[i] = State{8, Float64}(ntuple(k -> ic2(pg.core.positions[i], k), 8))
            end
            w  = wall_faces(inner, eq2, pg)
            ts = GeneralRKTimeStepper(eq2, MUSCL(Float64, 2, 8, order, NoLimiter(), w; moment_correction = correction,
                                                               streamed, conservative_plain_weights = project), mood, RK3_SSP_Tableau(Float64))
            m  = content(pg)
            plain_drop = false
            for step in 1:10
                ts(eq2, pg, (step - 1) * dt, dt)
                plain_drop |= any(i -> !pg.core.is_boundary[i] && w.role[i] == 0x00 && mood_flags(ts)[i], 1:pg.meta.N)
            end
            return pg, w, ts, content(pg) / m - 1, plain_drop
        end
        disc = closed(Tagged(Ball((0.5, 0.5), 0.4), 1))
        let n = 30, jitter = 0.2
            mood = MOOD(EPD1(), MOODu1(1e-3))
            _, _, _, drift, dropped = vessel_run(disc; n, jitter, mood, inner = AlignedRusanovFlux(), streamed = true)
            projected, w, step, residual, projected_drop = vessel_run(disc; n, jitter, mood, inner = AlignedRusanovFlux(), project = true)
            @test dropped && projected_drop
            @test abs(drift) > 1e-8
            @test abs(residual) < 1e-12
            @test mood_inadmissible(step) == 0
            @test all(i -> minimum(projected.rhos[i]) > 0, 1:projected.meta.N)
            # Reuse the wall wrapper with a different owner of the cached weights.
            HC = HyperCloudCore
            nb = projected.neighbor
            band = HC._BandFaces(w)
            outer_pairs = [(i, q, nb.indices[k]) for i in 1:projected.meta.N if w.role[i] == 0x03
                           for (q, k) in enumerate(nb.ranges[i]) if HC._reverse_face(band, i, q)[1] == 1]
            @test !isempty(outer_pairs)
            function reverse_error(scheme)
                return maximum(outer_pairs) do (i, q, j)
                    kj = HC._reverse_slot(nb.indices, nb.ranges, j, i)
                    norm(HC._reverse_face(band, i, q)[SVector(2, 3)] - (2 * projected.core.volumes[j]) * scheme.dweights[kj])
                end
            end
            projected_scheme = step.divergence_interpolator
            ordinary = MUSCL(Float64, 2, 8, 2, NoLimiter(), w; streamed = true)
            for scheme in (ordinary, projected_scheme)
                HC.prepare_geometry!(scheme, projected)
                @test reverse_error(scheme) < 1e-14
            end
            update_volumes!(projected, ShepardVolumes())
            HC.prepare_geometry!(projected_scheme, projected)
            @test reverse_error(projected_scheme) < 1e-14
        end
        pg, w, _, c = vessel_run(disc)
        @test abs(c) < 1e-13
        @test all(i -> all(isfinite, pg.rhos[i]) && minimum(pg.rhos[i]) > 0, 1:pg.meta.N)
        # the outer ring: the interior particles with a band particle and no layer particle in the stencil
        role = Array(w.role)[1:pg.meta.N]
        nbr(i) = (pg.neighbor.indices[k] for k in pg.neighbor.ranges[i])
        @test count(==(0x03), role) > 0 && all(i -> (role[i] == 0x00) == pg.core.is_boundary[i], 1:pg.meta.N)
        @test all(i -> (role[i] == 0x03) == (!pg.core.is_boundary[i] && role[i] ∉ (0x01, 0x02) && any(j -> role[j] == 0x01, nbr(i))), 1:pg.meta.N)
        # Check the slots of the three rings, where the reverse weights are populated. A stencil cut by the wall
        # gives some tied pairs a transverse face-vector component.
        dist, band = HyperCloudCore.get_distances(pg), HyperCloudCore._BandFaces(w)
        near_slots = ((i, q, k) for i in findall(!iszero, role) for (q, k) in enumerate(pg.neighbor.ranges[i]))
        @test any(near_slots) do (i, q, k)
            rev = HyperCloudCore._reverse_face(band, i, q)
            return rev[1] > 0 && any(iszero, dist[k]) && abs(rev[2 + (iszero(dist[k][1]) ? 0 : 1)]) > 1e-8
        end
        # the box
        _, _, _, cb = vessel_run(closed(Tagged(Cuboid((0.1, 0.1), (0.9, 0.9)), 1)))
        @test abs(cb) < 1e-13
        # With adaptive divergence the order-3 to order-2 drop uses a degree-1 fit and can flip an aligned slot's ordering.
        mood = MOOD(EPD1(), MOODu1(1e-3))
        _, _, ts3, c3 = vessel_run(disc; order = 3, mood)
        @test any(mood_flags(ts3)) && abs(c3) < 1e-13
        pa, wa, ta, ca = vessel_run(disc; order = 3, mood, inner = AlignedRusanovFlux())
        @test any(mood_flags(ta)) && abs(ca) < 1e-13
        # Force a known sign reversal at a band slot in a single RHS. Both slots must cancel the cached reference terms.
        p = argmin(i -> sum(abs2, pa.core.positions[i] - SVector(1 / 3, 7 / 12)), 1:pa.meta.N)
        @test wa.role[p] == 0x01
        for i in 1:pa.meta.N
            pa.rhos[i] = State{8, Float64}(ntuple(k -> ic2(pa.core.positions[i], k), 8))
            pa.core.particle_orders[i] = 3
        end
        pa.core.particle_orders[p] = 2
        ma = ta.divergence_interpolator
        slots = pa.neighbor.ranges[p]
        how, ok = HyperCloudCore._dynamic_weights(Val(2), Val(1), ma, slots, pa)
        da = HyperCloudCore.get_distances(pa)
        aligned_band = HyperCloudCore._BandFaces(wa)
        @test ok && any(enumerate(slots)) do (q, k)
            return HyperCloudCore._reverse_face(aligned_band, p, q)[1] == 0.5 &&
                any(<(0), ma.dweights[k] .* HyperCloudCore._slot_weight(how, ma, k, da[k], pa))
        end
        K = ta.K_E_stages[1]
        HyperCloudCore.compute_explicit_rhs!(ta, eq2, pa, K, ta.K_X_stages[1], ta.K_V_stages[1], ta.V_stages[1], pa.rhos, 0.0, true)
        @test abs(sum(pa.core.volumes[i] * sum(K[i]) for i in 1:pa.meta.N if !pa.core.is_boundary[i])) < 1e-12

        # Plain drops leave a residual outside the three-ring budget. These are drift bounds for the measured runs.
        _, _, _, cd, pd = vessel_run(disc; n = 32, order = 3, mood)
        @test pd && abs(cd) < 8e-4
        # The aligned 32² bound also accepts main's drift of +4.878e-4.
        _, _, _, cad, pad = vessel_run(disc; n = 32, order = 3, mood, inner = AlignedRusanovFlux())
        @test pad && abs(cad) < 5e-4
        @testset "40² aligned disc: bounded mass drift with plain MOOD drops" begin
            # Main drifts by +1.97e-4 and the new closure by +3.26e-4. Correcting the near-wall defects can remove
            # cancellation with the residual from plain particles that drop order.
            _, _, _, drift, plain_drop = vessel_run(disc; n = 40, order = 3, mood, inner = AlignedRusanovFlux())
            @test plain_drop
            @test abs(drift) < 1e-3
        end
        channel = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0);
                            bc_map = Dict{Int, AbstractBoundaryCondition}(3 => wall, 4 => wall), is_periodic = (true, false))
        _, _, _, cc = vessel_run(channel; n = 16)
        @test abs(cc) < 1e-13
        _, _, _, ccm, pcm = vessel_run(channel; n = 16, order = 3, mood)
        @test pcm && abs(ccm) < 3e-4

        _, _, _, cm = vessel_run(disc; order = 1, correction = true)
        @test abs(cm) < 1e-13
        # the block pipeline: the same run
        pgb = vessel(4, disc, 1 / 12)
        bs = BlockState(eq2b, pgb)
        set_block_states!((x, b) -> State{4, Float64}(ntuple(k -> ic2(x, 4(b - 1) + k), 4)), bs, pgb)
        tsb = BlockTimeStepper(eq2b, MUSCL(Float64, 2, 4, 2, NoLimiter(), wall_faces(RusanovFlux(), eq2b, pgb)), MOOD(NoMOOD()), (), RK3_SSP_Tableau(Float64))
        mb = content(pgb, bs)
        advance!((t, d) -> tsb(eq2b, pgb, bs, t, d), 0.25, 0.3 / 12)
        @test abs(content(pgb, bs) / mb - 1) < 1e-13
        @test block_vs_full(bs, view(pg.rhos, 1:pg.meta.N)) < 1e-12
    end

    @testset "A stage whose right-hand side nothing reads is evaluated in full next to closing walls" begin
        # ARS222 never reads `K_E[3]`, and the step skipped that flux pass: with wall faces the pass also closes the pairs
        # (residuals, factors, the closure counter), so the next closure read stale residuals and two closures were made
        # instead of three (both pipelines). Wall faces are never skipped: the run is that of every stage in full.
        bt = IMEX_ARS222_Tableau(Float64)
        function run(block::Bool)
            if block
                pg = grid(2, true)
                bs = BlockState(eq_b, pg)
                set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg)
                w  = wall_faces(RusanovFlux(), eq_b, pg)
                BlockTimeStepper(eq_b, scheme(2, w), MOOD(), (), bt)(eq_b, pg, bs, 0.0, dt)
                return w.host.passes, copy(w.host.keys), copy(w.resid[1:pg.meta.N]), checkpoint_state(pg, bs).blocks
            else
                pg = full_grid(true)
                w  = wall_faces(RusanovFlux(), eq_f, pg)
                GeneralRKTimeStepper(eq_f, scheme(8, w), MOOD(), bt)(eq_f, pg, 0.0, dt)
                return w.host.passes, copy(w.host.keys), copy(w.resid[1:pg.meta.N]), checkpoint_state(pg).rhos
            end
        end
        for block in (false, true)
            passes, keys, resid, state = run(block)
            @test passes == 3 && keys == UInt[1, 2, 3]
            HyperCloudCore._STAGE_SKIP[] = false
            ref = try
                run(block)
            finally
                HyperCloudCore._STAGE_SKIP[] = true
            end
            @test (passes, keys, resid, state) == ref
        end
    end
end

@testset "Shared wall density" begin
    HCC = HyperCloudCore
    @testset "Signed normal half fluxes and species fallback" begin
        for T in (Float32, Float64)
            hp = SVector{8, T}(3, -1, 4, -2, 2, -1, 2, -1)
            he = SVector{8, T}(2, -2, 3, -3, 0, 0, 0, 0)
            c1, c2 = SVector{2, T}(1, 1), SVector{2, T}(-1, -0.5)
            dir1, dir2 = SVector{2, T}(1, 1), SVector{2, T}(-1, 1)
            cn1, cn2 = HCC._project_wall_normal(c1, 4), HCC._project_wall_normal(c2, 4)
            a1, b1 = HCC._normal_halves(hp, he, cn1, dir1, Val(2))
            a2, b2 = HCC._normal_halves(hp, he, cn2, dir2, Val(2))
            @test (cn1, cn2) == (SVector{2, T}(0, 1), SVector{2, T}(0, -0.5))
            @test (a1, a2, b1, b2) == (SVector{2, T}(4, 2), SVector{2, T}(-2, -1), SVector{2, T}(-3, 0), SVector{2, T}(1.5, 0))
            λ = map(HCC._shared_wall_ratio, a1 + a2, b1 + b2, abs.(a1) + abs.(a2), abs.(b1) + abs.(b2))
            @test λ == SVector{2, T}(T(4) / 3, 0)
            @test HCC._use_shared_wall_ratio(λ, a1, b1) == (λ, SVector{2, T}(0, 1), SVector{2, T}(4, 0))
            @test HCC._use_shared_wall_ratio(λ, a2, b2) == (λ, SVector{2, T}(0, 1), SVector{2, T}(-2, 0))
            # Swap the normal sorting of the second slot. Its raw mass need not vanish even if the group balances.
            a3, b3 = HCC._normal_halves(hp, he, cn2, -dir2, Val(2))
            λ3 = HCC._shared_wall_ratio(a1[1] + a3[1], b1[1] + b3[1], abs(a1[1]) + abs(a3[1]), abs(b1[1]) + abs(b3[1]))
            @test abs(a1[1] + λ3 * b1[1]) > T(0.1)
            @test abs((a1[1] + λ3 * b1[1]) + (a3[1] + λ3 * b3[1])) <= 8eps(T) * (abs(a1[1]) + abs(a3[1]))
            @test HCC._shared_wall_ratio(a1[1], b1[1], a1[1], -b1[1]) == HCC._face_closure(hp, he, cn1, dir1, Val(2))[1][1]
            @test HCC._face_closure(hp, he, c1, dir1, Val(2))[1][1] != λ[1]
            @test HCC._shared_wall_ratio(zero(T), -one(T), one(T), one(T)) == 0
            @test HCC._shared_wall_ratio(one(T), -eps(T), one(T), one(T)) == 0
            # A failed group still uses a closing pair when it has support.
            @test HCC._use_shared_wall_ratio(zero(λ), a1, b1) == (λ, SVector{2, T}(0, 1), SVector{2, T}(4, 0))
            tiny = nextfloat(zero(T))
            for (a, b) in ((one(T), -tiny), (tiny, -floatmax(T)))
                ratio = HCC._shared_wall_ratio(a, b, a, -b)
                @test iszero(ratio)
                @test HCC._use_shared_wall_ratio(SVector(ratio), SVector(a), SVector(b)) ==
                    (SVector(zero(T)), SVector(one(T)), SVector(zero(T)))
            end
        end
    end

    @testset "Oppositely sorted slots share one density" begin
        wall = MirrorBC(EmitWall(true))
        bc = Dict{Int, AbstractBoundaryCondition}(tag => wall for tag in 1:4)
        for T in (Float32, Float64)
            eq = DiscreteTransport(Val(4), [(0, -2), (0, -1), (0, 1), (0, 2)]; T)
            geom = get_rectangular_domain(T, (0, 0), (1, 1); bc_map = bc)
            dx = T(1 / 8)
            pg = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(one(T), T(2.5) * dx), 4)
            w = wall_faces(AlignedRusanovFlux(), eq, pg; shared_wall_tags = (4,))
            sc = MUSCL(T, 2, 4, 1, NoLimiter(), w)
            p = argmin(p -> sum(abs2, pg.core.positions[p] .- (0, 1)), interior_indices(pg))
            nb = filter(k -> HCC._closing_tag(w, pg, pg.neighbor.indices[k]) == 4, pg.neighbor.ranges[p])[1:2]
            other = first(k for k in pg.neighbor.ranges[p] if HCC._closing_tag(w, pg, pg.neighbor.indices[k]) == 1)
            scan = [nb[1], other, nb[2]]
            HCC.ensure_capacity!(w.half, pg.meta.N)
            HCC.ensure_capacity!(sc.dweights, length(pg.neighbor.indices))
            # Both states carry tangential half fluxes. The signed y-only sums are 2.25 and -1.25.
            w.half[p] = SVector{4, T}(3, -2, 2, -1)
            w.ehalf[4] = SVector{4, T}(5, -4, 1, -1)
            sc.dweights[nb[1]] = SVector{2, T}(1, 1)
            sc.dweights[nb[2]] = SVector{2, T}(1, -0.25)
            sc.dweights[other] = SVector{2, T}(0, 4)   # The other face would change the ratio if included.
            how, group = HCC.CachedWeights(), HCC._wall_group(w)
            for k in nb
                c = sc.dweights[k]
                dir = HCC._dissipation_direction(w.inner, c, HCC.get_distances(pg)[k], true)
                _, density, open, _, group = HCC._wall_slot_closure(how, w, sc, pg, p, pg.neighbor.indices[k], 4, scan, c, dir, group, true)
                @test only(density) == T(1.8)
                @test iszero(open)
            end
        end
    end

    @testset "Local return and clamps" begin
        μ = fill(SVector(0.0, 0.0), 2)
        applied = copy(μ)
        role, indices, ranges = fill(0x02, 2), [2, 1], [1:1, 2:2]
        dirty = falses(2)
        e = [SVector(1.0, 0.0), SVector(3.0, 0.0)]
        zz = fill(sum(e), 2)
        for (resid, factor) in (((0.75, 0.25), 0.25), ((-4.1, 0.0), -1.0), ((9.0, 9.0), 4.0))
            r2 = [SVector(r, 1.0) for r in resid]
            for p in 1:2
                HCC._wall_mu_body!(p, μ, applied, r2, zz, role, indices, ranges, 4.0, dirty, true)
            end
            @test μ == fill(SVector(factor, 0.0), 2)
            factor == 0.25 && @test sum(μ[p][1] * e[p][1] for p in 1:2) == sum(resid)
        end
    end

    @testset "Validation and fixed channel right-hand side" begin
        # The emitted uniform distribution has zero normal momentum and nonzero tangential momentum.
        eq = DiscreteTransport(Val(8), [(-1.0, -1.0), (-1.0, 1.0), (0.0, -1.0), (0.0, 1.0),
                                        (0.5, -0.5), (0.5, 0.5), (2.0, -0.5), (2.0, 0.5)])
        bc = MirrorBC(EmitWall(true))
        function channel(; conditions = Dict{Int, AbstractBoundaryCondition}(3 => bc, 4 => bc), mover = NoGridMover(), jitter = 0.0, periodic = (true, false))
            geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); bc_map = conditions, is_periodic = periodic)
            return ParticleGrid(geom, (0.125, 0.125), ExponentialWeightFunction(1.0, 2.5 / 8), 8;
                                mover, randomness = (jitter, jitter), rng = MersenneTwister(42), volume_estimator = MLSVolumes(2))
        end
        pg = channel()
        f = AlignedRusanovFlux()
        for tags in ((3, 3), (0,), (-4,), (true,), (4.0,), [4], (2,), (5,))
            @test_throws ArgumentError wall_faces(f, eq, pg; shared_wall_tags = tags)
        end
        @test_throws ArgumentError wall_faces(f, eq, channel(mover = LagrangianMover()); shared_wall_tags = (4,))
        localbc = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(EmitWall(true, true)), 4 => bc)
        @test_throws ArgumentError wall_faces(f, eq, channel(conditions = localbc); shared_wall_tags = (4,))
        ghostbc = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(EmitWall(false)), 4 => MirrorBC(EmitWall(false)))
        @test_throws ArgumentError wall_faces(f, eq, channel(conditions = ghostbc); shared_wall_tags = (4,))
        wf = wall_faces(f, eq, pg; shared_wall_tags = (4,))
        @test !HCC._shared_wall_tag(wf, 3) && HCC._shared_wall_tag(wf, 4)
        ctx = Dict{Symbol, Any}(:T => Float64, :D => 2, :M => 8, :Flux => wf)
        for name in (:Central, :Upwind, :WENO)
            conf = Dict{Symbol, Any}(:name => name, :order => 1, :upwind_alg_nd => :Classic)
            message = ArgumentError("wall faces selected with `shared_wall_tags` need a MUSCL scheme, got $name. " *
                                    "Use MUSCL or omit `shared_wall_tags`")
            @test_throws message build_scheme(conf, ctx)
            @test_throws message build_scheme(Val(name), conf, ctx)
        end
        conf = Dict{Symbol, Any}(:name => :WallTestScheme)
        @test build_scheme(conf, merge(ctx, Dict(:Flux => f))) isa CentralDivergence
        @test_throws ArgumentError("wall faces selected with `shared_wall_tags` need a MUSCL scheme, got WallTestScheme. " *
                                   "Use MUSCL or omit `shared_wall_tags`") build_scheme(conf, ctx)
        @test_throws ArgumentError GeneralRKTimeStepper(eq, MUSCL(Float64, 2, 8, 1, NoLimiter(), wf; moment_correction = true),
                                                       MOOD(), RK1_Euler_Tableau(Float64))

        function channel_rhs!(pg, eq, sc, matching)
            ts = GeneralRKTimeStepper(eq, sc, MOOD(), RK1_Euler_Tableau(Float64))
            N = pg.meta.N
            HCC.update_size!(ts, N, length(pg.neighbor.indices), false)
            HCC.update_size!(sc, N)
            u = HCC.wall_emission(EmitFace(), eq, nothing)
            for p in 1:N
                x = pg.core.positions[p]
                pg.rhos[p] = matching ? u : (1 + 0.1cospi(2x[1]) * x[2]) * u
            end
            order = scheme_order(sc)
            fill!(view(pg.core.particle_orders, 1:N), order)
            rhs!(full) = HCC.compute_explicit_rhs!(ts, eq, pg, ts.K_E_stages[1], ts.K_X_stages[1], ts.K_V_stages[1], ts.V_stages[1],
                                                  pg.rhos, 0.0, full)
            K = parent(ts.K_E_stages[1])
            I = interior_indices(pg)
            rhs!(true)
            initial = K[I]
            if !matching && order == 2
                @testset "Unclipped emission returns the booked mass" begin
                    w = sc.flux
                    layer = filter(p -> w.role[p] == 0x02, I)
                    factors = [only(w.mu[p]) for p in layer]
                    @test all(μ -> -1 < μ < w.cap, factors)
                    @test any(μ -> abs(μ) > 1e-6, factors)
                    booked = sum(only(w.resid[p]) for p in I if w.role[p] != 0x00)
                    z = zero(eltype(pg.rhos))
                    increment = fill(z, pg.meta.N)
                    for p in layer
                        HCC._wall_emit_body!(p, eq, increment, w, sc, pg, Val(:all), z)
                    end
                    emitted = sum(pg.core.volumes[p] * only(wall_mass(eq, increment[p])) for p in layer)
                    @test abs(booked) > 1e-8
                    @test emitted ≈ booked atol=1e-14 rtol=0
                end
            end
            if !matching
                p = argmin(p -> sum(abs2, pg.core.positions[p] .- (0.5, 0.875)), I)
                nb = pg.neighbor.ranges[p]
                @test HCC._muscl_cached(sc, p, nb, pg)
                pg.core.particle_orders[p] = 1
                @test HCC._muscl_cached(sc, p, nb, pg) == (order == 2)
                dirty = parent(ts.work.dirty)
                fill!(dirty, false)
                dirty[p] = true
                HCC.expand_mask!(dirty, parent(ts.work.scratch), pg, order_reach(sc, EPD1()))
                rhs!(false)
                partial = K[I]
                rhs!(true)
                @test maximum(norm, K[I] - initial) > 1e-6
                @test maximum(norm, K[I] - partial) < 1e-14
            end
            return initial
        end
        scheme(w) = MUSCL(Float64, 2, 8, 2, NoLimiter(), w)
        off = channel_rhs!(pg, eq, scheme(wall_faces(f, eq, pg)), true)
        @test off == channel_rhs!(pg, eq, scheme(wall_faces(f, eq, pg; shared_wall_tags = ())), true)
        @test maximum(norm, off) > 1e-3
        @test maximum(norm, channel_rhs!(pg, eq, scheme(wall_faces(f, eq, pg; shared_wall_tags = (3, 4))), true)) < 1e-12
        pgj = channel(jitter = 0.15)
        channel_rhs!(pgj, eq, scheme(wall_faces(f, eq, pgj; shared_wall_tags = (3, 4))), false)
        @testset "Dynamic wall weights after an order 3 to 1 drop" begin
            dynamic = MUSCL(Float64, 2, 8, 3, NoLimiter(), wall_faces(f, eq, pgj; shared_wall_tags = (3, 4)))
            channel_rhs!(pgj, eq, dynamic, false)
        end

        # The same BC object closes both faces. Force a switch 1 → 4 → 1 in the scan of the upper-left particle.
        box = channel(conditions = Dict{Int, AbstractBoundaryCondition}(t => bc for t in 1:4), periodic = (false, false))
        w = wall_faces(f, eq, box; shared_wall_tags = (1, 4))
        sc = scheme(w)
        channel_rhs!(box, eq, sc, true)
        p = argmin(p -> sum(abs2, box.core.positions[p] .- (0.0, 1.0)), interior_indices(box))
        nb = box.neighbor.ranges[p]
        tag(k) = HCC._closing_tag(w, box, box.neighbor.indices[k])
        left, top = filter(k -> tag(k) == 1, nb), filter(k -> tag(k) == 4, nb)
        @test length(left) >= 2 && !isempty(top)
        how = HCC.CachedWeights()
        z = (zero(State{8, Float64}), SVector(0.0), SVector(0.0))
        interleaved = [left[1]; top; left[2:end]]
        a, r, out = HCC._wall_pair_slots(how, w, sc, eq, box.rhos, p, interleaved, box, z)
        ag, rg, outg = HCC._wall_pair_slots(how, w, sc, eq, box.rhos, p, [left; top], box, z)
        @test a ≈ ag && r ≈ rg && out ≈ outg
        @test all(t -> only(HCC._shared_wall_ratio(how, w, sc, box, p, t, interleaved)) > 0, (1, 4))
        Fi = flux(eq, box.rhos[p])
        tangent = sum(interleaved) do k
            c = sc.dweights[k]
            HCC._contract(c - HCC._project_wall_normal(c, tag(k)), Fi)
        end
        expected = 2box.core.volumes[p] * wall_mass(eq, tangent)
        @test abs(only(expected)) > 1e-8
        @test r ≈ expected                   # all groups accepted, so only tangential flux enters the residual

        @testset "An unselected tag keeps its pairwise closure" begin
            pairwise = wall_faces(f, eq, box)
            top_only = wall_faces(f, eq, box; shared_wall_tags = (4,))
            pairwise_scheme, top_scheme = scheme(pairwise), scheme(top_only)
            channel_rhs!(box, eq, pairwise_scheme, true)
            channel_rhs!(box, eq, top_scheme, true)
            a_left, r_left, out_left = HCC._wall_pair_slots(how, pairwise, pairwise_scheme, eq, box.rhos, p, left, box, z)
            a_top, r_top, out_top = HCC._wall_pair_slots(how, w, sc, eq, box.rhos, p, top, box, z)
            a, r, out = HCC._wall_pair_slots(how, top_only, top_scheme, eq, box.rhos, p, interleaved, box, z)
            @test a ≈ a_left + a_top atol=1e-14 rtol=0
            @test r ≈ r_left + r_top atol=1e-14 rtol=0
            @test out ≈ out_left + out_top atol=1e-14 rtol=0

            # Fix the common particle factor to isolate the emission rule for each face.
            pairwise.mu[p] = top_only.mu[p] = w.mu[p] = SVector(0.25)
            emit_left = HCC._wall_emit_slots(how, pairwise, pairwise_scheme, eq, p, left, box, first(z))
            emit_top = HCC._wall_emit_slots(how, w, sc, eq, p, top, box, first(z))
            emit = HCC._wall_emit_slots(how, top_only, top_scheme, eq, p, interleaved, box, first(z))
            @test emit ≈ emit_left + emit_top atol=1e-14 rtol=0
        end
    end
end

include("unit_wall_velocity.jl")
