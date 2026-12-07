# Wall faces (`WallFaces`): the pairs of an interior particle with the ghosts of a wall closed by themselves, and the
# closure for the pair defects next to the wall. The test physics: the discrete transport of the block tests with a wall
# that emits a uniform distribution. Its numerical flux is the generic Rusanov flux with the largest speed a of all
# velocities, F* = ½ (v + a) f_L + ½ (v − a) f_R per component, so the "half fluxes" of a state are Σ_k ½ (v_k ± a) f_k.

struct EmitWall
    closing::Bool
    locally::Bool                # the emission made per particle (as for a wall whose face depends on the gas)
end
EmitWall(closing::Bool) = EmitWall(closing, false)
HyperCloudCore.wall_face_local(w::EmitWall) = w.locally
# (the ghost fill: the even reflection, block by block in the block pipeline too)
@inline (::EmitWall)(eq::Union{DiscreteTransport, BlockOf}, U::State, wall) = U
HyperCloudCore.closes_wall_pairs(w::EmitWall) = w.closing

struct EmitFace{H, T}
    half::SVector{H, T}          # the half fluxes of the emission (unit mass, uniform over the velocities)
end
@inline function _transport_half(eq::DiscreteTransport{D, W, T}, U::State{W, T}, off::Int) where {D, W, T}
    acc = zero(SVector{2D, T})
    @inbounds for k in 1:W
        v = eq.speeds[off + k]
        acc += SVector{2D, T}(ntuple(j -> T(0.5) * (v[(j + 1) ÷ 2] + (isodd(j) ? eq.vmax[(j + 1) ÷ 2] : -eq.vmax[(j + 1) ÷ 2])) * U[k], Val(2D)))
    end
    return acc
end
HyperCloudCore.wall_species(::DiscreteTransport) = 1
HyperCloudCore.wall_half_zero(::DiscreteTransport{D, W, T}) where {D, W, T} = zero(SVector{2D, T})
@inline HyperCloudCore.wall_half_fluxes(eq::DiscreteTransport{D, W, T, 1}, U::State{W, T}) where {D, W, T} = _transport_half(eq, U, 0)
@inline function HyperCloudCore.wall_half_fluxes(eq::DiscreteTransport{D, W, T}, Y, N::Int, nb::Int, p::Int) where {D, W, T}
    acc = zero(SVector{2D, T})
    @inbounds for b in 1:nb
        acc += _transport_half(eq, Y[(b - 1) * N + p], (b - 1) * W)
    end
    return acc
end
function HyperCloudCore.wall_face(::EmitWall, eq::DiscreteTransport{D, W, T, NB, L}) where {D, W, T, NB, L}
    half = zero(SVector{2D, T})
    for b in 1:NB
        half += _transport_half(eq, State{W, T}(ntuple(_ -> one(T) / L, Val(W))), (b - 1) * W)
    end
    return EmitFace(half)
end
@inline function _emit_density(half_i::SVector{H, T}, half_w::SVector{H, T}, c::Space{D, T}, dir::Space{D, T}) where {H, D, T}
    a = zero(T); b = zero(T)
    @inbounds for d in 1:D
        if dir[d] > zero(T)
            a += c[d] * half_i[2d - 1]; b += c[d] * half_w[2d]
        else
            a += c[d] * half_i[2d];     b += c[d] * half_w[2d - 1]
        end
    end
    return (a > zero(T) && b < zero(T)) ? (-a / b, a) : (-one(T), zero(T))
end
_emit_L(::DiscreteTransport{D, W, T, NB, L}) where {D, W, T, NB, L} = L
@inline function HyperCloudCore.wall_pair_state(face::EmitFace, eq::Union{DiscreteTransport{D, W, T}, BlockOf{D, W, T}}, Ui::State{W, T}, half, c, dir) where {D, W, T}
    λ, _ = _emit_density(half, face.half, c, dir)
    return λ < zero(T) ? Ui : State{W, T}(ntuple(_ -> λ / _emit_L(HyperCloudCore._unblock(eq)), Val(W)))
end
@inline function HyperCloudCore.wall_pair_emission(face::EmitFace, eq::Union{DiscreteTransport{D, W, T}, BlockOf{D, W, T}}, Ui::State{W, T}, half, c, dir, μ) where {D, W, T}
    λ, _ = _emit_density(half, face.half, c, dir)
    return λ < zero(T) ? zero(State{W, T}) : State{W, T}(ntuple(_ -> μ[1] * λ / _emit_L(HyperCloudCore._unblock(eq)), Val(W)))
end
@inline HyperCloudCore.wall_pair_outflow(face::EmitFace, eq::DiscreteTransport{D, W, T}, half, c, dir) where {D, W, T} =
    SVector{1, T}(_emit_density(half, face.half, c, dir)[2])
@inline HyperCloudCore.wall_mass(::DiscreteTransport{D, W, T, 1}, U::State{W, T}) where {D, W, T} = SVector{1, T}(sum(U))
@inline HyperCloudCore.wall_mass(::BlockOf{D, W, T, <:DiscreteTransport}, U::State{W, T}) where {D, W, T} = sum(U)

# A wall that moves: the same emission, the pair closed in the frame of the wall. The pair then has to carry c ⋅ w n;
# the emission of this wall does not move with it, so n is the density of the particle (with the mean of the two sides
# the pair carried 3 % too much at every resolution), and a + λ b = c ⋅ w n_i gives λ. What the pairs of a particle
# need of it besides its half fluxes is its density (`EmitLocal`).
struct EmitLocal{T}
    n::T
end
HyperCloudCore.wall_local_zero(::DiscreteTransport{D, W, T}) where {D, W, T} = EmitLocal(zero(T))
@inline HyperCloudCore.wall_local_face(::EmitFace, eq::DiscreteTransport{D, W, T, 1}, Ui::State{W, T}, half, w) where {D, W, T} = EmitLocal(sum(Ui))
@inline function HyperCloudCore.wall_local_face(::EmitFace, eq::DiscreteTransport{D, W, T}, Y, N::Int, nb::Int, p::Int, half, w) where {D, W, T}
    n = zero(T)
    @inbounds for b in 1:nb
        n += sum(Y[(b - 1) * N + p])
    end
    return EmitLocal(n)
end
# (the density of the emission, what the particle sends relative to the wall, what the pair has to carry)
@inline function _emit_density(half_i::SVector{H, T}, half_w::SVector{H, T}, c::Space{D, T}, dir::Space{D, T}, n_i::T, w::Space{D, T}) where {H, D, T}
    a = zero(T); b = zero(T)
    @inbounds for d in 1:D
        if dir[d] > zero(T)
            a += c[d] * half_i[2d - 1]; b += c[d] * half_w[2d]
        else
            a += c[d] * half_i[2d];     b += c[d] * half_w[2d - 1]
        end
    end
    q = sum(c .* w) * n_i
    s = a - q
    (s > zero(T) && b < zero(T)) || return (-one(T), zero(T), q)
    return (-s / b, s, q)
end
@inline function HyperCloudCore.wall_pair_state(face::EmitFace, eq::Union{DiscreteTransport{D, W, T}, BlockOf{D, W, T}}, Ui::State{W, T}, half, c, dir,
                                                loc::EmitLocal, w) where {D, W, T}
    λ, _, _ = _emit_density(half, face.half, c, dir, loc.n, w)
    return λ < zero(T) ? Ui : State{W, T}(ntuple(_ -> λ / _emit_L(HyperCloudCore._unblock(eq)), Val(W)))
end
@inline function HyperCloudCore.wall_pair_emission(face::EmitFace, eq::Union{DiscreteTransport{D, W, T}, BlockOf{D, W, T}}, Ui::State{W, T}, half, c, dir, μ,
                                                   loc::EmitLocal, w) where {D, W, T}
    λ, _, _ = _emit_density(half, face.half, c, dir, loc.n, w)
    return λ < zero(T) ? zero(State{W, T}) : State{W, T}(ntuple(_ -> μ[1] * λ / _emit_L(HyperCloudCore._unblock(eq)), Val(W)))
end
@inline HyperCloudCore.wall_pair_outflow(face::EmitFace, eq::DiscreteTransport{D, W, T}, half, c, dir, loc::EmitLocal, w) where {D, W, T} =
    SVector{1, T}(_emit_density(half, face.half, c, dir, loc.n, w)[2])
@inline HyperCloudCore.wall_pair_target(face::EmitFace, eq::DiscreteTransport{D, W, T}, half, c, dir, loc::EmitLocal, w) where {D, W, T} =
    SVector{1, T}(_emit_density(half, face.half, c, dir, loc.n, w)[3])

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
        # misuse: the faces inside another scheme (no closure: they ran as an ordinary flux) are refused; a scheme without
        # them on a grid whose walls close their pairs is warned (ordinary ghost walls, not conservative)
        @test_throws ArgumentError GeneralRKTimeStepper(eq_f, UpwindDivergence(Float64, 1, 8, 1, :Classic, w), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        plain = scheme(8, RusanovFlux())
        @test_logs (:warn, r"no wall faces") match_mode = :any prepare_geometry!(plain, full_grid(true))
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
        # the flux pass runs in three launches (the particles away from the walls with the plain flux, the band with the
        # residual only, the layer with the faces): every particle in exactly one, the ghosts in the first
        lists = HyperCloudCore._wall_split_lists!(w, pg)
        seen = vcat((Array(parent(l[1]))[1:l[2]] for l in (lists.plain, lists.band, lists.layer))...)
        @test sort(seen) == collect(1:pg.meta.N)
        @test all(i -> role[i] == 0x00, Array(parent(lists.plain[1]))[1:lists.plain[2]]) &&
              all(i -> role[i] == 0x01, Array(parent(lists.band[1]))[1:lists.band[2]]) && lists.layer[2] == count(==(0x02), role)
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
            ts3 = GeneralRKTimeStepper(eq_f, MUSCL(Float64, 1, 8, order, MinmodLimiter(:hard), wall_faces(RusanovFlux(), eq_f, pg3)), MOOD(NoMOOD()),
                                       RK3_SSP_Tableau(Float64))
            m3 = content(pg3)
            advance!((t, d) -> ts3(eq_f, pg3, t, d), 1.0, dt)
            @test abs(content(pg3) / m3 - 1) < 1e-12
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
            advance!((t, d) -> (ts_f(eq_f, pg_f, t, d); ts_b(eq_b, pg_b, bs, t, d)), tend, dt)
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

    @testset "The KernelAbstractions CPU backend runs the same kernels" begin
        function run(backend)
            set_backend!(backend)
            try
                pg = full_grid(true)
                ts = GeneralRKTimeStepper(eq_f, scheme(8, wall_faces(RusanovFlux(), eq_f, pg)), MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
                m = content(pg)
                advance!((t, d) -> ts(eq_f, pg, t, d), 0.3, dt)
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
        pg = full_grid(true)
        sc0 = scheme(8, RusanovFlux())
        w = wall_faces(RusanovFlux(), eq_f, pg)
        sc = scheme(8, w)
        ts = GeneralRKTimeStepper(eq_f, sc, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        ts0 = GeneralRKTimeStepper(eq_f, sc0, MOOD(NoMOOD()), RK3_SSP_Tableau(Float64))
        e0 = memory_estimate(pg, ts0, sc0; particles = 1000, slots = 5000)
        e1 = memory_estimate(pg, ts, sc; particles = 1000, slots = 5000)
        # role, the tag of the moving wall, the half fluxes, the (empty) local face, six vectors of one number and one factor
        # array per stage; the partners' face vectors per slot
        @test e1.per_particle - e0.per_particle == 1 + 4 + 2 * 8 + 1 + 6 * 8 + 3 * 8
        @test e1.per_slot - e0.per_slot == 2 * 8
        reserve!(pg, ts, sc; limit = 2 * memory_estimate(pg, ts, sc).bytes)
        m = content(pg)
        advance!((t, d) -> ts(eq_f, pg, t, d), 0.2, dt)                     # (a fixed buffer that had to grow throws)
        @test abs(content(pg) / m - 1) < 1e-12 && w.role.fixed && w.rev.fixed && all(a -> a.fixed, w.host.applied)
        # block pipeline: the residuals of a launch's blocks as well
        pg_b = grid(2, true)
        bs = BlockState(eq_b, pg_b)
        set_block_states!((x, b) -> State{2, Float64}(ic(x[1], 2b - 1), ic(x[1], 2b)), bs, pg_b)
        wb = wall_faces(RusanovFlux(), eq_b, pg_b)
        scb = scheme(2, wb)
        ts_b = BlockTimeStepper(eq_b, scb, RK3_SSP_Tableau(Float64))
        eb = memory_estimate(pg_b, ts_b, bs, scb)
        reserve!(pg_b, ts_b, bs, scb; limit = 2 * eb.bytes)
        mb = content(pg_b, bs)
        advance!((t, d) -> ts_b(eq_b, pg_b, bs, t, d), 0.2, dt)
        @test abs(content(pg_b, bs) / mb - 1) < 1e-12 && wb.slot.fixed
    end

    @testset "A wall at rest whose emission is made per particle: the run of the wall at rest" begin
        # (a wall whose face depends on the gas, `wall_face_local`: the pair functions with the local face and the wall's
        # velocity zero; for the test wall they give what the plain ones give)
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
        # wall, so the density of the pair's target is not that of the gas at the wall in the limit. HyperCloud's diffuse
        # wall emits the Maxwellian at the wall's velocity and converges)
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
end
