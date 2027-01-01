# Collisionless velocity populations with quadrature weights included in each component.
# The same nodes can be laid out as a standard state or in blocks.
const HandbackCore = HyperCloudCore

@enum HandbackOrderDrop HB_KEEP_ORDER HB_DROP_ALL HB_DROP_MIXED HB_DROP_GHOSTS

struct HandbackGas{W, T, D, A <: AbstractVector{Space{D, T}}} <: HyperbolicPDE{D, W, T}
    nodes::A
    mass_nodes::Int
    order_drop::HandbackOrderDrop
end
HandbackGas(::Val{W}, nodes::A, mass_nodes = length(nodes); order_drop = HB_KEEP_ORDER) where {W, T, D, A <: AbstractVector{Space{D, T}}} =
    HandbackGas{W, T, D, A}(nodes, mass_nodes, order_drop)
HandbackCore.Adapt.adapt_structure(to, gas::HandbackGas{W}) where {W} =
    HandbackGas(Val(W), HandbackCore.Adapt.adapt(to, gas.nodes), gas.mass_nodes; gas.order_drop)

@inline HandbackCore.num_blocks(gas::HandbackGas{W}) where {W} = length(gas.nodes) ÷ W
@inline function HandbackCore.block_transport_speeds(gas::HandbackGas{W, T}, d::Int, b::Int) where {W, T}
    return State{W, T}(ntuple(@inline(k -> (@inbounds gas.nodes[(b-1)*W+k][d])), Val(W)))
end
@inline HandbackCore.transport_speeds(gas::HandbackGas, d::Int) = HandbackCore.block_transport_speeds(gas, d, 1)
HandbackCore.wall_species(::HandbackGas) = 1
@inline function handback_mass(gas::HandbackGas{W,T}, U::State, b) where {W,T}
    mass = zero(T)
    @inbounds for k in 1:W
        (b-1)*W + k <= gas.mass_nodes && (mass += U[k])
    end
    return mass
end
@inline HandbackCore.wall_mass(gas::HandbackGas, U::State) = SVector(handback_mass(gas, U, 1))
@inline HandbackCore.wall_mass(e::BlockOf{D, W, T, <:HandbackGas}, U::State) where {D, W, T} = handback_mass(e.eq, U, e.b)

struct HandbackWall{T, F, Mode, D}
    velocity::Space{D, T}
    field::F
    accommodation::T
    temperature::T
end
HandbackWall(v::Space{D, T}, mode; field = nothing, accommodation = one(T), temperature = one(T)) where {D, T} =
    HandbackWall{T, typeof(field), mode, D}(v, field, T(accommodation), T(temperature))
HandbackCore.closes_wall_pairs(op::HandbackWall) = HandbackCore.wall_closure_mode(op) === :pairwise
HandbackCore.wall_closure_mode(::HandbackWall{T, F, Mode}) where {T, F, Mode} = Mode
HandbackCore.mirror_handback_velocity(op::HandbackWall, ::HandbackGas) = op.velocity
HandbackCore.mirror_handback_support(op::HandbackWall, ::HandbackGas) =
    op.accommodation == 1 ? true : "partial accommodation is unsupported"
HandbackCore.wall_face_local(op::HandbackWall) = isnan(op.temperature)
HandbackCore.wall_velocity_field(op::HandbackWall) = op.field
HandbackCore.uses_wall_state(::HandbackWall) = true

struct HandbackFace{T, D}
    velocity::Space{D, T}
    temperature::T
    norm::T
end
@inline handback_weight(v, w, theta) = exp(-sum(abs2, v - w) / (2theta))
@inline function handback_face(gas, w, theta)
    norm = zero(theta)
    @inbounds for k in 1:gas.mass_nodes
        norm += handback_weight(gas.nodes[k], w, theta)
    end
    return HandbackFace(w, theta, norm)
end
HandbackCore.wall_face(op::HandbackWall, gas::HandbackGas) = handback_face(gas, op.velocity, op.temperature)
@inline HandbackCore.wall_local_face(face::HandbackFace, gas::HandbackGas, w::Space) =
    handback_face(gas, w, face.temperature)
@inline handback_params(face, ::Nothing) = face
@inline handback_params(face, localface) = localface
@inline function handback_eqpop(gas::HandbackGas{W, T}, b, face) where {W, T}
    return State{W, T}(ntuple(Val(W)) do k
        @inline
        v = @inbounds gas.nodes[(b - 1)*W + k]
        return handback_weight(v, face.velocity, face.temperature) / face.norm
    end)
end
@inline HandbackCore.wall_emission(face::HandbackFace, gas::HandbackGas, loc) =
    handback_eqpop(gas, 1, handback_params(face, loc))
@inline HandbackCore.wall_emission(face::HandbackFace, eq::BlockOf{D, W, T, <:HandbackGas}, loc) where {D, W, T} =
    handback_eqpop(eq.eq, eq.b, handback_params(face, loc))

@inline handback_slide(::Nothing, op, wall) = op.velocity
@inline handback_slide(field, op, wall) = first(HandbackCore._wall_sample(field, wall.position, wall.normal))
@inline function handback_ghost_halves(gas::HandbackGas{W, T}, p, b, n, face) where {W, T}
    a = zero(T)
    m = zero(T)
    @inbounds for k in 1:W
        j = (b-1)*W+k
        j <= gas.mass_nodes || continue
        v = gas.nodes[j]
        vn = dot(v, n)
        a += max(vn, zero(T)) * p[k]
        m -= min(vn, zero(T)) * handback_weight(v, face.velocity, face.temperature) / face.norm
    end
    return SVector(a, m)
end
@inline function handback_ghost(gas::HandbackGas{W, T}, U, b, normal, face, density) where {W, T}
    return State{W, T}(ntuple(Val(W)) do k
        @inline
        v = @inbounds gas.nodes[(b-1)*W+k]
        dot(v, normal) >= zero(T) ? (@inbounds U[k]) :
            density * handback_weight(v, face.velocity, face.temperature) / face.norm
    end)
end
@inline function (op::HandbackWall)(gas::HandbackGas, U::State, wall::WallPoint, Uw::State)
    face = handback_face(gas, handback_slide(op.field, op, wall), op.temperature)
    a, m = handback_ghost_halves(gas, Uw, 1, wall.normal, face)
    return handback_ghost(gas, U, 1, wall.normal, face, a / m)
end
HandbackCore.wall_reduction_type(::HandbackWall{T,F,Mode,D}, ::HandbackGas) where {T,F,Mode,D} =
    Tuple{HandbackFace{T,D}, T}
@inline function HandbackCore.block_wall_reduce(op::HandbackWall{T}, gas::HandbackGas, Y, N, nb, g, wall, Yw) where {T}
    face = handback_face(gas, handback_slide(op.field, op, wall), op.temperature)
    halves = zero(SVector{2, T})
    @inbounds for b in 1:nb
        halves += handback_ghost_halves(gas, Yw[(b-1)*N+g], b, wall.normal, face)
    end
    return (face, halves[1] / halves[2])
end
@inline HandbackCore.block_wall_apply(::HandbackWall, gas::HandbackGas, U::State, b::Int, prm, wall, Y, N, nb, g) =
    handback_ghost(gas, U, b, wall.normal, prm...)

struct HandbackSlide{T}
    speed::T
    slope::T
end
@inline (f::HandbackSlide)(x) = Space(f.speed + f.slope*x[1], zero(f.speed))

function handback_channel(gas::HandbackGas{W, T}; mode = :mirror_handback, velocity = T(0.04), field = nothing,
                          lower_velocity = zero(T), limiter = NoLimiter(), blocks = num_blocks(gas) > 1, chunk = 0,
                          cols = 8, rows = 12, jitter = zero(T), seed = 78, project = true, cap = T(4), shared = (), slot_major = false,
                          volumes = MLSVolumes(2), mood = MOOD(), streamed = true, mover = NoGridMover(),
                          flux = RusanovFlux(), low_storage = true, support = T(2.5), sides = (), plain_tolerance = nothing,
                          bottom = HandbackWall(Space(lower_velocity, zero(T)), mode),
                          top = HandbackWall(Space(field === nothing ? velocity : zero(T), zero(T)), mode; field)) where {W, T}
    h = inv(T(24))
    bcs = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(bottom), 4 => MirrorBC(top))
    for (tag, op) in enumerate(sides)
        op === nothing && continue   # (a side tag without a condition)
        bcs[tag] = op isa AbstractBoundaryCondition ? op : MirrorBC(op)
    end
    dom = get_rectangular_domain(T, (zero(T), zero(T)), (cols*h, rows*h); is_periodic = (isempty(sides), false), bc_map = bcs)
    return handback_setup(gas, dom, h; limiter, blocks, chunk, jitter, seed, project, cap, shared, slot_major,
                          volumes, mood, streamed, mover, flux, low_storage, support, plain_tolerance)
end

function handback_setup(gas::HandbackGas{W,T,D}, dom, h; limiter = NoLimiter(), blocks = num_blocks(gas) > 1, chunk = 0,
                        jitter = zero(T), seed = 78, project = true, cap = T(4), shared = (), slot_major = false, volumes = MLSVolumes(2),
                        mood = MOOD(), streamed = true, mover = NoGridMover(), flux = RusanovFlux(),
                        low_storage = true, support = T(2.5), plain_tolerance = nothing) where {W,T,D}
    pg = ParticleGrid(dom, ntuple(_ -> h, D), ExponentialWeightFunction(one(T), T(support)*h), W;
                      volume_estimator = volumes, mover, randomness = ntuple(_ -> jitter, D), rng = Random.MersenneTwister(seed))
    if slot_major
        nd = HandbackCore.with_slot_layout(pg.neighbor, pg.meta.N, HandbackCore.SlotMajorSlots)
        pg = ParticleGrid(pg.meta, pg.geometry, pg.domain, pg.core, pg.shared, nd, pg.reorder, pg.bins, pg.mover, pg.rhos)
    end
    # Forward the tolerance only when a caller gives one, so the default fixtures test the true default of `wall_faces`.
    tolerance = plain_tolerance === nothing ? (;) : (; handback_plain_tolerance = plain_tolerance)
    w = wall_faces(flux, gas, pg; blocks, shared_wall_tags = shared, cap, tolerance...)
    scheme = MUSCL(T, D, W, 2, limiter, w; streamed, conservative_plain_weights = project)
    rk = RK2_SSP_Tableau(T)
    if blocks
        stages = HandbackCore.StageBuffers(BlockOf(gas, 1), scheme, mood, rk; low_storage)
        ts = BlockTimeStepper(gas, stages, (); blocks_per_launch = chunk)
        return (; gas, pg, w, scheme, ts, bs = BlockState(gas, pg))
    end
    ts = GeneralRKTimeStepper(gas, scheme, mood, rk)
    return (; gas, pg, w, scheme, ts, bs = nothing)
end

function handback_cavity(gas::HandbackGas{W,T,D}, cells; kwargs...) where {W,T,D}
    h = inv(T(24))
    stationary = zero(Space{D,T})
    slide = setindex(stationary, T(0.04), 1)
    bcs = Dict{Int,AbstractBoundaryCondition}(
        tag => MirrorBC(HandbackWall(tag == 2D ? slide : stationary, :mirror_handback)) for tag in 1:2D)
    dom = get_rectangular_domain(T, Tuple(stationary), ntuple(i -> cells[i]*h, D); bc_map = bcs)
    return handback_setup(gas, dom, h; kwargs...)
end

function handback_init!(sim, perturbation; velocity = zero(first(sim.gas.nodes)))
    gas, pg, bs = sim.gas, sim.pg, sim.bs
    T = eltype(velocity)
    face = handback_face(gas, velocity, one(T))
    if bs === nothing
        base = handback_eqpop(gas, 1, face)
        for i in 1:pg.meta.N
            pg.rhos[i] = perturbation(pg.core.positions[i], 1, base)
        end
    else
        set_block_states!((x,b) -> perturbation(x, b, handback_eqpop(gas, b, face)), bs, pg)
    end
    return sim
end
@inline handback_step!(s, t, dt) = s.bs === nothing ? s.ts(s.gas, s.pg, t, dt) : s.ts(s.gas, s.pg, s.bs, t, dt)

# Lower the selected rows after the normal order reset. The step still uses
# MUSCL2's cached linear divergence weights and disabled MOOD.
handback_dropped(mode, boundary, p) =
    mode === HB_DROP_ALL || (mode !== HB_KEEP_ORDER && boundary) || (mode === HB_DROP_MIXED && p % 3 == 0)

for Part in (HandbackCore._StandardPart, HandbackCore._BlockStepPart, HandbackCore._ChunkE2Part)
    @eval function HandbackCore._part_begin!(pt::$Part, gas::HandbackGas, time, dt)
        invoke(HandbackCore._part_begin!, Tuple{$Part, Any, Any, Any}, pt, gas, time, dt)
        if gas.order_drop !== HB_KEEP_ORDER
            core = pt.pg.core
            for p in 1:pt.pg.meta.N
                handback_dropped(gas.order_drop, core.is_boundary[p], p) && (core.particle_orders[p] = 1)
            end
        end
        return nothing
    end
end
