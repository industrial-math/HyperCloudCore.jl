# =========================================================================
# A BLOCK STATE SPLIT OVER DEVICES (the velocity decomposition)
#
# Every device holds the whole particle cloud and a range of blocks of the state, with its own stage buffers and
# scheme. The ordinary flux of a block depends on that block alone. What couples the
# blocks are per-particle reductions (the conservative wall flux, the sources, the frame velocity, the cross-block
# admissibility of MOOD, the kinetic walls' parameters): the devices exchange their partial sums, (D + 2) N numbers
# at a time, through host buffers (summed in part order), plus the MOOD flags (an OR) and, for a kinetic wall whose
# operator reads other blocks of a ghost, the mirrored ghost rows (copied device to device; a wall whose reduction is a
# sum over the blocks exchanges its sums instead, `wall_partial_type`). The step runs in lockstep
# phases over the parts.
# =========================================================================
export BlockDevices, BlockPart, host_state, host_reduction

"""
    BlockPart(pg, ts::BlockTimeStepper, bs::BlockState; activate = nothing)

One device's share of a split block state (see [`BlockDevices`](@ref)): its grid (the whole cloud, on the device's
storage), its stepper and its state, both built for the same block range (`blocks` of [`BlockTimeStepper`](@ref) and
[`BlockState`](@ref)), and `activate`, a callable that makes the device current before the part's launches
(`() -> CUDA.device!(d)`; `nothing` for a host part or a single device).
"""
struct BlockPart{PG <: ParticleGrid, TS <: BlockTimeStepper, BS <: BlockState, F} <: _BlockStepPart
    pg::PG
    ts::TS
    bs::BS
    activate::F
    scratch::Dict{DataType, Any}    # the exchange array per partial type (a `Growable`, on the part's storage)
    rows::Dict{Any, Any}            # per wall tag (or group of tags): the gathered mirrored ghost rows of all blocks and the ghost map
end
function BlockPart(pg::ParticleGrid{D, W, T}, ts::BlockTimeStepper{D, W, T}, bs::BlockState{W, T}; activate = nothing) where {D, W, T}
    ts.blocks == bs.blocks || throw(ArgumentError("BlockPart: the stepper runs the blocks $(ts.blocks), the state holds $(bs.blocks)"))
    return BlockPart(pg, ts, bs, activate, Dict{DataType, Any}(), Dict{Any, Any}())
end
@inline _activate(pt::BlockPart) = (pt.activate === nothing || pt.activate(); nothing)
# `f(pt)` on every part with its device made current: concurrently, one task per part, when every part has its own device
# (an `activate`) and Julia runs with several threads, sequentially otherwise (host parts). In sequence the devices never
# overlapped (every launch synchronises), and two GPUs took twice as long as one. A device's current context and stream
# are task-local: a task synchronises its device before it ends (a phase can end with a plain asynchronous copy, e.g.
# the state copied out at the step's end), so the next task and the host exchanges see finished work.
_sync_device(b::KABackend) = KA.synchronize(b.backend)
_sync_device(::ExecutionBackend) = nothing
function _on_part(f::F, pt::BlockPart) where {F}
    _activate(pt)
    try
        return f(pt)
    finally
        _sync_device(get_backend())
    end
end
function _foreach_part(f::F, parts) where {F}
    if length(parts) > 1 && Threads.nthreads() > 1 && all(pt -> pt.activate !== nothing, parts)
        @sync for pt in parts
            # (the task's launches do not wait one by one, see `_sync_launch`)
            Threads.@spawn Base.ScopedValues.with(() -> _on_part(f, pt), _DEFERRED_SYNC => true)
        end
    else
        for pt in parts
            _on_part(f, pt)
        end
    end
    return nothing
end
# Peer copies may enqueue on the source's or the destination's stream. Drain all the streams
# on the issuing task before starting another phase, including when a copy throws.
function _with_peer_copies(f::F, parts) where {F}
    try
        f()
    finally
        _sync_part_streams(parts)
    end
    return nothing
end
function _sync_part_streams(parts)
    failures = nothing
    for pt in parts
        try
            _activate(pt)
            _sync_device(get_backend())
        catch err
            failures === nothing && (failures = CompositeException())
            push!(failures.exceptions, err)
        end
    end
    failures === nothing || throw(failures)
    return nothing
end
_storage(pt::BlockPart) = typeof(parent(pt.bs.data)).name.wrapper
function _part_scratch!(pt::BlockPart, ::Type{P}, n::Int) where {P}
    g = get!(pt.scratch, P) do
        scratch = Growable{P}(_storage(pt))
        scratch.exact = _exact_run(pt.pg)
        scratch
    end::Growable{P}
    ensure_capacity!(g, n)
    return g
end

"""
    BlockDevices(eq, parts::Vector{<:BlockPart})
    (devs::BlockDevices)(time, dt)
    get_time_step(devs::BlockDevices; cached_weights = true)

A block state of the block equation `eq` split over devices: `parts` hold consecutive block ranges that cover
`1:num_blocks(eq)` in order, each on its device (its storage) with the whole cloud, its stepper and its state. A step
is the step of [`BlockTimeStepper`](@ref) (the same code, over a list of parts) in lockstep over the parts, and
exchanges, through host buffers, the per-particle partial sums of the reductions and the MOOD flags, and, device to
device, the mirrored ghost rows of the kinetic walls:

- the per-particle reductions are sums over the blocks of per-block contributions: the sources' parameters
  ([`block_partial`](@ref), by default the equation's [`block_moments`](@ref)), the frame velocity of a Lagrangian
  mover and the cross-block admissibility of MOOD (the equation's `block_moments`, finalized by
  [`finalize_fluid_velocity`](@ref) and [`finalize_admissible`](@ref)); every part sums its blocks, the sums over the
  parts are formed in part order on the host. The same exchange handles the maximum state scale for `MOODk`;
- the MOOD flag pass runs per part, the flags are OR-ed over the parts, the drop pass runs on every part (the same
  orders everywhere), as does every host-side decision;
- for a kinetic wall, each part reduces a disjoint share of the ghosts in each tag or group of equal wall conditions.
  The reduction reads every block of those ghosts in global block order, then the parts exchange the resulting
  parameters. Wall application runs over each part's own blocks of all ghosts. Operators whose application reads the
  cross-block rows retain the full gather. An operator that opts out with `wall_apply_reads_blocks` receives
  `nothing` for `Y` and uses `U` for its own mirrored block. Each part then gathers rows only for its ghost share.
  With a [`wall_partial_type`](@ref) as well, the parts exchange one partial sum per ghost through the host and no rows.
- for pairwise conservative wall faces with prescribed, static faces, the parts sum incident half fluxes across
  blocks before closing the wall pairs. Then they sum the band residuals in part order and share one set of
  emission factors. Build a separate [`WallFaces`](@ref) on each part with `first_block = first(blocks)`.
  Construction checks that the parts have identical closing tags, prescribed face parameters and velocity fields.
  The first exchange after each list build checks that the ordered layer and band index lists match.

The parts' device work runs concurrently, one task per part, when every part has its own device (an `activate`) and
Julia runs with several threads (start it with at least as many threads as parts). Construct the object on the task
that uploaded the parts, or finish the uploads on their issuing tasks first. Each task synchronises its device
at the end of its phase. Partial sums, scales and flags pass through host buffers between phases. Ghost rows and
wall parameters on the row paths are copied between parts, with peer access or staging according to the array
backend. On the wall sum path, parameters pass through a host buffer by default.
The parts' grids are copies of one cloud (a `device_grid` per device; copies, not the shared arrays of
`device_grid(Array, pg)`), and each part moves its own positions and orders. Moving boundary pieces and free bodies run
on every part in lockstep: each part places the ghosts and sweeps its own cloud with its own blocks, one part after
the other. Eligible device parts query the swept region and update volumes on the device when possible (see
[`sweep_boundaries!`](@ref) for eligibility and host fallback conditions). The step checks particle counts
and checksums of the ordered geometry after each sweep, including each synchronisation sub-interval. The load on a
free body is the sum of the parts' partial stress
moments ([`block_stress_moments`](@ref)), formed on the host in part order. The parts' grids must have matching pieces
and motions, and moving pieces require a static interior (`NoGridMover`). Share the entire geometry across parts or
give each geometry independent copies of its free bodies. Multiple parts require prescribed static conservative
faces and pairwise closure. Active MOOD diagnostics are unavailable on a split state. Particle adaptivity and
reordering are single-stepper host events. Whole-state MOOD criteria are unavailable on the block pipeline. The result agrees
with the single stepper to round-off because the per-part partial sums are grouped differently.

The per-stepper `memory_estimate` and `reserve!` cover the registered buffers of each part. The split exchange
buffers have a separate footprint. `checkpoint_state` stores the global block order, and `restore_checkpoint!`
can distribute it over a different number of parts.

Boundary passes use the first part's boundary map. Every step checks that each part has the same
tags and condition objects (`===`). Update the maps together when changing a condition.
"""
struct BlockDevices{D, W, T, EQ <: HyperbolicPDE{D, W, T}, P <: BlockPart}
    pde::EQ
    parts::Vector{P}
    host::Dict{Any, Any}            # a key per exchange type: one host receive array per part and one accumulator
    ghosts::Dict{Any, Any}          # per wall tag (or group of tags): (the ghost indices, the geometry version they belong to)

    function BlockDevices{D, W, T, EQ, P}(eq::EQ, parts::Vector{P}) where {D, W, T, EQ <: HyperbolicPDE{D, W, T}, P <: BlockPart}
        _validate_block_parts(eq, parts)
        devs = new(eq, parts, Dict{Any, Any}(), Dict{Any, Any}())
        if length(parts) > 1
            p1 = first(parts)
            for bc in values(p1.pg.geometry.bc_map)
                _is_block_wall(bc, eq) || continue
                _activate(p1)
                op = _kop(p1.ts, bc)
                wall_apply_reads_blocks(op, eq) && continue
                S = wall_partial_type(op, eq)
                S === nothing || _check_wall_partial(devs, op, _keq(p1.ts, eq), S, uses_wall_state(bc.op))
            end
        end
        return devs
    end
end

BlockDevices(eq::HyperbolicPDE{D, W, T}, parts::Vector{P}) where {D, W, T, P <: BlockPart} =
    BlockDevices{D, W, T, typeof(eq), P}(eq, parts)

# A caller with the geometry, MOOD settings and flux selection can validate these options before
# building the parts or fitting their initial states. A diagnostics flag with MOOD off creates no recorder.
# Keep the legacy flags for downstream callers that validate options before constructing their steppers.
function _validate_split_options(mood::MOOD; wall_faces::Bool = false, moving_pieces::Bool = false, free_bodies::Bool = false)
    _records_mood_diagnostics(mood) &&
        throw(ArgumentError("BlockDevices: the MOOD diagnostics are not available on a split state (build the steppers without `diagnostics`)"))
    return nothing
end
_part_wall_faces(pt) = _scheme_flux(pt.ts.stages.divergence_interpolator)
_has_local_wall_faces(::WallFaces{F, SHARED, LOC}) where {F, SHARED, LOC} = LOC
_check_split_handback_faces(::Any) = nothing
function _check_split_handback_faces(walls::WallFaces)
    walls.handback === nothing || _handback_error("split block states are unsupported. Use a single BlockTimeStepper")
    return nothing
end
function _check_split_wall_faces(walls::WallFaces)
    _check_split_handback_faces(walls)
    _has_local_wall_faces(walls) &&
        throw(ArgumentError("BlockDevices: conservative wall faces across parts require prescribed static faces (moving or gas-temperature faces are unsupported)"))
    _has_shared_wall_tags(walls) &&
        throw(ArgumentError("BlockDevices: conservative wall faces across parts require pairwise closure (omit `shared_wall_tags`)"))
    return nothing
end
_split_face_fields(::Nothing) = ()
_split_face_fields(setup) = Tuple((tag, field) for (tag, field, _, _) in setup.fields)

function _check_split_face_parameters(parts)
    descriptors(pt) = _on_part(pt) do p
        w = _part_wall_faces(p)
        return Array(w.closing), Array(w.faces), _split_face_fields(w.host.field_setup)
    end
    closing, faces, fields = descriptors(first(parts))
    for k in 2:length(parts)
        tags, prescribed, other_fields = descriptors(parts[k])
        tags == closing ||
            throw(ArgumentError("BlockDevices: part $k needs the same conservative closing tags as part 1"))
        all(i -> !closing[i] || isequal(prescribed[i], faces[i]), eachindex(closing)) ||
            throw(ArgumentError("BlockDevices: part $k needs the same prescribed wall face parameters as part 1"))
        other_fields === fields ||
            throw(ArgumentError("BlockDevices: part $k needs the same conservative wall velocity fields as part 1"))
    end
    return nothing
end
function _validate_block_parts(eq, parts)
    isempty(parts) && throw(ArgumentError("BlockDevices: no parts"))
    nb = num_blocks(eq)
    first(first(parts).bs.blocks) == 1 && last(last(parts).bs.blocks) == nb ||
        throw(ArgumentError("BlockDevices: the parts must cover the blocks 1:$nb, they hold $(map(pt -> pt.bs.blocks, parts))"))
    for k in 2:length(parts)
        first(parts[k].bs.blocks) == last(parts[k - 1].bs.blocks) + 1 ||
            throw(ArgumentError("BlockDevices: the parts' blocks must be consecutive, got $(parts[k - 1].bs.blocks) then $(parts[k].bs.blocks)"))
    end
    N = first(parts).pg.meta.N
    all(pt -> pt.pg.meta.N == N && pt.bs.N[] == N, parts) || throw(ArgumentError("BlockDevices: the parts' grids and states must hold the same particles"))
    p1 = first(parts)
    w1 = _part_wall_faces(p1)
    w1 isa WallFaces && length(parts) > 1 && _check_split_wall_faces(w1)
    for (k, pt) in enumerate(parts)
        _check_split_part_handback(pt)
        _check_block_mover(pt.pg.mover)
        pt.ts.pde === eq || pt.ts.pde == eq || throw(ArgumentError("BlockDevices: every part's stepper must be built for the equation"))
        (pt.ts.stages.num_stages == p1.ts.stages.num_stages && pt.ts.stages.tableau == p1.ts.stages.tableau &&
         length(pt.ts.explicit_sources) == length(p1.ts.explicit_sources) && length(pt.ts.implicit_sources) == length(p1.ts.implicit_sources)) ||
            throw(ArgumentError("BlockDevices: the parts' steppers must share the tableau and the sources"))
        isempty(pt.bs.blocks) && throw(ArgumentError("BlockDevices: a part holds no blocks ($(pt.bs.blocks))"))
        # (the drop passes run per part and the flags are exchanged: parts with another criterion, strategy or check
        # form gave a MOOD that was silently skipped on some parts, and mixed `mood_substeps` crashed the compiler)
        (typeof(pt.ts.stages.mood) == typeof(p1.ts.stages.mood) && pt.ts.stages.mood == p1.ts.stages.mood &&
         _checks_substeps(pt.ts.stages) == _checks_substeps(p1.ts.stages)) ||
            throw(ArgumentError("BlockDevices: the parts' steppers must share the MOOD settings (criterion, strategy, `mood_substeps`)"))
        _validate_split_options(pt.ts.stages.mood)
        w = _part_wall_faces(pt)
        (w isa WallFaces) == (w1 isa WallFaces) ||
            throw(ArgumentError("BlockDevices: every part must use the same wall face closure"))
        if w isa WallFaces
            typeof(w) === typeof(w1) && isequal(w.inner, w1.inner) && w.cap == w1.cap ||
                throw(ArgumentError("BlockDevices: every part must use the same wall face closure"))
            w.first == first(pt.bs.blocks) ||
                throw(ArgumentError("BlockDevices: part $k needs wall_faces with first_block = $(first(pt.bs.blocks))"))
            k > 1 && any(p -> _part_wall_faces(p).half === w.half, view(parts, 1:(k - 1))) &&
                throw(ArgumentError("BlockDevices: build independent wall faces for every part"))
        end
        typeof(pt.pg.mover) === typeof(p1.pg.mover) && isequal(pt.pg.mover, p1.pg.mover) ||
            throw(ArgumentError("BlockDevices: part $k needs the same grid mover and parameters as part 1"))
    end
    _check_split_boundaries(parts)
    # every part owns its cloud and its sources' parameters: on a shared grid every part's drop pass lowered the orders
    # once more (MOOD silently wrong), shared parameter arrays race between the concurrent parts
    for k in 2:length(parts), j in 1:(k - 1)
        (parts[k].pg === parts[j].pg || parent(parts[k].pg.core.particle_orders) === parent(parts[j].pg.core.particle_orders)) &&
            throw(ArgumentError("BlockDevices: parts $j and $k share a grid; every part needs its own copy of the cloud (`deepcopy`, or a `device_grid` per device)"))
        any(((a, b),) -> a.params === b.params, zip((parts[k].ts.explicit_sources..., parts[k].ts.implicit_sources...),
                                                   (parts[j].ts.explicit_sources..., parts[j].ts.implicit_sources...))) &&
            throw(ArgumentError("BlockDevices: parts $j and $k share a source's parameter array; build the sources per part"))
    end
    _lagrangian_type(p1.pg.mover) && _contribution_type(block_moments, (eq,), eq) === nothing &&
        throw(ArgumentError("BlockDevices: a Lagrangian mover in the block pipeline needs the equation's `block_moments` (and `finalize_fluid_velocity`)"))
    # Setup can enqueue initial state and grid uploads on the caller's streams.
    _sync_part_streams(parts)
    w1 isa WallFaces && length(parts) > 1 && _check_split_face_parameters(parts)
    return nothing
end
# Compare the CSG structure as well as the ordered pieces: an identical piece can bound the fluid on
# either side, and the rest of the domain controls contact, clearance and which particles a sweep uncovers.
_same_split_shape(a, b) = isequal(a, b)
_same_split_shape(::Moving, ::Moving) = true   # the pieces are compared separately, with part and piece diagnostics
function _same_split_shape(a::S, b::S) where {S <: Union{UnionShape, IntersectionShape}}
    return all(((x, y),) -> _same_split_shape(x, y), zip(a.shapes, b.shapes))
end
_same_split_shape(a::ComplementShape, b::ComplementShape) = _same_split_shape(a.shape, b.shape)
_same_split_shape(a::Tagged, b::Tagged) = isequal(a.tag, b.tag) && _same_split_shape(a.shape, b.shape)
_same_split_shape(a::Translated, b::Translated) = isequal(a.offset, b.offset) && _same_split_shape(a.shape, b.shape)
_same_split_shape(a::Rotated, b::Rotated) = isequal((a.R, a.center), (b.R, b.center)) && _same_split_shape(a.shape, b.shape)

function _check_split_boundaries(parts)
    ref = first(parts).pg
    refstages = first(parts).ts.stages
    any(pt -> has_moving_pieces(pt.pg.geometry), parts) || return nothing
    ref.mover isa NoGridMover ||
        throw(ArgumentError("BlockDevices: moving pieces need a static interior cloud (NoGridMover)"))
    geometries = Base.IdSet{Any}()
    owners = IdDict{RigidBody, Int}()
    for (k, pt) in enumerate(parts)
        pg, geo = pt.pg, pt.pg.geometry
        pcs, refpcs = geo.pieces, ref.geometry.pieces
        length(pcs) == length(refpcs) ||
            throw(ArgumentError("BlockDevices: part $k needs the same moving pieces and free bodies as part 1"))
        for (i, (a, b)) in enumerate(zip(refpcs, pcs))
            prefix = "BlockDevices: moving piece $i of part $k"
            typeof(a.motion) === typeof(b.motion) ||
                throw(ArgumentError("$prefix needs the same motion type as part 1 (the same moving pieces and free bodies)"))
            isequal(a.shape, b.shape) ||
                throw(ArgumentError("$prefix needs the same shape as part 1"))
            if b.motion isa RigidBody
                if !(geo in geometries)
                    owner = get(owners, b.motion, 0)
                    owner == 0 || throw(ArgumentError("$prefix shares a rigid body already owned by a piece of part $owner. " *
                                                     "Share the entire geometry across parts or copy the body for each geometry."))
                    owners[b.motion] = k
                end
                for field in (:mass, :inertia, :com, :translate, :rotate, :gravity, :contact, :clearance,
                              :fit_degree, :V0, :W0, :times, :X, :R, :angle, :V, :Vc, :W, :acc, :wdot)
                    isequal(getfield(a.motion, field), getfield(b.motion, field)) ||
                        throw(ArgumentError("$prefix needs the same rigid-body `$field` as part 1"))
                end
            else
                isequal(a.motion, b.motion) ||
                    throw(ArgumentError("$prefix needs the same prescribed motion and parameters as part 1"))
            end
        end
        (_same_split_shape(ref.geometry.shape, geo.shape) && isequal(ref.domain, pg.domain) &&
         isequal(ref.geometry.piece_of_tag, geo.piece_of_tag)) ||
            throw(ArgumentError("BlockDevices: part $k needs the same moving domain and boundary tags as part 1"))
        isequal((ref.meta.dx, ref.meta.R, ref.neighbor.weight_func), (pg.meta.dx, pg.meta.R, pg.neighbor.weight_func)) ||
            throw(ArgumentError("BlockDevices: part $k needs the same grid spacing and weight function as part 1"))
        scheme_order(pt.ts.stages.divergence_interpolator) == scheme_order(refstages.divergence_interpolator) ||
            throw(ArgumentError("BlockDevices: part $k needs the same sweep reconstruction order as part 1"))
        pt.ts.stages.full_search_per_stage == refstages.full_search_per_stage ||
            throw(ArgumentError("BlockDevices: part $k needs the same `full_search_per_stage` setting as part 1"))
        push!(geometries, geo)
    end
    return nothing
end
# The type of the moments the cross-block admissibility exchanges: `nothing` for an equation without moments or without its
# own `finalize_admissible` (the default `true` needs no exchange). Host-only.
function _admissible_moments_type(eq)
    P = _contribution_type(block_moments, (eq,), eq)
    (P === nothing || !_overrides(finalize_admissible, Tuple{typeof(eq), P}, Tuple{HyperbolicPDE, Any})) && return nothing
    return P
end

"""
    host_state(devs::BlockDevices) -> Vector{State{W, T}}

The whole block-major state (`nb N` entries, block `b` at `(b − 1) N + 1 … b N`) gathered from the parts onto the host.
"""
function host_state(devs::BlockDevices{D, W, T}) where {D, W, T}
    N   = first(devs.parts).pg.meta.N
    out = Vector{State{W, T}}(undef, num_blocks(devs.pde) * N)
    for pt in devs.parts
        _activate(pt)
        copyto!(out, (first(pt.bs.blocks) - 1) * N + 1, parent(pt.bs.data), 1, pt.bs.nb * N)
    end
    return out
end

# =========================================================================
# THE EXCHANGES
# =========================================================================
# The host buffers of an exchange under `key` (a partial type, or `(:max, T)`): a receive buffer per part and the
# accumulator
function _host_buffers!(devs::BlockDevices, key, ::Type{P}, N::Int) where {P}
    recv, acc = get!(devs.host, key) do
        ([Vector{P}(undef, 0) for _ in devs.parts], Vector{P}(undef, 0))
    end::Tuple{Vector{Vector{P}}, Vector{P}}
    length(acc) < N && (foreach(r -> resize!(r, N), recv); resize!(acc, N))
    return recv, acc
end
# The reduction `op` over the parts (in part order, from `init`) of an array of each (`get(pt)`, one entry per particle),
# formed on the host; `_exchange!` also writes it back into every part's array. Both return the host result. The downloads
# and the uploads run concurrently, one task per device (`_foreach_part`; they went one part after the other, P transfers
# in a row over the host's links); the sum is formed on the host in part order as before: bit-identical.
function _host_reduce!(op::O, devs::BlockDevices, key, ::Type{P}, init, get::F, N::Int) where {O, P, F}
    recv, acc = _host_buffers!(devs, key, P, N)
    _foreach_part(pt -> copyto!(recv[_part_index(devs, pt)], 1, get(pt), 1, N), devs.parts)
    fill!(view(acc, 1:N), init)
    for r in recv
        @inbounds for i in 1:N
            acc[i] = op(acc[i], r[i])
        end
    end
    return acc
end
function _exchange!(op::O, devs::BlockDevices, key, ::Type{P}, init, get::F, N::Int) where {O, P, F}
    acc = _host_reduce!(op, devs, key, P, init, get, N)
    _foreach_part(pt -> copyto!(get(pt), 1, acc, 1, N), devs.parts)
    return acc
end
_part_index(devs::BlockDevices, pt) = findfirst(p -> p === pt, devs.parts)::Int
# The sum of the parts' exchange arrays of type `P` (`pt.scratch[P]`), the maximum of a real array, the OR of a Bool array
_exchange_sum!(devs::BlockDevices, ::Type{P}, N::Int) where {P} =
    _exchange!(+, devs, P, P, zero(P), pt -> parent(pt.scratch[P]::Growable{P}), N)
_exchange_max!(devs::BlockDevices{D, W, T}, get::F, N::Int) where {D, W, T, F} = _exchange!(max, devs, (:max, T), T, zero(T), get, N)
_exchange_or!(devs::BlockDevices, get::F, N::Int) where {F} = _exchange!(|, devs, Bool, Bool, false, get, N)

# Conservative faces exchange only the layer's incident halves and the band's per-species residuals. Every part
# retains its local residual for partial MOOD passes, where unchanged rows still contribute to the global sum.
@inline _wall_pack_body!(j, compact, values, list) = (@inbounds compact[j] = values[list[j]]; nothing)
@inline _wall_unpack_body!(j, values, compact, list) = (@inbounds values[list[j]] = compact[j]; nothing)
_face_list(pt, name) = getproperty(_wall_split_lists!(_part_wall_faces(pt), pt.pg), name)
# The geometry pass replaces the cached lists on a rebuild. Compare their active prefixes on the
# host once per set of lists, before any compact pack or upload uses their positions interchangeably.
function _check_split_face_lists!(devs, parts)
    checked = get(devs.host, :face_lists, nothing)
    if checked !== nothing
        matching = all(eachindex(parts)) do k
            lists = _part_wall_faces(parts[k]).host.split
            lists !== nothing && checked[k].value === lists
        end
        matching && return nothing
    end

    read_lists(pt) = _on_part(pt) do p
        lists = _wall_split_lists!(_part_wall_faces(p), p.pg)
        map(((g, n),) -> Array(view(parent(g), 1:n)), (lists.layer, lists.near))
    end
    layer, near = read_lists(first(parts))
    for k in 2:length(parts)
        other_layer, other_near = read_lists(parts[k])
        layer == other_layer ||
            throw(ArgumentError("BlockDevices: part $k needs the same ordered conservative wall layer indices as part 1"))
        near == other_near ||
            throw(ArgumentError("BlockDevices: part $k needs the same ordered conservative wall band indices as part 1"))
    end
    devs.host[:face_lists] = [WeakRef(_part_wall_faces(pt).host.split) for pt in parts]
    return nothing
end
function _reduce_face_list!(devs::BlockDevices, parts, field, name, ::Type{S}) where {S}
    _check_split_face_lists!(devs, parts)
    n = last(_face_list(first(parts), name))
    n == 0 && return S[]
    _foreach_part(parts) do pt
        list, _ = _face_list(pt, name)
        foreach_particle(_wall_pack_body!, get_backend(), n,
            (_wall_sums!(pt, S, n), getproperty(_part_wall_faces(pt), field), list))
    end
    return _host_reduce!(+, devs, (:face, field, S), S, zero(S), pt -> parent(_wall_sums(pt, S)), n)
end
function _upload_face_list!(pt, dest, list, n, values::Vector{S}) where {S}
    n == 0 && return nothing
    compact = _wall_sums!(pt, S, n)
    copyto!(parent(compact), 1, values, 1, n)
    foreach_particle(_wall_unpack_body!, get_backend(), n, (dest, compact, list))
    return nothing
end
function _parts_flux!(devs::BlockDevices, parts, eq, i, t_i, full, N, faces::WallFaces)
    _check_split_handback_faces(faces)
    length(parts) == 1 && return _parts_flux!(_NoExchange(), parts, eq, i, t_i, full, N, faces)
    any(pt -> (h = _part_wall_faces(pt).host; h !== nothing && h.trace !== nothing), parts) &&
        throw(ArgumentError("wall mass tracing requires a single-device block state"))
    _foreach_part(parts) do pt
        ts, pg = pt.ts, pt.pg
        interp = ts.stages.divergence_interpolator
        prepare_geometry!(interp, pg)
        nb = _num_local(ts)
        _wall_before_flux!(_scheme_flux(interp), _keq(ts, eq), _call_table(ts, eq), pg,
            parent(_part_stage(pt, i)), nb, _launch_width(ts, nb), ts.stages.work.dirty, full)
    end
    halves = _reduce_face_list!(devs, parts, :half, :layer, eltype(faces.half))
    _foreach_part(parts) do pt
        _upload_face_list!(pt, _part_wall_faces(pt).half, _face_list(pt, :layer)..., halves)
        ts = pt.ts
        _launch_flux!(get_backend(), ts, _keq(ts, eq), _call_table(ts, eq), pt.pg, i, t_i, full,
            N, _num_local(ts), nothing, nothing, Val(false))
    end
    residual = _reduce_face_list!(devs, parts, :resid, :near, eltype(faces.resid))
    leader = first(parts)
    _on_part(leader) do pt
        walls = _part_wall_faces(pt)
        total = _wall_sums!(pt, eltype(walls.resid), N; key = :face_total_residual)
        _upload_face_list!(pt, total, _face_list(pt, :near)..., residual)
        _wall_factors!(walls, pt.pg, UInt(i), pt.ts.stages.work.dirty, full, total)
        list, n = _face_list(pt, :layer)
        compact = _wall_sums!(pt, eltype(walls.mu), n)
        foreach_particle(_wall_pack_body!, get_backend(), n, (compact, walls.mu, list))
        # Hand off the one set of finalized factors. This host accumulator is free after the residual upload.
        n > 0 && copyto!(residual, 1, parent(compact), 1, n)
    end
    # A changed factor can extend MOOD's dirty region past the particles whose fluxes were recomputed.
    full || _exchange_or!(devs, pt -> parent(pt.ts.stages.work.dirty), N)
    _foreach_part(parts) do pt
        walls = _part_wall_faces(pt)
        pt === leader || _upload_face_list!(pt, walls.mu, _face_list(pt, :layer)..., residual)
        ts = pt.ts
        _launch_wall_emission!(get_backend(), ts, _keq(ts, eq), _call_table(ts, eq), pt.pg, i, N, _num_local(ts), walls)
    end
    return nothing
end

# Kernel bodies (see Backend.jl) of the exchanged reductions: the sum of the per-block contributions over the part's `nb`
# blocks (global block indices `off + 1 … off + nb`), and the finalization from the sums over the parts
@inline function _block_partial_body!(p, out, st, eq, Y, N, nb, off, is_boundary)
    is_boundary[p] && return nothing
    out[p] = _sum_blocks(block_partial, (st, eq), Y, N, nb, off, p)
    return nothing
end
@inline function _block_finalize_body!(p, params, st, sums, pg, is_boundary, t, dt_coeff)
    is_boundary[p] && return nothing
    params[p] = finalize_reduction(st, sums[p], dt_coeff, p, pg, t)
    return nothing
end
@inline function _velocity_partial_body!(p, out, eq, Y, N, nb, off, is_boundary)
    is_boundary[p] && return nothing
    out[p] = _sum_blocks(block_moments, (eq,), Y, N, nb, off, p)
    return nothing
end
@inline function _velocity_finalize_body!(p, w, eq, sums, alpha, is_boundary, zero_space)
    w[p] = is_boundary[p] ? zero_space : alpha * finalize_fluid_velocity(eq, sums[p])
    return nothing
end
@inline function _admissible_partial_body!(p, out, eq, Y, N, nb, off, is_boundary, dirty, full)
    (is_boundary[p] || !(full || dirty[p])) && return nothing
    out[p] = _sum_blocks(block_moments, (eq,), Y, N, nb, off, p)
    return nothing
end
@inline function _admissible_finalize_body!(p, triggered, eq, sums, is_boundary, dirty, full)
    (is_boundary[p] || !(full || dirty[p])) && return nothing
    finalize_admissible(eq, sums[p]) || (triggered[p] = true)
    return nothing
end
# (`off`: the place of the part's first block in the rows of all blocks)
@inline function _gather_rows_body!(q, rows, S, ghost_idx, N, ng, off)
    b = (q - 1) ÷ ng + 1
    j = (q - 1) % ng + 1
    @inbounds rows[off + q] = S[(b - 1) * N + ghost_idx[j]]
    return nothing
end

# The ghosts of a tag or a group of tags (host indices), cached by the geometry version of the first part's grid, with
# the per-part device copies of the index list and of the map particle → position in the list
function _ghost_list!(devs::BlockDevices, tag, N::Int)
    pt1 = first(devs.parts)
    pg1 = pt1.pg
    v   = pg1.meta.geometry_version
    cached = get(devs.ghosts, tag, nothing)
    cached !== nothing && cached[2] == v && return cached[1]::Vector{Int}
    _activate(pt1)
    isb  = Array(view(pg1.core.is_boundary, 1:N))
    tags = Array(view(pg1.core.tags, 1:N))
    list = findall(i -> isb[i] && tags[i] in tag, 1:N)       # (`in` an integer: equality)
    gmap = zeros(Int, N)
    for (j, g) in enumerate(list)
        gmap[g] = j
    end
    _foreach_part(devs.parts) do pt
        AT = _storage(pt)
        E = eltype(parent(pt.ts.ghost_scratch))
        rows = (Growable{E}(AT), Growable(adapt(AT, list)), Growable(adapt(AT, gmap)), Growable{E}(AT))
        foreach(g -> g.exact = pt.ts.donors.exact, rows)     # (a run that cannot grow, `_exact_sizes!`)
        pt.rows[tag] = rows
    end
    devs.ghosts[tag] = (list, v)
    return list
end
# Scratches gathered into the rows of all blocks of every part (`slots`: pairs of the place in `pt.rows[tag]` and the
# scratch `get(pt)`): every part gathers its blocks' rows into its own arrays (concurrently on several devices), then
# copies the other parts' rows from theirs, device to device (`nb × ghosts` states per part and scratch; through host
# buffers these were a download and `nb × ghosts` uploads per part, the largest host cost of a split step). Both
# scratches of a wall go in the same two phases. (A name of its own: a method of `_gather_ghost_rows!` with the slot
# and the scratch as arguments was ambiguous with the one below for a single tag, an `Int`: every split step with a wall
# that runs alone failed.)
function _gather_rows_slots!(devs::BlockDevices, tag, N::Int, slots::Tuple)
    list = _ghost_list!(devs, tag, N)
    ng   = length(list)
    nb   = num_blocks(devs.pde)
    ng == 0 && return nothing
    _foreach_part(devs.parts) do pt
        idx = pt.rows[tag][2]
        for (slot, get) in slots
            rows = pt.rows[tag][slot]
            ensure_capacity!(rows, nb * ng)
            foreach_particle(_gather_rows_body!, get_backend(), pt.bs.nb * ng, (rows, get(pt), idx, N, ng, (first(pt.bs.blocks) - 1) * ng))
        end
    end
    _with_peer_copies(devs.parts) do
        for pt in devs.parts, src in devs.parts
            src === pt && continue
            _activate(pt)
            off = (first(src.bs.blocks) - 1) * ng
            for (slot, _) in slots
                copyto!(parent(pt.rows[tag][slot]), off + 1, parent(src.rows[tag][slot]), off + 1, src.bs.nb * ng)
            end
        end
    end
    return nothing
end
_ghost_rows(pt::BlockPart, tag, N::Int, ng::Int) = (r = pt.rows[tag]; _GhostRows(parent(r[1]), parent(r[3]), N, ng))
_ghost_rows_w(pt::BlockPart, tag, N::Int, ng::Int) = (r = pt.rows[tag]; _GhostRows(parent(r[4]), parent(r[3]), N, ng))

# =========================================================================
# THE STEP: the phases of the block step in lockstep over the parts (`_step_parts!`, BlockStepper.jl), with the
# exchanges below where a phase reduces over all blocks of a particle
# =========================================================================
function (devs::BlockDevices{D, W, T})(time::Real, dt::T) where {D, W, T}
    _check_split_bc_maps(devs.parts)
    # Map agreement makes the first part's selection authoritative for all parts.
    _check_split_part_handback(first(devs.parts))
    foreach(pt -> _check_wall_field_step!(_part_wall_faces(pt), devs.pde, pt.pg), devs.parts)
    if _CHUNK_E2[] && length(devs.parts) == 1
        pt = only(devs.parts)
        plan = _storage_plan(pt.ts, pt.pg)
        if plan !== nothing
            _activate(pt)
            # Use the same stage storage as a whole-state step. Source and wall exchanges still use the BlockPart.
            return _step_parts!(devs, (_OnePart(pt.pg, pt.ts, pt.bs, plan),), devs.pde, time, dt)
        end
    end
    geom = first(devs.parts).pg.geometry
    has_moving_pieces(geom) && return _step_moving_parts!(devs, time, dt, has_free_bodies(geom))
    return _step_parts!(devs, devs.parts, devs.pde, time, dt)
end

# Read the map through the concrete part type, even for a Vector{BlockPart}.
_part_bc_map(pt::BlockPart) = pt.pg.geometry.bc_map
function _check_split_part_handback(pt::BlockPart)
    _check_split_handback(pt.pg)
    return _check_split_handback_faces(_part_wall_faces(pt))
end

function _check_split_bc_maps(parts)
    ref = _part_bc_map(first(parts))::Dict{Int, AbstractBoundaryCondition}
    for k in 2:length(parts)
        bcs = _part_bc_map(parts[k])::Dict{Int, AbstractBoundaryCondition}
        bcs === ref && continue
        length(bcs) == length(ref) ||
            throw(ArgumentError("BlockDevices: part $k needs the same boundary tags as part 1"))
        for (tag, bc) in ref
            get(bcs, tag, nothing) === bc ||
                throw(ArgumentError("BlockDevices: part $k needs the same boundary condition as part 1 for tag $tag"))
        end
    end
    return nothing
end

# =========================================================================
# MOVING PIECES AND FREE BODIES: the moving-boundary machinery of the single stepper on every part, in lockstep
#
# Every part holds the whole cloud, so nothing of the moving boundaries is split: the sync of the pieces before the step,
# the ghost placement and the neighbour searches of the stages (`_part_stage_geometry!`, `_part_end!`) and the sweep after
# the step run on every part, each remapping its own blocks. What a sweep removes and inserts follows from the positions,
# volumes, flags, neighbour lists and the pieces' poses, which are the same on every part as long as the clouds are; the
# states enter only the reconstruction of the inserted particles, block by block as in the single stepper. The clouds are
# compared after every sweep. The one new reduction over all blocks is the load on a free body.
# =========================================================================
function _step_moving_parts!(devs::BlockDevices{D, W, T}, time, dt::T, bodies::Bool) where {D, W, T}
    parts = devs.parts
    for pt in parts                                         # (before the sync, which remaps the states)
        pt.bs.N[] == pt.pg.meta.N ||
            throw(ArgumentError("BlockDevices: the state of the blocks $(pt.bs.blocks) was set for $(pt.bs.N[]) particles, the part's grid has $(pt.pg.meta.N)"))
    end
    max_order = scheme_order(first(parts).ts.stages.divergence_interpolator)
    _sync_split_boundaries!(devs, T(time), max_order)
    _step_parts!(devs, parts, devs.pde, time, dt, bodies ? _part_stress_moments! : nothing)
    _parts_sweep!(devs, "sweep of the moving pieces", time + dt) do pt
        _with_block_vectors(v -> sweep_boundaries!(pt.pg, time + dt, max_order; states = v), pt.bs, pt.pg)
    end
    return nothing
end

# Catch a disagreement while it exists, even if a later sub-interval would produce the same cloud again.
function _sync_split_boundaries!(devs::BlockDevices, t::T, max_order) where {T}
    ref = first(devs.parts).pg
    t0, tsweep = ref.meta.boundary_time, ref.meta.sweep_time
    n = _boundary_sync_steps(ref, t)
    for k in 2:length(devs.parts)
        pg = devs.parts[k].pg
        (pg.meta.boundary_time == t0 && pg.meta.sweep_time == tsweep && _boundary_sync_steps(pg, t) == n) ||
            throw(ErrorException("BlockDevices: part $k disagrees with part 1 on the boundary synchronisation interval " *
                                 "at t = $t. Start with copies of one cloud at the same time."))
    end
    n == 0 && return _check_same_cloud(devs, "sync of the moving pieces", t)
    # Keep a part's remapped blocks on the host for the whole sync, with one download and upload if needed.
    states = map(pt -> _LazyStates(() -> _block_vectors(pt.bs)), devs.parts)
    try
        for k in 1:n
            tk = _boundary_sync_time(t0, t, k, n)
            for (pt, st) in zip(devs.parts, states)
                _on_part(p -> _sync_boundary_interval!(p.pg, tk, max_order, st), pt)
            end
            _check_same_cloud(devs, "sync of the moving pieces", tk)
        end
    finally
        for (pt, st) in zip(devs.parts, states)
            _on_part(p -> _finish_block_vectors!(p.bs, p.pg, st), pt)
        end
    end
    return nothing
end

# Sweep one part at a time: shape evaluations run on the host and the parts of a `device_grid`
# share the geometry. Then compare the clouds.
function _parts_sweep!(f::F, devs::BlockDevices, what::String, t) where {F}
    foreach(pt -> _on_part(f, pt), devs.parts)
    _check_same_cloud(devs, what, t)
    return nothing
end

# The guard of the lockstep: per part the counts and a checksum of the bits of every particle's position, volume, wall
# geometry, tag and flag. The hash includes the particle index. Summing with wrap-around removes any dependence on the
# device's reduction order. One kernel writes to the grid's integer scratch and one reduction runs per part.
@inline function _mix64(h::UInt64)
    h = (h ⊻ (h >> 30)) * 0xbf58476d1ce4e5b9
    h = (h ⊻ (h >> 27)) * 0x94d049bb133111eb
    return h ⊻ (h >> 31)
end
@inline _hash_float(h::UInt64, x::AbstractFloat) = _mix64(h ⊻ UInt64(reinterpret(Unsigned, x)))
@inline function _cloud_hash_body!(p, out, X, V, tags, is_boundary, normals, wall_distances, wall_curvatures)
    @inbounds begin
        h = foldl(_hash_float, Tuple(X[p]); init = _mix64(p % UInt64))
        h = _hash_float(h, V[p])
        h = _hash_float(h, wall_distances[p])
        h = foldl(_hash_float, Tuple(normals[p]); init = h)
        h = foldl(_hash_float, Tuple(wall_curvatures[p]); init = h)
        h = _mix64(h ⊻ ((tags[p] % UInt64) << 1) ⊻ (is_boundary[p] % UInt64))
        out[p] = h % Int
    end
    return nothing
end
function _cloud_checksum(pg::ParticleGrid)
    N, c = pg.meta.N, pg.core
    N == 0 && return 0
    buf = pg.shared.int_buffer
    ensure_capacity!(buf, N)
    foreach_particle(_cloud_hash_body!, get_backend(), N, (buf, c.positions, c.volumes, c.tags, c.is_boundary,
                                                           c.normals, c.wall_distances, c.wall_curvatures))
    return sum(view(parent(buf), 1:N))
end
function _check_same_cloud(devs::BlockDevices, what::String, t = nothing)
    length(devs.parts) == 1 && return nothing
    clouds = map(pt -> _on_part(p -> (p.pg.meta.N, p.pg.meta.N_ghost, _cloud_checksum(p.pg)), pt), devs.parts)
    k = findfirst(!=(first(clouds)), clouds)
    k === nothing && return nothing
    when = t === nothing ? "during $what" : "after the $what at t = $t"
    throw(ErrorException("BlockDevices: the parts' clouds differ $when: " *
                         "$(_cloud_difference(devs.parts[1], devs.parts[k], k)). Every part sweeps its own copy of the cloud and must " *
                         "take the same decisions, so the run cannot go on. A grid was changed on one part only, the parts' " *
                         "pieces move differently, or a device's neighbour search or ghost placement is not reproducible."))
end
# What differs, for the message: the counts, else the first particle of the first array that differs
function _cloud_difference(p1::BlockPart, pk::BlockPart, k::Int)
    m1, mk = p1.pg.meta, pk.pg.meta
    (m1.N, m1.N_ghost) == (mk.N, mk.N_ghost) ||
        return "part 1 holds $(m1.N) particles ($(m1.N_ghost) ghosts), part $k $(mk.N) ($(mk.N_ghost) ghosts)"
    for name in (:is_boundary, :tags, :positions, :volumes, :wall_distances, :normals, :wall_curvatures)
        a, b = map(pt -> _on_part(p -> Array(view(getproperty(p.pg.core, name), 1:m1.N)), pt), (p1, pk))
        i = findfirst(i -> a[i] !== b[i], 1:m1.N)
        i === nothing || return "the $name of parts 1 and $k first differ at particle $i of $(m1.N) ($(a[i]) and $(b[i]))"
    end
    return "the checksums of parts 1 and $k"
end

# Every part has the same ordered cloud. Select donors on the first part, then form each part's
# compact partial stresses using those indices. Sum over the parts in the original order.
_part_stress_moments!(out, ids, n, pt::_BlockStepPart, eq) =
    _part_load_moments!(out, ids, n, pt, eq, parent(_part_stage(pt, 1)))
_part_state_stress!(out, ids, n, pt::BlockPart, eq) =
    _part_load_moments!(out, ids, n, pt, eq, _part_state(pt))

function _part_load_moments!(out, ids, n, pt, eq, Y)
    foreach_particle(_load_block_stress!, get_backend(), n,
                     (out, ids, Y, _keq(pt.ts, eq), pt.pg.meta.N, _num_local(pt.ts), _block_offset(pt.ts)))
end

function _split_compact_load(moments!, devs::BlockDevices, parts, eq, load, tags, scratch)
    p1 = first(parts)
    pg = p1.pg
    rows, bytes = _on_part(p -> _load_donors!(scratch, p.pg, load, tags), p1)
    n = length(rows)
    S = eltype(scratch.moments)
    n == 0 && return _finish_compact_load(eq, pg, load, rows, S[], bytes)
    ids = first.(rows)
    _foreach_part(parts) do pt
        dst = pt.pg.shared.int_buffer
        ensure_capacity!(dst, n)
        copyto!(dst, 1, ids, 1, n)
        moments!(_part_scratch!(pt, S, n), dst, n, pt, eq)
    end
    values = _host_reduce!(+, devs, (:load, S), S, zero(S), pt -> parent(pt.scratch[S]::Growable{S}), n)
    return _finish_compact_load(eq, pg, load, rows, values, bytes + n * sizeof(S) * length(parts))
end

function _advance_bodies_from_load!(devs::BlockDevices, parts, eq, time, dt, moments!::F) where {F}
    p1 = first(parts)
    first_geom = p1.pg.geometry
    stressed = stress_moments_type(eq) !== nothing
    loads = map(first_geom.pieces) do pc
        (pc.motion isa RigidBody && stressed) || return nothing
        quad = _body_quadrature(p1.pg, pc, time)
        tags = findall(==(quad.piece), first_geom.piece_of_tag) .- 1
        scratch = _on_part(p -> _body_scratch!(eq, p.pg), p1)
        result = _split_compact_load(moments!, devs, parts, eq, quad, tags, scratch)
        (result.force, result.torque)
    end
    advanced = Base.IdSet{Any}()
    for pt in parts
        geom = pt.pg.geometry
        geom in advanced && continue
        push!(advanced, geom)
        load = stressed ? (pc -> loads[findfirst(p -> p === pc, geom.pieces)]) : nothing
        _advance_bodies!(pt.pg, time, dt, load)
    end
    return nothing
end

function patch_load(devs::BlockDevices, patch::PatchLoad)
    p1 = first(devs.parts)
    N = p1.pg.meta.N
    next_block = 1
    for (k, pt) in enumerate(devs.parts)
        pt.pg.meta.N == pt.bs.N[] == N && length(pt.bs.data) >= N * pt.bs.nb ||
            throw(ArgumentError("patch_load: part $k's grid and block state must hold $N particles"))
        pt.ts.blocks == pt.bs.blocks && pt.bs.nb == length(pt.bs.blocks) &&
            first(pt.bs.blocks) == next_block && pt.bs.nb > 0 ||
            throw(ArgumentError("patch_load: part $k's stepper and state must hold the same consecutive blocks starting at $next_block"))
        next_block += pt.bs.nb
    end
    next_block == num_blocks(devs.pde) + 1 || throw(ArgumentError("patch_load: the parts must hold all blocks"))
    _check_same_cloud(devs, "the patch load")
    load = _patch_quadrature(p1.pg, patch)
    scratch = _on_part(p -> _patch_scratch(devs.pde, p.pg), p1)
    result = _split_compact_load(_part_state_stress!, devs, devs.parts, devs.pde, load, patch.tag, scratch)
    checksums = N > 0 && length(devs.parts) > 1 ? length(devs.parts) * sizeof(Int) : 0
    return (; result..., host_bytes = result.host_bytes + checksums)
end

_exchange_part(::BlockDevices, pt::BlockPart) = pt
_exchange_part(devs::BlockDevices, ::_ChunkE2Part) = only(devs.parts)

# The reduction of source `n` (explicit or implicit) at the stage array of index `i`: the partials over every part's
# blocks, the sum, the parameters on every part
function _reduce_source!(devs::BlockDevices, parts, eq, which::Val, n::Int, i::Int, t_i, dt_coeff, mask::Nothing = nothing)
    N  = first(parts).pg.meta.N
    P  = _contribution_type(block_partial, (_part_source(first(parts), which, n).term, eq), eq)
    _foreach_part(parts) do pt
        st  = _part_source(pt, which, n)
        buf = _part_scratch!(_exchange_part(devs, pt), P, N)
        foreach_particle(_block_partial_body!, get_backend(), N,
            (buf, st.term, _keq(pt.ts, eq), parent(_part_stage(pt, i)), N, _num_local(pt.ts), _block_offset(pt.ts), pt.pg.core.is_boundary))
    end
    _exchange_sum!(devs, P, N)
    _foreach_part(parts) do pt
        st = _part_source(pt, which, n)
        ensure_capacity!(st.params, N)
        foreach_particle(_block_finalize_body!, get_backend(), N,
            (st.params, st.term, _exchange_part(devs, pt).scratch[P], pt.pg, pt.pg.core.is_boundary, t_i, dt_coeff))
    end
    return nothing
end

# The part's scratch stores rows for its boundary particles, read through the particle-to-row map.
function _part_ghost_rows(pt::BlockPart, scratch, N::Int)
    gmap, ng = _ghost_rows!(pt.ts, pt.pg)
    return _GhostRows(parent(scratch), parent(gmap), N, ng)
end
# A kinetic wall on a split state: the mirrored ghost rows of all blocks of the tag (or group of tags), gathered from
# the parts and given to every part
function _gather_ghost_rows!(devs::BlockDevices, parts, tag, N::Int, wall_state::Bool)
    rows = (1, pt -> _part_ghost_rows(pt, pt.ts.ghost_scratch, N))
    _gather_rows_slots!(devs, tag, N, wall_state ? (rows, (4, pt -> _part_ghost_rows(pt, pt.ts.ghost_scratch_w, N))) : (rows,))
    return nothing
end
function _wall_rows(devs::BlockDevices, part::_BlockStepPart, bc::MirrorBC, tag, N::Int)
    pt = _exchange_part(devs, part)
    ng = length(devs.ghosts[tag][1])
    return (_ghost_rows(pt, tag, N, ng), uses_wall_state(bc.op) ? _ghost_rows_w(pt, tag, N, ng) : nothing)
end

# The reduction of a kinetic wall split over the parts by ghosts: part `k` reduces the `k`-th of `P` consecutive shares
# of the tag's ghost list (`_ghost_share`) and hands its parameters to the other parts (a copy of the particle range
# of its share, device to device); every part then applies the wall to its blocks of all ghosts. Each ghost's reduction
# reads the same rows in the same order as on one part: bit-identical, and the reduction (a loop over all blocks per
# ghost, which every part repeated) is divided by P. An operator whose application does not read the rows
# (`wall_apply_reads_blocks(op, eq) == false`, e.g. a fully diffuse wall) gets the rows of all blocks for the part's
# share of the ghosts only: the rows held and copied per part fall from 2 × nb × ghosts to 2 × nb × ghosts / P (plus a
# send buffer of the part's blocks, the size of its own ghost scratches).
_ghost_share(ng::Int, P::Int, k::Int) = (div((k - 1) * ng, P) + 1):div(k * ng, P)
# Per part and tag: the share's particle indices, the map particle → row in the share (0 elsewhere), and the send and
# receive rows of the two slots (mirrored fit, wall-point state), cached by geometry version and share range. A part
# can be reused in a new split with the same cloud and a different share of the ghosts.
function _share_data!(devs::BlockDevices, tag, N::Int)
    list = _ghost_list!(devs, tag, N)
    v = devs.ghosts[tag][2]
    P = length(devs.parts)
    for (k, pt) in enumerate(devs.parts)
        r = _ghost_share(length(list), P, k)
        c = get(pt.rows, (:share, tag), nothing)
        c !== nothing && c.v == v && c.r === r && continue
        gmap = zeros(Int, N)
        for (j, g) in enumerate(view(list, r))
            gmap[g] = j
        end
        pt.rows[(:share, tag)] = _on_part(pt) do part
            AT = _storage(part)
            E = eltype(parent(part.ts.ghost_scratch))
            mk(x) = (g = Growable(adapt(AT, x)); g.exact = part.ts.donors.exact; g)
            mkE() = (g = Growable{E}(AT); g.exact = part.ts.donors.exact; g)
            (; v, r, list = mk(list[r]), gmap = mk(gmap), send = (mkE(), mkE()), recv = (mkE(), mkE()))
        end
    end
    return list
end
# (work item `q`: block `b` of the part, ghost `j` of the list; its share `k` holds the list positions `lo + 1 … lo + nk`,
# and the part's rows of share `k` start after those of the shares before it, `nbl × lo`)
@inline function _gather_share_body!(q, rows, S, ghost_idx, N, ng, P, nbl)
    b = (q - 1) ÷ ng + 1
    j = (q - 1) % ng + 1
    k = 1
    while div(k * ng, P) < j
        k += 1
    end
    lo = div((k - 1) * ng, P)
    nk = div(k * ng, P) - lo
    @inbounds rows[nbl * lo + (b - 1) * nk + (j - lo)] = S[(b - 1) * N + ghost_idx[j]]
    return nothing
end
# The rows of all blocks for every part's share of the ghosts (`slots`: pairs of the slot 1 or 2 and the scratch
# `get(pt)`): every part gathers its blocks' rows of every share into its send rows (one launch per slot), then every part
# copies its share's rows from the parts, device to device
function _gather_share_rows!(devs::BlockDevices, tag, N::Int, slots::Tuple)
    list = _share_data!(devs, tag, N)
    ng, P, nb = length(list), length(devs.parts), num_blocks(devs.pde)
    ng == 0 && return nothing
    _foreach_part(devs.parts) do pt
        idx = pt.rows[tag][2]
        c = pt.rows[(:share, tag)]
        for (slot, get) in slots
            ensure_capacity!(c.send[slot], pt.bs.nb * ng)
            foreach_particle(_gather_share_body!, get_backend(), pt.bs.nb * ng, (c.send[slot], get(pt), idx, N, ng, P, pt.bs.nb))
        end
    end
    _with_peer_copies(devs.parts) do
        for pt in devs.parts
            c = pt.rows[(:share, tag)]
            nk = length(c.r)
            nk == 0 && continue
            _activate(pt)
            for (slot, _) in slots
                ensure_capacity!(c.recv[slot], nb * nk)
            end
            for src in devs.parts, (slot, _) in slots
                copyto!(parent(c.recv[slot]), (first(src.bs.blocks) - 1) * nk + 1, parent(src.rows[(:share, tag)].send[slot]),
                        src.bs.nb * (first(c.r) - 1) + 1, src.bs.nb * nk)
            end
        end
    end
    return nothing
end
# The rows a part reduces its share of the ghosts from: the share's rows (stride the share), or the rows of all ghosts
function _share_rows(devs::BlockDevices, pt::BlockPart, bc::MirrorBC, tag, N::Int, shared::Bool)
    shared || return _wall_rows(devs, pt, bc, tag, N)
    c = pt.rows[(:share, tag)]
    nk = length(c.r)
    return (_GhostRows(parent(c.recv[1]), parent(c.gmap), N, nk),
            uses_wall_state(bc.op) ? _GhostRows(parent(c.recv[2]), parent(c.gmap), N, nk) : nothing)
end
# Every share's wall parameters (`getp(pt)`, one entry per particle) to the other parts, device to device: the particle
# range of the share in the ghost `list`, which is sorted
function _copy_wall_params!(getp::F, parts, list) where {F}
    _with_peer_copies(parts) do
        for (k, src) in enumerate(parts)
            r = _ghost_share(length(list), length(parts), k)
            isempty(r) && continue
            lo, hi = list[first(r)], list[last(r)]
            for dst in parts
                dst === src && continue
                _activate(dst)
                copyto!(parent(getp(dst)), lo, parent(getp(src)), lo, hi - lo + 1)
            end
        end
    end
    return nothing
end
# The same through one host array: every part downloads the particle range of its share, then uploads the range of all
# shares. That is 2 P transfers, concurrent on several devices, instead of P (P − 1) copies issued one after the other.
# The entries between the ghosts of the wall are copied too (whatever they hold); nothing reads them.
function _exchange_wall_params!(getp::F, devs::BlockDevices, parts, list, ::Type{R}) where {F, R}
    lo, hi = first(list), last(list)
    buf = get!(() -> Vector{R}(undef, 0), devs.host, (:wall_params, R))::Vector{R}
    length(buf) < hi && resize!(buf, hi)
    _foreach_part(parts) do pt
        r = _ghost_share(length(list), length(parts), _part_index(devs, pt))
        isempty(r) && return nothing
        a, b = list[first(r)], list[last(r)]
        copyto!(buf, a, parent(getp(pt)), a, b - a + 1)
    end
    _foreach_part(pt -> copyto!(parent(getp(pt)), lo, buf, lo, hi - lo + 1), parts)
    return nothing
end
# How the parameters finalized from sums reach the other parts: through the host (the default, chosen from the count of the
# copies; not measured on devices yet) or device to device. The same values; a switch for tests and benchmarks.
const _WALL_PARAMS_HOST = Ref(true)
function _parts_mirror!(devs::BlockDevices, parts, bc::MirrorBC, tag, eq, i::Int, t, N::Int)
    length(parts) == 1 && return _parts_mirror!(_NoExchange(), parts, bc, tag, eq, i, t, N)
    _foreach_part(pt -> _launch_wall_fit!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, _num_local(pt.ts)), parts)
    op = _kop(first(parts).ts, bc)
    shared = !wall_apply_reads_blocks(op, eq)
    sum_type = shared ? wall_partial_type(op, eq) : nothing
    if sum_type !== nothing
        _check_wall_partial(devs, op, _keq(first(parts).ts, eq), sum_type, uses_wall_state(bc.op))
        return _parts_reduce_sums!(devs, parts, bc, tag, eq, i, t, N, sum_type)
    end
    slots = ((1, pt -> _part_ghost_rows(pt, pt.ts.ghost_scratch, N)), (2, pt -> _part_ghost_rows(pt, pt.ts.ghost_scratch_w, N)))
    if shared
        _gather_share_rows!(devs, tag, N, uses_wall_state(bc.op) ? slots : (slots[1],))
    else
        _gather_ghost_rows!(devs, parts, tag, N, uses_wall_state(bc.op))
        _share_data!(devs, tag, N)
    end
    nb = num_blocks(eq)
    getp(pt) = _wall_params!(pt.ts, bc, _first_tag(tag), eq)
    _foreach_part(parts) do pt
        S, S_w = _share_rows(devs, pt, bc, tag, N, shared)
        params = getp(pt)
        ensure_capacity!(params, N)
        c = pt.rows[(:share, tag)]
        gm = _wall_motion(pt.pg, _first_tag(tag), t)
        co = pt.pg.core
        foreach_listed(_block_wall_reduce_body!, get_backend(), c.list, length(c.r),
            (params, _kop(pt.ts, bc), _keq(pt.ts, eq), S, N, nb, co.positions, co.is_boundary, co.tags, co.normals, co.wall_distances,
             co.wall_curvatures, gm, _body_tag(tag), S_w, pt.ts.ghost_geom.donor))
    end
    list = devs.ghosts[tag][1]
    _copy_wall_params!(getp, parts, list)
    _foreach_part(parts) do pt
        S = shared ? nothing : _ghost_rows(pt, tag, N, length(list))
        _launch_wall_apply!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts), getp(pt), S)
    end
    return nothing
end

# The rest of `_parts_mirror!` for an operator whose reduction is a sum over the blocks (`wall_partial_type`) and whose
# application reads its own block only: every part sums the contributions of its blocks for all ghosts of the wall, the sums
# over the parts are formed on the host in part order, and every part finalizes its share of the ghosts and hands the
# parameters to the others through the host. One finalization per ghost: every part applies the same parameters, so the
# blocks of a ghost stay consistent. No rows are gathered, and the share needs no map (it is a range of the ghost list).
function _parts_reduce_sums!(devs::BlockDevices, parts, bc::MirrorBC, tag, eq, i::Int, t, N::Int, ::Type{S}) where {S}
    list = _ghost_list!(devs, tag, N)
    ng = length(list)
    getp(pt) = _wall_params!(pt.ts, bc, _first_tag(tag), eq)
    geometry(pt) = (c = pt.pg.core; (c.positions, c.normals, c.wall_distances, c.wall_curvatures,
                                     _wall_motion(pt.pg, _first_tag(tag), t), pt.ts.ghost_geom.donor))
    ng == 0 && return nothing
    _foreach_part(parts) do pt
        rows   = _part_ghost_rows(pt, pt.ts.ghost_scratch, N)
        rows_w = uses_wall_state(bc.op) ? _part_ghost_rows(pt, pt.ts.ghost_scratch_w, N) : nothing
        foreach_particle(_block_wall_partial_body!, get_backend(), ng,
            (_wall_sums!(pt, S, ng), _kop(pt.ts, bc), _keq(pt.ts, eq), rows, rows_w, N, _num_local(pt.ts), _block_offset(pt.ts),
             pt.rows[tag][2], geometry(pt)...))
    end
    _exchange!(+, devs, (:wall, S), S, zero(S), pt -> parent(_wall_sums(pt, S)), ng)
    _foreach_part(parts) do pt
        params = getp(pt)
        ensure_capacity!(params, N)
        r = _ghost_share(ng, length(parts), _part_index(devs, pt))
        isempty(r) && return nothing
        foreach_particle(_block_wall_finalize_body!, get_backend(), length(r),
            (params, _kop(pt.ts, bc), _keq(pt.ts, eq), _wall_sums(pt, S), pt.rows[tag][2], first(r) - 1, geometry(pt)...))
    end
    _WALL_PARAMS_HOST[] ? _exchange_wall_params!(getp, devs, parts, list, wall_reduction_type(_kop(first(parts).ts, bc), eq)) :
                          _copy_wall_params!(getp, parts, list)
    _foreach_part(parts) do pt
        _launch_wall_apply!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts), getp(pt), nothing)
    end
    return nothing
end
# The sums of a part, one entry per ghost of the wall, shared by the walls with the same type of sum
_wall_sums(pt::BlockPart, ::Type{S}) where {S} = pt.rows[(:sums, S)]::Growable{S}
function _wall_sums!(pt::BlockPart, ::Type{S}, ng::Int; key = (:sums, S)) where {S}
    g = get!(pt.rows, key) do
        sums = Growable{S}(_storage(pt))
        sums.exact = pt.ts.donors.exact
        sums
    end::Growable{S}
    ensure_capacity!(g, ng)
    return g
end
# Check on the host before launching kernels, also covering operators later installed in the boundary map.
function _check_wall_partial(devs::BlockDevices, op, eq, S, wall_state::Bool)
    throw(ArgumentError("BlockDevices: `wall_partial_type` of $(typeof(op)) must return a bits type or nothing, got $S"))
end
function _check_wall_partial(::BlockDevices{D, W, T}, op, eq, ::Type{S}, wall_state::Bool) where {D, W, T, S}
    isbitstype(S) || throw(ArgumentError("BlockDevices: `wall_partial_type` of $(typeof(op)) must be a bits type with `+` and `zero`, got $S"))
    z = try
        zero(S)
    catch err
        err isa InterruptException && rethrow()
        throw(ArgumentError("BlockDevices: `wall_partial_type` of $(typeof(op)) requires `zero($S)` returning $S. Got $(sprint(showerror, err))"))
    end
    z isa S || throw(ArgumentError("BlockDevices: `zero($S)` must return $S for $(typeof(op)), got $(typeof(z))"))
    Base.promote_op(+, S, S) === S ||
        throw(ArgumentError("BlockDevices: `wall_partial_type` of $(typeof(op)) requires `+($S, $S)` returning $S"))
    U, wall = State{W, T}, WallPoint{D, T, D * D}
    args = wall_state ? (U, Int, wall, U) : (U, Int, wall)
    _overrides(block_wall_partial, Tuple{typeof(op), typeof(eq), args...}, NTuple{2 + length(args), Any}) ||
        throw(ArgumentError("BlockDevices: $(typeof(op)) has a `wall_partial_type` but no `block_wall_partial(op, eq, U, b, wall$(wall_state ? ", Uw" : ""))` on $(typeof(eq))"))
    _overrides(block_wall_finalize, Tuple{typeof(op), typeof(eq), S, wall}, NTuple{4, Any}) ||
        throw(ArgumentError("BlockDevices: $(typeof(op)) has a `wall_partial_type` but no `block_wall_finalize(op, eq, s::$S, wall)` on $(typeof(eq))"))
    return nothing
end

# The frame velocity of a Lagrangian mover from the exchanged moments (`block_moments`); the other movers do not read the
# state across the blocks
function _frame_velocity!(devs::BlockDevices{D, W, T}, parts, eq, i::Int, t_i) where {D, W, T}
    pg1 = first(parts).pg
    _lagrangian_type(pg1.mover) || return _local_frame_velocity!(parts, eq, i, t_i)
    N  = pg1.meta.N
    P  = _contribution_type(block_moments, (eq,), eq)
    _foreach_part(parts) do pt
        buf = _part_scratch!(pt, P, N)
        foreach_particle(_velocity_partial_body!, get_backend(), N,
            (buf, _keq(pt.ts, eq), parent(pt.ts.stages.Y_stages[i]), N, _num_local(pt.ts), _block_offset(pt.ts), pt.pg.core.is_boundary))
    end
    _exchange_sum!(devs, P, N)
    _foreach_part(parts) do pt
        alpha = pt.pg.mover isa ScaledLagrangianMover ? pt.pg.mover.alpha : one(T)
        foreach_particle(_velocity_finalize_body!, get_backend(), N,
            (pt.ts.grid_w, _keq(pt.ts, eq), pt.scratch[P], alpha, pt.pg.core.is_boundary, zero(Space{D, T})))
    end
    return nothing
end

# The partials of the cross-block admissibility of the candidate `i` on every part, summed (the host sum returned)
function _devices_admissible_sums!(devs::BlockDevices, parts, P::Type, i::Int, full::Bool, N::Int)
    eq = devs.pde
    _foreach_part(parts) do pt
        buf = _part_scratch!(pt, P, N)
        foreach_particle(_admissible_partial_body!, get_backend(), N,
            (buf, _keq(pt.ts, eq), parent(_mood_candidate(pt.ts.stages, i)), N, _num_local(pt.ts), _block_offset(pt.ts),
             pt.pg.core.is_boundary, parent(_part_work(pt).dirty), full))
    end
    return _exchange_sum!(devs, P, N)
end
# The cross-block admissibility of the candidates from the exchanged moments (without moments or `finalize_admissible`
# the default, `true`, holds)
function _cross_flags!(devs::BlockDevices, parts, eq, i::Int, full::Bool, N::Int)
    P = _admissible_moments_type(eq)
    P === nothing && return nothing
    _devices_admissible_sums!(devs, parts, P, i, full, N)
    _foreach_part(parts) do pt
        work = _part_work(pt)
        foreach_particle(_admissible_finalize_body!, get_backend(), N,
            (parent(work.triggered), _keq(pt.ts, eq), pt.scratch[P], pt.pg.core.is_boundary, parent(work.dirty), full))
    end
    return nothing
end

# The count of inadmissible candidates: the flags of the blocks of every part OR-ed, the cross-block check of the summed
# partials on the host
_cross_in_kernel(::BlockDevices) = Val(false)
function _count_inadmissible_flags(devs::BlockDevices, parts, eq, i::Int, N::Int)
    flags = copy(_exchange_or!(devs, pt -> parent(_part_work(pt).scratch), N))
    P = _admissible_moments_type(eq)
    if P !== nothing
        sums = _devices_admissible_sums!(devs, parts, P, i, true, N)
        pt1 = first(parts)
        _activate(pt1)
        isb = Array(view(pt1.pg.core.is_boundary, 1:N))
        for p in 1:N
            isb[p] && continue
            flags[p] |= !finalize_admissible(eq, sums[p])
        end
    end
    return count(view(flags, 1:N))
end

"""
    host_reduction(f, devs::BlockDevices) -> Vector{P}

The sum over all blocks of the per-block contribution `f(U::State{W}, b)` (a kernel function of the state `U` of the
global block `b` of a particle, additive over the blocks, of the type `P` of `f` at the zero state), summed over every
part's blocks and over the parts on the host, for every particle (ghosts included). What a snapshot of a split state
reduces: the moments, `host_reduction((U, b) -> block_moments(eq, U, b), devs)`.
"""
function host_reduction(f::F, devs::BlockDevices{D, W, T}) where {F, D, W, T}
    N = first(devs.parts).pg.meta.N
    P = typeof(f(zero(State{W, T}), 1))
    _foreach_part(devs.parts) do pt
        buf = _part_scratch!(pt, P, N)
        foreach_particle(_host_reduction_body!, get_backend(), N, (buf, f, parent(pt.bs.data), N, pt.bs.nb, first(pt.bs.blocks) - 1))
    end
    return copy(view(_exchange_sum!(devs, P, N), 1:N))
end
@inline function _host_reduction_body!(p, out, f, Y, N, nb, off)
    out[p] = _sum_blocks(f, (), Y, N, nb, off, p)
    return nothing
end

"""
    get_time_step(devs::BlockDevices; cached_weights = true) -> T

The CFL step of a split block state: the smallest over the parts (`get_time_step` of every part's state).
"""
function get_time_step(devs::BlockDevices{D, W, T}; cached_weights::Bool = true) where {D, W, T}
    dt = T(Inf)
    for pt in devs.parts
        _activate(pt)
        dt = min(dt, get_time_step(pt.pg, devs.pde, pt.ts.stages.divergence_interpolator, pt.bs; cached_weights))
    end
    return dt
end

"""
    set_block_states!(f, devs::BlockDevices)

Sets every part's blocks from `f(x, b)` (the global block index `b`), as `set_block_states!` of a single state.
"""
function set_block_states!(f, devs::BlockDevices)
    for pt in devs.parts
        _on_part(pt) do part
            set_block_states!(f, part.bs, part.pg)
        end
    end
    return nothing
end
