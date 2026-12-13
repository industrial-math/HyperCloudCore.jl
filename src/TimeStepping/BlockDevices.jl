# =========================================================================
# A BLOCK STATE SPLIT OVER DEVICES (the velocity decomposition)
#
# Every device holds the whole particle cloud and a range of blocks of the state, with its own stage buffers and
# scheme; the flux of a block depends on that block alone, so the right-hand side needs no exchange. What couples the
# blocks are per-particle reductions (the source parameters, the frame velocity of a moving grid, the cross-block
# admissibility of MOOD, the kinetic walls' parameters): the devices exchange their partial sums, (D + 2) N numbers
# at a time, through host buffers (summed in part order), plus the MOOD flags (an OR) and, for a kinetic wall whose
# operator reads other blocks of a ghost, the mirrored ghost rows (copied device to device). The step runs in lockstep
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
function _foreach_part(f::F, parts) where {F}
    if length(parts) > 1 && Threads.nthreads() > 1 && all(pt -> pt.activate !== nothing, parts)
        @sync for pt in parts
            # (the task's launches do not wait one by one, see `_sync_launch`)
            Threads.@spawn (_activate(pt); Base.ScopedValues.with(() -> f(pt), _DEFERRED_SYNC => true); _sync_device(get_backend()); nothing)
        end
    else
        for pt in parts
            _activate(pt)
            f(pt)
        end
    end
    return nothing
end
_storage(pt::BlockPart) = typeof(parent(pt.bs.data)).name.wrapper
function _part_scratch!(pt::BlockPart, ::Type{P}, n::Int) where {P}
    g = get!(pt.scratch, P) do
        Growable{P}(_storage(pt))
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
  parts are formed in part order on the host;
- the MOOD flag pass runs per part, the flags are OR-ed over the parts, the drop pass runs on every part (the same
  orders everywhere), as does every host-side decision;
- a kinetic wall: the mirrored ghost rows of all blocks are gathered per tag, or per group of walls with the same
  condition object as the single stepper groups them (`nb × ghosts` states, exchanged per application), and every
  part runs the operator's reduction (`block_wall_reduce`, unchanged) and its application on them, so the walls are
  those of the single stepper bit for bit.

The parts' device work runs concurrently, one task per part, when every part has its own device (an `activate`) and
Julia runs with several threads (start it with at least as many threads as parts); the exchanges in between run on the host.
The parts' grids are copies of one cloud (a `device_grid` per device; copies, not the shared arrays of
`device_grid(Array, pg)`: every part moves its own positions and orders). Moving boundary pieces and free bodies run
on every part in lockstep: the sync and the sweep of the pieces on every part's cloud with its own blocks (on the host,
one part after the other), checked after every sweep (the parts' clouds must agree: an `ErrorException` otherwise), and
the load on a free body from the parts' partial stress moments summed on the host. Not supported on a split state: the
particle adaptivity and the reordering (host events of the single stepper), the wall faces and the MOOD diagnostics.
The result agrees with the single stepper to round-off (the partial sums are added in a different order).
"""
struct BlockDevices{D, W, T, EQ <: HyperbolicPDE{D, W, T}, P <: BlockPart}
    pde::EQ
    parts::Vector{P}
    host::Dict{Any, Any}            # host exchange buffers: a partial type → (recv, acc); `(:max, T)` → those of `_exchange_max!`
    ghosts::Dict{Any, Any}          # per wall tag (or group of tags): (the ghost indices, the geometry version they belong to)
end
function BlockDevices(eq::HyperbolicPDE{D, W, T}, parts::Vector{P}) where {D, W, T, P <: BlockPart}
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
    for pt in parts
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
        # (the wall faces' closure sums over the blocks of one state: on a part it saw its own blocks as all of them)
        _scheme_flux(pt.ts.stages.divergence_interpolator) isa WallFaces &&
            throw(ArgumentError("BlockDevices: wall faces (`wall_faces`, conservative walls) are not available on a split state"))
        # (moving pieces and free bodies: every part sweeps its own cloud in lockstep, `_parts_sweep!`; a part without
        # them would keep its cloud while the others change theirs)
        (has_moving_pieces(pt.pg.geometry) == has_moving_pieces(p1.pg.geometry) &&
         has_free_bodies(pt.pg.geometry) == has_free_bodies(p1.pg.geometry) &&
         length(pt.pg.geometry.pieces) == length(p1.pg.geometry.pieces)) ||
            throw(ArgumentError("BlockDevices: the parts' grids must have the same moving pieces and free bodies (copies of one cloud)"))
        mood_diagnostics(pt.ts) === nothing ||
            throw(ArgumentError("BlockDevices: the MOOD diagnostics are not available on a split state (build the steppers without `diagnostics`)"))
    end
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
    return BlockDevices{D, W, T, typeof(eq), P}(eq, parts, Dict{Any, Any}(), Dict{Any, Any}())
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
# written back into every part's array; returns the host result. The downloads and the uploads run concurrently, one
# task per device (`_foreach_part`; they went one part after the other, P transfers in a row over the host's links);
# the sum is formed on the host in part order as before: bit-identical.
function _exchange!(op::O, devs::BlockDevices, key, ::Type{P}, init, get::F, N::Int) where {O, P, F}
    recv, acc = _host_buffers!(devs, key, P, N)
    _foreach_part(pt -> copyto!(recv[_part_index(devs, pt)], 1, get(pt), 1, N), devs.parts)
    fill!(view(acc, 1:N), init)
    for r in recv
        @inbounds for i in 1:N
            acc[i] = op(acc[i], r[i])
        end
    end
    _foreach_part(pt -> copyto!(get(pt), 1, acc, 1, N), devs.parts)
    return acc
end
_part_index(devs::BlockDevices, pt) = findfirst(p -> p === pt, devs.parts)::Int
# The sum of the parts' exchange arrays of type `P` (`pt.scratch[P]`), the maximum of a real array, the OR of a Bool array
_exchange_sum!(devs::BlockDevices, ::Type{P}, N::Int) where {P} =
    _exchange!(+, devs, P, P, zero(P), pt -> parent(pt.scratch[P]::Growable{P}), N)
_exchange_max!(devs::BlockDevices{D, W, T}, get::F, N::Int) where {D, W, T, F} = _exchange!(max, devs, (:max, T), T, zero(T), get, N)
_exchange_or!(devs::BlockDevices, get::F, N::Int) where {F} = _exchange!(|, devs, Bool, Bool, false, get, N)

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
# The gathered mirrored ghost rows of all blocks of a wall tag (`rows[(b − 1) ng + j]`: block `b` of the `j`-th ghost)
# seen as the block-major scratch of the whole state (`x[(b − 1) N + g]`, `gmap[g] = j`); a bits kernel argument
struct _GhostRows{A, M}
    rows::A
    gmap::M
    N::Int
    ng::Int
end
@inline function Base.getindex(x::_GhostRows, i::Int)
    b = (i - 1) ÷ x.N + 1
    g = (i - 1) % x.N + 1
    return @inbounds x.rows[(b - 1) * x.ng + x.gmap[g]]
end
Base.eltype(::Type{_GhostRows{A, M}}) where {A, M} = eltype(A)
Adapt.adapt_structure(to, x::_GhostRows) = _GhostRows(adapt(to, x.rows), adapt(to, x.gmap), x.N, x.ng)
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
    pg1 = first(devs.parts).pg
    v   = pg1.meta.geometry_version
    cached = get(devs.ghosts, tag, nothing)
    cached !== nothing && cached[2] == v && return cached[1]::Vector{Int}
    isb  = Array(view(pg1.core.is_boundary, 1:N))
    tags = Array(view(pg1.core.tags, 1:N))
    list = findall(i -> isb[i] && tags[i] in tag, 1:N)       # (`in` an integer: equality)
    gmap = zeros(Int, N)
    for (j, g) in enumerate(list)
        gmap[g] = j
    end
    for pt in devs.parts
        _activate(pt)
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
    for pt in devs.parts, src in devs.parts
        src === pt && continue
        _activate(pt)
        off = (first(src.bs.blocks) - 1) * ng
        for (slot, _) in slots
            copyto!(parent(pt.rows[tag][slot]), off + 1, parent(src.rows[tag][slot]), off + 1, src.bs.nb * ng)
        end
    end
    # (a copy between devices may run on the source's or the destination's stream: every device finished before the
    # rows are read)
    for pt in devs.parts
        _activate(pt)
        _sync_device(get_backend())
    end
    return nothing
end
_ghost_rows(pt::BlockPart, tag, N::Int, ng::Int) = (r = pt.rows[tag]; _GhostRows(parent(r[1]), parent(r[3]), N, ng))
_ghost_rows_w(pt::BlockPart, tag, N::Int, ng::Int) = (r = pt.rows[tag]; _GhostRows(parent(r[4]), parent(r[3]), N, ng))

# =========================================================================
# THE STEP: the phases of the block step in lockstep over the parts (`_step_parts!`, BlockStepper.jl), with the
# exchanges below where a phase reduces over all blocks of a particle
# =========================================================================
# Moving boundary pieces and free bodies: every part holds the whole cloud, so the moving-boundary machinery of the
# single stepper runs on every part in lockstep: the sync of the pieces before the step and the sweep after it (the
# region, the removals and insertions, the static ghosts, each part remapping its own blocks), the ghost placement and
# the neighbour searches of the stages (`_part_stage_geometry!`, `_part_end!`). The sweep's decisions are geometric
# (positions, volumes, flags, neighbour lists, the pieces' poses), the same on every part as long as the parts' clouds
# are; the states enter only the reconstruction of the inserted particles, per block, as in the single stepper. After
# every sweep the clouds are compared (`_check_same_cloud`). The load on a free body reduces over all blocks: every part
# sums the stress moments of its blocks, the sums over the parts are formed on the host (`_advance_bodies_from_load!`).
function (devs::BlockDevices{D, W, T})(time::Real, dt::T) where {D, W, T}
    parts = devs.parts
    p1    = first(parts)
    eq    = devs.pde
    for pt in parts
        pt.bs.N[] == pt.pg.meta.N || throw(ArgumentError("BlockDevices: a part's state was set for $(pt.bs.N[]) particles, its grid has $(pt.pg.meta.N)"))
    end
    moving    = has_moving_pieces(p1.pg.geometry)
    max_order = scheme_order(p1.ts.stages.divergence_interpolator)
    moving && _parts_sweep!(devs, T(time), "the sync of the moving pieces") do pt
        _with_block_vectors(v -> _sync_boundaries!(pt.pg, T(time), max_order; states = v), pt.bs, pt.pg)
    end
    _step_parts!(devs, parts, eq, time, dt, has_free_bodies(p1.pg.geometry) ? _SplitStressMoments() : nothing)
    moving && _parts_sweep!(devs, time + dt, "the sweep of the moving pieces") do pt
        _with_block_vectors(v -> sweep_boundaries!(pt.pg, time, time + dt, max_order; states = v), pt.bs, pt.pg)
    end
    return nothing
end

# `f(pt)` on every part, one after the other (the sweep is a host pass on a host copy of the part's grid; the parts share
# the geometry object on devices), then the check that the clouds agree
function _parts_sweep!(f::F, devs::BlockDevices, t, what::String) where {F}
    for pt in devs.parts
        _activate(pt)
        f(pt)
    end
    _check_same_cloud(devs, t, what)
    return nothing
end

# The guard of the lockstep: after a sweep every part must hold the same cloud. A count and a checksum of the bits of
# every particle's position, volume, tag and flag (mixed with its index, summed with wrap-around: independent of the order
# of the reduction, so a GPU reduction gives the same number), one kernel and one reduction per part.
@inline function _mix64(h::UInt64)
    h = (h ⊻ (h >> 30)) * 0xbf58476d1ce4e5b9
    h = (h ⊻ (h >> 27)) * 0x94d049bb133111eb
    return h ⊻ (h >> 31)
end
@inline _bits64(x::AbstractFloat) = UInt64(reinterpret(Unsigned, x))
@inline function _cloud_hash_body!(p, out, X, V, tags, isb)
    @inbounds begin
        h = foldl(@inline((a, c) -> _mix64(a ⊻ _bits64(c))), X[p]; init = _mix64(UInt64(p)))
        h = _mix64(h ⊻ _bits64(V[p]))
        h = _mix64(h ⊻ (UInt64(tags[p] % UInt32) << 1) ⊻ UInt64(isb[p]))
        out[p] = h
    end
    return nothing
end
function _cloud_checksum(pt::BlockPart)
    N = pt.pg.meta.N
    buf = _part_scratch!(pt, UInt64, N)
    co = pt.pg.core
    foreach_particle(_cloud_hash_body!, get_backend(), N, (buf, co.positions, co.volumes, co.tags, co.is_boundary))
    return N == 0 ? UInt64(0) : sum(view(parent(buf), 1:N))
end
function _check_same_cloud(devs::BlockDevices, t, what::String)
    sums = map(devs.parts) do pt
        _activate(pt)
        (pt.pg.meta.N, pt.pg.meta.N_ghost, _cloud_checksum(pt))
    end
    k = findfirst(!=(first(sums)), sums)
    k === nothing && return nothing
    throw(ErrorException("BlockDevices: the parts' clouds differ after $what at t = $t: part 1 holds $(sums[1][1]) particles " *
                         "($(sums[1][2]) ghosts, checksum $(string(sums[1][3]; base = 16))), part $k $(sums[k][1]) ($(sums[k][2]) ghosts, " *
                         "checksum $(string(sums[k][3]; base = 16))). Every part sweeps its own copy of the cloud and must take the same " *
                         "decisions; a part whose positions, volumes or neighbour lists differ (a non-deterministic neighbour search, " *
                         "a grid changed on one part only) would go on with another particle set. Stopped."))
end

# The load on the free bodies at the step's start (`_advance_free_bodies!`: the conditions at `time` are applied to a
# copy of the state in the first stage's buffer on every part): the stress moments of every particle over the part's
# blocks, summed over the parts on the host in part order, and the bodies advanced once per distinct geometry (device
# parts share the grid's geometry object, `device_grid`, and with it the bodies' records; host parts made by `deepcopy`
# have one each, all advanced with the same sums)
struct _SplitStressMoments end
@inline function _part_stress_moments_body!(p, out, Y, eq, N, nb, off)
    @inbounds out[p] = _sum_blocks(block_stress_moments, (eq,), Y, N, nb, off, p)
    return nothing
end
function _advance_bodies_from_load!(devs::BlockDevices, parts, eq, time, dt, ::_SplitStressMoments)
    p1 = first(parts)
    N  = p1.pg.meta.N
    S  = stress_moments_type(eq)
    sums = nothing
    if S !== nothing
        _foreach_part(parts) do pt
            buf = _part_scratch!(pt, S, N)
            foreach_particle(_part_stress_moments_body!, get_backend(), N,
                (buf, parent(_part_stage(pt, 1)), _keq(pt.ts, eq), N, _num_local(pt.ts), _block_offset(pt.ts)))
        end
        sums = copy(view(_exchange_sum!(devs, S, N), 1:N))
    end
    done = IdDict{Any, Nothing}()
    for pt in parts
        haskey(done, pt.pg.geometry) && continue
        done[pt.pg.geometry] = nothing
        _activate(pt)
        advance_bodies!(eq, pt.pg, time, dt, out -> copyto!(out, 1, sums, 1, N))
    end
    return nothing
end

# The reduction of source `n` (explicit or implicit) at the stage array of index `i`: the partials over every part's
# blocks, the sum, the parameters on every part
function _reduce_source!(devs::BlockDevices, parts, eq, which::Val, n::Int, i::Int, t_i, dt_coeff, mask::Nothing = nothing)
    N  = first(parts).pg.meta.N
    P  = _contribution_type(block_partial, (_part_source(first(parts), which, n).term, eq), eq)
    _foreach_part(parts) do pt
        st  = _part_source(pt, which, n)
        buf = _part_scratch!(pt, P, N)
        foreach_particle(_block_partial_body!, get_backend(), N,
            (buf, st.term, _keq(pt.ts, eq), parent(_part_stage(pt, i)), N, _num_local(pt.ts), _block_offset(pt.ts), pt.pg.core.is_boundary))
    end
    _exchange_sum!(devs, P, N)
    _foreach_part(parts) do pt
        st = _part_source(pt, which, n)
        ensure_capacity!(st.params, N)
        foreach_particle(_block_finalize_body!, get_backend(), N,
            (st.params, st.term, pt.scratch[P], pt.pg, pt.pg.core.is_boundary, t_i, dt_coeff))
    end
    return nothing
end

# A kinetic wall on a split state: the mirrored ghost rows of all blocks of the tag (or group of tags), gathered from
# the parts and given to every part
function _gather_ghost_rows!(devs::BlockDevices, parts, tag, N::Int, wall_state::Bool)
    # (the part's scratch holds the rows of its boundary particles, `_ghost_rows!`: read by the particle through the map)
    scratch(pt, g) = ((gmap, ng) = _ghost_rows!(pt.ts, pt.pg); _GhostRows(parent(g), parent(gmap), N, ng))
    rows = (1, pt -> scratch(pt, pt.ts.ghost_scratch))
    _gather_rows_slots!(devs, tag, N, wall_state ? (rows, (4, pt -> scratch(pt, pt.ts.ghost_scratch_w))) : (rows,))
    return nothing
end
function _wall_rows(devs::BlockDevices, pt::BlockPart, bc::MirrorBC, tag, N::Int)
    ng = length(devs.ghosts[tag][1])
    return (_ghost_rows(pt, tag, N, ng), uses_wall_state(bc.op) ? _ghost_rows_w(pt, tag, N, ng) : nothing, N, nothing)
end

# The reduction of a kinetic wall split over the parts by ghosts: part `k` reduces the `k`-th of `P` consecutive shares
# of the tag's ghost list (`_ghost_share`) and hands its parameters to the other parts (a copy of the particle range
# of its share, device to device); every part then applies the wall to its blocks of all ghosts. Each ghost's reduction
# reads the same rows in the same order as on one part: bit-identical, and the reduction (a loop over all blocks per
# ghost, which every part repeated) is divided by P. An operator whose application reads no other block of a ghost
# (`wall_apply_reads_blocks(op, eq) == false`, e.g. a fully diffuse wall) gets the rows of all blocks for the part's
# share of the ghosts only: the rows held and copied per part fall from 2 × nb × ghosts to 2 × nb × ghosts / P (plus a
# send buffer of the part's blocks, the size of its own ghost scratches).
_ghost_share(ng::Int, P::Int, k::Int) = (div((k - 1) * ng, P) + 1):div(k * ng, P)
# Per part and tag: the share's particle indices, the map particle → row in the share (0 elsewhere), and the send and
# receive rows of the two slots (mirrored fit, wall-point state), cached with the geometry version of the ghost list
function _share_data!(devs::BlockDevices, tag, N::Int)
    list = _ghost_list!(devs, tag, N)
    v = devs.ghosts[tag][2]
    P = length(devs.parts)
    for (k, pt) in enumerate(devs.parts)
        c = get(pt.rows, (:share, tag), nothing)
        c !== nothing && c.v == v && continue
        _activate(pt)
        AT = _storage(pt)
        r = _ghost_share(length(list), P, k)
        gmap = zeros(Int, N)
        for (j, g) in enumerate(view(list, r))
            gmap[g] = j
        end
        E = eltype(parent(pt.ts.ghost_scratch))
        mk(x) = (g = Growable(adapt(AT, x)); g.exact = pt.ts.donors.exact; g)
        mkE() = (g = Growable{E}(AT); g.exact = pt.ts.donors.exact; g)
        pt.rows[(:share, tag)] = (; v, r, list = mk(list[r]), gmap = mk(gmap), send = (mkE(), mkE()), recv = (mkE(), mkE()))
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
    _sync_parts(devs.parts)
    return nothing
end
_sync_parts(parts) = foreach(pt -> (_activate(pt); _sync_device(get_backend())), parts)
# The rows a part reduces its share of the ghosts from: the share's rows (stride the share), or the rows of all ghosts
function _share_rows(devs::BlockDevices, pt::BlockPart, bc::MirrorBC, tag, N::Int, shared::Bool)
    shared || return _wall_rows(devs, pt, bc, tag, N)
    c = pt.rows[(:share, tag)]
    nk = length(c.r)
    return (_GhostRows(parent(c.recv[1]), parent(c.gmap), N, nk),
            uses_wall_state(bc.op) ? _GhostRows(parent(c.recv[2]), parent(c.gmap), N, nk) : nothing, N, nothing)
end
function _parts_mirror!(devs::BlockDevices, parts, bc::MirrorBC, tag, eq, i::Int, t, N::Int)
    _foreach_part(pt -> _launch_wall_fit!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, _num_local(pt.ts)), parts)
    shared = !wall_apply_reads_blocks(_kop(first(parts).ts, bc), eq)
    scratch(pt, g) = ((gmap, ng) = _ghost_rows!(pt.ts, pt.pg); _GhostRows(parent(g), parent(gmap), N, ng))
    slots = ((1, pt -> scratch(pt, pt.ts.ghost_scratch)), (2, pt -> scratch(pt, pt.ts.ghost_scratch_w)))
    if shared
        _gather_share_rows!(devs, tag, N, uses_wall_state(bc.op) ? slots : (slots[1],))
    else
        _gather_ghost_rows!(devs, parts, tag, N, uses_wall_state(bc.op))
        _share_data!(devs, tag, N)
    end
    nb = num_blocks(eq)
    getp(pt) = _wall_params!(pt.ts, bc, _first_tag(tag), eq)
    _foreach_part(parts) do pt
        S, S_w, NS, rows = _share_rows(devs, pt, bc, tag, N, shared)
        params = getp(pt)
        ensure_capacity!(params, N)
        c = pt.rows[(:share, tag)]
        gm = _wall_motion(pt.pg, _first_tag(tag), t)
        co = pt.pg.core
        foreach_listed(_block_wall_reduce_body!, get_backend(), c.list, length(c.r),
            (params, _kop(pt.ts, bc), _keq(pt.ts, eq), S, NS, nb, co.positions, co.is_boundary, co.tags, co.normals, co.wall_distances,
             co.wall_curvatures, gm, _body_tag(tag), S_w, rows))
    end
    # (every share's parameters to the other parts: the particle range of the share, sorted as the list)
    list = devs.ghosts[tag][1]
    for (k, src) in enumerate(parts)
        r = src.rows[(:share, tag)].r
        isempty(r) && continue
        lo, hi = list[first(r)], list[last(r)]
        for dst in parts
            dst === src && continue
            _activate(dst)
            copyto!(parent(getp(dst)), lo, parent(getp(src)), lo, hi - lo + 1)
        end
    end
    _sync_parts(parts)
    _foreach_part(parts) do pt
        S, _, NS, rows = shared ? _share_rows(devs, pt, bc, tag, N, true) : _wall_rows(devs, pt, bc, tag, N)
        _launch_wall_apply!(pt.ts, bc, pt.pg, _part_stage(pt, i), tag, eq, t, N, _num_local(pt.ts), getp(pt), (S, NS, rows))
    end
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
        isb  = Array(view(first(parts).pg.core.is_boundary, 1:N))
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
        _activate(pt)
        set_block_states!(f, pt.bs, pt.pg)
    end
    return nothing
end
