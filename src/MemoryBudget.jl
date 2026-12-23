# =========================================================================
# MEMORY BUDGET
#
# Every growable buffer of a run (grid, time stepper, interpolator) is either *per particle* (length ≥ N)
# or *per neighbour slot* (length ≥ the slot capacity of the neighbour lists, see `_slot_capacity`), or
# has a fixed size such as the block stepper's per-block scratch. `memory_estimate` prepares any lazy
# buffers and prices their payloads from element types and capacities. `reserve!` sizes the buffers once,
# to the largest particle capacity that fits a byte limit, and freezes them. A later
# `ensure_capacity!` beyond the reserved capacity throws a `CapacityError` instead of reallocating. A
# reallocation holds the old and the new array at the same time, which is what a device that is short
# of memory must avoid; with a reservation the run either fits from the start or stops with a clear error
# when it outgrows the budget.
#
# The host grid is always built first (also for a device run, see `device_grid`), so its neighbour search
# is the "CPU pretest" that tells how many neighbour slots a particle needs (`slots_per_particle`).
# =========================================================================
export memory_estimate, reserve!, slots_per_particle

# --- the growable buffers of each object ---------------------------------------------------------
# `particle_buffers(x, moving)` and `slot_buffers(x)` list the `Growable`s of `x`; `fixed_arrays(x)` the
# arrays that depend on neither count; `fixed_buffers(x)` gives any such growables and their required lengths.
# Host-only state (the reordering permutations) is left out, and so
# is `neighbor.ranges`, which holds N + 1 entries and is handled on its own.
particle_buffers(::Any, ::Bool) = ()
slot_buffers(::Any) = ()
fixed_arrays(::Any) = ()
fixed_buffers(::Any) = ()

particle_buffers(pg::ParticleGrid, ::Bool) = (
    pg.rhos,
    pg.core.positions, pg.core.is_boundary, pg.core.volumes, pg.core.tags, pg.core.particle_orders,
    pg.core.normals, pg.core.wall_distances, pg.core.wall_curvatures,
    pg.shared.rho_buffer, pg.shared.pos_buffer, pg.shared.float_buffer, pg.shared.float_buffer2,
    pg.shared.bit_buffer, pg.shared.int_buffer,
    pg.neighbor.counts, pg.neighbor.offsets, pg.bins.cell_particles, pg.bins.bin_of,
    _load_particle_buffers(pg.shared.load[])...)
_load_particle_buffers(::Nothing) = ()
_load_particle_buffers(s::_LoadScratch) = (s.rows, s.moments)
slot_buffers(pg::ParticleGrid) = (pg.neighbor.indices, pg.neighbor.weights, pg.neighbor.distances)
fixed_arrays(pg::ParticleGrid) = (pg.bins.cell_start, pg.bins.cell_count, pg.bins.bin_neighbors,
    _load_fixed_arrays(pg.shared.load[])...)
_load_fixed_arrays(::Nothing) = ()
_load_fixed_arrays(s::_LoadScratch) = (s.count,)
fixed_buffers(pg::ParticleGrid) = _load_fixed_buffers(pg.shared.load[])
_load_fixed_buffers(::Nothing) = ()
_load_fixed_buffers(s::_LoadScratch) = ((s.facets, length(s.facets)), (s.tags, length(s.tags)))

function _prepare_load_budget!(eq, pg)
    scratch = _body_scratch!(eq, pg)
    scratch === nothing && return nothing
    spacing = minimum(pg.meta.dx) / 2
    nfacets = maximum(length(_surface!(pc.motion, pc.shape, spacing, pg.geometry).points)
                      for pc in pg.geometry.pieces if pc.motion isa RigidBody)
    ensure_capacity!(scratch.facets, nfacets)
    ensure_capacity!(scratch.tags, count(!iszero, pg.geometry.piece_of_tag))
    return nothing
end

"""
    prepare_patch_loads!(eq, pg::ParticleGrid, patches)

Register the scratch for a [`PatchLoad`](@ref) or collection of patches on the storage of `pg`.
Call before [`memory_estimate`](@ref) and [`reserve!`](@ref) to include the donor buffers and space
for the largest patch's facets. A fixed reservation can only evaluate patches that fit the
registered scratch for the equation's stress moment type.
"""
prepare_patch_loads!(eq, pg::ParticleGrid, patch::PatchLoad) = prepare_patch_loads!(eq, pg, (patch,))
function prepare_patch_loads!(eq, pg::ParticleGrid, patches)
    isempty(patches) && return nothing
    scratch = _patch_scratch(eq, pg)
    ensure_capacity!(scratch.facets, maximum(p -> length(p.points), patches))
    return nothing
end

# The stage buffers from their declaration (`StageBuffers`): the state buffers `nb` entries per particle (`_Blocked`), the
# positions and volumes of a moving grid and the MOOD masks one, the diagnostics per (particle, block)
particle_buffers(sb::_Stages, moving::Bool) = _stage_particle_buffers(sb, moving, 1, _has_implicit_terms(sb))
_stage_particle_buffers(sb::_Stages, moving::Bool, nb::Int, implicit::Bool, e2_width::Int = nb) = (
    map(g -> _Blocked(g, _state_buffer_blocks(sb, g, nb, e2_width)), _state_buffers(sb, implicit))...,
    map(g -> _Blocked(g, nb), _substep_buffers(sb))..., (moving ? _moving_buffers(sb) : ())...,
    _mask_buffers(sb.work)..., _diagnostic_buffers(sb.work.diagnostics, nb)...)
# The MOOD diagnostics: per (particle, block) and, the rejections per component, `W` entries per (particle, block)
_diagnostic_buffers(::Nothing, nb::Int) = ()
_diagnostic_buffers(d::MOODDiagnostics, nb::Int) =
    (map(g -> _Blocked(g, nb), _block_buffers(d))..., _Blocked(d.components, nb * d.W), _particle_buffers(d)...)
slot_buffers(ts::_Stages) =
    uses_slot_buffers(ts.divergence_interpolator) ? (ts.int_buffer.df_flux, ts.int_buffer.df_scratch, ts.int_buffer.mask) : ()

particle_buffers(w::MLSWeights, ::Bool) = (w.inv_moment, w.ok)
# The two weight caches of a MUSCL scheme are the same object when the degrees coincide: count it once.
particle_buffers(m::MUSCL, moving::Bool) = (m.gradients, particle_buffers(m.grad_weights, moving)...,
    (m.div_weights === m.grad_weights ? () : particle_buffers(m.div_weights, moving))..., particle_buffers(m.flux, moving)...)
slot_buffers(m::MUSCL) = (m.dweights, (_moment_active(m) ? (m.mweights,) : ())..., slot_buffers(m.flux)...)
# Wall faces (the scheme's flux, `WallFaces`): the roles, the residuals and the factors per particle, the partners' face
# vectors per slot of the three wall rings. The factors that every stage's right-hand side holds are made by
# `_prepare_budget!` of the stepper; the residuals of a launch's blocks are the block stepper's (`_Blocked`).
particle_buffers(w::WallFaces, ::Bool) =
    (w.role, w.wtag, w.host.rev_start, _wall_pair_buffers(w)..., w.resid, w.out, w.zz, w.r2, w.mu, _wall_field_buffers(w.static_field)..., _handback_particle_buffers(w.handback)..., w.host.applied...)
_wall_field_buffers(::Nothing) = ()
_wall_field_buffers(field) = (field.params, field.halves)
fixed_arrays(m::MUSCL) = fixed_arrays(m.flux)
fixed_arrays(w::WallFaces) =
    (_wall_field_arrays(w.static_field, w.host.field_setup)..., _handback_fixed_arrays(w.handback, w)...)
_handback_fixed_arrays(::Nothing, w) = ()
function _handback_fixed_arrays(h::_MirrorHandback, w)
    h.speeds === nothing && return ()
    setup = w.host.handback_setup
    tables = w.static_field === nothing ? _added_wall_kernel_arrays(setup.eq, setup.keq) : ()
    return (h.speeds, w.mtab, tables...)
end
_wall_field_arrays(::Nothing, setup) = ()
function _wall_field_arrays(field, setup)
    arrays = setup.table === nothing ? (field.tags,) : (field.tags, setup.table)
    return (arrays..., _added_wall_kernel_arrays(setup.eq, setup.keq)...)
end

function _added_wall_kernel_arrays(eq, keq)
    keq === eq && return ()
    # Follow the same Adapt rules as the kernel, collecting its added array storage without copying it.
    host = _KernelArrayCollector()
    adapt(host, eq)
    kernel = _KernelArrayCollector()
    adapt(kernel, keq)
    return Tuple(a for a in keys(kernel.arrays) if !haskey(host.arrays, a))
end

struct _KernelArrayCollector
    arrays::IdDict{AbstractArray, Nothing}
end
_KernelArrayCollector() = _KernelArrayCollector(IdDict{AbstractArray, Nothing}())
function Adapt.adapt_storage(to::_KernelArrayCollector, a::AbstractArray)
    isbits(a) || (to.arrays[a] = nothing)
    return a
end
struct _WallSlots{G <: Growable}
    g::G
    used::Int
end
_handback_particle_buffers(::Nothing) = ()
_handback_particle_buffers(h::_MirrorHandback) = (h.B,)
_handback_slot_buffers(::Nothing, n) = ()
_handback_slot_buffers(h::_MirrorHandback, n) = (_WallSlots(h.gamma, n),)
slot_buffers(w::WallFaces) = (_WallSlots(w.rev, w.host.rev_slots), _handback_slot_buffers(w.handback, w.host.rev_slots)...)
_element_bytes(b::_WallSlots) = _element_bytes(b.g)
_wall_budget!(::Any, K_stages) = nothing
function _wall_budget!(w::WallFaces, K_stages)
    w.handback === nothing && foreach(i -> _wall_applied!(w, UInt(i), 0), eachindex(K_stages))
    return nothing
end

# `_prepare_budget!(x, pg)`: makes the buffers of `x` that the run on `pg` will need but that are created lazily (before
# `memory_estimate` prices and `reserve!` freezes them)
_prepare_budget!(::Any, pg) = nothing
_prepare_budget!(m::MUSCL, pg) = _prepare_budget!(m.flux, pg)
function _prepare_budget!(w::WallFaces, pg)
    # A host preflight may run while a device backend is selected. Check the arrays before using
    # the host fallback, whose particle loop does not perform its own residency checks.
    backend = _launch_backend(pg)
    resident = backend isa KABackend ? backend.backend : KA.CPU()
    args = (_wall_row_buffers(w)..., w.closing, w.loctag, pg.core.positions, pg.core.is_boundary, pg.core.tags,
            pg.neighbor.indices, pg.neighbor.ranges, pg.neighbor.counts)
    check_resident(resident, kernel_view(args))
    return _prepare_wall_rows!(w, pg, backend)
end
_prepare_budget!(ts::GeneralRKTimeStepper, pg) =
    (_prepare_load_budget!(ts.pde, pg); _wall_budget!(_scheme_flux(ts.divergence_interpolator), ts.K_E_stages); nothing)

# The block pipeline: the state arrays are block-major, `nb` elements per particle (`_Blocked`); the positions, volumes,
# MOOD masks and the source parameters are per particle. With a `MirrorBC` that reduces over the blocks (the kinetic
# walls) the block-major scratch of the mirrored states and the wall parameters per tag count too: they are made for
# the grid's conditions first (a full copy of the state grew outside the reservation at the first wall pass).
function _prepare_budget!(ts::BlockTimeStepper, pg)
    _prepare_load_budget!(ts.pde, pg)
    _wall_budget!(_scheme_flux(ts.stages.divergence_interpolator), ts.stages.K_E_stages)
    _tag_list!(ts, pg, 0; budgeting = true); _tag_list!(ts, pg, -1; budgeting = true)   # (the flux pass's lists)
    _ghost_rows!(ts, pg)            # (the rows of the ghost scratches, the stencil of the ghost fits' weights)
    # Cached fits keep all their rows. Other runs reuse the largest span of each buffer.
    reuse = _reuse_ghost_fits(ts, pg)
    target_rows, wall_rows = -1, -1       # −1: no condition needs the buffer
    for (tag, bc) in pg.geometry.bc_map
        bc isa Union{ExtrapolationBC, MirrorBC} || continue
        _, n = _tag_list!(ts, pg, tag; budgeting = true)
        if _is_block_wall(bc, ts.pde)
            _wall_params!(ts, bc, tag, ts.pde)
            group = _wall_group(pg.geometry, tag, bc)
            tag == first(group) || continue
            length(group) > 1 && ((_, n) = _tag_list!(ts, pg, group; budgeting = true))
        end
        target_rows = reuse ? max(target_rows, 0) + n : max(target_rows, n)
        if bc isa MirrorBC && uses_wall_state(bc.op)
            wall_rows = reuse ? max(wall_rows, 0) + n : max(wall_rows, n)
            ensure_capacity!(ts.ghost_scratch_w, 1)
        end
    end
    target_rows >= 0 && foreach(b -> ensure_capacity!(b, 1), _scratch_buffers(ts.ghost_geom))
    ts.ghost_fit_rows[] = (target_rows, wall_rows)
    return nothing
end
# A lazy buffer enters the budget once it has storage or a fixed capacity.
_has_budgeted_storage(g::Growable) = !isempty(parent(g)) || g.fixed
struct _Blocked{G <: Growable}
    g::G
    nb::Int
end
# The ghost scratches of the block stepper: `nb` rows per boundary particle (`_ghost_rows!`), the ghosts' share `ng / N` of
# the particles of the grid the budget was prepared for (`_prepare_budget!`); per particle `nb` rows on a moving grid
# (its sweeps change the ghosts: the budget is an upper bound there)
struct _GhostShare{G <: Growable}
    g::G
    nb::Int
    ng::Int
    N::Int
end
function _ghost_rows_buffer(ts, g::Growable, nb::Int, moving::Bool)
    _, N, ng, _ = ts.ghost_rows[]
    return (moving || N <= 0) ? _Blocked(g, nb) : _GhostShare(g, nb, ng, N)
end
_element_bytes(b::_GhostShare) = cld(b.nb * b.ng * _element_bytes(b.g), b.N)

struct _GhostFitWeights{G <: Growable}
    g::G
    stride::Int
    rows::Int
    particles::Int
end
_element_bytes(b::_GhostFitWeights) = cld(max(b.rows, 0) * b.stride * _element_bytes(b.g), max(b.particles, 1))
# The scratch of the scheme (the interaction buffer, the gradient cache) is replicated for the blocks of one launch
function particle_buffers(ts::BlockTimeStepper, moving::Bool, e2_width::Int = length(ts.blocks))
    sb, nb = ts.stages, length(ts.blocks)
    nc = _launch_width(ts, nb)
    geom = ts.ghost_geom
    _, N, _, stride = ts.ghost_rows[]
    target_rows, wall_rows = ts.ghost_fit_rows[]
    ghost_fit = _has_budgeted_storage(geom.donor) ? _scratch_buffers(geom) : ()
    # Reserve unused weights at zero capacity so a change of boundary operator cannot grow them.
    target_weights = _GhostFitWeights(geom.wt, stride, target_rows, N)
    wall_weights = _GhostFitWeights(geom.wt_w, stride, wall_rows, N)
    return (_stage_particle_buffers(sb, moving, nb, _has_implicit(ts), e2_width)...,
            (moving ? (ts.grid_w,) : ())...,
            ts.donors,
            map(st -> st.params, (ts.explicit_sources..., ts.implicit_sources...))...,
            (isempty(ts.wall_params) ? () : (_ghost_rows_buffer(ts, ts.ghost_scratch, nb, moving), values(ts.wall_params)...))...,
            (_has_budgeted_storage(ts.ghost_scratch_w) ? (_ghost_rows_buffer(ts, ts.ghost_scratch_w, nb, moving),) : ())...,
            (ts.grad_scratch === nothing ? () : (_Blocked(ts.grad_scratch, nc),))...,
            (_scheme_flux(sb.divergence_interpolator) isa WallFaces ? (_Blocked(_scheme_flux(sb.divergence_interpolator).slot, nc),) : ())...,
            ghost_fit..., target_weights, wall_weights,
            (_has_budgeted_storage(ts.ghost_map) ? (ts.ghost_map,) : ())...,
            (ent[2] for ent in values(ts.ghost_lists))...)
end
slot_buffers(ts::BlockTimeStepper) = map(g -> _Blocked(g, _launch_width(ts, length(ts.blocks))), slot_buffers(ts.stages))
fixed_buffers(ts::BlockTimeStepper) = ((ts.u2_ranges, length(ts.blocks)),)
particle_buffers(bs::BlockState, ::Bool) = (_Blocked(bs.data, bs.nb), _Blocked(bs.cfl, bs.nb))

_array_bytes(a::AbstractArray) = length(a) * sizeof(eltype(a))
_element_bytes(b::AbstractArray) = sizeof(eltype(b))

# Logical exchange array payload per part and on the host, counted by reference even when arrays alias.
# The arrays are made by the first step (and by a snapshot's `host_reduction`), so ask after one.
_exchange_bytes(devs::BlockDevices) = (; parts = [_held_bytes(values(pt.rows)) + _held_bytes(values(pt.scratch)) for pt in devs.parts],
                                         host = _held_bytes(values(devs.host)) + _held_bytes(values(devs.ghosts)))
_held_bytes(g::Growable) = _array_bytes(parent(g))
_held_bytes(a::AbstractArray) = isbitstype(eltype(a)) ? _array_bytes(a) : sum(_held_bytes, a; init = 0)
_held_bytes(c::Union{Tuple, NamedTuple, Base.ValueIterator}) = sum(_held_bytes, c; init = 0)
_held_bytes(::AbstractRange) = 0                            # (a share of the ghosts)
_held_bytes(x) = 0                                          # (a geometry version)
_element_bytes(b::_Blocked) = b.nb * _element_bytes(b.g)

_buffer(g::Growable) = g
_buffer(b::Union{_Blocked, _GhostShare, _GhostFitWeights, _WallSlots}) = b.g
_capacity(::Growable, n) = n
_capacity(b::_Blocked, n) = b.nb * n
_budget_slot_capacity(b, slots, layout) = _capacity(b, slots)
_budget_slot_capacity(b::_WallSlots, slots, ::Nothing) = b.used
# With changing geometry any row can enter a wall ring. Its reverse layout is bounded by the neighbour capacity.
_budget_slot_capacity(b::_WallSlots, slots, layout) = slots
_capacity(b::_GhostShare, n) = max(b.nb * cld(n * b.ng, b.N), 1)
_particle_capacity(b, n, slots, layout) = _capacity(b, n)
_particle_capacity(b::_GhostFitWeights, n, slots, ::Nothing) = clamp(b.rows, 0, n) * b.stride
# For a growable reservation every particle may fall in one fitted tag or group. The neighbour
# reservation bounds the longest stencil: N times that stencil in slot-major, possibly only one long row in row-major.
# Each stencil adds its donor to the neighbours (at most N distinct particles in the fit).
_particle_capacity(b::_GhostFitWeights, n, slots, ::Type{SlotMajorSlots}) = b.rows < 0 ? zero(n) : min(n * n, n + slots)
_particle_capacity(b::_GhostFitWeights, n, slots, ::Type{RowMajorSlots}) = b.rows < 0 ? zero(n) : n * min(n, slots + 1)

"""
    slots_per_particle(pg::ParticleGrid) -> Float64

Neighbour slots per particle that the current neighbour lists of `pg` occupy in its slot layout: the mean
neighbour count on a host grid (row-major slots), the maximum neighbour count on a device grid (slot-major
slots, `max_nb` slots per particle). The default of `reserve!`; raise it for a run whose neighbourhoods
grow (moving or adaptive grids).
"""
slots_per_particle(pg::ParticleGrid) = Float64(_slots_per_particle(pg))
# Keep the default reservation ratio exact: rounding the mean before multiplying by N can add a spurious slot.
_slots_per_particle(pg::ParticleGrid) = _slots_needed(pg) // max(pg.meta.N, 1)

# The slot capacity the current neighbour lists need (the capacity `pg.neighbor(pg)` sized them for).
function _slots_needed(pg::ParticleGrid)
    N = pg.meta.N
    N == 0 && return 0
    total = sum(view(pg.neighbor.counts, 1:N))
    return _slot_capacity(eltype(pg.neighbor.ranges), total, pg.meta.max_nb, N)
end

"""
    memory_estimate(pg::ParticleGrid, objs...; particles = pg.meta.N, slots = _slots_needed(pg)) -> NamedTuple

Prices registered grid, stepper and interpolator buffers for the current layout. Supplying `particles`
or `slots` prices a reservation of those capacities. Reused ghost fits reserve the sum of the rows
across fitted groups, counted separately for target and wall-point weights. With reuse disabled,
each weight array is sized for its largest launch. Growable reservations allow every particle in
one such launch and use the largest stencil the reservation can hold. The reported `per_particle` and `per_slot` rates
describe the current stencil and ghost share. The total `bytes` prices the integer ghost rows and, for a
reservation, the full stencil allowance. It includes `fixed` bytes for such arrays as the cell list and
per-block scratch. `allocated` includes growth headroom when estimating unreserved buffers.
After a boundary change, the estimate describes the new layout. Existing reserved buffers keep
their capacities until the next `reserve!`. Reserve again before stepping after replacing a
per-block wall operator with one that reduces over blocks, since it can allocate a new wall
parameter buffer for the existing tag.
The estimate can allocate buffers that are created lazily, such as tag lists and wall parameters. Returns
`(; bytes, per_particle, per_slot, fixed, particles, slots, allocated)`.

Include optional static patch scratch with [`prepare_patch_loads!`](@ref) before estimating or reserving.
The estimate covers registered array payloads. Temporary device query and donor-map arrays used by
unreserved moving-boundary sweeps are outside this estimate. A device grid fixed by [`reserve!`](@ref)
uses the host sweep and avoids those arrays. Estimate each `BlockDevices` part with its own grid,
stepper, block state and scheme, including its copy of any prescribed wall velocity cache. A split run also
holds the capacities of
`BlockPart.rows` (gathered, send and receive rows, ghost index lists and maps, or one sum per ghost
on the [wall sum path](@ref wall_partial_type)) and
`BlockPart.scratch` (device reduction exchange arrays). The host also holds cached ghost lists and
`BlockDevices.host` (one receive vector per part and an accumulator per exchange key). These
arrays are outside the per-stepper estimate. After a step, `HyperCloudCore._exchange_bytes(devs)` counts their
logical payload. With `Array` storage, the per-part ghost lists alias the host list and maps can alias across
parts. The tally counts these references separately and excludes transfer staging, runtime overhead and other
device allocations.
"""
function memory_estimate(pg::ParticleGrid, objs...; particles::Union{Int, Nothing} = nothing, slots::Union{Int, Nothing} = nothing)
    reservation = particles !== nothing || slots !== nothing
    particles = something(particles, pg.meta.N)
    slots = slots === nothing ? _slots_needed(pg) : slots
    particles >= 0 && slots >= 0 || throw(ArgumentError("particles and slots must be non-negative"))
    budget = _budget_layout(pg, objs)
    exact = _exact_run(pg)
    layout = reservation && !exact ? eltype(pg.neighbor.ranges) : nothing
    bytes = Int(_budget_bytes(budget, big(particles), big(slots), layout, true))
    allocated = _budget_bytes(budget, big(particles), big(slots), layout, exact)
    if !reservation
        allocated += sum(_retained_wall_bytes, budget.slots; init = 0)
    end
    return (; bytes, budget.per_particle, budget.per_slot, budget.fixed, particles, slots, allocated = Int(allocated))
end

_retained_wall_bytes(::Any) = 0
_retained_wall_bytes(b::_WallSlots) = b.g.fixed ? max(0, length(b.g) - b.used) * _element_bytes(b) : 0

_budget_particle_buffers(o, pg, moving) = particle_buffers(o, moving)
_budget_particle_buffers(ts::BlockTimeStepper, pg, moving) =
    particle_buffers(ts, moving, _e2_width(_storage_plan(ts, pg), length(ts.blocks)))

function _budget_layout(pg, objs)
    foreach(o -> _prepare_budget!(o, pg), objs)
    moving = _is_moving(pg)
    all = (pg, objs...)
    particles = collect(Iterators.flatten(_budget_particle_buffers(o, pg, moving) for o in all))
    slots = collect(Iterators.flatten(slot_buffers(o) for o in all))
    buffers = collect(Iterators.flatten(fixed_buffers(o) for o in all))
    ranges = pg.neighbor.ranges
    per_particle = sum(_element_bytes, particles; init = 0) + _element_bytes(ranges)
    per_slot = sum(_element_bytes, slots; init = 0)
    fixed = sum(_array_bytes, Iterators.flatten(fixed_arrays(o) for o in all); init = 0) + _element_bytes(ranges)
    fixed += sum(gn -> last(gn) * _element_bytes(first(gn)), buffers; init = 0)
    return (; particles, slots, buffers, ranges, per_particle, per_slot, fixed)
end

function _budget_bytes(budget, n, slots, layout, exact::Bool)
    priced(g, count) = ceil(BigInt, count * _growth(g, exact)) * _element_bytes(g)
    particle_bytes = sum(b -> priced(_buffer(b), _particle_capacity(b, n, slots, layout)), budget.particles; init = 0)
    slot_bytes = sum(b -> priced(_buffer(b), _budget_slot_capacity(b, slots, layout)), budget.slots; init = 0)
    # `fixed` already includes the extra range sentinel.
    range_bytes = priced(budget.ranges, n + 1) - _element_bytes(budget.ranges)
    return budget.fixed + particle_bytes + slot_bytes + range_bytes
end
_growth(g::Growable, exact::Bool) = (g.fixed || g.exact || exact) ? 1 // 1 : GROWTH_HEADROOM

# Whether the run on the grid `pg` cannot grow its buffers (`_exact_sizes!`): its state buffer says so
_exact_run(pg::ParticleGrid) = pg.rhos.exact

"""
    _exact_sizes!(pg::ParticleGrid, objs...)

Marks the run on `pg` as one that cannot grow its buffers (a static grid: no grid mover, no moving pieces, no particle
adaptivity; the caller decides, HyperCloud's runners for the block form): every buffer of the grid and of `objs` is
sized exactly when it grows, without the headroom `GROWTH_HEADROOM`, and so are the buffers made later for the grid (a
`BlockState`, the buffers of a block stepper at its first step). The grid keeps fixed reservations. Other existing grid buffers
and prepared wall-row and wall field buffers shrink to their live lengths if they have spare capacity.
A growable buffer normally takes 25 % headroom.
`memory_estimate(…).allocated` accounts for the headroom of the registered buffers.
"""
function _exact_sizes!(pg::ParticleGrid, objs...)
    _is_moving(pg) && throw(ArgumentError("_exact_sizes!: the grid moves (a mover or moving pieces), its buffers grow"))
    _mark_exact!(pg, objs...)
    # the grid's buffers, made with the headroom when it was built: cut to their length (as `reserve!` does, contents kept)
    N = pg.meta.N
    foreach(g -> _cut!(g, N), particle_buffers(pg, false))
    foreach(g -> _cut!(g, _slots_needed(pg)), slot_buffers(pg))
    _cut!(pg.neighbor.ranges, N + 1)
    foreach(o -> _cut_wall_rows!(o, N), objs)
    return nothing
end
_cut!(g::Growable, n::Int) = (length(g.data) > n && !g.fixed && (g.data = _resized(g.data, n)); nothing)
_cut_wall_rows!(::Any, n) = nothing
_cut_wall_rows!(m::MUSCL, n) = _cut_wall_rows!(m.flux, n)
function _cut_wall_rows!(w::WallFaces, n)
    for g in _wall_row_buffers(w)
        if length(g) > n && !g.fixed
            w.host.rows_version = -1
            _cut!(g, n)
        end
    end
    if w.handback !== nothing
        _cut!(w.handback.B, n)
        _cut!(w.handback.gamma, w.host.rev_slots)
        w.host.handback_setup.version[] = -1
    end
    for g in _wall_field_buffers(w.static_field)
        if length(g) > n && !g.fixed
            w.host.field_setup.version[] = -1
            _cut!(g, n)
        end
    end
    return nothing
end
function _mark_exact!(pg::ParticleGrid, objs...)
    moving = _is_moving(pg)
    pg.neighbor.ranges.exact = true
    for o in (pg, objs...)
        _mark_exact_buffers!(o, moving)
    end
    return nothing
end
function _mark_exact_buffers!(o, moving)
    foreach(_set_exact!, particle_buffers(o, moving))
    foreach(_set_exact!, slot_buffers(o))
    foreach(gn -> _set_exact!(first(gn)), fixed_buffers(o))
    _mark_exact_extra!(o)
    return nothing
end
_set_exact!(g::Growable) = (g.exact = true; nothing)
_set_exact!(b) = _set_exact!(b.g)
# (buffers of an object that the budget lists only once they exist)
_mark_exact_extra!(::Any) = nothing
function _mark_exact_extra!(ts::BlockTimeStepper)
    foreach(_set_exact!, (ts.ghost_scratch, ts.ghost_scratch_w, ts.ghost_map, ts.grid_w, ts.donors, ts.u2_ranges, ts.ghost_geom.donor,
                          ts.ghost_geom.degree, ts.ghost_geom.wt, ts.ghost_geom.wt_w))
    ts.grad_scratch === nothing || _set_exact!(ts.grad_scratch)
    foreach(g -> _set_exact!(g), _state_buffers(ts.stages, true))
    foreach(g -> _set_exact!(g), _substep_buffers(ts.stages))
    _mark_exact_extra!(ts.stages.divergence_interpolator)
    return nothing
end

"""
    reserve!(pg::ParticleGrid, objs...; limit, tolerance = 0.05, slots_per_particle = slots_per_particle(pg)) -> NamedTuple

Sizes every growable buffer of the grid `pg` and of the time stepper and interpolators `objs` once, to the
largest particle capacity whose `memory_estimate` fits `limit` bytes less the fraction `tolerance`, with
`slots_per_particle` neighbour slots per particle, and freezes the capacities: from then on
`ensure_capacity!` throws a `CapacityError` instead of reallocating a buffer (a reallocation holds the old
and the new array at the same time). Call it on the objects of the run that live on the device, right
after construction and before the first step. `slots_per_particle` defaults to what the current
neighbour lists occupy (the host grid's search is the "CPU pretest" of the run); raise it for a moving or
adaptive run whose neighbourhoods grow. Reserve again before stepping after a change of boundary
operators that requires more ghost-fit scratch or a new boundary group list, even when the number of fit
rows stays the same. Throws an `ArgumentError` if the current particle count or
neighbour lists do not fit the limit. Returns `(; particles, slots, bytes, limit)`: the reserved
capacities and the bytes the buffers occupy.

A reservation on the objects of one `BlockPart` covers the registered buffers and excludes the
split exchange workspace described by `memory_estimate`. Split runs have no overall memory limit.
"""
function reserve!(pg::ParticleGrid, objs...; limit::Integer, tolerance::Real = 0.05,
                  slots_per_particle::Real = _slots_per_particle(pg))
    0 <= tolerance < 1 || throw(ArgumentError("tolerance must be in [0, 1), got $tolerance"))
    slots_per_particle >= 0 || throw(ArgumentError("slots_per_particle must be non-negative, got $slots_per_particle"))
    budget = _budget_layout(pg, objs)
    N, needed = pg.meta.N, _slots_needed(pg)
    # The usable bytes and the slot demand in exact arithmetic (a float tolerance or ratio as the exact rational it is):
    # in floats, `limit (1 − 2^-60)` rounded up to `limit`, and a Float16 ratio overflowed at 65 504 slots
    tol    = _exact(tolerance)
    ratio  = _exact(slots_per_particle)
    allowed = Int(fld(limit * (1 - tol), 1))
    layout = _exact_run(pg) ? nothing : eltype(pg.neighbor.ranges)
    min_bytes = _budget_bytes(budget, big(0), big(0), layout, true)
    allowed >= min_bytes ||
        throw(ArgumentError("a limit of $limit bytes does not even hold the minimum layout ($min_bytes bytes)"))
    # Search using the same integer buffer capacities used for the allocation.
    slots_for(n) = cld(n * ratio, 1)
    bytes_for(n) = _budget_bytes(budget, big(n), slots_for(n), layout, true)
    # Each candidate needs at least one neighbour range per particle.
    particles, upper = 0, div(allowed - budget.fixed, _element_bytes(budget.ranges))
    while particles < upper
        n = upper - (upper - particles) ÷ 2
        if bytes_for(n) <= allowed
            particles = n
        else
            upper = n - 1
        end
    end
    slots = Int(slots_for(particles))
    particles >= N || throw(ArgumentError(
        "a limit of $limit bytes holds $particles particles at $slots_per_particle slots each, the grid has $N " *
        "(the current layout needs $(memory_estimate(pg, objs...).bytes) bytes)"))
    slots >= needed || throw(ArgumentError(
        "the reservation holds $slots neighbour slots, the current neighbour lists need $needed: " *
        "raise `slots_per_particle` (now $slots_per_particle, the lists occupy $(_slots_per_particle(pg)))"))

    bytes = Int(bytes_for(particles))
    # A reservation can shrink or repurpose the buffers that hold a fitted wall group's weights.
    for obj in objs
        obj isa BlockTimeStepper && (obj.ghost_fit_cache.version = -1)
    end
    _reserve_ranges!(pg.neighbor, particles)            # N + 1 entries, the new tail marked empty
    for b in budget.particles
        _reserve!(_buffer(b), Int(_particle_capacity(b, big(particles), big(slots), layout)))
    end
    for b in budget.slots
        _reserve!(_buffer(b), _budget_slot_capacity(b, slots, layout))
    end
    for (g, n) in budget.buffers
        _reserve!(g, n)
    end
    return (; particles, slots, bytes, limit = Int(limit))
end

# A real number as the exact rational it is (a float too: every float is a dyadic rational), for the host-side arithmetic
# of `reserve!`
_exact(x::Integer) = Rational{BigInt}(x)
_exact(x::Rational) = Rational{BigInt}(x)
_exact(x::AbstractFloat) = (isfinite(x) || throw(ArgumentError("expected a finite number, got $x")); Rational{BigInt}(x))
_exact(x::Real) = Rational{BigInt}(x)

# Exactly `n` elements (no headroom; a buffer that is larger, e.g. from the 25 % headroom of a growth or
# of the host grid a device grid was copied from, is shrunk), then fixed.
function _reserve!(g::Growable, n::Int)
    length(g.data) == n || (g.data = _resized(g.data, n))
    g.fixed = true
    return nothing
end

_resized(v::Vector, n::Int) = resize!(v, n)
function _resized(v::AbstractVector, n::Int)
    w = similar(v, n)
    m = min(n, length(v))
    m == 0 || copyto!(w, 1, v, 1, m)
    return w
end

function _reserve_ranges!(nd::NeighborData, particles::Int)
    old_len = length(nd.ranges)
    _reserve!(nd.ranges, particles + 1)
    old_len < particles + 1 && fill!(view(nd.ranges, (old_len + 1):(particles + 1)), _empty_slots(eltype(nd.ranges)))
    return nothing
end
