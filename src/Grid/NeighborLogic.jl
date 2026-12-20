
@inline get_n_offsets(::Val{1}) = 3
@inline get_n_offsets(::Val{2}) = 9
@inline get_n_offsets(::Val{3}) = 27

"""
    GlobalBins(T, domain_mins, domain_maxs, R, max_particles, is_periodic)

The coarse cell list of the neighbour search, stored as a counting sort (every pass of its
construction is a kernel; see `build_global_bins!`):

- `cell_particles`: particle indices sorted by bin, in descending index order within a bin;
- `cell_start` (`num_bins + 2` entries): the particles of bin `b` are
  `cell_particles[cell_start[b]:cell_start[b + 1] - 1]`; bin `num_bins + 1` is the always-empty dummy
  bin that `bin_neighbors` points to for out-of-domain and repeated offsets;
- `cell_count`: particles per bin (also the scatter cursor while building);
- `bin_of`: the bin of every particle;
- `bin_neighbors`: the `3^D` bins around every bin, fixed at construction (periodic axes wrap).

Bins are at least `R` wide, so the ±1-bin window around a particle's bin contains all its neighbours.
"""
function GlobalBins(::Type{T}, domain_mins::Space{D, T}, domain_maxs::Space{D, T}, R::Real, max_particles::Int,
                    is_periodic::SVector{D, Bool}) where {D, T}
    domain_size = domain_maxs .- domain_mins

    # `floor` guarantees coarse_size = domain_size / coarse_dims ≥ R (`ceil` gave coarse_size ≤ R, which
    # misses neighbours between `coarse_size` and `R` away from a particle at the edge of its bin). The bins are wider than
    # the cutoff of the lists (`_cutoff_sq`, R (1 + 32 eps)) by the round-off of the bin coordinates (eps per bin along the
    # axis): with bins exactly `R` wide (the domain a multiple of R, a lattice) a pair at the cutoff whose two positions
    # rounded to either side of a bin was two bins apart and missed.
    coarse_dims = ntuple(d -> max(1, floor(Int, domain_size[d] / (R * (1 + (40 + 4 * domain_size[d] / R) * eps(T))))), Val(D))
    coarse_size = domain_size ./ coarse_dims
    num_bins    = prod(coarse_dims)
    cap         = ceil(Int, max_particles * 1.25)

    N_OFF = get_n_offsets(Val(D))
    bin_neighbors = Vector{SVector{N_OFF, Int}}(undef, num_bins)
    _fill_bin_neighbors!(bin_neighbors, coarse_dims, is_periodic)

    return GlobalBins{D, T, N_OFF}(domain_mins, domain_maxs, coarse_size, coarse_dims,
                                   fill(num_bins + 1, num_bins + 2), zeros(Int, num_bins + 1),
                                   Growable(zeros(Int, cap)), Growable(zeros(Int, cap)), bin_neighbors)
end

# The 3^D window around every bin, with per-axis periodic wrapping (host, once per grid).
function _fill_bin_neighbors!(bin_neighbors::Vector{SVector{N_OFF, Int}}, coarse_dims::NTuple{D, Int},
                              is_per::SVector{D, Bool}) where {N_OFF, D}
    ci = CartesianIndices(coarse_dims)
    li = LinearIndices(coarse_dims)
    window = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    num_bins  = prod(coarse_dims)
    dummy_bin = num_bins + 1

    for b in 1:num_bins
        cart_idx = ci[b]
        raw = ntuple(Val(N_OFF)) do idx
            nb_cart = cart_idx + window[idx]
            valid_bin = true
            final_cart = ntuple(Val(D)) do d
                nc = nb_cart[d]
                cd = coarse_dims[d]
                if nc < 1 || nc > cd
                    is_per[d] && return mod1(nc, cd)
                    valid_bin = false
                    return 1                      # junk, caught by valid_bin
                end
                return nc
            end
            valid_bin ? li[CartesianIndex(final_cart)] : dummy_bin
        end
        # A periodic axis with fewer than three bins maps several offsets onto the same bin. Visiting
        # it more than once would list every neighbour in it several times, so repeats become the dummy bin.
        bin_neighbors[b] = SVector{N_OFF, Int}(ntuple(Val(N_OFF)) do idx
            v = raw[idx]
            any(k -> raw[k] == v, 1:(idx - 1)) ? dummy_bin : v
        end)
    end
    return nothing
end

# =========================================================================
# FAST SPATIAL HASHING (Coordinates -> 1D Bin Index)
# =========================================================================
"""
    get_flat_bin_index(pos, mins, bin_size, dims)

Converts 1D, 2D, or 3D physical coordinates into a flattened, 1D array index corresponding to a specific spatial coarse bin.
"""
@inline function get_flat_bin_index(pos::Space{1, T}, mins::Space{1, T}, bin_size::Space{1, T}, dims::NTuple{1, Int}) where {T}
    return _bin_coordinate(pos[1], mins[1], bin_size[1], dims[1])
end

@inline function get_flat_bin_index(pos::Space{2, T}, mins::Space{2, T}, bin_size::Space{2, T}, dims::NTuple{2, Int}) where {T}
    return _bin_coordinate(pos[1], mins[1], bin_size[1], dims[1]) + (_bin_coordinate(pos[2], mins[2], bin_size[2], dims[2]) - 1) * dims[1]
end

@inline function get_flat_bin_index(pos::Space{D, T}, mins::Space{D, T}, bin_size::Space{D, T}, dims::NTuple{D, Int}) where {D, T}
    cartesian = ntuple(Val(D)) do d
        _bin_coordinate(pos[d], mins[d], bin_size[d], dims[d])
    end
    return LinearIndices(dims)[cartesian...]
end

# The bin of a coordinate along one axis, clamped to `1:n`. The ratio is clamped as a float before the conversion: a
# non-finite position (a blown-up Lagrangian run) lands in the first bin instead of throwing `InexactError` from
# `floor(Int, NaN)` inside a kernel (which ended the run without its data), and a huge one cannot overflow `Int`.
# Every finite position gets the bin it got before (`clamp(floor(r) + 1, 1, n) == floor(clamp(r, 0, n - 1)) + 1`).
@inline function _bin_coordinate(x::T, lo::T, h::T, n::Int) where {T}
    r = (x - lo) / h
    r = ifelse(isnan(r), zero(T), clamp(r, zero(T), T(n - 1)))
    return floor(Int, r) + 1
end

# =========================================================================
# GLOBAL BIN BUILDING (counting sort)
# =========================================================================
"""
    build_global_bins!(pg::ParticleGrid)

Rebuilds the cell list for the current positions: bin index and per-bin histogram (atomic adds), a
prefix sum over the bins, an atomic scatter into `cell_particles`, and an insertion sort of every
bin's (small) segment by descending particle index. The sort makes the lists independent of the order
in which the atomics landed, so the neighbour lists, and everything computed from them, are the same
on every backend and in every run.
"""
function build_global_bins!(pg::ParticleGrid)
    N       = pg.meta.N
    bins    = pg.bins
    backend = _launch_backend(pg)
    nb      = prod(bins.coarse_dims)
    cs, cc, cp, bo = bins.cell_start, bins.cell_count, bins.cell_particles, bins.bin_of

    fill!(cc, 0)
    foreach_particle(_bin_count!, backend, N, (bo, cc, pg.core.positions, bins.mins, bins.coarse_size, bins.coarse_dims))

    # Segment starts: exclusive prefix sum of the counts, 1-based; the dummy bin nb + 1 is empty.
    fill!(view(cs, 1:1), 0)
    cumsum!(view(cs, 2:nb + 1), view(cc, 1:nb))
    view(cs, 1:nb + 1) .+= 1
    fill!(view(cs, nb + 2:nb + 2), N + 1)

    fill!(view(cc, 1:nb), 0)                              # reused as the scatter cursor; ends up as the count again
    foreach_particle(_bin_scatter!, backend, N, (cp, bo, cs, cc))
    foreach_particle(_bin_sort!, backend, nb, (cp, cs))
    return nothing
end

# Kernel bodies of the cell list (see Backend.jl).
@inline function _bin_count!(i, bin_of, cell_count, pos, mins, coarse_size, coarse_dims)
    b = get_flat_bin_index(pos[i], mins, coarse_size, coarse_dims)
    bin_of[i] = b
    KA.@atomic cell_count[b] += 1
    return nothing
end

@inline function _bin_scatter!(i, cell_particles, bin_of, cell_start, cursor)
    b = bin_of[i]
    k = KA.@atomic cursor[b] += 1
    cell_particles[cell_start[b] + k - 1] = i
    return nothing
end

# One bin per work item: insertion sort of its segment, descending (the order the former linked list produced).
@inline function _bin_sort!(b, cell_particles, cell_start)
    lo = cell_start[b]
    hi = cell_start[b + 1] - 1
    @inbounds for s in (lo + 1):hi
        v = cell_particles[s]
        t = s - 1
        while t >= lo && cell_particles[t] < v
            cell_particles[t + 1] = cell_particles[t]
            t -= 1
        end
        cell_particles[t + 1] = v
    end
    return nothing
end

# =========================================================================
# SLOT LAYOUTS
#
# Row-major (`UnitRange{Int}` slot ranges): the slots of a particle are contiguous, the layout the
# host likes. Slot-major (`StepRange{Int, Int}` with stride N): slot k of all particles is contiguous,
# so the threads of a wavefront, which handle consecutive particles, read consecutive addresses; the
# layout a device likes (it pads every particle to `max_nb` slots). The element type of `ranges`
# selects the layout; `device_grid` converts between them.
# =========================================================================
const RowMajorSlots  = UnitRange{Int}
const SlotMajorSlots = StepRange{Int, Int}

@inline _slot_range(::Type{RowMajorSlots}, i, c, incl, N)  = (incl - c + 1):incl
@inline _slot_range(::Type{SlotMajorSlots}, i, c, incl, N) = i:N:(i + (c - 1) * N)
# The last slot in use, including any preceding padding, in either layout.
_last_live_slot(ranges) = maximum(r -> isempty(r) ? 0 : last(r), ranges; init = 0)

_slot_capacity(::Type{RowMajorSlots}, total, max_nb, N)  = total
_slot_capacity(::Type{SlotMajorSlots}, total, max_nb, N) = max_nb * N
_empty_slots(::Type{RowMajorSlots})  = 1:0
_empty_slots(::Type{SlotMajorSlots}) = 1:1:0
_slot_sentinel(::Type{RowMajorSlots}, cap, N)  = (cap + 1):cap              # `first - 1` is the number of slots in use
_slot_sentinel(::Type{SlotMajorSlots}, cap, N) = (cap + 1):max(N, 1):cap

"""
    with_slot_layout(nd::NeighborData, N, R) -> NeighborData

The neighbour data of `N` particles in the layout `R` (`RowMajorSlots` or `SlotMajorSlots`), the same
object if it already has it. Host arrays only.
"""
function with_slot_layout(nd::NeighborData{D, T, WF}, N::Int, ::Type{R}) where {D, T, WF, R}
    eltype(nd.ranges) === R && return nd
    old    = nd.ranges
    counts = [length(old[i]) for i in 1:N]
    max_nb = maximum(counts; init = 0)
    cap    = _slot_capacity(R, sum(counts), max_nb, N)
    incl   = cumsum(counts)
    ranges = fill(_empty_slots(R), length(old))
    for i in 1:N; ranges[i] = _slot_range(R, i, counts[i], incl[i], N); end
    ranges[N + 1] = _slot_sentinel(R, cap, N)
    indices = Vector{Int}(undef, cap); weights = Vector{T}(undef, cap); distances = Vector{Space{D, T}}(undef, cap)
    for i in 1:N
        for (k_new, k_old) in zip(ranges[i], old[i])
            indices[k_new]   = nd.indices[k_old]
            weights[k_new]   = nd.weights[k_old]
            distances[k_new] = nd.distances[k_old]
        end
    end
    return NeighborData{D, T, WF}(nd.weight_func, Growable(ranges), Growable(indices), Growable(weights), Growable(distances),
                                  nd.counts, nd.offsets)
end

# =========================================================================
# NEIGHBOUR SEARCH
# =========================================================================
"""
    (nd::NeighborData)(pg::ParticleGrid; wrap = true)

Rebuilds the neighbour lists in the grid's slot layout. The passes run through the grid's execution
backend, including for a grid built with `device_grid`.

# Details
- Forces physical coordinates back into the primary periodic domain limits if periodicity is active
  (`wrap = false` skips it, for positions that a search has wrapped already, e.g. those restored from a checkpoint:
  `mins + mod(x − mins, L)` is not guaranteed to return such a position bit for bit in floating point).
- Rebuilds the cell list (`build_global_bins!`).
- **Pass 1 (Counting):** Scans the adjacent bins to count neighbours within the interaction radius of
  each particle. Row-major slots use the prefix sum to place each row. Slot-major slots use the
  largest count and a stride equal to the particle count.
- **Pass 2 (Writing):** Rescans the bins, writing neighbour indices, weights and distances into the slots.
"""
function (nd::NeighborData{D, T})(pg::ParticleGrid{D, M, T}; wrap::Bool = true) where {D, M, T}
    backend = _launch_backend(pg)
    N = pg.meta.N
    R = eltype(nd.ranges)                                 # the slot layout

    # --- ENFORCE PER-AXIS PERIODIC WRAPPING ---
    if wrap && any(pg.domain.is_periodic)
        foreach_particle(_wrap_position!, backend, N, (pg.core.positions, pg.domain.is_periodic, pg.domain.L, pg.domain.canvas_mins))
    end

    build_global_bins!(pg)

    pos  = pg.core.positions
    bins = pg.bins
    R_sq = _cutoff_sq(pg.meta.R)                         # (the cutoff of the lists, see `_cutoff_sq`)
    L, L_inv = pg.domain.L_wrap, pg.domain.invL_wrap

    # --- PASS 1: COUNTING ---
    counts = nd.counts
    foreach_particle(_count_neighbours!, backend, N,
        (counts, pos, bins.bin_of, bins.cell_start, bins.cell_particles, bins.bin_neighbors, L, L_inv, R_sq))

    # Row-major slots use the prefix sum to place each row. The slot-major
    # layout has a fixed stride and needs only the largest row for capacity.
    incl = R === SlotMajorSlots ? nothing : pg.shared.int_buffer
    total_neighbors = if incl === nothing || N == 0
        0
    else
        cumsum!(view(incl, 1:N), view(counts, 1:N))
        sum(view(counts, 1:N))
    end
    pg.meta.max_nb  = maximum(view(counts, 1:N); init = 0)
    capacity = _slot_capacity(R, total_neighbors, pg.meta.max_nb, N)
    foreach_particle(_neighbour_ranges!, backend, N, (nd.ranges, incl, counts, N))
    fill!(view(nd.ranges, (N + 1):(N + 1)), _slot_sentinel(R, capacity, N))
    ensure_capacity!(nd, capacity)

    # --- PASS 2: WRITING ---
    offsets = nd.offsets
    fill!(offsets, 0)
    foreach_particle(_write_neighbours!, backend, N,
        (pos, bins.bin_of, bins.cell_start, bins.cell_particles, bins.bin_neighbors, L, L_inv, R_sq,
         nd.ranges, offsets, nd.indices, nd.weights, nd.distances, nd.weight_func))

    pg.meta.geometry_version = _next_geometry_version!()   # neighbour lists, distances and weights changed
    return nothing
end

# =========================================================================
# LOCAL REPAIR AFTER A CHANGE OF THE PARTICLE SET
# =========================================================================
"""
    _repair_neighbours!(pg, new_index, dirty) -> Bool

Brings the neighbour lists up to date after the particle arrays were compacted and extended (`_apply_topology!`),
without searching the neighbours of every particle. `new_index[i]` is the new index of the old particle `i` (0: removed;
the compaction keeps the order), the particles from `maximum(new_index) + 1` on are new, and `dirty` are the survivors
(new indices) that had a removed particle among their neighbours.

A particle that neither lost nor gained a neighbour keeps its list: its slots stay where they are and their entries
are renumbered (the order within a list is that of the cell list, which an order-preserving renumbering keeps, and the
positions have not changed). The lists of the dirty particles, of the new particles and of the particles within `R` of
a new one are counted and written again from the rebuilt cell list, with the kernels of the full search, into slots
behind the ones in use. The lists are those a full search gives, entry for entry; the slot layout is not (the old
slots of the rewritten lists stay unused), so a full search has to follow before anything relies on the layout (the
particle management does one at the end of a call). The search of one round of events cost a tenth of a time step,
for a few dozen changed particles; with up to eight rounds per call it was most of the cost of the management on
flows whose active region is small (a 3-D blast: 77 %).

Host grids in the row-major layout only: returns `false` without changing anything on other grids. It also returns
`false` when the slot buffers are frozen (`reserve!`) and too small; by then the cell list (`pg.bins`) has been rebuilt
for the new particle set and the counts of the marked particles written (`pg.neighbor.counts`, `pg.shared.bit_buffer`),
but no list or slot range has changed. The caller then searches in full, which rebuilds all of them.
"""
function _repair_neighbours!(pg::ParticleGrid{D, M, T}, new_index::Vector{Int}, dirty::Vector{Int}) where {D, M, T}
    nd = pg.neighbor
    (eltype(nd.ranges) === RowMajorSlots && parent(pg.core.positions) isa Array && parent(nd.indices) isa Array) || return false
    N      = pg.meta.N
    N_old  = length(new_index)
    N_kept = maximum(new_index; init = 0)
    backend = _launch_backend(pg)
    pos  = pg.core.positions
    R_sq = _cutoff_sq(pg.meta.R)                         # (the cutoff of the lists, see `_cutoff_sq`)
    L, L_inv = pg.domain.L_wrap, pg.domain.invL_wrap
    used = first(nd.ranges[N_old + 1]) - 1                # slots in use (the sentinel of the old particle set)

    # The particles whose lists are written again: the cell list first (it gives the neighbours of the new particles)
    t_lap = time_ns()
    build_global_bins!(pg)
    t_lap = _adapt_lap!(:repair_bins, t_lap)
    bins = pg.bins
    mark = pg.shared.bit_buffer
    fill!(view(mark, 1:N), false)
    for i in dirty; mark[i] = true; end
    idx, dvec = Int[], Space{D, T}[]
    R_mark = _mark_sq(pg.meta.R)       # (every particle whose list can hold `a`: the cutoff of the lists and a margin)
    for a in (N_kept + 1):N
        mark[a] = true
        n = _collect_near!(pg, pos[a], R_mark, idx, dvec)
        for k in 1:n; mark[idx[k]] = true; end
    end
    list = findall(view(mark, 1:N))
    t_lap = _adapt_lap!(:repair_mark, t_lap)

    # Their counts and slots, behind the slots in use
    counts = nd.counts
    foreach_particle(_count_listed!, backend, length(list),
        (list, counts, pos, bins.bin_of, bins.cell_start, bins.cell_particles, bins.bin_neighbors, L, L_inv, R_sq))
    need = used
    for i in list; need += counts[i]; end
    (need > length(nd.indices) && nd.indices.fixed) && return false
    ensure_capacity!(nd, need)

    t_lap = _adapt_lap!(:repair_count, t_lap)
    # The survivors' slot ranges follow the compaction (ascending: a particle never moves up), their entries are renumbered
    ranges = nd.ranges
    if N_kept < N_old
        @inbounds for i in 1:N_old
            w = new_index[i]
            (w == 0 || w == i) || (ranges[w] = ranges[i])
        end
        foreach_particle(_renumber_slots!, backend, N_kept, (ranges, nd.indices, new_index, mark))
    end
    t_lap = _adapt_lap!(:repair_renumber, t_lap)
    at = used
    offsets = nd.offsets
    @inbounds for i in list
        ranges[i]  = (at + 1):(at + counts[i])
        offsets[i] = 0
        at += counts[i]
    end
    ranges[N + 1] = _slot_sentinel(RowMajorSlots, need, N)
    foreach_particle(_write_listed!, backend, length(list),
        (list, pos, bins.bin_of, bins.cell_start, bins.cell_particles, bins.bin_neighbors, L, L_inv, R_sq,
         ranges, offsets, nd.indices, nd.weights, nd.distances, nd.weight_func))
    for i in list; pg.meta.max_nb = max(pg.meta.max_nb, counts[i]); end
    pg.meta.geometry_version = _next_geometry_version!()
    _adapt_lap!(:repair_write, t_lap)
    return true
end

# Kernel bodies (see Backend.jl): the passes of the full search for the listed particles, and the renumbering of the
# entries of a kept list (the rewritten ones, `skip`, hold removed particles until they are written again)
@inline _count_listed!(q, list, counts, args...) = _count_neighbours!(@inbounds(list[q]), counts, args...)
@inline _write_listed!(q, list, args...) = _write_neighbours!(@inbounds(list[q]), args...)
@inline function _renumber_slots!(i, ranges, indices, new_index, skip)
    @inbounds if !skip[i]
        for k in ranges[i]
            indices[k] = new_index[indices[k]]
        end
    end
    return nothing
end

# =========================================================================
# KERNEL BODIES OF THE NEIGHBOUR SEARCH (see Backend.jl)
# =========================================================================
@inline function _wrap_position!(i, pos::AbstractVector{Space{D, T}}, is_per, L_vec, mins_vec) where {D, T}
    @inbounds p_i = pos[i]
    @inbounds pos[i] = Space{D, T}(ntuple(Val(D)) do d
        p = p_i[d]
        is_per[d] ? mins_vec[d] + mod(p - mins_vec[d], L_vec[d]) : p
    end)
    return nothing
end

# The squared cutoff of the neighbour lists: `R²` widened by `64 eps` (a relative 32 eps on the distance). A pair at the
# cutoff itself (a lattice with `R` a multiple of the spacing) was listed or not by the rounding of its two positions
# with the bare `d2 <= R²`, so that a uniform periodic lattice got different stencils at different particles (1-D,
# R = 2Δx: 3 or 4 neighbours, i.e. one-sided ones; Shepard volumes 0.90-1.10 Δx instead of Δx). The tolerance is
# relative to `R` only: a pair is decided by its computed squared distance alone, the same wherever the cloud lies (a
# tolerance of the positions' magnitude listed a Float32 pair 0.25098 apart with R = 0.25 at the origin 10 000 and not
# at 0). It covers the round-off of the positions of a lattice with `|x| ≲ 10 R`. Every search of the lists (the full
# one, the repair, `_ensure_lists!`), the refresh of the distances (`refresh_geometry!`) and the capacity estimates
# use it; the bins are wider than it (`GlobalBins`), so the ±1-bin window holds every listed pair.
@inline _cutoff_sq(R::T) where {T} = R^2 * (1 + 64 * eps(T))
# A bound of it for the host-side searches around a point (`_collect_near!`), which compute the distances otherwise
@inline _mark_sq(R::T) where {T} = _cutoff_sq(R) * (1 + 16 * eps(T))

@inline function _count_neighbours!(i, counts, pos, bin_of, cell_start, cell_particles, bin_neighbors, L, L_inv, R_sq)
    c = 0
    @inbounds for b in bin_neighbors[bin_of[i]]
        for s in cell_start[b]:(cell_start[b + 1] - 1)
            j = cell_particles[s]
            if i != j
                dist = get_distance(pos, i, j, L, L_inv)
                sum(abs2, dist) <= R_sq && (c += 1)
            end
        end
    end
    counts[i] = c
    return nothing
end

# Slot range of particle `i` in the layout of `ranges`, from its count and the inclusive prefix sum of the counts.
@inline function _neighbour_ranges!(i, ranges, incl, counts, N)
    ranges[i] = _slot_range(eltype(ranges), i, counts[i], incl === nothing ? 0 : incl[i], N)
    return nothing
end

@inline function _write_neighbours!(i, pos, bin_of, cell_start, cell_particles, bin_neighbors, L, L_inv, R_sq,
                                    ranges, offsets, indices, weights, distances, weight_func)
    r = ranges[i]
    @inbounds for b in bin_neighbors[bin_of[i]]
        for s in cell_start[b]:(cell_start[b + 1] - 1)
            j = cell_particles[s]
            if i != j
                dist = get_distance(pos, i, j, L, L_inv)
                d2 = sum(abs2, dist)
                if d2 <= R_sq
                    write_idx = first(r) + offsets[i] * step(r)
                    offsets[i] += 1
                    indices[write_idx]   = j
                    weights[write_idx]   = weight_func(d2)
                    distances[write_idx] = dist
                end
            end
        end
    end
    return nothing
end
