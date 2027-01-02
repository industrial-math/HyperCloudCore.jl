export wall_mass_trace!, unmatched_wall_mirrors

# The observer belongs to the host copy of a run's flux. No diagnostic buffers or extra arguments enter solver kernels.
mutable struct _WallMassTrace{F, L}
    observe::F
    patch_moments::Bool
    geometry::Any
    source_rows::Dict{Int, Tuple{Vector{SVector{L, Float64}}, Vector{SVector{L, Float64}}}}
end

"""
    wall_mass_trace!(observe, walls::WallFaces; patch_moments = false)

Install a host observer `observe(sample)` on this run's conservative wall flux. Pass `nothing` to disable it.
One sample is emitted per transport evaluation, including MOOD retries. The fields `stage` and `full` identify
the stage and a full versus partial evaluation. For a fixed cloud, retain the last sample of each stage and
integrate its signed rates with the time step and the tableau's explicit weights. Rates are per species,
positive into the gas. Sources, changes of volume and moving-wall remaps are outside this budget.

`total = plain + band + emission` to round-off. `band` is the negative of what the wall algorithm books
(including open wall pairs), `emission` is the measured return and `plain` is the remaining transport.
The latter can also include unbooked one-sided pairs, ordinary ghost boundaries, and differences between
actual and reference fluxes. On a partial evaluation any emission already in the RHS is recovered from the
applied factors and the measured increment. `handover`, `receiving`, `clipping` and `return_error` break
down `band + emission`. The counters include failed closing slots by patch, receiving sums by role and
species, both clip bounds and live particle orders. `geometry` summarizes the cached face-vector defects,
reciprocity and tied axes beyond the band. It is refreshed when the wall geometry, volumes or derivative
weights are rebuilt.

With `patch_moments = true` on a block equation with linear `block_moments`, the sample also includes
`patches.base` and `patches.emission`: signed moment rates from the closing wall slots and their
corrective emission, indexed by tag. These exclude the interior pair defects. For a gas with walls at
rest, the energy entry of the combined patch rates is heat into the gas and mechanical work is zero.

For the pairwise closure only (`:mirror_handback` walls are refused), on a fixed grid with stationary walls
and a standard (without explicit sources) or single-device block MUSCL stepper (a split `BlockDevices` run
refuses the trace at its first flux pass). On the block pipeline, the trace tracks the mass added to the RHS by explicit
sources when MOOD can reuse rows. Device arrays are copied to the host on an enabled run. The tracer
adds readback and replay time. Attach it to the configured stepper's flux before running, after any
backend conversion.
"""
function wall_mass_trace!(observe, walls::WallFaces{F, SHARED, LOC, P, L}; patch_moments::Bool = false) where {F, SHARED, LOC, P, L}
    host = walls.host
    host === nothing && throw(ArgumentError("attach the wall mass trace to the stepper's host flux"))
    !isempty(host.moving) && throw(ArgumentError("wall mass tracing requires stationary walls"))
    walls.first == 1 || throw(ArgumentError("wall mass tracing requires a complete block state"))
    walls.handback === nothing || throw(ArgumentError("wall mass tracing supports the pairwise closure only, not the mirror hand-back"))
    patch_moments && !host.blocks && throw(ArgumentError("wall patch moments require the block pipeline"))
    host.trace = observe === nothing ? nothing : _WallMassTrace{typeof(observe), L}(observe, patch_moments, nothing, Dict())
    return walls
end

_wall_trace_view(a, n) = _wall_trace_storage(parent(a), n)
_wall_trace_storage(a::Array, n) = view(a, 1:n)
_wall_trace_storage(a, n) = Array(view(a, 1:n))

function _wall_trace_rate(w::WallFaces{F, SHARED, LOC, P, L}, eq, pg, rhs, nb) where {F, SHARED, LOC, P, L}
    N = pg.meta.N
    K = _wall_trace_view(rhs, N * nb)
    v = _wall_trace_view(pg.core.volumes, N)
    ghost = _wall_trace_view(pg.core.is_boundary, N)
    z = zero(SVector{L, Float64})
    if !w.host.blocks
        return _wall_trace_standard_rate(eq, K, v, ghost, z)
    end
    return _wall_trace_block_rate(K, v, ghost, _wall_trace_storage(w.mtab, nb), z)
end

function _wall_trace_standard_rate(eq, K, v, ghost, z::SVector{L}) where {L}
    for p in eachindex(v)
        ghost[p] && continue
        z += Float64(v[p]) * SVector{L, Float64}(_mass_vec(eq, K[p], Val(L)))
    end
    return z
end

function _wall_trace_block_rate(K, v, ghost, table, z::SVector{L}) where {L}
    for (b, (m, s)) in enumerate(table)
        x = 0.0
        offset = (b - 1) * length(v)
        for p in eachindex(v)
            ghost[p] && continue
            x += Float64(v[p]) * Float64(_tab_mass(m, K[offset + p]))
        end
        z = setindex(z, z[s] + x, s)
    end
    return z
end

# The source kernels add to the transport RHS in place. Measure their increments, and on a retry
# discard the old increments only for the rows the flux pass overwrote. Capture that mask before
# the wall factors can mark additional rows dirty.
function _wall_trace_source_carry!(trace::_WallMassTrace{F, L}, pg, dirty, stage, full) where {F, L}
    N = pg.meta.N
    z = zero(SVector{L, Float64})
    carried, _ = get!(trace.source_rows, stage) do
        (fill(z, N), fill(z, N))
    end
    if full
        resize!(carried, N)
        fill!(carried, z)
        return z
    end
    mask = _wall_trace_view(dirty, N)
    for p in eachindex(carried)
        mask[p] && (carried[p] = z)
    end
    return sum(carried)
end

# Snapshot volume-weighted mass by particle before the source passes. After them, add the
# measured change to any source contribution the row already held.
function _wall_trace_source_rows!(trace::_WallMassTrace{F, L}, w, pg, rhs, nb, stage, after) where {F, L}
    N = pg.meta.N
    carried, before = trace.source_rows[stage]
    z = zero(SVector{L, Float64})
    K = _wall_trace_view(rhs, N * nb)
    v = _wall_trace_view(pg.core.volumes, N)
    ghost = _wall_trace_view(pg.core.is_boundary, N)
    table = _wall_trace_storage(w.mtab, nb)
    resize!(before, N)
    for p in 1:N
        ghost[p] && continue
        mass = z
        for (b, (m, s)) in enumerate(table)
            mass = setindex(mass, mass[s] + Float64(_tab_mass(m, K[(b - 1) * N + p])), s)
        end
        rate = Float64(v[p]) * mass
        if after
            carried[p] += rate - before[p]
        else
            before[p] = rate
        end
    end
    return nothing
end

function _wall_trace_finish!(trace::_WallMassTrace, w, eq, pg, interp, K, nb, key, stage, full, before, Y, table,
                             source_carry = zero(before))
    rhs_rate = _wall_trace_rate(w, eq, pg, K, nb)
    total = rhs_rate - source_carry
    applied = _wall_trace_view(_wall_applied!(w, key, pg.meta.N), pg.meta.N)
    # On a device adapt the read-only inputs in bulk, skipping the large slot scratch and cached reverse vectors.
    on_host = parent(w.role) isa Array
    hw = on_host ? w : adapt(Array, _wall_with(w, eltype(w.slot)[], nothing, eltype(w.rev)[]))
    hg = on_host ? pg : adapt(Array, pg)
    hi = on_host ? interp : adapt(Array, _with_flux(interp, w.inner))
    if trace.geometry === nothing
        trace.geometry = _wall_trace_geometry(hw, hg, hi)
    end
    patch = trace.patch_moments ? _wall_trace_patch_setup(hw, on_host ? eq : adapt(Array, eq), Y, nb, pg.meta.N,
                                                        on_host ? table : adapt(Array, table), applied) : nothing
    data = _wall_trace_layers(hw, hg, hi, applied, patch)
    emission_increment = rhs_rate - before
    inherited = full ? zero(total) : data.applied - data.increment
    emission = emission_increment + inherited
    band = -sum(data.booked)
    plain = before - source_carry - inherited - band
    trace.observe((; stage, full, total, plain, band, emission, emission_increment,
                   handover = data.handed + band, receiving = data.unclipped - data.handed,
                   clipping = data.applied - data.unclipped, return_error = emission_increment - data.increment,
                   geometry = trace.geometry, patches = _wall_trace_patch_reduce(patch), data...))
    return nothing
end

function _wall_trace_layers(w, pg, interp, applied, patch)
    L = length(eltype(w.resid))
    z = zero(SVector{L, Float64})
    booked = fill(z, 4)
    handed = unclipped = delivered = increment = z
    lower = upper = zero(SVector{L, Int})
    positive = fill(zero(SVector{L, Int}), 4)
    fallback = copy(positive)
    absent = copy(positive)
    min_positive = fill(SVector{L, Float64}(ntuple(_ -> Inf, L)), 4)
    patch_pairs = zeros(Int, length(w.closing))
    patch_failed = fill(zero(SVector{L, Int}), length(w.closing))
    orders = zeros(Int, scheme_order(interp) + 1)
    role = w.role
    idx, ranges = pg.neighbor.indices, pg.neighbor.ranges
    for p in 1:pg.meta.N
        pg.core.is_boundary[p] && continue
        orders[clamp(pg.core.particle_orders[p], 0, length(orders) - 1) + 1] += 1
        r = Int(role[p]) + 1
        r == 1 && continue
        booked[r] += w.resid[p]
        zz = w.zz[p]
        positive[r] += zz .> 0
        fallback[r] += zz .< 0
        absent[r] += zz .== 0
        min_positive[r] = min.(min_positive[r], ifelse.(zz .> 0, zz, Inf))
        r == 3 || continue                       # layer
        e = (2 * Float64(pg.core.volumes[p])) * SVector{L, Float64}(w.out[p])
        raw = _wall_unclipped_factor(p, w.r2, w.zz, role, idx, ranges)
        handed += w.r2[p]
        unclipped += e .* raw
        delivered += e .* applied[p]
        increment += e .* w.mu[p]
        lower += raw .< -one(w.cap)
        upper += raw .> w.cap
        nb = ranges[p]
        cached = _muscl_cached(interp, p, nb, pg)
        _with_slot_weights(_wall_trace_pairs!, Val(:all), cached, interp, p, nb, pg, nothing,
                           (w, pg, interp, p, nb, patch_pairs, patch_failed, patch))
    end
    return (; booked = Tuple(booked), handed, unclipped, applied = delivered, increment,
            clips = (; lower, upper), sums = (; positive, fallback, absent, min_positive),
            pairs = (; by_patch = patch_pairs, failed_by_patch = patch_failed), orders)
end

function _wall_trace_pairs!(how, w, pg, interp, p, nb, pairs, failed, patch)
    ord = pg.core.particle_orders
    MO = scheme_order(interp)
    dist = get_distances(pg)
    group = _wall_group(w)
    for k in nb
        j = pg.neighbor.indices[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        c = _slot_weight(how, interp, k, dist[k], pg)
        fl = _moment_active(interp) ? w : w.inner
        dir = _dissipation_direction(fl, c, dist[k], MO == 1 || min(ord[p], ord[j]) < MO)
        cn, λ, χ, _, group = _wall_slot_closure(how, w, interp, pg, p, j, tag, nb, c, dir, group, _shared_wall_tag(w, tag))
        pairs[tag] += 1
        failed[tag] += χ .!= 0
        _wall_trace_patch_pair!(patch, w, pg, interp, p, k, j, tag, c, cn, dir, λ, χ)
    end
    return nothing
end

# Replay raw wall-pair fluxes, including shared-face tangential continuation and the
# first-order moment correction. Accumulate in state space and take linear moments once per patch.
function _wall_trace_patch_setup(w, eq, Y, nb, N, table, applied)
    z = zero(eltype(Y))
    block_moments(eq, z, 1) === nothing && throw(ArgumentError("wall patch tracing requires linear block_moments"))
    shape = (nb, length(w.closing))
    states = _wall_trace_view(Y, N * nb)
    return (; base = fill(z, shape), emission = fill(z, shape), eq,
            blocks = [_blockof(eq, table, b) for b in 1:nb], states, N, applied)
end

_wall_trace_patch_pair!(::Nothing, w, pg, interp, p, k, j, tag, c, cn, dir, λ, χ) = nothing
function _wall_trace_patch_pair!(patch, w, pg, interp, p, k, j, tag, c, cn, dir, λ, χ)
    V2 = 2 * pg.core.volumes[p]
    μ = patch.applied[p]
    for (b, eq) in enumerate(patch.blocks)
        U = patch.states[(b - 1) * patch.N + p]
        F = flux(eq, U)
        E = iszero(λ) ? zero(U) : _wall_emitted(w, eq, p, j, tag)
        g = iszero(λ) ? U : _scale(w, eq, E, λ) + _scale(w, eq, U, χ)
        f_L, f_R, F_L, F_R = sort_flux(U, g, F, flux(eq, g), dir)
        G = _contract(cn, w.inner(f_L, f_R, F_L, F_R, eq)) + _contract(c - cn, F)
        if _moment_active(interp)
            G -= (eltype(U)(0.5) * sum(max_eigenvalues(eq, f_L, f_R) .* interp.mweights[k])) * (g - U)
        end
        patch.base[b, tag] -= V2 * G
        factor = λ .* μ
        iszero(factor) && continue
        z = zero(U)
        Em = _scale(w, eq, E, factor)
        f_L, f_R, F_L, F_R = sort_flux(z, Em, flux(eq, z), flux(eq, Em), dir)
        patch.emission[b, tag] -= V2 * _contract(cn, w.inner(f_L, f_R, F_L, F_R, eq))
    end
    return nothing
end

_wall_trace_patch_reduce(::Nothing) = nothing
function _wall_trace_patch_reduce(patch)
    reduce_flux(F) = [sum(b -> block_moments(patch.eq, F[b, t], b), axes(F, 1)) for t in axes(F, 2)]
    return (; base = reduce_flux(patch.base), emission = reduce_flux(patch.emission))
end

function _wall_trace_geometry(w, pg, interp)
    v, ghost = pg.core.volumes, pg.core.is_boundary
    idx, ranges, dist = pg.neighbor.indices, pg.neighbor.ranges, get_distances(pg)
    weights = interp.dweights
    roles = zeros(Int, 4)
    onesided = zeros(Int, 4)
    pairs = tied = 0
    face_l1 = fit_l1 = volume_l1 = row_l1 = 0.0
    for p in 1:pg.meta.N
        ghost[p] && continue
        r = Int(w.role[p]) + 1
        roles[r] += 1
        row = zero(eltype(weights))
        for k in ranges[p]
            q = idx[k]
            if !ghost[q]
                l = _reverse_slot(idx, ranges, q, p)
                onesided[r] += iszero(l)
                if r == 1 && iszero(w.role[q]) && (q > p || iszero(l))
                    pairs += 1
                    tied += any(iszero, dist[k])
                    c = weights[k]
                    d = iszero(l) ? zero(c) : weights[l]
                    face_l1 += norm((2 * v[p]) * c + (2 * v[q]) * d)
                    fit_l1 += (v[p] + v[q]) * norm(c + d)
                    volume_l1 += abs(v[p] - v[q]) * norm(c - d)
                end
            end
            row += weights[k]
        end
        r == 1 && (row_l1 += 2 * v[p] * norm(row))
    end
    return (; roles = Tuple(roles), onesided = Tuple(onesided), plain = (; pairs, tied, face_l1, fit_l1, volume_l1, row_l1))
end

"""
    unmatched_wall_mirrors(pg::ParticleGrid, axis; center = 0, atol = minimum(pg.meta.dx) / 1000)

Return the indices of interior particles whose reflection about coordinate `center` along `axis`
has no interior particle within `atol` in the maximum norm. Ghosts are excluded. This host geometry
diagnostic also works on ordinary ghost-wall grids. Device positions and boundary flags are copied in bulk.
The reflected coordinate is evaluated as `2center - x[axis]` with a fused multiply-add.
"""
function unmatched_wall_mirrors(pg::ParticleGrid{D}, axis::Integer; center::Real = 0,
                                atol::Real = minimum(pg.meta.dx) / 1000) where {D}
    1 <= axis <= D || throw(ArgumentError("mirror axis must be in 1:$D"))
    isfinite(center) && isfinite(atol) && atol > 0 || throw(ArgumentError("mirror needs finite center and positive finite atol"))
    x = _wall_trace_view(pg.core.positions, pg.meta.N)
    ghost = _wall_trace_view(pg.core.is_boundary, pg.meta.N)
    inside = findall(!, ghost)
    isempty(inside) && return inside
    # Keep quotients well within the exact-integer range of the floating-point type as well as Int.
    scale = max(abs(float(center)), maximum(i -> maximum(abs, x[i]), inside))
    bin_width = max(atol, 8eps(float(scale)), scale / (typemax(Int) ÷ 8))
    bin(x) = ntuple(d -> floor(Int, x[d] / bin_width), D)
    bins = Dict{NTuple{D, Int}, Vector{Int}}()
    for i in inside
        push!(get!(Vector{Int}, bins, bin(x[i])), i)
    end
    unmatched = Int[]
    for i in inside
        c, xi = promote(center, x[i][axis])
        y = setindex(Space{D, typeof(c)}(x[i]), fma(oftype(c, 2), c, -xi), axis)
        if !isfinite(y[axis])
            push!(unmatched, i)
            continue
        end
        cell = bin(y)
        cells = CartesianIndices(ntuple(d -> (cell[d] - 1):(cell[d] + 1), D))
        present = any(cells) do c
            points = get(bins, Tuple(c), nothing)
            points !== nothing && any(j -> maximum(abs, x[j] - y) <= atol, points)
        end
        present || push!(unmatched, i)
    end
    return unmatched
end
