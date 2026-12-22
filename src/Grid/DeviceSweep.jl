# The shape (which can hold a mesh or a Julia callable) stays on the host. Query
# positions in the swept boxes and distances to their lattice points using the
# device's existing cell list. Commit volumes only when the queries and the new
# volumes rule out remaps and redistribution.
function _try_device_sweep!(pg::ParticleGrid{D, M, T}, geom, shape_t, posed, boxes,
                            t_old, t, clear, gap, samples_per_dx) where {D, M, T}
    # A reservation fixes the registered buffers. Its remaining byte allowance
    # is not tracked on the grid, so do not allocate query or donor-map arrays.
    pg.core.positions.fixed && return false
    # The host keeps the denominator in the promoted precision and rounds each
    # share into its volume buffer. The device sums and stores both in T.
    wf = pg.neighbor.weight_func
    Base.promote_op(wf, T) === T || return false
    # foreach_particle adapts the weight before either volume kernel sees it.
    Base.promote_op(kernel_view(wf), T) === T || return false
    gap_sq = gap^2
    isfinite(gap_sq) || return false
    storage = _storage_type(pg.rhos)
    backend = _launch_backend(pg)
    c, bins, cd = pg.core, pg.bins, pg.domain
    cells = (bins.cell_start, bins.cell_particles)
    query_grid = (bins.mins, bins.coarse_size, bins.coarse_dims, cd.is_periodic, cd.L_wrap, cd.invL_wrap)

    # Potential insertions of interior points and static wall ghosts. Geometry
    # decides which tests to make, then the device returns whether any succeeded.
    queries = Tuple{Space{D, T}, Bool}[]
    dx = minimum(pg.meta.dx)
    reach = pg.meta.R + 2dx
    for box in boxes
        _sweep_lattice(pg, geom, box) do x
            if _sweep_insertable(geom, posed, x, t, gap, reach)
                push!(queries, (x, false))
            elseif _sweep_static_tag(geom, shape_t, x, t, dx / 2) != 0
                push!(queries, (x, true))
            end
        end
    end
    if !isempty(queries)
        flags = storage{Bool}(undef, length(queries))
        cutoff_sq = (pg.meta.R + maximum(pg.meta.dx))^2
        foreach_particle(_sweep_lattice_event!, backend, length(queries),
                         (flags, adapt(storage, queries), c.positions, c.is_boundary, cells, query_grid,
                          (sqrt(gap_sq), gap_sq), (sqrt(cutoff_sq), cutoff_sq)))
        any(flags) && return false
    end

    # Covered particles require a signed distance at their actual coordinates.
    # Return only interior positions from bins intersecting the swept boxes.
    host_bins = Set{Int}()
    for (lo, hi) in boxes
        all(lo .<= hi) || continue
        lo_bin = _sweep_bin_coords(lo, bins)
        hi_bin = _sweep_bin_coords(hi, bins)
        for I in CartesianIndices(map(:, lo_bin, hi_bin))
            push!(host_bins, LinearIndices(bins.coarse_dims)[I])
        end
    end
    if !isempty(host_bins)
        active = adapt(storage, sort!(collect(host_bins)))
        counts = storage{Int}(undef, length(active))
        foreach_particle(_sweep_positions!, backend, length(active), (nothing, counts, active, cells, c.positions, c.is_boundary))
        offsets = cumsum([0; Array(counts)])
        if offsets[end] > 0
            points = pg.shared.pos_buffer
            foreach_particle(_sweep_positions!, backend, length(active), (points, adapt(storage, offsets), active, cells, c.positions, c.is_boundary))
            for x in Array(view(points, 1:offsets[end]))
                any(b -> all(b[1] .<= x .<= b[2]), boxes) || continue
                _sweep_covers(geom, shape_t, posed, x, t, clear) && return false
            end
        end
    end

    hq = dx / samples_per_dx
    changed = _changed_sweep_points(pg, geom, t_old, t, boxes, hq)
    isempty(changed) && return true
    R_sq = pg.meta.R^2
    return _sweep_device_volumes!(pg, backend, storage, changed, R_sq, hq^D, cells, query_grid)
end

_sweep_bin_coords(x::Space{D}, bins) where {D} =
    ntuple(d -> _bin_coordinate(x[d], bins.mins[d], bins.coarse_size[d], bins.coarse_dims[d]), Val(D))

@inline function _sweep_positions!(k, out, offsets, active, cells, X, isb)
    starts, indices = cells
    @inbounds begin
        b = active[k]
        n = out === nothing ? 0 : offsets[k]
        for s in starts[b]:(starts[b + 1] - 1)
            p = indices[s]
            isb[p] && continue
            n += 1
            out === nothing || (out[n] = X[p])
        end
        out === nothing && (offsets[k] = n)
    end
    return nothing
end

@inline function _sweep_lattice_event!(i, flags, queries, X, isb, cells, grid, gap, cutoff)
    @inbounds begin
        x, ghost = queries[i]
        empty = !_sweep_has_near(x, gap, Val(false), X, isb, cells, grid)
        flags[i] = empty && (!ghost || _sweep_has_near(x, cutoff, Val(true), X, isb, cells, grid))
    end
    return nothing
end

@inline function _sweep_has_near(x, radius, ::Val{interior}, X, isb, cells, grid) where {interior}
    starts, indices = cells
    mins, size, dims, periodic, L, Li = grid
    r, r_sq = radius
    @inbounds for I in _point_bin_region(x, r, mins, size, dims, periodic)
        b = _point_bin_index(I, dims, periodic)
        for s in starts[b]:(starts[b + 1] - 1)
            p = indices[s]
            interior && isb[p] && continue
            sum(abs2, _wrapped_diff(X[p], x, L, Li)) <= r_sq && return true
        end
    end
    return false
end

function _sweep_device_volumes!(pg::ParticleGrid{D, M, T}, backend, storage, changed, R_sq, ω, cells, grid) where {D, M, T}
    # For each donor bin, list the changed points that can reach it, in the
    # same order as the host sweep. Each bin owns its particles, so the gather
    # preserves the order of the additions without atomic floating-point sums.
    mins, size, dims, periodic, L, Li = grid
    bin_points = Dict{Int, Vector{Int}}()
    r = sqrt(R_sq)
    for (q, (x, _)) in enumerate(changed)
        for I in _point_bin_region(x, r, mins, size, dims, periodic)
            b = _point_bin_index(I, dims, periodic)
            push!(get!(Vector{Int}, bin_points, b), q)
        end
    end
    active = sort!(collect(keys(bin_points)))
    offsets = Int[1]
    points = Int[]
    for b in active
        append!(points, bin_points[b])
        push!(offsets, length(points) + 1)
    end
    bin_map = (adapt(storage, active), adapt(storage, offsets), adapt(storage, points))
    lattice = adapt(storage, changed)
    scale = storage{T}(undef, length(changed))
    wf = pg.neighbor.weight_func
    c = pg.core
    foreach_particle(_sweep_point_scale!, backend, length(changed),
                     (scale, lattice, c.positions, c.is_boundary, cells, grid, r, R_sq, wf))

    δV = pg.shared.float_buffer
    flags = storage{Bool}(undef, length(active))
    foreach_particle(_sweep_bin_delta!, backend, length(active),
                     (flags, δV, c.volumes, c.positions, c.is_boundary, cells, bin_map, lattice, scale, L, Li, R_sq, ω, wf))
    any(flags) && return false
    foreach_particle(_sweep_commit_bin!, backend, length(active), (c.volumes, δV, cells, bin_map[1]))
    return true
end

@inline function _sweep_point_scale!(q, scale, lattice, X, isb, cells, grid, r, R_sq, wf)
    starts, indices = cells
    mins, size, dims, periodic, L, Li = grid
    S = zero(R_sq)
    @inbounds begin
        x, _ = lattice[q]
        for I in _point_bin_region(x, r, mins, size, dims, periodic)
            b = _point_bin_index(I, dims, periodic)
            for s in starts[b]:(starts[b + 1] - 1)
                p = indices[s]
                isb[p] && continue
                d2 = sum(abs2, _wrapped_diff(X[p], x, L, Li))
                d2 <= R_sq && (S += wf(d2))
            end
        end
        scale[q] = S
    end
    return nothing
end

@inline function _sweep_bin_delta!(k, flags, δV, V, X, isb, cells, bin_map, lattice, scale, L, Li, R_sq, ω, wf)
    starts, indices = cells
    active, offsets, points = bin_map
    @inbounds begin
        b = active[k]
        retry = false
        for s in starts[b]:(starts[b + 1] - 1)
            p = indices[s]
            δ = zero(R_sq)
            if !isb[p]
                for a in offsets[k]:(offsets[k + 1] - 1)
                    q = points[a]
                    S = scale[q]
                    S > zero(S) || continue
                    x, in_new = lattice[q]
                    d2 = sum(abs2, _wrapped_diff(X[p], x, L, Li))
                    d2 <= R_sq || continue
                    # Match the host's multiplication and division order.
                    signed_ω = in_new ? ω : -ω
                    δ += signed_ω * wf(d2) / S
                end
                # A debit that crosses zero must be redistributed on the host,
                # and a particle that empties has to be removed there.
                v = V[p]
                retry |= !iszero(δ) && !(v + δ > oftype(v, 1e-12) * v)
            end
            δV[p] = δ
        end
        flags[k] = retry
    end
    return nothing
end

@inline function _sweep_commit_bin!(k, V, δV, cells, active)
    starts, indices = cells
    @inbounds begin
        b = active[k]
        for s in starts[b]:(starts[b + 1] - 1)
            p = indices[s]
            δ = δV[p]
            iszero(δ) || (V[p] += δ)
        end
    end
    return nothing
end
