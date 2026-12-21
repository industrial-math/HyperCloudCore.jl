# The grid pass is intentionally serial and runs on the host. A bin mask marks
# the neighbourhood of thin-solid samples for crossing links. For narrow gaps,
# keep the source tag too, so nearby unrelated walls do not trigger fit checks.
function _geometry_candidates(pg)
    bins = pg.bins
    direct_bins = falses(length(bins.cell_count))
    solid_bins = falses(length(bins.cell_count))
    solid_sources = falses(length(bins.cell_count))
    direct_sources = falses(length(bins.cell_count))
    gap_bins = Set{Tuple{Int, Int}}()
    gap_sources = Set{Tuple{Int, Int}}()
    function mark_neighbors!(candidates, sources, bin)
        sources[bin] && return
        sources[bin] = true
        for b in bins.bin_neighbors[bin]
            candidates[b] = true
        end
    end
    function visit(x, tag, solid, direct)
        (solid || direct) || return
        bin = get_flat_bin_index(x, bins.mins, bins.coarse_size, bins.coarse_dims)
        if solid
            mark_neighbors!(solid_bins, solid_sources, bin)
            direct && mark_neighbors!(direct_bins, direct_sources, bin)
        elseif (bin, tag) ∉ gap_sources
            push!(gap_sources, (bin, tag))
            for b in bins.bin_neighbors[bin]
                push!(gap_bins, (b, tag))
            end
        end
        return nothing
    end
    return direct_bins, solid_bins, gap_bins, visit
end

_geometry_wrap(geom, x) = map(x, geom.mins, geom.maxs, geom.is_periodic) do y, lo, hi, periodic
    periodic ? _wrap_periodic(y, lo, hi - lo) : y
end

# First exposed hit on a finite segment. Work in the primary window between
# seam crossings. The input displacement already uses the minimum image.
function _first_grid_hit(geom, shape, leaves, x::Space{D, T}, direction, len, after, tol, stack;
                         maxprobe = len / 8) where {D, T}
    tol <= maxprobe || return tol
    wrap(point) = _geometry_wrap(geom, point)
    start = zero(T)
    for _ in 0:D
        p = x + start * direction
        # Choose the downstream window when starting at a seam.
        origin = x + (wrap(p + 2tol * direction) - (p + 2tol * direction))
        finish = _seam_limit(geom, origin, direction, len)
        while after < finish + tol
            hit = _geometry_ray_hit(leaves, origin, direction, finish, after, tol, 0, 0, stack;
                                     include_origin = true)
            hit === nothing && break
            point = origin + hit.distance * direction
            frame = leaves[hit.leaf].frame
            plane_tol = _geometry_plane_tol(frame, point, world_to_body(frame, point), hit.local_normal, len)
            # Segment slack also covers tangential coordinate rounding. Only
            # the plane error needs the extra margin for a two-sided probe.
            δ = max(tol, 4plane_tol / abs(dot(direction, hit.normal)))
            side = _exposure(shape, point, direction, δ, maxprobe, wrap)
            side === nothing && return δ
            if side != 0
                normal = side * hit.normal_sign * hit.normal
                exterior = wrap(point + side * δ * direction)
                tag = _checked_tag(boundary_tag(shape, exterior), exterior)
                return (; hit.distance, hit.facet, hit.leaf, hit.leaf_tag, tag, normal, point, side)
            end
            after = hit.distance
        end
        finish >= len && break
        start = finish
        # Give an exposed facet precisely at the seam a chance in the next window.
        after = max(after, start - tol)
    end
    return nothing
end

_geometry_segment_tol(x, direction, len, h) =
    8eps(eltype(x)) * max(dot(abs.(x), abs.(direction)), len, h)
_geometry_probe_limit(pg) = min(minimum(pg.meta.dx), pg.meta.R) / 8

function _unresolved_grid_probe!(groups, x, i, j, probe, maxprobe)
    loc = _GeometryLocation(x, 0, 0, 0, 0, 0, i, j)
    _record_geometry!(groups, :warning, :unresolved_grid_probe, 0, 0, 0, probe, maxprobe, :length, loc; high = true)
end

function _solid_crossing(geom, shape, leaves, x, direction, len, tol, maxprobe, cosine, stack)
    entrance = nothing
    after = -tol
    while true
        hit = _first_grid_hit(geom, shape, leaves, x, direction, len, after, tol, stack; maxprobe)
        (hit === nothing || hit isa eltype(x)) && return hit
        if hit.side == 1
            entrance = hit
        else
            if entrance !== nothing && dot(entrance.normal, hit.normal) <= -cosine
                return entrance, hit
            end
            entrance = nothing
        end
        after = hit.distance
    end
end

function _direct_geometry_link!(groups, geom, shape, leaves, pg, i, j, v, cosine, stack)
    len = norm(v)
    iszero(len) && return
    x, y = pg.core.positions[i], pg.core.positions[j]
    # Choose the same traversal order for the physical pair after reindexing.
    if Tuple(y) < Tuple(x)
        x, y, i, j, v = y, x, j, i, -v
    end
    direction = v / len
    h = pg.meta.max_dx
    maxprobe = _geometry_probe_limit(pg)
    crossing = _solid_crossing(geom, shape, leaves, x, direction, len,
                               _geometry_segment_tol(x, direction, len, h), maxprobe, cosine, stack)
    if !(crossing isa Tuple)
        reverse_hit = _solid_crossing(geom, shape, leaves, y, -direction, len,
                                      _geometry_segment_tol(y, direction, len, h), maxprobe, cosine, stack)
        if reverse_hit isa Tuple
            crossing, i, j = reverse_hit, j, i
        else
            probe = max(something(crossing, zero(len)), something(reverse_hit, zero(len)))
            iszero(probe) || _unresolved_grid_probe!(groups, x, i, j, probe, maxprobe)
            return
        end
    end
    a, b = crossing
    loc = _GeometryLocation(a.point, a.facet, b.leaf, b.facet, b.leaf_tag, b.tag, i, j)
    _record_geometry!(groups, :warning, :direct_solid_link, a.leaf, a.leaf_tag, a.tag,
                      b.distance - a.distance, pg.meta.R, :length, loc)
    return nothing
end

function _ghost_geometry_links!(groups, geom, shape, leaves, pg, i, near_thin_solid, cosine, stack)
    c, nb = pg.core, pg.neighbor
    x, n, tag = c.positions[i], c.normals[i], c.tags[i]
    suspect = false
    h, R = pg.meta.max_dx, pg.meta.R
    angle_tol = 8eps(eltype(x)) * max(h, R)
    maxprobe = _geometry_probe_limit(pg)
    for k in nb.ranges[i]
        j = nb.indices[k]
        c.is_boundary[j] && continue
        v = nb.distances[k]
        # Near a screened thin solid try oblique links as well. Elsewhere,
        # look for links towards the back of the ghost's wall (e.g. at a curve).
        near_thin_solid || dot(v, n) >= -angle_tol || continue
        len = norm(v)
        iszero(len) && continue
        direction = v / len
        tol = _geometry_segment_tol(x, direction, len, h)
        hit = _first_grid_hit(geom, shape, leaves, x, direction, len, -tol, tol, stack; maxprobe)
        if hit isa NamedTuple && hit.side == 1 && hit.distance <= tol
            hit = _first_grid_hit(geom, shape, leaves, x, direction, len, tol, tol, stack; maxprobe)
        end
        if hit isa eltype(x)
            _unresolved_grid_probe!(groups, x, i, j, hit, maxprobe)
            continue
        end
        (hit === nothing || hit.side != -1 || dot(n, hit.normal) > -cosine) && continue
        marginal = len + tol >= R - oftype(h, 0.01) * h
        suspect |= !marginal
        loc = _GeometryLocation(x, 0, hit.leaf, hit.facet, hit.leaf_tag, hit.tag, i, j)
        _record_geometry!(groups, marginal ? :info : :warning,
                          marginal ? :shared_ghost_marginal : :shared_ghost,
                          0, 0, tag, len, R, :length, loc)
    end
    return suspect
end

function _mirror_geometry_link!(groups, geom, shape, leaves, pg, i, wall, v, cosine, stack)
    len = norm(v)
    iszero(len) && return false
    direction = v / len
    tol = _geometry_segment_tol(wall, direction, len, pg.meta.max_dx)
    maxprobe = _geometry_probe_limit(pg)
    hit = _first_grid_hit(geom, shape, leaves, wall, direction, len, 4tol, tol, stack; maxprobe)
    if hit isa eltype(wall)
        _unresolved_grid_probe!(groups, wall, i, 0, hit, maxprobe)
        return true
    end
    n = pg.core.normals[i]
    (hit === nothing || hit.side != 1 || dot(n, hit.normal) > -cosine) && return false
    # A target on the far face has not overshot it.
    hit.distance < len - tol || return false
    loc = _GeometryLocation(wall + v, 0, hit.leaf, hit.facet, hit.leaf_tag, hit.tag, i, 0)
    _record_geometry!(groups, :warning, :mirror_crossing, 0, 0, pg.core.tags[i],
                      len - hit.distance, zero(len), :length, loc; high = true)
    return true
end

_mirror_geometry_degree(::MirrorBC{Q}, options, dim) where {Q} =
    _ghost_degree(Val(something(options.fit_degree, Q)), dim)

function _mirror_geometry_fit(pg::ParticleGrid{D, M, T}, i, bc, wall, target, degree::Val{Q}) where {D, M, T, Q}
    c, nb = pg.core, pg.neighbor
    x, isb = c.positions, c.is_boundary
    L, Li = pg.domain.L_wrap, pg.domain.invL_wrap
    j, q = _ghost_donor(i, target, x, isb, c.particle_orders, nb.ranges, nb.indices, L, Li, degree, Val(D))
    columns = length(_target_basis(degree, zero(target)))
    observed_rank, actual_degree = 0, -1
    if j != 0
        rg = nb.ranges[j]
        rows = 1 + count(k -> !isb[nb.indices[k]], rg)
        A = Matrix{T}(undef, rows, columns)
        basis(m) = _target_basis(degree, _min_image(x[m] - target, L, Li) ./ pg.meta.dx)
        A[1, :] = basis(j)
        row = 1
        for k in rg
            m = nb.indices[k]
            isb[m] && continue
            row += 1
            A[row, :] = basis(m)
        end
        # Julia's pivoted QR rank applies a relative threshold to the pivoted
        # R factor. Diagnose rank at the requested degree, before any fallback.
        observed_rank = rank(qr!(A, ColumnNorm()); rtol = max(rows, columns) * eps(T))
        sink = _SumStates(pg.rhos, _uses_wall_state(_WallOp(bc.op)))
        actual_degree, _ = _fit_weights(degree, q, sink, wall, j, target, rg, nb.indices, x, isb, L, Li,
                                        nb.weight_func, inv(minimum(pg.meta.dx)))
    end
    return observed_rank, columns, actual_degree, j
end

function _record_mirror_fit!(groups, pg::ParticleGrid{D, M, T}, i, bc, wall, target, degree::Val{Q}) where {D, M, T, Q}
    observed_rank, columns, actual_degree, j = _mirror_geometry_fit(pg, i, bc, wall, target, degree)
    tag = pg.core.tags[i]
    loc = _GeometryLocation(target, 0, 0, 0, 0, 0, i, j)
    if observed_rank < columns
        _record_geometry!(groups, :warning, :mirror_rank, 0, 0, tag, T(observed_rank), T(columns), :rank, loc)
    end
    if actual_degree < Q
        _record_geometry!(groups, :warning, :mirror_degree_fallback, 0, 0, tag,
                          T(actual_degree), T(Q), :degree, loc)
    end
    return nothing
end

function _grid_geometry_links!(groups, pg::ParticleGrid{D, M, T}, active, shape, leaves,
                               direct_bins, solid_bins, gap_bins, options) where {D, M, T}
    isempty(leaves) && return
    geom, bins, c, nb = pg.geometry, pg.bins, pg.core, pg.neighbor
    cosine = T(options.opposing_cosine) - 8eps(T)
    periodic = any(geom.is_periodic)
    stack = Int[]
    motion = GhostMotion(Val(D), T)
    for i in 1:pg.meta.N
        bin = bins.bin_of[i]
        if !c.is_boundary[i]
            x = c.positions[i]
            # The surface width pass stops at the seam, so include pairs
            # that wrap even if neither end was marked by a width sample.
            near_seam = periodic && any(1:D) do d
                geom.is_periodic[d] && min(x[d] - geom.mins[d], geom.maxs[d] - x[d]) <= pg.meta.R
            end
            (direct_bins[bin] || near_seam) || continue
            for k in nb.ranges[i]
                j = nb.indices[k]
                c.is_boundary[j] && continue
                wraps = near_seam && any(1:D) do d
                    geom.is_periodic[d] && abs(c.positions[j][d] - x[d]) > pg.domain.L_wrap[d] / 2
                end
                if wraps
                    j < i && continue
                else
                    direct_bins[bin] || continue
                    j < i && direct_bins[bins.bin_of[j]] && continue
                end
                _direct_geometry_link!(groups, geom, shape, leaves, pg, i, j, nb.distances[k], cosine, stack)
            end
            continue
        end
        active[i] || continue
        suspect = _ghost_geometry_links!(groups, geom, shape, leaves, pg, i, solid_bins[bin], cosine, stack)
        tag = c.tags[i]
        bc = get(geom.bc_map, tag, nothing)
        bc isa MirrorBC || continue
        wall, target = _ghost_points(i, c.positions, c.normals, c.wall_distances, motion, Val(true))
        crossing = _mirror_geometry_link!(groups, geom, shape, leaves, pg, i, wall, target - wall, cosine, stack)
        if crossing || suspect || (bin, tag) in gap_bins
            degree = _mirror_geometry_degree(bc, options, Val(D))
            _record_mirror_fit!(groups, pg, i, bc, wall, target, degree)
        end
    end
    return nothing
end

function _grid_tag_counts(pg, exposed)
    counts = Dict(t => (carried = 0, active = 0) for t in exposed)
    active = falses(pg.meta.N)
    c, nb = pg.core, pg.neighbor
    for i in 1:pg.meta.N
        c.is_boundary[i] || continue
        tag = c.tags[i]
        old = get(counts, tag, (carried = 0, active = 0))
        on = any(k -> !c.is_boundary[nb.indices[k]], nb.ranges[i])
        active[i] = on
        counts[tag] = (carried = old.carried + 1, active = old.active + Int(on))
    end
    return counts, active
end

function _grid_tag_findings!(findings::Vector{_GeometryFinding{D, T}}, geom, counts, exposed, patches, complete) where {D, T}
    function record(severity, code, tag, count, detail; leaf = 0, leaf_tag = 0, locations = _GeometryLocation{D, T}[])
        push!(findings, _GeometryFinding{D, T}(severity, code, leaf, leaf_tag, tag, count, nothing, nothing,
                                               :count, locations, detail))
    end
    for tag in exposed
        n, loc = patches[tag]
        leaf, leaf_tag, location = loc
        if n > 1
            record(:info, :ambiguous_merged_tag, tag, n, "disconnected or separately tagged exposed patches share this final tag";
                   leaf, leaf_tag, locations = [location])
        end
        if counts[tag].active == 0
            detail = "$(counts[tag].carried) ghosts carry this tag. None has an interior neighbour."
            haskey(geom.bc_map, tag) && (detail *= " The mapped condition does not reach the fluid.")
            record(:warning, :no_active_ghosts, tag, 0, detail; leaf, leaf_tag, locations = [location])
        end
    end
    isempty(geom.bc_map) && return
    for tag in keys(geom.bc_map)
        (tag in exposed || (haskey(counts, tag) && counts[tag].carried > 0)) && continue
        # A complete exposure scan can distinguish a hidden or absent tag
        # from a missing one on a fluid boundary.
        record(complete ? :info : :warning, :unused_boundary_condition, tag, 1,
               "no boundary particle carries this mapped tag")
    end
    for (tag, count) in counts
        (count.carried == 0 || haskey(geom.bc_map, tag)) && continue
        record(:warning, :unmapped_ghost_tag, tag, count.carried, "these ghosts have no boundary condition and keep their state")
    end
    return nothing
end

"""
    check_geometry(pg::ParticleGrid; options=GeometryOptions()) -> GeometryReport

Screen the geometry at the host grid's boundary time and check its snapped
cloud. The report includes active and carried ghosts, links crossing exposed
opposed walls, and donor rank and fit degree for suspect `MirrorBC` stencils.
Surface widths remain visible alongside measured cloud defects. Returns
silently and does not change the grid. Check a device run at construction time
or pass a grid copied to host `Array` storage with [`device_grid`](@ref).
"""
check_geometry(pg::ParticleGrid; options::GeometryOptions = GeometryOptions()) =
    _check_grid_geometry(pg, options, nothing)

function _check_grid_geometry(pg::ParticleGrid{D, M, T}, options, labels) where {D, M, T}
    parent(pg.core.positions) isa Array || throw(ArgumentError("check_geometry requires a host ParticleGrid"))
    direct_bins, solid_bins, gap_bins, visit_width = _geometry_candidates(pg)
    patches = Dict{Int, Tuple{Int, Tuple{Int, Int, _GeometryLocation{D, T}}}}()
    function visit_patch(leaf, leaf_tag, tag, loc, connected)
        n, rep = get(patches, tag, (0, (leaf, leaf_tag, loc)))
        patches[tag] = (n + Int(connected), rep)
        return nothing
    end
    geom = pg.geometry
    surface, shape, leaves = _screen_geometry(geom, Tuple(pg.meta.dx), pg.meta.R, options, pg.meta.boundary_time,
                                             visit_width, visit_patch)
    exposed = surface.coverage.exposed_tags
    counts, active = _grid_tag_counts(pg, exposed)
    findings = surface.findings
    _grid_tag_findings!(findings, geom, counts, exposed, patches, surface.coverage.status === :screened)
    groups = Dict{Tuple{Symbol, Symbol, Int, Int, Int}, _GeometryMeasurements{D, T}}()
    _grid_geometry_links!(groups, pg, active, shape, leaves, direct_bins, solid_bins, gap_bins, options)
    for ((severity, code, leaf, leaf_tag, tag), g) in groups
        push!(findings, _GeometryFinding{D, T}(severity, code, leaf, leaf_tag, tag, g.count, first(g.examples)[1],
                                              g.limit, g.units, last.(g.examples), ""))
    end
    sort!(findings; by = _finding_key)
    c = surface.coverage
    grid_status = isempty(leaves) ? :tags_only :
                  any(f -> f.code === :unresolved_grid_probe, findings) ? :unresolved : :screened
    coverage = _GeometryCoverage(c.status, c.width_pass, grid_status, c.leaves,
                                 c.screened_leaves, c.facets, c.exposed_facets, c.samples, c.exposed_samples, exposed)
    names = labels === nothing ? Dict{Int, String}() : copy(labels)
    return GeometryReport(surface.spacing, surface.radius, coverage, findings, counts, names)
end

function _check_grid_geometry!(pg, mode, options, labels, sink)
    report = _check_grid_geometry(pg, options, labels)
    sink === nothing || sink(report)
    if any(_geometry_warning, report.findings)
        mode === :strict && throw(GeometryCheckError(report))
        @warn _geometry_warning_summary(report)
    end
    return nothing
end
