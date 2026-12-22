export place_ghosts!, sweep_boundaries!

const _WARNED_SWEEP = Ref(false)

# =========================================================================
# MOVING BOUNDARIES — ghost particles that follow their piece, interior particles that make way
# =========================================================================
#
# A `Moving` piece of the domain's shape is a rigid body with a prescribed motion. The cloud stays Eulerian:
#   * its ghost particles are placed at the piece's pose at every stage time (`place_ghosts!`, exact rigid
#     motion of the positions and normals from the step start: no drift);
#   * after each step the region's volumes follow the pieces (what they covered leaves the interior particles,
#     what they uncovered joins them), then the interior particles a piece has covered, or come closer to than a
#     quarter spacing, are removed and the region it has left is refilled with the lattice points of the canvas that
#     are at least half a spacing inside and half a spacing from every particle, through the remap of the adaptivity
#     in rounds of independent events, with the states of the remaining particles untouched (point values; the
#     inserted ones get the local reconstruction); the static walls' ghosts are added where a piece uncovered their
#     band (`sweep_boundaries!`).
# The boundary conditions see the ghosts at the time of the state they build (`tag_motion`), with the wall
# velocity in the `WallPoint`.

"""
    place_ghosts!(pg, X, t_from, t_to)

Moves the ghost particles of the moving pieces in the position buffer `X` (their positions at `t_from`) to the
pieces' poses at `t_to`, rotates their stored normals and wall curvatures from `pg.meta.boundary_time` to `t_to` and sets
`boundary_time = t_to`. Exact rigid motion (no integration). A kernel; nothing happens on a domain without
moving pieces.
"""
function place_ghosts!(pg::ParticleGrid{D, M, T}, X, t_from, t_to) where {D, M, T}
    geom = pg.geometry
    has_moving_pieces(geom) || return nothing
    # The kernel gets one displacement per piece and a table tag -> piece: a full `GhostMotion` per tag (39 numbers
    # in 3-D, two tuples) exceeded the 4 KiB kernel parameter limit of older NVIDIA GPUs (sm_61: 5.1 KiB for a ball
    # with tag 7)
    ptab = _piece_table(geom)
    moves = map(pc -> _Placement(pose(pc, t_from), pose(pc, t_to)), geom.pieces)
    turns = map(pc -> (b = pose(pc, pg.meta.boundary_time); e = pose(pc, t_to); e.R * b.R'), geom.pieces)
    foreach_particle(_place_ghost!, get_backend(), pg.meta.N,
                     (X, pg.core.normals, pg.core.wall_curvatures, pg.core.is_boundary, pg.core.tags, ptab, moves, turns))
    pg.meta.boundary_time = T(t_to)
    return nothing
end

# The rigid displacement of a piece between two poses, as `_place_ghost!` applies it: `x -> c_to + R (x - c_from)`
struct _Placement{D, T, L}
    R::SMatrix{D, D, T, L}
    c_from::Space{D, T}
    c_to::Space{D, T}
end
_Placement(from::RigidMotion, to::RigidMotion) = _Placement(to.R * from.R', from.c, to.c)

# The moving piece of each boundary tag (index `tag + 1`, 0 = static), as a fixed-size bits table for the kernels
function _piece_table(geom::GeometricDomain)
    pot = geom.piece_of_tag
    length(pot) <= 64 || throw(ArgumentError("moving boundaries support boundary tags up to 63 (got $(length(pot) - 1))"))
    return ntuple(i -> i <= length(pot) ? Int8(pot[i]) : Int8(0), Val(64))
end

# Kernel body (see Backend.jl): a ghost of a moving piece takes the piece's displacement; static ghosts and interior
# particles are left alone.
@inline function _place_ghost!(p, X, normals, curvs, isb, tags, ptab, moves, turns)
    @inbounds begin
        isb[p] || return nothing
        k  = tags[p] + 1
        pc = 1 <= k <= 64 ? Int(ptab[k]) : 0
        pc == 0 && return nothing
        m  = moves[pc]
        X[p] = m.c_to + m.R * (X[p] - m.c_from)
        R  = turns[pc]
        n_old      = normals[p]
        normals[p] = R * n_old
        curvs[p]   = _rotate_curvature(curvs[p], n_old, normals[p], R)
    end
    return nothing
end

# The region changed between `t_old` and `t`: the lattice points (spacing dx / samples_per_dx) a piece has covered
# leave the volumes of the interior particles that shared them, the points it has uncovered join them. Once per sweep
# over the union of the boxes, before the events, so that no point is counted twice (the remaps of neighbouring events
# overlap). The partition is that of the interior particles (ghosts excluded, as in the volume estimators). The states
# are point values and are left alone: blending them with the reconstructed content of the swept points (a cell-average
# operation) perturbed every particle within R of a face at every step, and the scheme amplified the perturbations into
# an error behind a receding face that did not converge (0.06 at N = 40 ... 160; 0.03 / 0.018 / 0.018 without the
# blending, see `sweep_boundaries!`). A particle whose whole share is gone is removed right after: returns those
# particles (indices), the ones this pass emptied.
function _changed_sweep_points(pg::ParticleGrid{D, M, T}, geom, t_old::T, t::T, boxes, hq::T) where {D, M, T}
    cd = pg.domain
    # The lattice points that changed side. Each once: the boxes overlap (a set over several boxes), and on a
    # periodic axis the cell index runs over one period only (index 0 and n are one point after wrapping; a box
    # spanning the axis counted the seam twice and grew the region by 1/n of the swept volume).
    n_per   = ntuple(d -> cd.is_periodic[d] ? max(1, round(Int, cd.L[d] / hq)) : 0, Val(D))
    visited = length(boxes) > 1 ? Set{NTuple{D, Int}}() : nothing
    changed = Tuple{Space{D, T}, Bool}[]
    for b in boxes
        lo_b, hi_b = b
        rng = ntuple(Val(D)) do d
            a, z = ceil(Int, (lo_b[d] - cd.canvas_mins[d]) / hq), floor(Int, (hi_b[d] - cd.canvas_mins[d]) / hq)
            n_per[d] > 0 ? (max(a, 1):min(z, n_per[d])) : (a:z)
        end
        for I in CartesianIndices(rng)
            if visited !== nothing
                key = Tuple(I)
                key in visited && continue
                push!(visited, key)
            end
            y = _wrap_point(pg, Space{D, T}(ntuple(d -> cd.canvas_mins[d] + (I[d] - T(0.5)) * hq, Val(D))))
            in_new = _is_interior(geom, y, t)
            _is_interior(geom, y, t_old) == in_new || push!(changed, (y, in_new))
        end
    end
    return changed
end

function _update_region!(hg::ParticleGrid{D, M, T}, geom, t_old::T, t::T, boxes, samples_per_dx::Int) where {D, M, T}
    N, isb, V = hg.meta.N, hg.core.is_boundary, hg.core.volumes
    wf, R_sq = hg.neighbor.weight_func, hg.meta.R^2
    hq = minimum(hg.meta.dx) / samples_per_dx
    ω = hq^D
    changed = _changed_sweep_points(hg, geom, t_old, t, boxes, hq)
    isempty(changed) && return Int[]
    # The boxes locate changed quadrature points. Their donors come from the full
    # search ball, which can extend across a periodic seam beyond those boxes.
    δV = hg.shared.float_buffer
    covered = hg.shared.bit_buffer
    fill!(view(δV, 1:N), zero(T))
    fill!(view(covered, 1:N), false)
    idx, dvec = Int[], Space{D, T}[]
    for (y, in_new) in changed
        n = _collect_near!(hg, y, R_sq, idx, dvec)
        S = zero(T)
        @inbounds for k in 1:n
            isb[idx[k]] || (S += wf(sum(abs2, dvec[k])))
        end
        S > 0 || continue
        sgn = in_new ? one(T) : -one(T)
        @inbounds for k in 1:n
            j = idx[k]
            isb[j] && continue
            share = sgn * ω * wf(sum(abs2, dvec[k])) / S
            δV[j] += share
            share < zero(T) && (covered[j] = true)
        end
    end
    # Keep the original shares wherever they fit. Charge any remaining debit as the same fraction
    # of each covered-point neighbour's available volume, so that small donors do not empty first.
    excess = zero(T)
    for j in 1:N
        available = V[j] + δV[j]
        available >= zero(T) && continue
        excess -= available
        δV[j] = -V[j]
    end
    excess > zero(T) && _redistribute_covered_volume!(δV, covered, V, N, excess)

    emptied = Int[]
    for j in 1:N
        iszero(δV[j]) && continue
        Vn = V[j] + δV[j]
        Vn > T(1e-12) * V[j] && (V[j] = Vn; continue)
        V[j] > zero(T) && push!(emptied, j)          # its whole share is covered: it is removed below and hands out
        V[j] = zero(T)                               # nothing. Keeping the old volume would restore covered region.
    end
    return emptied
end

function _redistribute_covered_volume!(δV, covered, V, N, excess::T) where {T}
    available = sum(j -> covered[j] ? V[j] + δV[j] : zero(T), 1:N)
    available > zero(T) || return nothing
    fraction = min(excess / available, one(T))
    for j in 1:N
        covered[j] || continue
        δV[j] = fraction == one(T) ? -V[j] : δV[j] - fraction * (V[j] + δV[j])
    end
    return nothing
end

"""
    sweep_boundaries!(pg, t_new, max_order; clearance = 0.25, min_gap = 0.5, samples_per_dx = 2, states = ())
        -> (; inserted, removed, mass_residual)

Makes the interior cloud follow the moving pieces of the domain from their poses at the last sweep
(`pg.meta.sweep_time`, the time the volumes near the pieces belong to) to those at `t_new` (their ghosts must already be at
`t_new`: `place_ghosts!`, or the time stepper, which calls this after every step). Interior particles that a piece
now covers, or that lie closer than `clearance` spacings to it, are removed; lattice points of the canvas that are
inside the region, at least `min_gap` spacings from every moving piece and from every remaining particle are
inserted (the lattice points of a static wall lie on the wall, as in the initial cloud).

Two steps, and the interior particles' states are point values that neither touches: a particle that stays keeps
its state (the sweep rewrote it, as the volume-weighted blend with the reconstructed content of the swept points,
and the scheme amplified the perturbations into an error behind a receding face that did not converge). First the
**region**: on a lattice with `samples_per_dx` points per spacing, the points a piece has covered since the last
sweep (`pg.meta.sweep_time`) leave the volumes of the interior particles that shared them and the points it has
uncovered join them. If a particle runs out of volume, its remaining covered share goes to neighbours of the
covered points that still have volume. The interior volumes follow the change in region volume up to the
quadrature when those neighbours have enough volume. Then the **topology**: each removal and insertion is the remap
of the adaptivity on the new region
(`_remap_event!` with `point_values = true`): a removed particle's remaining share of the region goes to its
neighbours, an inserted particle takes its share from them and its state is the limited linear reconstruction of
its neighbourhood averaged over that share, clipped to the old states within `R`; the states of the others stay.
The content of what a piece covered is gone, what it uncovered appears with the local state: an interpolation,
as a collocation scheme needs at a moving wall; the transport of the swept fluid is the equations' business,
through the wall velocity in the [`WallPoint`](@ref) of the conditions (enforcing the old content on the new region,
a conservative remap, flattened the solution around every insertion). The removals run in rounds of independent
events (centres at least the adaptivity's event spacing apart, `_event_spacing`), each round followed by the
topology change and a neighbour search, so that every remap sees the particles the earlier ones removed; the
insertions follow in rounds of their own. Last, the ghosts of the static walls are added where a piece uncovered their
band (lattice points outside a static wall, within the band of the interior, state of the nearest ghost of the
same tag). `mass_residual` is the change of `interior_mass` over the call: the content of what was covered and
uncovered. Nothing is renormalised to `domain_volume`, which is the volume at `t = 0`. A piece with points on
a periodic end is refused (pieces have no periodic images).

`clearance` must be ≥ 0, `min_gap` > 0 and `samples_per_dx` ≥ 1 (an `ArgumentError` otherwise). `states` are further
state arrays over the cloud (the blocks of a block state: host arrays of the grid's state type that can grow), compacted
and extended exactly like `pg.rhos` (the removed particles' entries dropped, the inserted ones reconstructed the same
way); `mass_residual` is that of `pg.rhos`.

On an unreserved device grid, the swept region is queried before copying the grid when both the host weight
function and its kernel-adapted form are inferred to return the grid's scalar type.
If no topology change or volume redistribution is needed,
the volumes update on the device and the state arrays stay resident. The per-point and per-particle volume sums
retain their order, with device weight evaluations subject to backend round-off. Grids fixed by [`reserve!`](@ref)
and grids with other weight result types use a host copy for the sweep.

Requires valid neighbour lists. Returns the counts and the content change of the call; `(0, 0, 0)` on a domain
without moving pieces.

The method `sweep_boundaries!(pg, t_old, t_new, max_order; ...)` is deprecated: it ignored `t_old` (the sweep always
starts at `pg.meta.sweep_time`) and forwards to this one.
"""
function sweep_boundaries!(pg::ParticleGrid{D, M, T}, t_new, max_order::Int;
                           clearance::Real = 0.25, min_gap::Real = 0.5, samples_per_dx::Int = 2, states = ()) where {D, M, T}
    clearance >= 0 || throw(ArgumentError("sweep_boundaries!: clearance must be ≥ 0 (in spacings), got $clearance"))
    min_gap > 0 || throw(ArgumentError("sweep_boundaries!: min_gap must be > 0 (in spacings), got $min_gap"))
    samples_per_dx >= 1 || throw(ArgumentError("sweep_boundaries!: samples_per_dx must be at least 1, got $samples_per_dx"))
    nothing_done = (inserted = 0, removed = 0, mass_residual = zero(State{M, T}))
    geom = pg.geometry
    (has_moving_pieces(geom) && pg.meta.N > 0) || return nothing_done
    t = T(t_new)
    pg.meta.boundary_time == t ||
        throw(ArgumentError("sweep_boundaries!: the ghosts are at t = $(pg.meta.boundary_time), not at $t (call place_ghosts! first)"))
    t_old = pg.meta.sweep_time                          # the region the volumes near the pieces belong to
    mass0 = interior_mass(pg)

    on_host = parent(pg.rhos) isa Array
    (on_host || _host_states(states)) ||
        throw(ArgumentError("sweep_boundaries!: extra state arrays of a device grid must be host arrays (the sweep runs on a host copy)"))
    all_states = states isa _LazyStates ? states : _state_list(pg, states)
    shape_t = at_time(geom.shape, t)
    dx, R = minimum(pg.meta.dx), pg.meta.R
    cd = pg.domain
    clear, gap = T(clearance) * dx, T(min_gap) * dx

    # The region the pieces can have changed: their boxes at `t_old` and `t`, widened by the band and a spacing
    boxes = map(geom.pieces) do piece
        lo0, hi0 = bounding_box(at_time(piece, t_old))      # unbounded pieces (a piston's half space): the canvas
        lo1, hi1 = bounding_box(at_time(piece, t))
        _clip_sweep_box(cd, min.(lo0, lo1), max.(hi0, hi1), R + 2dx)
    end
    inbox(x) = any(b -> all(b[1] .<= x .<= b[2]), boxes)
    _check_periodic_pieces(pg, geom, t)
    posed = map(pc -> at_time(pc, t), geom.pieces)
    if !on_host && _try_device_sweep!(pg, geom, shape_t, posed, boxes, t_old, t, clear, gap, samples_per_dx)
        pg.meta.sweep_time = t
        return (inserted = 0, removed = 0, mass_residual = interior_mass(pg) - mass0)
    end

    hg = on_host ? pg : device_grid(Array, pg)
    N = hg.meta.N
    all_states isa _LazyStates || (all_states[1] = hg.rhos)

    # 1. The region itself: what the pieces covered leaves the interior particles, what they uncovered joins them
    emptied = _update_region!(hg, geom, t_old, t, boxes, samples_per_dx)

    # 2. Covered: interior particles inside a piece or closer than `clearance` to it, removed in rounds of
    #    independent remaps (below). Particles whose whole share the piece covered have no volume and no content
    #    left: they go first, without a remap (as survivors of other events they made the remap divide 0 by 0)
    ad      = ParticleAdaptivity(T; samples_per_dx = samples_per_dx)
    spacing = _event_spacing(hg)
    df      = State{M, T}[]                              # neighbour-slot scratch of the remaps, shared by the rounds
    n_inside  = count(i -> !_is_interior(geom, hg.core.positions[i], t), emptied)
    n_removed = _drop_empty!(hg, max_order, emptied, all_states)
    first_round = true
    while true
        cand = _covered_particles(hg, geom, shape_t, posed, t, inbox, clear)
        first_round && (n_inside += count(i -> !_is_interior(geom, hg.core.positions[i], t), cand); first_round = false)
        isempty(cand) && break
        pos = hg.core.positions
        sel = _spaced(hg, [pos[i] for i in cand], spacing)
        _sweep_round!(hg, ad, [_AdaptEvent{D, T}(pos[cand[a]], [cand[a]], Space{D, T}[]) for a in sel], max_order, df, all_states)
        n_removed += length(sel)
    end
    # A piece moving too far in one step can cover particles before they are removed. Check its displacement
    # against the clearance; an inside particle alone does not establish how far the piece moved.
    n_inside > 0 && !_WARNED_SWEEP[] && (_WARNED_SWEEP[] = true;
        @warn "sweep_boundaries!: $n_inside interior particle(s) were inside a moving piece at t = $t before being removed; " *
              "Check the piece's displacement and the time step; keep the wall displacement per step at or below $clearance dx. " *
              "Reported once.")

    # 3. Uncovered: lattice points of the canvas inside the boxes and inside the region, at least `min_gap` from
    #    every moving piece and every particle, and within reach of a moving piece, inserted in rounds as well (each
    #    round sees the particles the earlier ones inserted, so a lattice point reached from both ends of a periodic
    #    axis is inserted once; all at once, every inserted particle took its share as if alone and the volumes
    #    swung between 0.2 and 2.7 h²). The lattice points of a static wall lie on the wall, as in `get_points`.
    n_inserted = 0
    while true
        cand = _uncovered_points(hg, geom, shape_t, posed, boxes, gap, R + 2dx, t)
        isempty(cand) && break
        sel = _spaced(hg, cand, spacing)
        _sweep_round!(hg, ad, [_AdaptEvent{D, T}(cand[a], Int[], [cand[a]]) for a in sel], max_order, df, all_states)
        n_inserted += length(sel)
    end

    # 4. The ghosts of the static walls next to what the pieces uncovered (the initial band only covers the
    #    region at t = 0)
    n_ghosts = _add_static_ghosts!(hg, geom, shape_t, t, boxes, gap, max_order, all_states)
    n_ghosts > 0 && _refresh_static_ghosts!(hg, geom, t, inbox)

    if n_removed + n_inserted + n_ghosts == 0
        on_host || copyto!(parent(pg.core.volumes), 1, parent(hg.core.volumes), 1, N)
        on_host || copyto!(parent(pg.rhos), 1, parent(hg.rhos), 1, N)
        pg.meta.sweep_time = t
        return (inserted = 0, removed = 0, mass_residual = interior_mass(pg) - mass0)
    end
    if !on_host
        total_nb, max_nb = _slots_after_events(hg, _AdaptEvent{D, T}[])     # the host copy is searched already
        ensure_capacity!(pg.neighbor, _slot_capacity(eltype(pg.neighbor.ranges), total_nb, max_nb, hg.meta.N))
        _upload_particles!(pg, hg)
        pg.neighbor(pg)
    end
    pg.meta.sweep_time = t
    return (inserted = n_inserted, removed = n_removed, mass_residual = interior_mass(pg) - mass0)
end

# Deprecated: the start time was never used, the sweep starts at `pg.meta.sweep_time`.
function sweep_boundaries!(pg::ParticleGrid, t_old, t_new, max_order::Int; kwargs...)
    Base.depwarn("`sweep_boundaries!(pg, t_old, t_new, max_order; ...)` is deprecated, use " *
                 "`sweep_boundaries!(pg, t_new, max_order; ...)` (the sweep always starts at `pg.meta.sweep_time`; " *
                 "`t_old` was ignored)", :sweep_boundaries!)
    return sweep_boundaries!(pg, t_new, max_order; kwargs...)
end

# The region searched for covered or uncovered points ends at the canvas.
_clip_sweep_box(cd, lo, hi, reach) = (max.(lo .- reach, cd.canvas_mins), min.(hi .+ reach, cd.canvas_maxs))

# The initial cloud by the sweep's own rules. `get_points` lays the lattice out next to the moving pieces (points within
# half a spacing of a piece become its ghosts); what the jitter or a corner leaves that the sweep would change is
# settled here, at grid construction, with the sweep's own tests (`_covered_particles`, `_uncovered_points`,
# `_add_static_ghosts!`, the defaults of `sweep_boundaries!`): covered particles are removed, empty lattice points
# within reach of a piece become interior particles, static ghosts are added where the band lacks them. There are no
# states yet, so nothing is remapped (the volumes are estimated afterwards). A sweep of the grid at the pieces' poses
# at `t = 0` is then a no-op (before, the first sweep of a body at rest inserted the particles a jittered cloud left
# out). Returns the number of particles changed; the grid is reordered and searched again if any.
function _settle_initial_cloud!(pg::ParticleGrid{D, M, T}; clearance::Real = 0.25, min_gap::Real = 0.5) where {D, M, T}
    geom = pg.geometry
    (geom.shape !== nothing && has_moving_pieces(geom) && pg.meta.N > 0) || return 0
    t       = pg.meta.boundary_time
    dx, R   = minimum(pg.meta.dx), pg.meta.R
    cd      = pg.domain
    clear, gap = T(clearance) * dx, T(min_gap) * dx
    shape_t = at_time(geom.shape, t)
    posed   = map(pc -> at_time(pc, t), geom.pieces)
    boxes   = map(posed) do pc
        lo, hi = bounding_box(pc)
        _clip_sweep_box(cd, lo, hi, R + 2dx)
    end
    inbox(x) = any(b -> all(b[1] .<= x .<= b[2]), boxes)
    sts = _state_list(pg, ())
    n_changed = 0
    for _ in 1:8
        cand = _covered_particles(pg, geom, shape_t, posed, t, inbox, clear)
        pts  = _uncovered_points(pg, geom, shape_t, posed, boxes, gap, R + 2dx, t)
        pts  = pts[_spaced(pg, pts, gap)]                  # (a point reached from two boxes or across a seam: once)
        (isempty(cand) && isempty(pts)) && break
        mask = pg.shared.bit_buffer
        fill!(view(mask, 1:pg.meta.N), false)
        foreach(i -> mask[i] = true, cand)
        _apply_topology!(pg, mask, pts, [zeros(State{M, T}, length(pts)) for _ in sts], fill(prod(pg.meta.dx), length(pts)), 0;
                         states = sts)
        pg.neighbor(pg)
        n_changed += length(cand) + length(pts)
    end
    n_changed += _add_static_ghosts!(pg, geom, shape_t, t, boxes, gap, 0, sts)
    if n_changed > 0
        pg.reorder(pg)
        pg.neighbor(pg)
    end
    return n_changed
end

# The pieces are evaluated without periodic images (the cell lists wrap, the shapes do not): a piece whose box
# reaches across a periodic end would lose its wrapped part (the region grew to the whole channel while the
# piece's ghosts stayed, and interior particles overlapped them). Refused instead of a silently wrong region.
# The box (conservative for rotated bodies) is only a first test; the piece is refused if it has points on a periodic
# end, sampled at half a spacing over the box (a ball spinning about its centre near the seam has a box that reaches
# r√2 from the centre and was refused although it never crosses).
function _check_periodic_pieces(hg::ParticleGrid, geom::GeometricDomain{GEO, D, T}, t) where {GEO, D, T}
    hq = minimum(hg.meta.dx) / 2
    for (k, piece) in enumerate(geom.pieces), d in 1:D
        geom.is_periodic[d] || continue
        posed  = at_time(piece, t)
        lo, hi = bounding_box(posed)
        (isfinite(lo[d]) && isfinite(hi[d])) || continue
        (lo[d] < geom.mins[d] || hi[d] > geom.maxs[d]) || continue
        any(i -> (lo[i] > hg.domain.canvas_maxs[i] || hi[i] < hg.domain.canvas_mins[i]), 1:D) && continue
        for e in (geom.mins[d], geom.maxs[d])
            (lo[d] <= e <= hi[d]) || continue
            rng = ntuple(i -> i == d ? (0:0) : (0:max(0, ceil(Int, (min(hi[i], hg.domain.canvas_maxs[i]) - max(lo[i], hg.domain.canvas_mins[i])) / hq))), Val(D))
            for I in CartesianIndices(rng)
                y = Space{D, T}(ntuple(i -> i == d ? e : max(lo[i], hg.domain.canvas_mins[i]) + I[i] * hq, Val(D)))
                signed_distance(posed, y) < zero(T) &&
                    throw(ArgumentError("sweep_boundaries!: moving piece $k reaches across the periodic ends of axis $d at t = $t " *
                                        "(at $y); moving pieces must stay inside the periodic period (no periodic images of pieces)"))
            end
        end
    end
    return nothing
end

# Interior particles whose volume the region pass of this call took entirely (`emptied`: covered by a piece): removed
# without a remap. Only those: a volume estimator can give an interior particle no volume of its own (`MLSVolumes`
# clamps negative weights to zero; degree 2 next to a piece's ghost shell), and dropping every particle without a
# volume removed such particles in the middle of the fluid at the first sweep of a body at rest, the sweep inserted
# lattice points into the holes (+400 particles in 17 rounds at 448²) and warned that they had been inside the piece.
function _drop_empty!(hg::ParticleGrid{D, M, T}, max_order::Int, emptied::Vector{Int}, states = _state_list(hg, ())) where {D, M, T}
    isempty(emptied) && return 0
    N, isb = hg.meta.N, hg.core.is_boundary
    mask = hg.shared.bit_buffer
    fill!(view(mask, 1:N), false)
    n = 0
    @inbounds for i in emptied
        isb[i] && continue
        mask[i] = true
        n += 1
    end
    n == 0 && return 0
    sts = _states_now(states, hg)
    _apply_topology!(hg, mask, Space{D, T}[], [State{M, T}[] for _ in sts], T[], max_order; states = sts)
    hg.neighbor(hg)
    return n
end

# Interior particles in the boxes that a moving piece covers or comes closer to than `clear`: the region's surface
# within `clear` and a moving piece's own surface too (the composite's nearest surface alone left a particle on a
# static wall next to an advancing face until the face covered it, the static wall winning the tie at distance 0;
# the piece's distance alone also removed particles next to parts of its surface that are no wall)
function _covered_particles(hg::ParticleGrid{D, M, T}, geom, shape_t, posed, t::T, inbox, clear::T) where {D, M, T}
    pos, isb = hg.core.positions, hg.core.is_boundary
    out = Int[]
    for i in 1:hg.meta.N
        (isb[i] || !inbox(pos[i])) && continue
        x = pos[i]
        _sweep_covers(geom, shape_t, posed, x, t, clear) && push!(out, i)
    end
    return out
end

_sweep_covers(geom, shape_t, posed, x, t, clear) =
    !_is_interior(geom, x, t) ||
    (signed_distance(shape_t, x) > -clear && any(p -> abs(signed_distance(p, x)) < clear, posed))

# The static ghosts in the boxes take the wall geometry at `t` (those near where a piece was kept its normals and
# distances of t = 0 after it left)
function _refresh_static_ghosts!(hg::ParticleGrid, geom, t, inbox)
    pot = geom.piece_of_tag
    for i in 1:hg.meta.N
        hg.core.is_boundary[i] && inbox(hg.core.positions[i]) || continue
        tag = hg.core.tags[i]
        (tag + 1 <= length(pot) && pot[tag + 1] != 0) && continue
        hg.core.normals[i], hg.core.wall_distances[i], hg.core.wall_curvatures[i] = _ghost_geometry_curv(geom, hg.core.positions[i], t)
    end
    return nothing
end

# The canvas lattice (spacing dx; a non-periodic wall's lattice point on the wall, as in `get_points`) inside `box`
function _sweep_lattice(f, hg::ParticleGrid{D, M, T}, geom, box) where {D, M, T}
    cd, dx = hg.domain, hg.meta.dx
    wall_lo = ntuple(d -> cd.is_periodic[d] ? -1 : _wall_index(geom.mins[d], cd.canvas_mins[d], dx[d]), Val(D))
    wall_hi = ntuple(d -> cd.is_periodic[d] ? -1 : _wall_index(geom.maxs[d], cd.canvas_mins[d], dx[d]), Val(D))
    lo, hi = box
    # index tolerance: (canvas_max - canvas_min) / dx = 25.999999999999996 dropped the last row
    tol(r) = max(T(1e-6), 16 * eps(T) * abs(r))
    rng = ntuple(Val(D)) do d
        a, z = (lo[d] - cd.canvas_mins[d]) / dx[d], (hi[d] - cd.canvas_mins[d]) / dx[d]
        ceil(Int, a - tol(a)):floor(Int, z + tol(z))
    end
    for I in CartesianIndices(rng)
        x = Space{D, T}(ntuple(Val(D)) do d
            j = I[d]
            j == wall_lo[d] ? geom.mins[d] : j == wall_hi[d] ? geom.maxs[d] : cd.canvas_mins[d] + j * dx[d]
        end)
        x = _wrap_point(hg, x)
        # the canvas end can lie an ulp below canvas_min + n dx: the outermost row is clamped onto it, not dropped
        ε = 16 * eps(T) .* max.(abs.(cd.canvas_mins), abs.(cd.canvas_maxs), one(T))
        all(cd.canvas_mins .- ε .<= x .<= cd.canvas_maxs .+ ε) || continue
        f(clamp.(x, cd.canvas_mins, cd.canvas_maxs))
    end
    return nothing
end

# Lattice points in the boxes that are at least `gap` inside the region and from every particle, within `reach` of
# a moving piece (what a piece can have uncovered; holes of a jittered cloud elsewhere in a piece's box, a whole
# canvas for a piston, are the adaptivity's business)
function _uncovered_points(hg::ParticleGrid{D, M, T}, geom, shape_t, posed, boxes, gap::T, reach::T, t::T) where {D, M, T}
    out = Space{D, T}[]
    idx, dvec = Int[], Space{D, T}[]
    for b in boxes
        _sweep_lattice(hg, geom, b) do x
            _sweep_insertable(geom, posed, x, t, gap, reach) || return
            _collect_near!(hg, x, gap^2, idx, dvec) == 0 || return
            push!(out, x)
        end
    end
    return out
end

_sweep_insertable(geom, posed, x, t, gap, reach) =
    _is_interior(geom, x, t) && gap <= minimum(p -> abs(signed_distance(p, x)), posed) <= reach

# Tag of an eligible point in the static wall band, before checking for neighbours.
function _sweep_static_tag(geom, shape_t, x, t, h_snap)
    _is_interior(geom, x, t) && return 0
    φ, _, tag, pc = boundary_probe(shape_t, x)
    return pc === nothing && φ >= h_snap ? tag : 0
end

# A subset of `centres` (by index) no two of which are closer than `spacing` (periodic axes wrap): remaps with
# such centres are independent (`_event_spacing`)
function _spaced(hg::ParticleGrid{D, M, T}, centres::Vector{Space{D, T}}, spacing::T) where {D, M, T}
    L, Li = hg.domain.L_wrap, hg.domain.invL_wrap
    s2 = spacing^2
    sel = Int[]
    for a in eachindex(centres)
        any(b -> sum(abs2, _wrapped_diff(centres[b], centres[a], L, Li)) < s2, sel) || push!(sel, a)
    end
    return sel
end

# One round of independent events: the conservative remaps on the current topology, the topology change and the
# neighbour search, so that the next round sees the particles this one removed and inserted. (All events of a
# sweep at once, on the old topology, gave each remap the shares of every particle removed in its box: in 2-D a
# row of removals changed states by 0.2 and volumes by a factor up to 2.8 as far as 12 spacings from the face.)
function _sweep_round!(hg::ParticleGrid{D, M, T}, ad, events::Vector{_AdaptEvent{D, T}}, max_order::Int,
                       df::Vector{State{M, T}}, states = _state_list(hg, ())) where {D, M, T}
    sts   = _states_now(states, hg)
    N     = hg.meta.N
    N_new = N + sum(ev -> length(ev.added) - length(ev.removed), events)
    N_new > N && ensure_capacity!(hg, N_new)
    total_nb, max_nb = _slots_after_events(hg, events)
    ensure_capacity!(hg.neighbor, _slot_capacity(eltype(hg.neighbor.ranges), total_nb, max_nb, N_new))
    mask = hg.shared.bit_buffer
    fill!(view(mask, 1:N), false)
    for ev in events, r in ev.removed
        mask[r] = true
    end
    new_pos, new_vol = Space{D, T}[], T[]
    new_rho = [State{M, T}[] for _ in sts]
    for ev in events
        _remap_event!(hg, ad, ev, new_pos, new_rho, new_vol, df; removed_mask = mask, point_values = true, states = sts)
    end
    _apply_topology!(hg, mask, new_pos, new_rho, new_vol, max_order; states = sts)
    hg.neighbor(hg)
    return nothing
end

# Static-wall ghosts where the pieces uncovered the band: lattice points outside the region whose nearest surface
# is a static wall, at least half a spacing outside it (nearer points are snapped onto the wall in `get_points`),
# within `R + dx` of an interior particle (the band of `get_points`) and at least `gap` from every particle. Their
# state is that of the nearest ghost of the same tag (a constant Dirichlet band stays constant), their volume zero.
# Returns the number added; the neighbour lists are searched again if any.
function _add_static_ghosts!(hg::ParticleGrid{D, M, T}, geom, shape_t, t::T, boxes, gap::T, max_order::Int,
                             states = _state_list(hg, ())) where {D, M, T}
    isb, tags = hg.core.is_boundary, hg.core.tags
    cutoff_sq = (hg.meta.R + maximum(hg.meta.dx))^2
    h_snap = minimum(hg.meta.dx) / 2
    L, Li = hg.domain.L_wrap, hg.domain.invL_wrap
    idx, dvec = Int[], Space{D, T}[]
    xs, tg, us = Space{D, T}[], Int[], Int[]                  # (`us`: the donor index of the ghost's state)
    for b in boxes
        _sweep_lattice(hg, geom, b) do x
            tag = _sweep_static_tag(geom, shape_t, x, t, h_snap)
            tag != 0 || return
            _collect_near!(hg, x, gap^2, idx, dvec) == 0 || return
            any(y -> sum(abs2, _wrapped_diff(y, x, L, Li)) < gap^2, xs) && return
            n = _collect_near!(hg, x, cutoff_sq, idx, dvec)
            any(k -> !isb[idx[k]], 1:n) || return
            jbest, dbest, jany, dany = 0, T(Inf), 0, T(Inf)
            for k in 1:n
                d2 = sum(abs2, dvec[k])
                d2 < dany && (jany = idx[k]; dany = d2)
                (isb[idx[k]] && tags[idx[k]] == tag && d2 < dbest) && (jbest = idx[k]; dbest = d2)
            end
            push!(xs, x); push!(tg, tag); push!(us, jbest != 0 ? jbest : jany)
        end
    end
    isempty(xs) && return 0
    sts  = _states_now(states, hg)
    N, n = hg.meta.N, length(xs)
    total_nb, max_nb = _slots_after_events(hg, [_AdaptEvent{D, T}(x, Int[], [x]) for x in xs])
    ensure_capacity!(hg, N + n)
    ensure_particle_capacity!(hg.neighbor, N + n)
    ensure_capacity!(hg.neighbor, _slot_capacity(eltype(hg.neighbor.ranges), total_nb, max_nb, N + n))
    core = hg.core
    for st in sts
        _grow_state!(st, N + n)
    end
    donors = [[st[us[a]] for a in 1:n] for st in sts]             # (read before any write: a donor is never a new ghost)
    for a in 1:n
        p = N + a
        core.positions[p]       = xs[a]
        core.is_boundary[p]     = true
        core.tags[p]            = tg[a]
        core.particle_orders[p] = max_order
        core.volumes[p]         = zero(T)
        core.normals[p], core.wall_distances[p], core.wall_curvatures[p] = _ghost_geometry_curv(geom, xs[a], t)  # (as generated ghosts)
        for (s, st) in enumerate(sts)
            st[p] = donors[s][a]
        end
    end
    hg.meta.N       = N + n
    hg.meta.N_ghost = hg.meta.N - hg.meta.N_interior
    hg.neighbor(hg)
    return n
end
