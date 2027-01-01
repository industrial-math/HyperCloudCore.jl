# The opt-in policy shares the residual ledger and redistribution with pairwise walls.
struct _MirrorHandback{A <: AbstractVector, S}
    B::A                     # physical entering mass flux of unit-density emission, indexed by ghost
    gamma::A                 # c_n λ in the same packed near rows as the reverse faces
    speeds::S                # standard velocity table (blocks already use the stepper's table)
end
Adapt.adapt_structure(to, h::_MirrorHandback) = _MirrorHandback(adapt(to, h.B), adapt(to, h.gamma), adapt(to, h.speeds))

_handback_storage(::Nothing, eq, field, blocks, ::Type{T}, AT) where {T} = (nothing, nothing)
function _handback_storage(setup, eq, field, blocks, ::Type{T}, AT) where {T}
    keq = field !== nothing ? field.keq : blocks ? nothing : kernel_tables(AT, eq)
    speeds = blocks ? nothing : _handback_standard_speeds(eq, AT)
    h = _MirrorHandback(Growable{T}(AT), Growable{T}(AT), speeds)
    return merge(setup, (; keq)), h
end

function _handback_standard_speeds(eq::HyperbolicPDE{D, M, T}, AT) where {D, M, T}
    axes = ntuple(d -> transport_speeds(eq, d), Val(D))
    all(v -> v isa StaticVector{M} && all(isfinite, v), axes) ||
        _handback_error("needs finite transport speeds on every axis")
    return adapt(AT, [SVector{D, State{M, T}}(axes)])
end

function _handback_mass_weights(eq, ::Val{M}, ::Type{T}) where {M, T}
    weights = [only(wall_mass(eq, State{M, T}(ntuple(k -> k == j ? one(T) : zero(T), Val(M))))) for j in 1:M]
    return State{M, T}(weights)
end

_handback_error(message) = throw(ArgumentError("mirror_handback: " * message))

function _handback_selection(pg::ParticleGrid{D, M, T}, eq, flux, shared, first_block, blocks, cap;
                             plain_tolerance = :strict) where {D, M, T}
    bc_map = pg.geometry.bc_map
    for (tag, bc) in bc_map
        mode = wall_closure_mode(bc)
        mode in (:none, :pairwise, :mirror_handback) ||
            _handback_error("unknown wall closure mode $(repr(mode)) on tag $tag")
    end
    any(bc -> wall_closure_mode(bc) === :mirror_handback, values(bc_map)) || return nothing
    isempty(shared) || _handback_error("incompatible with nonempty shared_wall_tags (Flux_shared_wall_tags)")
    flux isa Union{RusanovFlux, AlignedRusanovFlux} || _handback_error("requires RusanovFlux or AlignedRusanovFlux")
    first_block == 1 || _handback_error("requires all blocks on a single device")
    (!blocks && num_blocks(eq) != 1) && _handback_error("the standard stepper requires a single full state")
    isfinite(cap) && cap >= 0 || _handback_error("requires a finite nonnegative cap")
    _check_handback_geometry(pg)
    boundary = _host_copy(pg.core.is_boundary, pg.meta.N)
    active = sort!(unique!(_host_copy(pg.core.tags, pg.meta.N)[boundary]))
    # Open faces keep their ghost slots as ordinary boundary fluxes, outside the ledger (which books interior pairs
    # and the slots of closing wall ghosts): the total transport mass rate is then the signed open ghost-slot flux.
    open_tags = filter(tag -> _handback_open_bc(get(bc_map, tag, nothing)), active)
    tags = filter(tag -> !(tag in open_tags), active)
    isempty(tags) && _handback_error("requires active wall ghosts")
    for tag in tags
        bc = get(bc_map, tag, nothing)
        bc isa MirrorBC && wall_closure_mode(bc) === :mirror_handback ||
            _handback_error("every active physical tag must be a MirrorBC wall that opts in, or an open face " *
                            "($_HANDBACK_OPEN_NAMES); tag $tag has $(_handback_bc_kind(bc)). " *
                            "Pairwise closure, mirror-only and gas-temperature walls cannot be mixed with hand-back")
        op = bc.op
        wall_face_local(op) && _handback_error("tag $tag requires a fixed wall temperature (:gas is unsupported)")
        supported = mirror_handback_support(op, eq)
        supported === true || _handback_error("tag $tag: $supported")
    end
    wall_species(eq) == 1 || _handback_error("requires one mass channel, with no mixtures")
    return (; tags, open_tags, eq, conditions = collect(bc_map), version = Ref(-1), normals = Ref(WeakRef(nothing)),
            plain_tolerance, plain_defect = Ref{Union{Nothing, _HandbackPlainDefect{T}}}(nothing), plain_warned = Ref(false))
end

# The plain-pair defect measured when the weights are prepared (see `handback_plain_defect`)
const _HandbackPlainDefect{T} = NamedTuple{(:rel, :max, :pairs, :defective, :tolerance), Tuple{T, T, Int, Int, Union{Symbol, T}}}

# The two sums of the relative plain-pair defect, accumulated in at least Float64: a sequential sum of 1e7 pair
# terms in Float32 is off by percents. The per-pair terms stay in T; the ratio is rounded to T once.
_plain_defect_sums(::Type{T}) where {T} = (z = zero(promote_type(T, Float64)); (; defect = z, scale = z))
@inline function _add_plain_defect(sums, d, la, lb)
    A = typeof(sums.defect)
    return (; defect = sums.defect + A(d), scale = sums.scale + (A(la) + A(lb)) / 2)
end
_plain_defect_rel(sums, ::Type{T}) where {T} = iszero(sums.defect) ? zero(T) : T(sums.defect / sums.scale)

# `:strict` (every plain pair opposes to round-off, else an error) or a relative bound on the measured defect
function _handback_plain_tolerance(tol, ::Type{T}) where {T}
    tol === :strict && return :strict
    tol isa Real && !(tol isa Bool) && !isnan(tol) && tol >= 0 && return T(tol)
    throw(ArgumentError("wall_faces: handback_plain_tolerance must be :strict or a nonnegative real bound " *
                        "on the relative plain-pair defect, got $(repr(tol))"))
end

"""
    handback_plain_defect(w) -> NamedTuple or nothing

The plain-pair defect of a `:mirror_handback` closure, measured on the host when the divergence weights are
prepared for the cloud (`prepare_geometry!` of the scheme, or the first step). `w` is the flux returned by
[`wall_faces`](@ref) or a [`MUSCL`](@ref) scheme built with it. Returns `nothing` for a flux without hand-back
and before the weights are prepared, otherwise `(; rel, max, pairs, defective, tolerance)`:

- `rel`: the relative defect `Σ |a + b| / Σ ½(|a| + |b|)` over the unordered plain pairs, with
  `a = V_p c_pq`, `b = V_q c_qp` the volume-weighted divergence weights of the pair (Euclidean norms). A pair is
  plain when neither particle is in the three wall rings, so its flux is not booked by the hand-back ledger.
  This is the normalisation of [`HyperCloudCore.conservation_defect`](@ref) (`equal.rel`, `total.rel`), restricted to the
  plain pairs; it is a round-off number for projected weights and on lattice clouds that pass the strict test;
- `max`: the largest per-pair `|a + b| / max(|a|, |b|)`;
- `pairs`: the number of unordered plain pairs, `defective`: how many of them fail the strict test
  `|a + b| <= 64 eps(T) max(|a|, |b|)`;
- `tolerance`: the `handback_plain_tolerance` of [`wall_faces`](@ref) (`:strict` or the bound).

Both sums of `rel` are accumulated in at least `Float64` and the ratio is rounded to `T` once. The value is the
last successful measurement of the closure: a later preparation that throws leaves it unchanged.

The unbooked plain-pair fluxes change the integrated mass at the rate
`-2 Σ_pairs [a ⋅ m(F*_pq) + b ⋅ m(F*_qp)]`, with `m(F*_pq)` the mass part of the flux evaluated in the slot of `p`
towards `q` (and `F*_qp` in the slot of `q`). When both slots evaluate the same interface flux (`F*_qp = F*_pq`,
as with Rusanov from full-order reconstructions) it reduces to `-2 Σ_pairs (a + b) ⋅ m(F*_pq)`; AlignedRusanov
orders the states by the directed weight on rows of reduced order, so the two slots can differ there. The drift
therefore depends on the flow (no mass flux, no drift) and on cancellation over the cloud as well as on the
geometry: `rel` measures the geometric defect, it does not bound the drift and the drift need not grow
monotonically with it. See the "Wall Faces" page for measured drifts.
"""
handback_plain_defect(::Any) = nothing
handback_plain_defect(m::MUSCL) = handback_plain_defect(m.flux)
handback_plain_defect(w::WallFaces) = w.handback === nothing || w.host === nothing ? nothing : w.host.handback_setup.plain_defect[]

# Conditions whose ghosts hold boundary data instead of a wall: their slots stay open-boundary fluxes under hand-back.
_handback_open_bc(bc) = bc isa Union{FixedDirichlet, OutflowBC}
const _HANDBACK_OPEN_NAMES = "FixedDirichlet or OutflowBC"
_handback_bc_kind(::Nothing) = "no boundary condition"
function _handback_bc_kind(bc)
    bc isa MirrorBC || return "the unsupported condition $(nameof(typeof(bc)))"
    mode = wall_closure_mode(bc)
    mode === :pairwise && return "a pairwise-closure wall"
    mode === :none && return "a mirror-only wall"
    return "a wall in mode $(repr(mode))"
end

# The sorted active open tags as a kernel argument: a short array searched in the kernel, so the memory does not
# grow with the largest tag id.
_handback_open_ids(open_tags) = collect(Int, open_tags)
@inline function _handback_open_ghost(open, tag)
    @inbounds for k in 1:length(open)
        open[k] == tag && return true
    end
    return false
end

function _check_handback_geometry(pg)
    pg.mover isa NoGridMover || _handback_error("grid movers are unsupported")
    (has_moving_pieces(pg.geometry) || has_free_bodies(pg.geometry)) &&
        _handback_error("moving and free boundary geometry are unsupported")
    pg.meta.mls_volumes || _handback_error("requires MLSVolumes")
    return nothing
end

function _has_handback_tags(pg)
    return hasproperty(pg.geometry, :bc_map) &&
           any(bc -> wall_closure_mode(bc) === :mirror_handback, values(pg.geometry.bc_map))
end

function _check_unwrapped_handback(pg)
    _has_handback_tags(pg) && _handback_error("requires streamed MUSCL2 with wall_faces")
    return nothing
end

function _check_split_handback(pg)
    _has_handback_tags(pg) && _handback_error("split block states are unsupported. Use a single BlockTimeStepper")
    return nothing
end

function _check_handback_adaptivity(pg)
    _has_handback_tags(pg) && _handback_error("particle adaptivity is unsupported")
    return nothing
end

_check_handback_grid!(::Nothing, w, eq, pg) = nothing
function _check_handback_grid!(h::_MirrorHandback, w, eq, pg)
    eq === w.host.handback_setup.eq || _handback_error("the equation changed. Rebuild wall_faces and the stepper")
    return _check_handback_grid!(h, w, pg)
end
function _check_handback_grid!(::_MirrorHandback, w, pg)
    _check_handback_geometry(pg)
    _same_wall_conditions(w.host.handback_setup.conditions, pg.geometry.bc_map) ||
        _handback_error("the boundary conditions changed. Rebuild wall_faces and the stepper")
    return nothing
end

_check_handback_scheme(::Nothing, interp) = nothing
function _check_handback_scheme(::_MirrorHandback, interp)
    interp isa MUSCL && scheme_order(interp) == 2 && _streamed(interp) && !_moment_active(interp) ||
        _handback_error("requires streamed MUSCL2 without moment correction")
    return nothing
end

function _check_handback_mood(w, mood)
    w isa WallFaces && w.handback !== nothing && !(mood.criterion isa NoMOOD) &&
        _handback_error("active MOOD is unsupported. Use MOOD()")
    return nothing
end

function _check_handback_rhs(w, full, chunk = nothing)
    w isa WallFaces && w.handback !== nothing || return nothing
    full || _handback_error("partial RHS computation is unsupported")
    chunk === nothing || _handback_error("requires the entire stage RHS through residual hand-back")
    return nothing
end

function _check_block_handback_rhs(ts, w, pg, full, N, nb, chunk)
    if w isa WallFaces
        _check_handback_rhs(w, full, chunk)
        if w.handback !== nothing
            nb == length(ts.blocks) == num_blocks(ts.pde) && N == pg.meta.N ||
                _handback_error("requires the full grid and all blocks for the stage RHS")
        end
    else
        _check_unwrapped_handback(pg)
    end
    return nothing
end

_prepare_handback_emission!(::Nothing, w, pg, backend) = nothing
function _prepare_handback_emission!(h::_MirrorHandback, w, pg::ParticleGrid{D, M, T}, backend) where {D, M, T}
    setup = w.host.handback_setup
    _check_handback_grid!(h, w, setup.eq, pg)
    version = pg.meta.geometry_version
    normals = parent(pg.core.normals)
    N = pg.meta.N
    setup.version[] == version && setup.normals[].value === normals && length(h.B) >= N && return nothing
    if setup.normals[].value !== normals && w.host.field_setup !== nothing
        w.host.field_setup.version[] = -1
    end
    setup.version[] = -1
    _refresh_wall_field!(w, pg, backend)
    ensure_capacity!(h.B, N)
    status = pg.shared.int_buffer
    AT = typeof(parent(h.B)).name.wrapper
    keq = setup.keq === nothing ? kernel_tables(AT, setup.eq) : setup.keq
    blocks = w.host.blocks
    table = blocks ? _block_table(setup.eq, AT) : nothing
    _check_handback_transport(setup.eq, w, Val(D), Val(M), T, blocks)
    velocities = fill(zero(Space{D, T}), length(w.closing))
    for tag in setup.tags
        v = mirror_handback_velocity(_wall_op(pg.geometry.bc_map[tag]), setup.eq)
        v === nothing || (velocities[tag] = v)
    end
    foreach_particle(_handback_emission_body!, backend, N,
                     (w, pg, h.B, status, keq, table, Val(blocks), adapt(AT, velocities),
                      adapt(AT, _handback_open_ids(setup.open_tags))))
    bad = maximum(view(parent(status), 1:N); init = 0)
    if bad != 0
        reason = ("missing wall tag or invalid normal", "non-tangential constant velocity. Use velocity_field for curved walls",
                  "nonfinite or unrealizable unit-density emission")[bad % 4]
        _handback_error("ghost $(bad ÷ 4): $reason")
    end
    setup.normals[] = WeakRef(normals)
    setup.version[] = version
    return nothing
end

function _check_handback_transport(eq, w, ::Val{D}, ::Val{M}, ::Type{T}, blocks) where {D, M, T}
    for b in 1:(blocks ? num_blocks(eq) : 1), d in 1:D
        v = blocks ? block_transport_speeds(eq, d, b) : transport_speeds(eq, d)
        v isa StaticVector{M} && all(isfinite, v) || _handback_error("needs finite transport speeds on every axis and block")
    end
    mtab = Array(w.mtab)
    all(entry -> entry[2] == 1, mtab) || _handback_error("requires one mass channel, with no mixtures")
    weights = (first(entry) for entry in mtab)
    # A reduced gas model may have auxiliary populations with zero mass weight.
    all(m -> all(x -> isfinite(x) && x >= zero(T), m), weights) && any(m -> any(>(zero(T)), m), weights) ||
        _handback_error("requires finite nonnegative mass weights and at least one positive mass weight")
    return nothing
end

@inline _normal_speeds(eq, n::Space{D, T}) where {D, T} =
    _axes_fold(@inline(d -> (@inbounds n[d]) * transport_speeds(eq, d)), zero(_state_type(eq)), Val(D))
@inline _handback_normal_speeds(::Nothing, eq, n) = _normal_speeds(eq, n)
@inline function _handback_normal_speeds(speeds::AbstractVector, eq, n::Space{D}) where {D}
    a = @inbounds speeds[1]
    return _axes_fold(@inline(d -> (@inbounds n[d] * a[d])), zero(_state_type(eq)), Val(D))
end
@inline _handback_normal_speeds(w::WallFaces, eq, n) = _handback_normal_speeds(w.handback.speeds, eq, n)
@inline _handback_eq(eq, table, b, ::Val{false}) = eq
@inline _handback_eq(eq, table, b, ::Val{true}) = _blockof(eq, table, b)
@inline _handback_mass(w, eq, U) = only(_wmass(w, eq, U))
@inline _handback_mass(w, eq::BlockOf, U) = _wmass(w, eq, U)

@inline function _handback_emission_body!(j, w, pg, B, status, eq, table, ::Val{Blocks}, velocities, open) where {Blocks}
    @inbounds begin
        status[j] = 0
        pg.core.is_boundary[j] || return nothing
        tag = _closing_tag(w, pg, j)
        # A ghost of an open face is boundary data, not a wall; any other ghost without a closing tag is an error.
        tag == 0 && _handback_open_ghost(open, pg.core.tags[j]) && return nothing
        n = pg.core.normals[j]
        T = eltype(n)
        status[j] = 4j + 1
        tag != 0 && all(isfinite, n) && abs(sum(abs2, n) - one(T)) <= 64eps(T) || return nothing
        v = velocities[tag]
        status[j] = 4j + 2
        all(isfinite, v) && abs(dot(n, v)) <= 64eps(T) * maximum(abs, v) || return nothing
        status[j] = 4j + 3
        half = zero(T)
        mass = zero(T)
        for b in 1:(Blocks ? num_blocks(eq) : 1)
            e = _handback_eq(eq, table, b, Val(Blocks))
            E = _wall_emitted(w, e, j, j, tag)
            all(@inline(x -> isfinite(x) && x >= zero(x)), E) || return nothing
            half += _handback_mass(w, e, min.(_handback_normal_speeds(w, e, n), zero(T)) .* E)
            mass += _handback_mass(w, e, E)
        end
        isfinite(half) && half <= zero(T) && abs(mass - one(T)) <= sqrt(eps(T)) || return nothing
        B[j] = half
        status[j] = 0
    end
    return nothing
end

_prepare_handback_weights!(::Nothing, w, pg, dw) = nothing
function _prepare_handback_weights!(h::_MirrorHandback, w, pg::ParticleGrid{D, M, T}, dw) where {D, M, T}
    N = pg.meta.N
    rows = _host_copy(pg.neighbor.ranges, N)
    slots = _last_live_slot(rows)
    indices = _host_copy(pg.neighbor.indices, slots)
    boundary = _host_copy(pg.core.is_boundary, N)
    roles = _host_copy(w.role, N)
    volumes = _host_copy(pg.core.volumes, N)
    weights = _host_copy(dw, slots)
    distances = _host_copy(pg.neighbor.distances, slots)
    seen = zeros(Int, N)
    setup = w.host.handback_setup
    strict = setup.plain_tolerance === :strict
    sums = _plain_defect_sums(T)
    largest = zero(T)
    pairs = defective = 0
    for p in 1:N
        boundary[p] && continue
        V = volumes[p]
        isfinite(V) && V >= zero(T) || _handback_error("invalid MLS volume at row $p")
        isempty(rows[p]) && _handback_error("missing linear divergence fit at row $p")
        row_sum = zero(Space{D,T})
        row_size = zero(row_sum)
        for k in rows[p]
            q = indices[k]
            all(isfinite, weights[k]) || _handback_error("nonfinite divergence weight at row $p")
            row_sum += weights[k]
            row_size += abs.(weights[k])
            boundary[q] && continue
            seen[q] == p && _handback_error("duplicate interior neighbour $q in row $p")
            seen[q] = p
            offset = distances[k]
            all(isfinite, offset) && !iszero(offset) ||
                _handback_error("interior displacement between rows $p and $q must be finite and nonzero")
            reverse = _reverse_slot(indices, rows, q, p)
            (p != q && reverse != 0 && offset == -distances[reverse]) ||
                _handback_error("asymmetric interior support between rows $p and $q")
            iszero(roles[p]) && iszero(roles[q]) || continue
            a, b = V * weights[k], volumes[q] * weights[reverse]
            d, la, lb = norm(a + b), norm(a), norm(b)
            opposing = d <= 64eps(T) * max(la, lb)
            opposing || !strict ||
                _handback_error("plain neighbours $p and $q need opposing volume-weighted coefficients. Enable conservative_plain_weights " *
                                "(HyperCloud: :Scheme_conservative_plain_weights => true)")
            p < q || continue                       # every unordered pair once
            pairs += 1
            defective += !opposing
            sums = _add_plain_defect(sums, d, la, lb)
            largest = max(largest, iszero(d) ? zero(T) : d / max(la, lb))
        end
        # Sequential summation of n slots costs at most about n eps(T) times
        # the component's L1 scale. Allow a factor of four for fitting and
        # storing the weights. This bounds the center-flux term in each axis
        # even when the flux scales differ between axes.
        n = length(rows[p])
        tolerance = (4 * n * eps(T)) * row_size
        if !all(isfinite, row_size) || !all(abs.(row_sum) .<= tolerance)
            ratios = map(row_sum, tolerance) do residual, limit
                isfinite(limit) || return T(NaN)
                return iszero(residual) && iszero(limit) ? zero(T) : abs(residual) / limit
            end
            _handback_error("divergence weights at row $p ($n slots) do not sum to zero " *
                            "(residual/limit by axis = $(Tuple(ratios))). Try wider support or more rows of particles in thin regions.")
        end
    end
    rel = _plain_defect_rel(sums, T)
    tolerance = setup.plain_tolerance
    setup.plain_defect[] = (; rel, max = largest, pairs, defective, tolerance)
    # The stored (rounded) `rel` against the stored bound, both in T: warns exactly when the accessor shows rel > tolerance
    if !strict && defective > 0 && !(rel <= tolerance) && !setup.plain_warned[]
        setup.plain_warned[] = true
        @warn "mirror_handback: the relative plain-pair defect $rel exceeds the bound handback_plain_tolerance = " *
              "$tolerance ($defective of $pairs plain pairs do not oppose): mass is not conserved to round-off. " *
              "Enable conservative_plain_weights (HyperCloud: :Scheme_conservative_plain_weights => true) for " *
              "round-off conservation"
    end
    ensure_capacity!(h.gamma, w.host.rev_slots)
    return nothing
end

_check_handback_fits!(::Nothing, w, muscl, pg) = nothing
function _check_handback_fits!(::_MirrorHandback, w, muscl, pg)
    N = pg.meta.N
    ok = _host_copy(muscl.div_weights.ok, N)
    boundary = _host_copy(pg.core.is_boundary, N)
    bad = findfirst(p -> !boundary[p] && !ok[p], 1:N)
    if bad !== nothing
        muscl.div_weights.version[] = -1
        _handback_error("singular linear divergence fit at row $bad")
    end
    return nothing
end

_wall_capacity!(::Nothing, w, muscl, eq, table, pg, Y, nb, backend) = nothing
function _wall_capacity!(::_MirrorHandback, w, muscl, eq, table, pg, Y, nb, backend)
    args = (_BandFaces(w), muscl, eq, table, pg, Y, nb, Val(w.host.blocks))
    foreach_listed(_handback_capacity_body!, backend, _wall_layer_list!(w, pg)..., args)
    return nothing
end

@inline function _handback_capacity_body!(p, band, muscl, eq, table, pg, Y, nb, blocks)
    @inbounds begin
        row = pg.neighbor.ranges[p]
        cached = _muscl_cached(muscl, p, row, pg)
        # A singular dynamic fit signals failure in the factor pass, before gamma can be read by emission.
        w = band.w
        T = eltype(w.handback.B)
        out = _with_slot_weights(_handback_capacity_slots!, Val(:all), cached, muscl, p, row, pg, T(NaN),
                                (p, row, band, muscl, eq, table, pg, Y, nb, blocks))
        w.out[p] = SVector(out)
    end
    return nothing
end

@inline function _handback_capacity_slots!(how, p, row, band, muscl, eq, table, pg, Y, nb, blocks)
    w = band.w
    h = w.handback
    T = eltype(h.B)
    out = zero(T)
    @inbounds for (q, k) in enumerate(row)
        j = pg.neighbor.indices[k]
        _closing_tag(w, pg, j) == 0 && continue
        slot = _handback_slot(band, p, q)
        h.gamma[slot] = zero(T)
        n = pg.core.normals[j]
        c = _slot_weight(how, muscl, k, pg.neighbor.distances[k], pg)
        cn = dot(c, n)
        isfinite(cn) || return T(NaN)
        B = h.B[j]
        cn > zero(T) && B < zero(T) || continue
        A = zero(T)
        for b in 1:nb
            e = _handback_eq(eq, table, b, blocks)
            vn = _handback_normal_speeds(w, e, n)
            A += _handback_mass(w, e, max.(vn, zero(T)) .* Y[(b - 1) * pg.meta.N + p])
        end
        a, b = cn * A, cn * B
        isfinite(a) && isfinite(b) || return T(NaN)
        lambda, _, _ = _pair_from_halves(a, b)
        gamma = cn * lambda
        isfinite(gamma) || return T(NaN)
        h.gamma[slot] = gamma
        out -= gamma * B
    end
    return out
end

@inline _handback_slot(band, p, q) = @inbounds band.rev_start[p] + (q - 1) * band.rev_stride

@inline function _handback_emit_body!(p, eq, K_E, band, pg)
    w = band.w
    @inbounds μ = only(w.mu[p])
    iszero(μ) && return nothing
    T = typeof(μ)
    acc = zero(_state_type(eq))
    @inbounds for (q, k) in enumerate(pg.neighbor.ranges[p])
        j = pg.neighbor.indices[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        gamma = w.handback.gamma[_handback_slot(band, p, q)]
        iszero(gamma) && continue
        vn = _handback_normal_speeds(w, eq, pg.core.normals[j])
        E = _wall_emitted(w, eq, p, j, tag)
        # Scale the entering half before applying μ: μγ can overflow even for a
        # representable deposit and would contaminate the zero-speed populations.
        acc += μ * (gamma * (min.(vn, zero(T)) .* E))
    end
    @inbounds K_E[p] -= T(2) * acc
    return nothing
end

@inline function _handback_check_rhs_body!(p, K_E, status, N, nb)
    @inbounds for b in 1:nb
        if !all(isfinite, K_E[(b - 1) * N + p])
            status[p] = p
            break
        end
    end
    return nothing
end

function _check_handback_emission!(w, pg, backend, key, K_E, nb)
    N = pg.meta.N
    # The factor pass cleared the status on success. A particle checks all of its
    # blocks here so parallel emission work-items never write the same flag.
    status = pg.shared.int_buffer
    foreach_listed(_handback_check_rhs_body!, backend, _wall_layer_list!(w, pg)..., (K_E, status, N, nb))
    bad = maximum(view(parent(status), 1:N); init = 0)
    bad == 0 || _handback_error("explicit stage $key, row $bad: nonfinite RHS after emission")
    return nothing
end

function _handback_stage_mu!(w, pg, backend, key)
    N = pg.meta.N
    status = pg.shared.int_buffer
    foreach_particle(_handback_mu_body!, backend, N,
        (w.mu, w.resid, w.r2, w.zz, w.out, w.role, pg.core.volumes, pg.neighbor.indices, pg.neighbor.ranges, w.cap, status))
    bad = maximum(view(parent(status), 1:N); init = 0)
    if bad != 0
        row = bad ÷ 4
        if bad % 4 == 3
            # The factor pass stored the rejected factor.
            μ = only(only(Array(view(parent(w.mu), row:row))))
            bound = μ < -1 ? "below the lower bound -1 (the wall would emit less than nothing)" :
                             "above the upper bound cap = $(w.cap) (the cap keyword of wall_faces)"
            _handback_error("explicit stage $key, row $row: emission factor would clip: μ = $μ is outside the allowed interval " *
                            "[-1, $(w.cap)], $bound. A steep jump next to the walls, e.g. at the corner of an open " *
                            "face, can violate either bound: start from a smooth state")
        end
        reason = ("nonfinite mass ledger or singular divergence fit", "residual has no receiving capacity")[bad % 4]
        _handback_error("explicit stage $key, row $row: $reason")
    end
    return nothing
end

@inline function _handback_mu_body!(p, mu, resid, r2, zz, out, role, V, indices, ranges, cap, status)
    @inbounds begin
        status[p] = 0
        r = role[p]
        iszero(r) && return nothing
        R = only(r == 0x03 ? resid[p] : r2[p])
        Z = only(zz[p])
        status[p] = 4p + 1
        all(isfinite, (R, Z)) || return nothing
        # Budget tolerance in unit-density, unit-rate units, scaled by the row's MLS volume.
        if iszero(Z) && abs(R) > 64eps(typeof(cap)) * V[p]
            status[p] = 4p + 2
            return nothing
        end
        if r == 0x02
            isfinite(only(out[p])) || return nothing
            μ = zero(cap)
            if V[p] > zero(cap) && only(out[p]) > zero(cap)
                μ = _safe_ratio(R, Z)
                for k in ranges[p]
                    q = indices[k]
                    role[q] == 0x02 && (μ += _safe_ratio(only(r2[q]), only(zz[q])))
                end
            end
            isfinite(μ) || return nothing
            mu[p] = SVector(μ)                   # (also the rejected factor, for the message)
            if !(-one(cap) <= μ <= cap)
                status[p] = 4p + 3
                return nothing
            end
        end
        status[p] = 0
    end
    return nothing
end
