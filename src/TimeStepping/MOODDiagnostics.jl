export MOODDiagnostics, mood_diagnostics, mood_diagnostic_fields, mood_component_rejections, mood_component_field,
       mood_reasons, mood_reason_names, reset_mood_diagnostics!

# =========================================================================
# MOOD DIAGNOSTICS
#
# What MOOD did and why, recorded while it runs: off unless the `MOOD` object asks for it (`MOOD(strategy, criterion;
# diagnostics = true)`). Without it the stepper holds `nothing` in the place of the container, the kernels get `nothing`
# in the place of the record, and every recording call is a method on `Nothing` that does nothing: the compiled passes
# are those of a stepper without diagnostics.
#
# The flag pass runs per particle (standard pipeline) or per (particle, block) pair (block pipeline, in parallel), so
# what it records is stored per (particle, block), block-major like the state, and reduced over the blocks of a
# particle when it is read. The drop pass and the pass at the end of a step run per particle.
# =========================================================================

# --- why a candidate was rejected: the bits of the `reasons` mask --------------------------------
const MOOD_INADMISSIBLE       = 0x0001
const MOOD_INADMISSIBLE_CROSS = 0x0002
const MOOD_DMP                = 0x0004
const MOOD_NO_TOLERANCE       = 0x0008
const MOOD_NEAR_JUMP          = 0x0010
const MOOD_ROUGH              = 0x0020
const MOOD_SMOOTH             = 0x0040
const MOOD_EXTREMUM_SIGN      = 0x0080
const MOOD_EXTREMUM_RATIO     = 0x0100
const MOOD_EXTREMUM_OFF       = 0x0200
const MOOD_TRANSPORT          = 0x0400
const MOOD_RELAXATION         = 0x0800
const MOOD_UNSPECIFIED        = 0x1000
const MOOD_ENTROPY            = 0x2000
const MOOD_AT_BOUNDARY        = 0x4000

"""
    mood_reasons() -> NamedTuple

The bits of the `reasons` mask of the MOOD diagnostics ([`MOODDiagnostics`](@ref)), by name. A rejected candidate
sets every bit that applies to one of its rejected components; the masks of a particle are OR-ed over the checks
since the last reset (and over its blocks).

| name | bit | set when |
|:--|:--|:--|
| `inadmissible` | `0x0001` | the candidate is not admissible (`is_admissible`; in the block pipeline: the state of the block) |
| `inadmissible_cross` | `0x0002` | block pipeline: the particle is not admissible across its blocks (`block_admissible`, e.g. the moments) |
| `dmp` | `0x0004` | a component left the range of the reference state over the stencil by more than the criterion accepts |
| `no_tolerance` | `0x0008` | the criterion had no tolerance to apply to that component: `MOODu1`, `MOODu2`; `MOODu3` without a non-advective rate (no equation or step, no gradient cache, a rate of zero: scalar laws, kinetic transport, the block pipeline) away from a jump; `MOODk` where the component is rough |
| `near_jump` | `0x0010` | `MOODu3`: the stencil is next to a jump of some component (no tolerance) |
| `rough` | `0x0020` | the component is rough: `MOODu3` (the tolerance is capped), `MOODk` (no tolerance, or `relative_wall` next to a boundary) |
| `smooth` | `0x0040` | the component is smooth and the violation is beyond its tolerance (`MOODu3`: the rate alone; `MOODk`: the share of the range, the implicit part, the flat level) |
| `extremum_sign` | `0x0080` | the smooth-extremum test failed because the second differences (`MOODu3`, `MOODk`) or curvatures (`MOODu2`) change sign over the stencil |
| `extremum_ratio` | `0x0100` | it failed because their magnitudes are not comparable among the nearest neighbours (one sign) |
| `extremum_off` | `0x0200` | no smooth-extremum test: `MOODu1`; `MOODu2` below order 3 or without cached coefficients; `ratio < 0` |
| `transport` | `0x0400` | a rejected component of the candidate violates without the candidate's implicit terms as well (see `transport` of the fields) |
| `relaxation` | `0x0800` | a rejected component does not: the implicit part of the candidate made its violation |
| `unspecified` | `0x1000` | flagged by a criterion that reports no details (`OnlyMOOD`, a criterion of another package) |
| `entropy` | `0x2000` | the specific entropy of the candidate is below that of its stencil (`MOODsmin`) or changed by more than the criterion accepts (`MOODsprod`); no component is recorded |
| `at_boundary` | `0x4000` | `MOODk`: the stencil of the particle holds a boundary particle and the component was judged with the tolerance of a wall (`relative_wall`) |
"""
mood_reasons() = (inadmissible = MOOD_INADMISSIBLE, inadmissible_cross = MOOD_INADMISSIBLE_CROSS, dmp = MOOD_DMP,
                  no_tolerance = MOOD_NO_TOLERANCE, near_jump = MOOD_NEAR_JUMP, rough = MOOD_ROUGH, smooth = MOOD_SMOOTH,
                  extremum_sign = MOOD_EXTREMUM_SIGN, extremum_ratio = MOOD_EXTREMUM_RATIO, extremum_off = MOOD_EXTREMUM_OFF,
                  transport = MOOD_TRANSPORT, relaxation = MOOD_RELAXATION, unspecified = MOOD_UNSPECIFIED,
                  entropy = MOOD_ENTROPY, at_boundary = MOOD_AT_BOUNDARY)

"""
    mood_reason_names(mask::Integer) -> Vector{Symbol}

The names of the bits set in a `reasons` mask (see [`mood_reasons`](@ref)).
"""
mood_reason_names(mask::Integer) = Symbol[name for (name, bit) in pairs(mood_reasons()) if (mask & bit) != 0]

# --- the event of one check: what the criterion reports about the candidate of one particle (block) ---------------
# A bits value built up by the criterion while it goes through the components (`_note`), only in diagnostic mode: the
# criteria take `nothing` in its place otherwise and leave at the first rejected component, as before.
struct MOODEvent{M, T}
    reasons::UInt16
    component::Int32                 # the rejected component with the largest violation relative to its range (0: none)
    violation::T                     # of that component: max(U* − max, min − U*)
    lo::T                            # the extrema of the reference state over the stencil
    hi::T
    scale::T
    tolerance::T
    threshold::T                     # what a violation has to exceed to count at all (δ, round-off)
    rejected::NTuple{M, Bool}
    los::NTuple{M, T}                # the bounds of every rejected component (zero for the others)
    his::NTuple{M, T}
    thresholds::NTuple{M, T}
end
@inline _new_event(::Nothing, ::State) = nothing
@inline _new_event(rec, ::State{M, T}) where {M, T} =
    MOODEvent{M, T}(0x0000, Int32(0), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), ntuple(@inline(_ -> false), Val(M)),
                    ntuple(@inline(_ -> zero(T)), Val(M)), ntuple(@inline(_ -> zero(T)), Val(M)), ntuple(@inline(_ -> zero(T)), Val(M)))

# Component `m` is rejected for the reasons `bits`. The worst one is kept: the largest v / (hi − lo), compared without
# the division (a range of zero is the largest).
@inline _note(::Nothing, m, bits, v, lo, hi, scale, tol, thr) = nothing
@inline function _note(ev::MOODEvent{M, T}, m::Int, bits::UInt16, v::T, lo::T, hi::T, scale::T, tol::T, thr::T) where {M, T}
    old, olo, ohi, othr = ev.rejected, ev.los, ev.his, ev.thresholds
    rejected = ntuple(@inline(j -> (j == m) | old[j]), Val(M))
    los = ntuple(@inline(j -> j == m ? lo : olo[j]), Val(M))
    his = ntuple(@inline(j -> j == m ? hi : ohi[j]), Val(M))
    thresholds = ntuple(@inline(j -> j == m ? thr : othr[j]), Val(M))
    if ev.component == 0 || v * (ev.hi - ev.lo) > ev.violation * (hi - lo)
        return MOODEvent{M, T}(ev.reasons | bits, Int32(m), v, lo, hi, scale, tol, thr, rejected, los, his, thresholds)
    end
    return MOODEvent{M, T}(ev.reasons | bits, ev.component, ev.violation, ev.lo, ev.hi, ev.scale, ev.tolerance,
                          ev.threshold, rejected, los, his, thresholds)
end
# A reason that belongs to no component
@inline _note_reason(::Nothing, bits) = nothing
@inline _note_reason(ev::MOODEvent{M, T}, bits::UInt16) where {M, T} =
    MOODEvent{M, T}(ev.reasons | bits, ev.component, ev.violation, ev.lo, ev.hi, ev.scale, ev.tolerance,
                    ev.threshold, ev.rejected, ev.los, ev.his, ev.thresholds)

"""
    MOODDiagnostics{T}

What MOOD did and why, accumulated since the last reset ([`reset_mood_diagnostics!`](@ref)). A stepper holds one if
its `MOOD` object was built with `diagnostics = true` (`MOOD(strategy, criterion; diagnostics = true)`, the key
`:diagnostics` of the `MOOD` namespace), [`mood_diagnostics`](@ref)`(ts)` returns it (`nothing` otherwise: the passes
of a stepper without diagnostics are compiled without any of it). It works on every backend and in both pipelines;
`BlockDevices` (a state split over devices) refuses it.

Recorded by the flag pass, per particle and block, for every rejected candidate:

- the number of rejections and the reasons ([`mood_reasons`](@ref));
- of the worst rejection (the largest violation relative to the range of the component over the stencil): the
  component, the violation `v = max(U* − max, min − U*)`, the range `max − min`, the scale of the component and the
  tolerance the criterion applied, and `transport`: the violation of the candidate without its implicit terms,
  `U* − Δt Σ_j a_ij K_I,j` (for the final combination `Σ_j b_j K_I,j`; `NaN` where the candidate has none). It tells a
  violation that the transport made from one that the implicit source made, e.g. the relaxation of a kinetic model.
  With several implicit sources in the standard stepper `K_I` is evaluated at the stage state, so the split is
  approximate;
- the number of rejections per component.

Recorded by the drop pass, per particle: the order decrements (`drops`; with a forcing strategy such as `StrictEPD0`
also the orders a particle loses to a dropped neighbour, so `drops` can exceed the particle's own rejections) and the
rejections at order 1, where there is nothing left to drop and the candidate is accepted (`floor_rejections`).

Recorded at the end of every step, per particle, from the orders the step ends with: whether the particle is below
the order of the scheme (`dropped_steps`), whether any of its edges ran below it (`lowered_steps`) and the share of
its edges that did (`lowered_edges`, summed over the steps). The order of an edge is what the strategy makes of the
orders of its particles: the smaller one, or with `EPD2` the minimum over both neighbourhoods, so that a drop lowers
edges two hops away that the particle orders do not show.

`steps` and `checks` count the steps and the flag passes since the reset. The accumulators are per particle index: a
change of the particle count resets them, and a run that reorders or adapts its particles should reset them after
every change. Read with [`mood_diagnostic_fields`](@ref), [`mood_component_rejections`](@ref) and
[`mood_component_field`](@ref).
"""
struct MOODDiagnostics{T, GI <: Growable{Int32}, GR <: Growable{UInt16}, GT <: Growable{T}}
    # per (particle, block), block-major
    rejections::GI
    reasons::GR
    component::GI
    violation::GT
    range::GT
    scale::GT
    tolerance::GT
    transport::GT
    components::GI                   # per (particle, block, component): entry ((b − 1) N + p − 1) W + m
    # per particle
    drops::GI
    floor_rejections::GI
    dropped_steps::GI
    lowered_steps::GI
    lowered_edges::GT
    W::Int                           # components per block (the components of the state in the standard pipeline)
    N::Base.RefValue{Int}
    nb::Base.RefValue{Int}
    block_offset::Base.RefValue{Int} # global index of the first block minus one
    steps::Base.RefValue{Int}
    checks::Base.RefValue{Int}
end
function MOODDiagnostics{T}(::Type{AT}, W::Int) where {T, AT <: AbstractArray}
    gi = () -> Growable{Int32}(AT)
    gt = () -> Growable{T}(AT)
    return MOODDiagnostics{T, typeof(gi()), typeof(Growable{UInt16}(AT)), typeof(gt())}(
        gi(), Growable{UInt16}(AT), gi(), gt(), gt(), gt(), gt(), gt(), gi(), gi(), gi(), gi(), gi(), gt(), W,
        Ref(0), Ref(0), Ref(0), Ref(0), Ref(0))
end
_records_mood_diagnostics(mood::MOOD) = mood.diagnostics && !(mood.criterion isa NoMOOD)

# The container of a stepper for the states of `eq` (nothing unless an active MOOD object asks for diagnostics)
_new_diagnostics(mood::MOOD, ::Type{T}, W::Int, ::Type{AT}) where {T, AT} =
    _records_mood_diagnostics(mood) ? MOODDiagnostics{T}(AT, W) : nothing

_block_buffers(d::MOODDiagnostics) = (d.rejections, d.reasons, d.component, d.violation, d.range, d.scale, d.tolerance, d.transport)
_particle_buffers(d::MOODDiagnostics) = (d.drops, d.floor_rejections, d.dropped_steps, d.lowered_steps, d.lowered_edges)

update_size!(::Nothing, N::Int, nb::Int) = nothing
function update_size!(d::MOODDiagnostics, N::Int, nb::Int)
    (N == d.N[] && nb == d.nb[]) && return nothing
    foreach(g -> ensure_capacity!(g, N * nb), _block_buffers(d))
    ensure_capacity!(d.components, N * nb * d.W)
    foreach(g -> ensure_capacity!(g, N), _particle_buffers(d))
    d.N[]  = N
    d.nb[] = nb
    reset_mood_diagnostics!(d)                      # (the entries belong to particle indices: another count, another cloud)
    return nothing
end

"""
    reset_mood_diagnostics!(d::MOODDiagnostics)
    reset_mood_diagnostics!(ts)

Clears the accumulators of the MOOD diagnostics (of the stepper `ts`; nothing to do for one without diagnostics):
what is read afterwards covers the steps since this call.
"""
reset_mood_diagnostics!(::Nothing) = nothing
function reset_mood_diagnostics!(d::MOODDiagnostics{T}) where {T}
    for g in (d.rejections, d.component, d.components, d.drops, d.floor_rejections, d.dropped_steps, d.lowered_steps)
        fill!(parent(g), zero(Int32))
    end
    fill!(parent(d.reasons), 0x0000)
    for g in (d.violation, d.range, d.scale, d.tolerance, d.lowered_edges)
        fill!(parent(g), zero(T))
    end
    fill!(parent(d.transport), T(NaN))
    d.steps[]  = 0
    d.checks[] = 0
    return nothing
end

# --- the record: what the flag kernel writes into ----------------------------------------------------------------
# The arrays of the container (of one block, in the block pipeline: `_block_arg` below), and the implicit terms of the
# candidate: the implicit sources of the stages with their coefficients (`nothing`: the candidate has none)
struct MOODRecord{AI, AR, AT, K, C}
    rejections::AI
    reasons::AR
    component::AI
    violation::AT
    range::AT
    scale::AT
    tolerance::AT
    transport::AT
    components::AI
    implicit::K
    coefficient::C
    N::Int
    W::Int
end
Adapt.adapt_structure(to, r::MOODRecord) = MOODRecord(
    adapt(to, r.rejections), adapt(to, r.reasons), adapt(to, r.component), adapt(to, r.violation), adapt(to, r.range),
    adapt(to, r.scale), adapt(to, r.tolerance), adapt(to, r.transport), adapt(to, r.components), adapt(to, r.implicit),
    r.coefficient, r.N, r.W)

# `parts`: `nothing` or `(K_j, c_j)` with the block-major arrays of the implicit sources of the stages and their
# coefficients in the candidate (`_mood_implicit_parts`)
_mood_record(::Nothing, parts) = nothing
function _mood_record(d::MOODDiagnostics{T}, parts) where {T}
    K, c = parts === nothing ? (nothing, nothing) : (map(parent, parts[1]), parts[2])
    return MOODRecord(parent(d.rejections), parent(d.reasons), parent(d.component), parent(d.violation), parent(d.range),
                      parent(d.scale), parent(d.tolerance), parent(d.transport), parent(d.components), K, c, d.N[], d.W)
end
# Block `b` of a launch over (particle, block) pairs sees its part of every array
@inline _block_part(a, b, n) = @inbounds view(a, ((b - 1) * n + 1):(b * n))
@inline _block_part(::Nothing, b, n) = nothing
@inline _block_part(a::Tuple, b, n) = map(x -> _block_part(x, b, n), a)
@inline _block_arg(r::MOODRecord, b, c, N, off) = MOODRecord(
    _block_part(r.rejections, b, N), _block_part(r.reasons, b, N), _block_part(r.component, b, N), _block_part(r.violation, b, N),
    _block_part(r.range, b, N), _block_part(r.scale, b, N), _block_part(r.tolerance, b, N), _block_part(r.transport, b, N),
    _block_part(r.components, b, N * r.W), _block_part(r.implicit, b, N), r.coefficient, r.N, r.W)

# Evaluate the transport-only state in the variables used to obtain the event's stencil bounds.
@inline _diagnostic_variables(::MOODCriterion, eq, U) = U
@inline _diagnostic_available(::MOODCriterion, eq, U) = true
@inline function _transport_violation(U::State{M, T}, m, lo, hi) where {M, T}
    x = @inbounds U[m]
    return max(x - hi, lo - x, zero(T))
end

# Kernel side of the record: the event of the check of particle `p` (of the block the record was cut for)
@inline _record!(::Nothing, p, ev, cand, criterion, eq) = nothing
@inline function _record!(rec::MOODRecord, p::Int, ev::MOODEvent{M, T}, cand::State{M, T}, criterion, eq) where {M, T}
    ev.reasons == 0x0000 && return nothing
    bits = ev.reasons
    @inbounds begin
        rec.rejections[p] += Int32(1)
        if ev.component != 0
            m  = Int(ev.component)
            tr = T(NaN)
            # (the two bits for every rejected component, so that the mask of a particle does not depend on how its
            # state is cut into blocks: the worst component of a block is not the worst of the whole state)
            # (no transport value where the transport-only state has no checked variables: primitive NAD of an
            # inadmissible one, whose conversion would throw; `NaN` and no transport or relaxation bit, as without implicit terms)
            U = rec.implicit === nothing ? cand : cand - _implicit_sum(zero(cand), p, rec.implicit, rec.coefficient)
            if rec.implicit !== nothing && _diagnostic_available(criterion, eq, U)
                transport = _diagnostic_variables(criterion, eq, U)
                tr = _transport_violation(transport, m, ev.lo, ev.hi)
                for j in 1:M
                    ev.rejected[j] || continue
                    tj = _transport_violation(transport, j, ev.los[j], ev.his[j])
                    isnan(tj) && continue
                    bits |= tj > ev.thresholds[j] ? MOOD_TRANSPORT : MOOD_RELAXATION
                end
            end
            rng = ev.hi - ev.lo
            # the worst rejection since the reset: the largest violation relative to the range (as in `_note`)
            if rec.component[p] == 0 || ev.violation * rec.range[p] > rec.violation[p] * rng
                rec.component[p] = ev.component
                rec.violation[p] = ev.violation
                rec.range[p]     = rng
                rec.scale[p]     = ev.scale
                rec.tolerance[p] = ev.tolerance
                rec.transport[p] = tr
            end
            base = (p - 1) * M
            for j in 1:M
                ev.rejected[j] && (rec.components[base + j] += Int32(1))
            end
        end
        rec.reasons[p] |= bits
    end
    return nothing
end

# The cross-block admissibility of the block pipeline (a per-particle pass after the launches over the blocks): noted in
# the mask of the particle's first block
@inline _note_cross!(::Nothing, p) = nothing
@inline _note_cross!(reasons, p) = (@inbounds reasons[p] |= MOOD_INADMISSIBLE_CROSS; nothing)
_cross_record(::Nothing) = nothing
_cross_record(d::MOODDiagnostics) = parent(d.reasons)

_count_check!(::Nothing) = nothing
_count_check!(d::MOODDiagnostics) = (d.checks[] += 1; nothing)

# The counters of the drop pass (per particle): `which` 1 an order decrement, 2 a rejection at order 1
_drop_counters(::Nothing) = nothing
_drop_counters(d::MOODDiagnostics) = (parent(d.drops), parent(d.floor_rejections))
@inline _count_drop!(::Nothing, which, p) = nothing
@inline _count_drop!(c::Tuple, which, p) = (@inbounds c[which][p] += Int32(1); nothing)
# (`n` at once: the orders a forced particle lost, see `_mood_force!`)
@inline _count_drop!(::Nothing, which, p, n) = nothing
@inline _count_drop!(c::Tuple, which, p, n) = (@inbounds c[which][p] += n % Int32; nothing)

# --- the end of a step: which particles and which edges ran below the order of the scheme ------------------------
# The level of a particle is what its edges take the minimum of: its order, or with EPD2 the lowest order of its
# neighbourhood (`_get_interface_orders`)
@inline _edge_level(::MOODStrategy, pg, i) = @inbounds pg.core.particle_orders[i]
@inline function _edge_level_body!(i, level, strategy, pg)
    @inbounds level[i] = _edge_level(strategy, pg, i)
    return nothing
end
@inline function _edge_count_body!(p, dropped, lowered, share, level, orders, is_boundary, nb_slices, nb_indices, max_order)
    @inbounds begin
        is_boundary[p] && return nothing
        orders[p] < max_order && (dropped[p] += Int32(1))
        lp  = level[p]
        n   = 0
        low = 0
        for k in nb_slices[p]
            n   += 1
            low += min(lp, level[nb_indices[k]]) < max_order
        end
        if low > 0
            lowered[p] += Int32(1)
            share[p]   += convert(eltype(share), low) / n
        end
    end
    return nothing
end
_step_diagnostics!(::Nothing, mood, work, pg, max_order::Int) = nothing
function _step_diagnostics!(d::MOODDiagnostics, mood, work, pg, max_order::Int)
    N = pg.meta.N
    level = parent(work.snapshot)                  # (the forcing snapshot of the drop pass: free between the checks)
    foreach_particle(_edge_level_body!, get_backend(), N, (level, mood.strategy, pg))
    foreach_particle(_edge_count_body!, get_backend(), N,
        (parent(d.dropped_steps), parent(d.lowered_steps), parent(d.lowered_edges), level, pg.core.particle_orders,
         pg.core.is_boundary, pg.neighbor.ranges, pg.neighbor.indices, max_order))
    d.steps[] += 1
    return nothing
end

# --- reading ------------------------------------------------------------------------------------------------------
# The first `n` entries of a buffer on the host (a copy; of a device array too)
_host_copy(a::AbstractArray, n::Int) = Array(view(a, 1:n))
"""
    mood_diagnostic_fields(d::MOODDiagnostics) -> NamedTuple

The diagnostics per particle, as host vectors of length `N` (copied from the storage of the stepper), reduced over the
blocks of a particle in the block pipeline:

- `rejections`: rejected candidates since the reset (summed over the blocks), `reasons`: the OR of their masks
  ([`mood_reasons`](@ref));
- `component`, `violation`, `range`, `scale`, `tolerance`, `transport`: the worst rejection (see
  [`MOODDiagnostics`](@ref)); `component` counts through the blocks (component `m` of block `b` is `(b − 1) W + m`),
  0 without a rejection; `relative_violation` is `violation / range` (`Inf` for a range of zero, 0 without a rejection);
- `drops`, `floor_rejections`, `dropped_steps`, `lowered_steps`, `lowered_edges`: the per-particle counters.
"""
function mood_diagnostic_fields(d::MOODDiagnostics{T}) where {T}
    N, nb, W, off = d.N[], d.nb[], d.W, d.block_offset[]
    rej, rea, cmp = _host_copy(parent(d.rejections), N * nb), _host_copy(parent(d.reasons), N * nb), _host_copy(parent(d.component), N * nb)
    vio, rng, scl = _host_copy(parent(d.violation), N * nb), _host_copy(parent(d.range), N * nb), _host_copy(parent(d.scale), N * nb)
    tol, tra      = _host_copy(parent(d.tolerance), N * nb), _host_copy(parent(d.transport), N * nb)
    rejections = zeros(Int, N); reasons = zeros(UInt16, N); component = zeros(Int, N)
    violation = zeros(T, N); ranges = zeros(T, N); scale = zeros(T, N); tolerance = zeros(T, N); transport = fill(T(NaN), N)
    for b in 1:nb, p in 1:N
        i = (b - 1) * N + p
        rejections[p] += rej[i]
        reasons[p]    |= rea[i]
        cmp[i] == 0 && continue
        if component[p] == 0 || vio[i] * ranges[p] > violation[p] * rng[i]
            component[p] = (b + off - 1) * W + cmp[i]
            violation[p], ranges[p], scale[p], tolerance[p], transport[p] = vio[i], rng[i], scl[i], tol[i], tra[i]
        end
    end
    relative = T[component[p] == 0 ? zero(T) : (ranges[p] > 0 ? violation[p] / ranges[p] : T(Inf)) for p in 1:N]
    host(g) = _host_copy(parent(g), N)
    return (; rejections, reasons, component, violation, range = ranges, scale, tolerance, transport, relative_violation = relative,
            drops = Int.(host(d.drops)), floor_rejections = Int.(host(d.floor_rejections)),
            dropped_steps = Int.(host(d.dropped_steps)), lowered_steps = Int.(host(d.lowered_steps)),
            lowered_edges = host(d.lowered_edges))
end

"""
    mood_component_rejections(d::MOODDiagnostics) -> Vector{Int}

The rejections per component since the reset, summed over the particles: entry `(b − 1) W + m` for component `m` of
the stepper's block `b` (the components of the state in the standard pipeline).
"""
function mood_component_rejections(d::MOODDiagnostics)
    N, nb, W = d.N[], d.nb[], d.W
    c = _host_copy(parent(d.components), N * nb * W)
    out = zeros(Int, nb * W)
    for b in 1:nb, p in 1:N, m in 1:W
        out[(b - 1) * W + m] += c[((b - 1) * N + p - 1) * W + m]
    end
    return out
end

"""
    mood_component_field(d::MOODDiagnostics, c::Integer) -> Vector{Int}

The rejections of component `c` (counted through the stepper's blocks as in [`mood_component_rejections`](@ref)) per
particle since the reset.
"""
function mood_component_field(d::MOODDiagnostics, c::Integer)
    N, nb, W = d.N[], d.nb[], d.W
    1 <= c <= nb * W || throw(ArgumentError("mood_component_field: component $c of $(nb * W)"))
    b, m = divrem(c - 1, W) .+ 1
    a = _host_copy(parent(d.components), N * nb * W)
    return Int[a[((b - 1) * N + p - 1) * W + m] for p in 1:N]
end
