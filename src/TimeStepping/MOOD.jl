export MOODu1, MOODu2, MOODu3, MOODk, OnlyMOOD, MOODPAD, EPD0, EPD1, EPD2, StrictEPD0, Halo

# =========================================================================
# STRATEGIES
# =========================================================================
"""
    Halo{Force_N} <: MOODStrategy

`Force_N` is the number of hops to which neighbours of a dropped particle are forced down to its
order. There is no recalculation depth: the stepper derives the recompute set from
`order_reach(interp, strategy)` (see below).

Strategies differ in how the interface degrees of an edge `(i, j)` are resolved
(`_get_interface_orders`):
- `EPD0`      : `(o_i, o_j)` — mismatched reconstruction allowed, no forcing
- `EPD1`      : `(min, min)` over the edge
- `EPD2`      : `(min, min)` over `N(i) ∪ N(j)`
- `StrictEPD0`: `(o_i, o_j)` + 1-hop forcing
"""
abstract type Halo{Force_N} <: MOODStrategy end
"Edge degrees `(k_i, k_j)`: each side of an edge reconstructs at its own order. No forcing."
struct EPD0       <: Halo{0} end
"Edge degrees `min(k_i, k_j)` on both sides. No forcing."
struct EPD1       <: Halo{0} end
"Edge degrees: minimum order over `N(i) ∪ N(j) ∪ {i, j}` on both sides. No forcing."
struct EPD2       <: Halo{0} end
"Edge degrees `(k_i, k_j)`; when a particle drops, its neighbours are lowered to its order (one hop, no cascade)."
struct StrictEPD0 <: Halo{1} end

# --- Forcing (pull formulation) ---
# Each particle computes the order its triggered neighbours force on it from the post-decrement
# `snapshot`, so a forced particle never cascades further, no two particles write the same entry
# (no atomics) and the result does not depend on the order of the loop. This relies on the neighbour
# relation being symmetric, which the search guarantees (one radius for all particles, wrapped distances).

"""
    forces_neighbours(strategy) -> Bool

`true` if the strategy lowers the orders of neighbours of a dropped particle (the forcing pass is
skipped otherwise). `NoStrategy` and `Halo{0}` do not force.
"""
@inline forces_neighbours(::MOODStrategy) = false
@inline forces_neighbours(::Halo{1}) = true

"""
    forced_order(strategy, j, pg, triggered, snapshot) -> Int

The order particle `j` ends up with after forcing, given the particles that dropped in this pass
(`triggered`) and the `snapshot` of all orders taken after the decrement. Called for interior
particles only. Defaults to `snapshot[j]` (no forcing).
"""
@inline forced_order(::MOODStrategy, j, pg, triggered, snapshot) = @inbounds snapshot[j]

@inline function forced_order(::Halo{1}, j, pg, triggered, snapshot)
    nb_slices  = pg.neighbor.ranges
    nb_indices = pg.neighbor.indices
    o = @inbounds snapshot[j]
    @inbounds for k in nb_slices[j]
        p = nb_indices[k]
        triggered[p] && (o = min(o, snapshot[p]))
    end
    return o
end

# --- Interface degree resolution (used by MUSCL) ---
@inline function _nb_min_order(pg, idx)
    orders = pg.core.particle_orders
    nb_idx = pg.neighbor.indices
    o = @inbounds orders[idx]
    @inbounds for k in pg.neighbor.ranges[idx]
        o = min(o, orders[nb_idx[k]])
    end
    return o
end

# (`@inbounds` inside: an `@inbounds` of the caller does not reach an inlined callee, and the flux kernel of a 2-D block
# carried 17 bounds checks from these lookups)
@inline _get_interface_orders(::MOODStrategy, pg, i, j) =
    @inbounds (pg.core.particle_orders[i], pg.core.particle_orders[j])          # EPD0, StrictEPD0, NoStrategy

@inline function _get_interface_orders(::EPD1, pg, i, j)
    o = @inbounds min(pg.core.particle_orders[i], pg.core.particle_orders[j])
    return (o, o)
end

@inline function _get_interface_orders(::EPD2, pg, i, j)
    o = min(_nb_min_order(pg, i), _nb_min_order(pg, j))
    return (o, o)
end

# The interface orders of the pairs of one particle in a flux loop: what the strategy needs of the particle itself, once
# per particle (`_interface_side`), then the orders of each pair from it (`_pair_orders`; the same values as
# `_get_interface_orders`). EPD2 took the neighbourhood minimum of both particles at every pair: two passes over a
# neighbour list per pair, of which the particle's own was the same for all its pairs.
@inline _interface_side(::MOODStrategy, pg, i) = nothing
@inline _interface_side(::EPD2, pg, i) = _nb_min_order(pg, i)
@inline _pair_orders(s::MOODStrategy, pg, side_i, i, j) = _get_interface_orders(s, pg, i, j)
@inline _pair_orders(::EPD2, pg, side_i::Int, i, j) = (o = min(side_i, _nb_min_order(pg, j)); (o, o))

# EPD2 in a flux pass: the neighbourhood minimum of every particle's order from a table made once per pass (after the
# pre-pass, which may lower orders of starved stencils), so that a pair reads two entries instead of walking both neighbour
# lists (a quarter of the cost of a 2-D BGK flux pass and more in 3-D, 80 neighbours). The same orders. `_flux_strategy`
# makes the table (`work.levels`) and gives the strategy the flux kernels get. Only for the built-in MUSCL, whose flux
# loop takes any strategy (the stepper sizes `work.levels` for it alone): every other scheme, one defined outside the
# package included, gets `EPD2` itself, as its call `interp(eq, i, …, strategy)` was made before the table.
struct _EPD2Levels{V <: AbstractVector{Int}} <: MOODStrategy
    levels::V
end
Adapt.adapt_structure(to, s::_EPD2Levels) = _EPD2Levels(adapt(to, s.levels))
@inline function _get_interface_orders(s::_EPD2Levels, pg, i, j)
    o = @inbounds min(s.levels[i], s.levels[j])
    return (o, o)
end
@inline _interface_side(s::_EPD2Levels, pg, i) = @inbounds s.levels[i]
@inline _pair_orders(s::_EPD2Levels, pg, side_i::Int, i, j) = (o = min(side_i, (@inbounds s.levels[j])); (o, o))
_flux_strategy(s::MOODStrategy, work, pg) = s
_flux_strategy(s::EPD2, work, pg) = _epd2_levels(s, work.levels, pg)
_epd2_levels(s::EPD2, ::Nothing, pg) = s
function _epd2_levels(::EPD2, levels::Growable{Int}, pg)
    N = pg.meta.N
    ensure_capacity!(levels, N)
    foreach_particle(_levels_body!, get_backend(), N, (levels, pg))
    return _EPD2Levels(parent(levels))
end
@inline function _levels_body!(i, levels, pg)
    @inbounds levels[i] = _nb_min_order(pg, i)
    return nothing
end

# (the level of a particle for the diagnostics of the lowered edges, see MOODDiagnostics.jl)
@inline _edge_level(::EPD2, pg, i) = _nb_min_order(pg, i)

# Locality (`order_reach`), CFL degree (`divergence_degree`) and cached-gradient access
# (`cached_gradients`) have generic defaults in API.jl; the scheme-specific
# overrides live next to the scheme (MUSCL block at the end of MUSCL.jl), so this file loads first.

# =========================================================================
# CRITERIA
# =========================================================================
"""
    MOODu1{T} <: MOODCriterion

Discrete Maximum Principle: flags a particle whose candidate leaves the extrema of its
neighbourhood (padded by `d`). A component whose neighbourhood range is below `d³` is never flagged: a guard for
exactly constant states (it carries state units cubed, so it is only a numerical cut-off; with `d ∝ Δx^D` it lies far
below any resolved variation).
"""
struct MOODu1{T} <: MOODCriterion
    d::T
end

"""
    MOODu2(d; plateau = 1e-3, ratio = 1/2) <: MOODCriterion

`MOODu1` plus a smooth-extremum override (Diot, Loubère, Clain) for the components that violate the DMP:
- **plateau**: a component that varies across the stencil by less than `plateau` times its global range
  (`max − min` over the cloud at the previous stage) is accepted. Such a component carries no structure the DMP
  could protect at the scale of the stencil; what violates it there is the truncation error of the update
  (e.g. the density in the tail of a vortex, driven by the momentum flux). Needs no curvature, so it also holds
  below order 3. `0` disables it. The default `1e-3` keeps a smooth vortex at full order from about 20 particles
  per core radius on, and bounds discontinuities to about `1e-3` of the jump.
- **smooth extremum** (curvature coefficients cached by MUSCL, consistency order ≥ 3): in every direction the
  curvature has one sign over the stencil (`(c_min h²)(c_max h²) > −d²`) and comparable magnitudes among the
  nearest neighbours, within `1.5h` (`|c|_min ≥ ratio |c|_max`, Diot's test; `ratio = 0` disables it), or it is
  negligible (`|c|_max h² < d`). The magnitudes are compared over the nearest neighbours only because over a
  whole meshfree stencil (radius `2.5h` and more) the curvature of a smooth solution changes by more than a factor
  2 wherever it decays on a few spacings; the test is still needed: next to a jump the curvature collapses from
  large to zero between neighbours, which the sign test does not see. Curvatures are compared as the
  variation `c h²` they cause over one particle spacing `h`, so `d` keeps the units of the state.
Falls back to `MOODu1` for interpolators without gradients.
"""
struct MOODu2{T} <: MOODCriterion
    d::T
    plateau::T
    ratio::T
end
MOODu2(d::T; plateau::Real = T(1e-3), ratio::Real = T(0.5)) where {T <: Real} = MOODu2{T}(d, T(plateau), T(ratio))

"Criterion that flags every particle (testing: one step drives all orders to 1)."
struct OnlyMOOD <: MOODCriterion end

"""
    MOODPAD() <: MOODCriterion

Physical admissibility only. The criterion never flags a candidate, so MOOD acts through the admissibility
check alone (`is_admissible`, the PAD): a candidate outside the admissible set drops its order and is
recomputed, everything else is left to the scheme's own stabilisation. For schemes whose limiting is a
priori (a slope limiter such as `VenkatakrishnanLimiter`, which is not positivity preserving) this adds the
positivity safeguard without the discrete maximum principle's cost or its dissipation at smooth extrema.
"""
struct MOODPAD <: MOODCriterion end

MOOD(criterion::MOODCriterion) = MOOD(EPD1(), criterion)

@inline function findLocalExtrema(rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int}, neighbor_fs::AbstractVector{State{M, T}}) where {M, T}
    minU = rho_i; maxU = rho_i
    @inbounds for k in nb_slice
        rho_j = neighbor_fs[k]
        minU = math_min.(minU, rho_j)
        maxU = math_max.(maxU, rho_j)
    end
    return minU, maxU
end

# The checks of the criteria take an event `ev` (MOODDiagnostics.jl) and return `(flagged, ev)`. Without diagnostics
# `ev` is `nothing`: `_note` returns `nothing`, and the check leaves at the first rejected component, as it always did.
# With an event it goes through all components and notes every rejected one.

# `neighbour_fs` is slot-indexed: the neighbour states of the previous stage (`neighbour_states(U_prev, pg)`).
@inline function _dmp_check(δ::T, rho_i::State{M, T}, nb_slice, newRho::State{M, T}, neighbour_fs, ev) where {M, T}
    minU, maxU = findLocalExtrema(rho_i, nb_slice, neighbour_fs)
    flagged = false
    # `δ³`: skip an (exactly) constant stencil; a numerical cut-off, not a dimensional bound (see `MOODu1`)
    for m in 1:M
        if abs(maxU[m] - minU[m]) >= δ^3 && (newRho[m] < minU[m] - δ || newRho[m] > maxU[m] + δ)
            ev = _note(ev, m, MOOD_DMP | MOOD_NO_TOLERANCE | MOOD_EXTREMUM_OFF, max(newRho[m] - maxU[m], minU[m] - newRho[m]),
                       minU[m], maxU[m], abs(rho_i[m]), zero(T), δ)
            ev === nothing && return true, nothing
            flagged = true
        end
    end
    return flagged, ev
end
@inline _dmp_fails(δ, rho_i, nb_slice, newRho, neighbour_fs) = first(_dmp_check(δ, rho_i, nb_slice, newRho, neighbour_fs, nothing))

(m::MOOD{<:MOODStrategy, NoMOOD})(args...) = false
(m::MOOD{<:MOODStrategy, OnlyMOOD})(args...) = true
(m::MOOD{<:MOODStrategy, MOODPAD})(args...) = false     # the admissibility check in `_mood_flag!` is what acts

function (m::MOOD{<:MOODStrategy, MOODu1{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T}
    return _dmp_fails(m.criterion.d, rho_i, nb_slice, newRho, neighbour_states(U_prev, pg))
end

(m::MOOD{<:MOODStrategy, MOODu2{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T} = _u2_fails(m.criterion, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, nothing)

"""
    _criterion_check(mood, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) -> (Bool, ev)

What the MOOD check calls: the criterion functor, except that `MOODu2` also receives `aux`, the global range
`max − min` per component of `U_prev` (`nothing` if its plateau test is off), and `MOODu3` the step and the cap of its
tolerance and the equation `eq`; see `_mood_aux`. `ev` is the event of the diagnostics (`nothing` without them), which
the criteria of the package fill in; another criterion is asked through its functor and noted without details.
`_criterion_flags(…)` is the check without an event.
"""
@inline function _criterion_check(mood::MOOD, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev)
    flagged = mood(interp, p, rho_i, nb_slice, cand, pg, U_prev)
    return flagged, (flagged ? _note_reason(ev, MOOD_UNSPECIFIED) : ev)
end
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:Union{NoMOOD, MOODPAD}}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    (false, ev)
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODu1}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _dmp_check(mood.criterion.d, rho_i, nb_slice, cand, neighbour_states(U_prev, pg), ev)
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODu2}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _u2_check(mood.criterion, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, ev)
@inline _criterion_flags(mood::MOOD, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq) =
    first(_criterion_check(mood, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, nothing))

"""
    _mood_aux(criterion, U_prev, pg, dt)

What a criterion needs from outside the kernel for one check against the reference state `U_prev`, `dt` ahead of which the
candidate lies (`nothing` if unknown): the global ranges of `MOODu2`'s plateau test, the tolerance data of `MOODu3`.
"""
_mood_aux(c::MOODCriterion, U, pg::ParticleGrid, dt) = _global_range(c, U, pg.meta.N)

"Global range `max − min` per component of `U[1:N]` for the plateau test of `MOODu2` (a reduction; `nothing` if off)."
_global_range(::MOODCriterion, U, N) = nothing
function _global_range(c::MOODu2, U::AbstractVector{State{M, T}}, N::Int) where {M, T}
    (N > 0 && c.plateau > zero(c.plateau)) || return nothing
    V = view(U, 1:N)
    lo = mapreduce(identity, (a, b) -> min.(a, b), V)
    hi = mapreduce(identity, (a, b) -> max.(a, b), V)
    return hi - lo
end

@inline _u2_fails(c::MOODu2, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, range) =
    first(_u2_check(c, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, range, nothing))
# All violating components are rejected for the same reasons `bits` (no curvature test available)
@inline _u2_note_all(::Nothing, violating, bits, newRho, minU, maxU, rho_i, δ) = nothing
@inline function _u2_note_all(ev::MOODEvent{M, T}, violating, bits, newRho, minU, maxU, rho_i, δ) where {M, T}
    for mm in 1:M
        violating[mm] && (ev = _note(ev, mm, bits, max(newRho[mm] - maxU[mm], minU[mm] - newRho[mm]), minU[mm], maxU[mm],
                                     abs(rho_i[mm]), zero(T), δ))
    end
    return ev
end
@inline function _u2_check(c::MOODu2{T}, g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T},
                           nb_slice::OrdinalRange{Int, Int}, newRho::State{M, T}, pg::ParticleGrid{D, M, T},
                           U_prev::AbstractVector{State{M, T}}, range, ev) where {D, M, T}
    δ = c.d
    nbs = neighbour_states(U_prev, pg)
    minU, maxU = findLocalExtrema(rho_i, nb_slice, nbs)
    # Components that violate the DMP (as in `_dmp_fails`) and are not a plateau
    violating = ntuple(Val(M)) do mm
        abs(maxU[mm] - minU[mm]) >= δ^3 && (newRho[mm] < minU[mm] - δ || newRho[mm] > maxU[mm] + δ) &&
            !(range !== nothing && maxU[mm] - minU[mm] < c.plateau * range[mm])
    end
    any(violating) || return false, ev

    # The curvature override needs cached gradients with a degree-2 reconstruction, i.e. a scheme
    # that caches them at consistency order ≥ 3. Otherwise behave like MOODu1.
    if cached_gradients(g) === nothing || scheme_order(g) < 3 || pg.core.particle_orders[p_idx] < 3
        return true, _u2_note_all(ev, violating, MOOD_DMP | MOOD_NO_TOLERANCE | MOOD_EXTREMUM_OFF, newRho, minU, maxU, rho_i, δ)
    end
    flagged = false

    grad_vec  = cached_gradients(g)
    neighbors = pg.neighbor.indices
    dists     = get_distances(pg)
    h  = minimum(pg.meta.dx)
    h2 = h^2
    near_sq = (T(_U2_RATIO_RADIUS) * h)^2
    for d in 1:D
        curve_idx = D + d
        c_i = grad_vec[p_idx][curve_idx]
        # Sign over the whole stencil; magnitudes over the nearest neighbours only (see `_U2_RATIO_RADIUS`)
        mini, maxi = c_i, c_i
        minAbs = abs.(c_i); maxAbs = minAbs
        @inbounds for k in nb_slice
            c_j = grad_vec[neighbors[k]][curve_idx]
            mini = math_min.(mini, c_j); maxi = math_max.(maxi, c_j)
            if sum(abs2, dists[k]) <= near_sq
                minAbs = math_min.(minAbs, abs.(c_j)); maxAbs = math_max.(maxAbs, abs.(c_j))
            end
        end
        for mm in 1:M
            violating[mm] || continue                       # only the components that violate the DMP
            max(abs(mini[mm]), abs(maxi[mm])) * h2 < δ && continue   # negligible curvature: variation below δ per spacing
            lo, hi = mini[mm] * h2, maxi[mm] * h2
            # Compare lo * hi > -δ² without squaring state-scale quantities.
            same_sign = if lo < zero(T) < hi
                -lo / abs(δ) < abs(δ) / hi
            else
                lo > zero(T) || hi < zero(T) || (!iszero(δ) && (iszero(lo) || iszero(hi)))
            end
            comparable = c.ratio <= zero(T) || minAbs[mm] >= c.ratio * maxAbs[mm]
            (same_sign && comparable) && continue
            ev = _note(ev, mm, MOOD_DMP | MOOD_NO_TOLERANCE | (same_sign ? MOOD_EXTREMUM_RATIO : MOOD_EXTREMUM_SIGN),
                       max(newRho[mm] - maxU[mm], minU[mm] - newRho[mm]), minU[mm], maxU[mm], abs(rho_i[mm]), zero(T), δ)
            ev === nothing && return true, nothing
            flagged = true
        end
    end
    return flagged, ev
end

"""
    MOODu3(d; tolerance = 0.3, gate = 8, ratio = 1/2, smooth = 0.05, jump = 0.1, noise = 1e-3) <: MOODCriterion

The discrete maximum principle up to what the equation itself does to a state besides transporting it, with a
smooth-extremum override from second differences. It works at every order (it needs no curvature coefficients), and for
a system such as the Euler equations it leaves smooth flow alone where `MOODu2` drops orders: on constant or slowly
varying components, at smooth extrema that move or grow, in resolved shear layers and vortices.

A component `m` of the candidate of particle `i` violates by `v = max(U* − max, min − U*, 0)` against the extrema of
the previous stage over the stencil (as `MOODu1`: `v ≤ d` and stencils that are constant up to `d³` are never flagged;
a violation below a few units of round-off of the state's scale isn't one either). A violating component is accepted if

1. **it is within the tolerance** `v ≤ τ` with

       τ = gate · Δt · |N(U, ∇U)|                                        where the component is smooth,
       τ = min( gate · Δt · |N(U, ∇U)| ,  tolerance · N^(−3/(2D)) · S )    where it is rough,
       τ = 0                                                             next to a jump of any component,

   - `Δt` is the elapsed time from the reference to the candidate. It is the Euler substep length for a substep,
     the explicit abscissa times the full step for an explicit or IMEX stage, or the full step for the final
     combination. (A checked stage with explicit abscissa 0, which no built-in tableau has, gets `τ = 0`: its
     candidate holds no explicit flux, so every excursion beyond round-off that is not a smooth extremum is flagged.)
   - `|N|` = [`nonadvective_rate`](@ref)`(eq, U_i, ∇U_i)`: along a particle path `DU/Dt = −N(U, ∇U)`, so an exact solution
     leaves the range of the states it is transported from by `Δt |N|` in a step `Δt` (for the Euler equations the
     compression `U div u` and the pressure terms). The maximum principle belongs to the transport alone. `|N|` is
     evaluated with the gradient the scheme cached for the reference state; it is the size of the truncation error of
     `div u` in smooth incompressible flow, it lets a smooth extremum grow as fast as the pressure drives it, and it is
     zero to round-off at a contact discontinuity (uniform velocity and pressure: the gradient operator is linear in
     the state). The default of `nonadvective_rate` is zero (scalar conservation laws, transport of kinetic models): no
     tolerance at all.
   - A component is **rough** where the largest second difference over the stencil (below) exceeds both `smooth` times
     the range of the component over the stencil and `noise` times its scale `S` = [`state_scale`](@ref)`(eq, U_i)`. A
     jump of any strength has second differences of a third of its height, the slope of a profile resolved by more
     than a few particles has not; the second bound keeps the grid noise of a nearly constant component from counting
     as rough. At an extremum both the second differences and the range are `∝ h²`: an extremum is rough at every
     resolution (it is accepted by 2. instead).
   - The **cap** `tolerance · N^(−3/(2D)) · S` (`N` the number of interior particles) bounds the tolerance at weak
     shocks and kinks, where the gradients (and with them `|N|`) are of the order of the jump over the spacing and
     `Δt |N|` says nothing. Relative to the state it shrinks like `h^(3/2)` (the relaxation of the bounds of Guermond,
     Nazarov, Popov and Tomas for convex limiting), faster than the number of steps grows, so what it lets through in a
     run vanishes under refinement, while it stays above what a change of order of a neighbour does to a smooth state
     (`∝ h²`): the drops of the criterion do not trigger further drops. Where the component is smooth there is no cap: a
     resolved compression (the cold gas ahead of the Noh shock gains 0.1 to 1 % of density per step) is the equation
     at work, not a violation.
   - The stencil is **next to a jump** if some component is rough, is no smooth extremum (2. below) and varies by more
     than `jump · S` over the stencil of `i` or of one of its neighbours. All components are then held to the strict
     principle: at a strong shock, a contact or a slip line the gradients behind `|N|` are the jump over the spacing
     times the irregularity of the cloud, also in the components that do not jump.

2. **or it is a smooth extremum**: the second differences `L_j = Σ_k w_jk (U_k − U_j − ∇U_j · x_jk) / Σ_k w_jk` of the
   previous stage (the weighted mean over the stencil of `j` of what the neighbours differ from the linear
   reconstruction at `j`; `≈ ⟨r²⟩ ΔU / 2D` for a smooth field; without a gradient cache the gradient term is left out)
   have one sign over the stencil of `i`, and comparable magnitudes among the neighbours within `1.5 h`
   (`|L|_min ≥ ratio · |L|_max`; `ratio = 0` tests the sign alone, a negative `ratio` switches the override off). Next
   to a jump the second differences change sign across it or collapse beside it; on grid-scale oscillations they
   alternate.

Otherwise the particle is flagged. `gate = 0` or `tolerance = 0` gives the strict criterion with the smooth-extremum
override alone.

A jump that the first-order scheme has smeared over a few spacings is a resolved layer to the criterion, which is what
lets a shear layer roll up. At a sharp slip line on an irregular cloud the velocity does not overshoot at the layer; the
velocity excess of a few percent that such a case shows lies in the plateaus, 7 to 16 spacings away: acoustic waves that
the sharp initial jump emits (it is no discrete steady state of the cloud), resolved and therefore left alone, as the
mode of a Kelvin–Helmholtz layer is. Positivity does not depend on the criterion (the admissibility check is separate).

The stepper hands the criterion the equation and the length of the step the candidate lies ahead of its reference;
called without them (the plain functor, the block pipeline), or with an interpolator without cached gradients, the
tolerance is zero. The cached gradients are those of the previous stage, which is the reference of the check for the
Euler substeps of an SSP tableau; for other tableaus the reference is `Uⁿ` and the gradients are a stage off (as for
the curvatures of `MOODu2`). The cancellation at a weak contact (one below `jump`) needs the unlimited gradients of the scheme:
with a gradient limiter the cached gradients are the limited ones, and the tolerance there is of the size of the cap.
"""
struct MOODu3{T} <: MOODCriterion
    d::T
    tolerance::T
    gate::T
    ratio::T
    smooth::T
    jump::T
    noise::T
end
MOODu3(d::T; tolerance::Real = T(U3_TOLERANCE_DEFAULT), gate::Real = T(U3_GATE_DEFAULT), ratio::Real = T(0.5),
       smooth::Real = T(U3_SMOOTH_DEFAULT), jump::Real = T(U3_JUMP_DEFAULT), noise::Real = T(U3_NOISE_DEFAULT)) where {T <: Real} =
    MOODu3{T}(d, T(tolerance), T(gate), T(ratio), T(smooth), T(jump), T(noise))
const U3_JUMP_DEFAULT = 0.1
const U3_NOISE_DEFAULT = 1e-3
const U3_TOLERANCE_DEFAULT = 0.3
const U3_GATE_DEFAULT = 8.0
const U3_SMOOTH_DEFAULT = 0.05

(m::MOOD{<:MOODStrategy, MOODu3{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T} = _u3_fails(m.criterion, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, nothing, nothing)

@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODu3}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _u3_check(mood.criterion, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev)

# What the flag pass hands `MOODu3` besides the equation: the step the candidate lies ahead of its reference and the cap
# of the tolerance relative to the scale of the state (`nothing` without a step: no tolerance)
_mood_aux(c::MOODu3, U, pg::ParticleGrid, dt::Nothing) = nothing
function _mood_aux(c::MOODu3{T}, U, pg::ParticleGrid{D}, dt::Real) where {T, D}
    (c.tolerance > zero(T) && c.gate > zero(T)) || return nothing
    return (T(dt) * c.gate, c.tolerance * T(max(pg.meta.N_interior, 1))^(-T(3) / (2 * D)))
end

# The second difference of `U` at particle `j`: the weighted mean over its neighbours of what their states differ from the
# linear reconstruction at `j` (with the gradients `grads` the scheme cached; `nothing`: from the state at `j`, which
# leaves a first-order term on an irregular cloud, the gradient times the offset of the stencil's centroid). Also the
# range of `U` over the stencil of `j`.
@inline function _second_difference(j::Int, U::AbstractVector{State{M, T}}, nbs, ranges, weights, dists, grads) where {M, T}
    @inbounds u_j = U[j]
    acc = zero(u_j)
    sw  = zero(T)
    lo, hi = u_j, u_j
    @inbounds for k in ranges[j]
        w   = weights[k]
        u_k = nbs[k]
        acc += w * (u_k - _linear_value(u_j, grads, j, dists[k]))
        sw  += w
        lo = math_min.(lo, u_k); hi = math_max.(hi, u_k)
    end
    return (sw > zero(T) ? acc / sw : acc), hi - lo
end
@inline _linear_value(u_j::State{M, T}, ::Nothing, j, dist::Space{D, T}) where {M, T, D} = u_j
@inline function _linear_value(u_j::State{M, T}, grads, j, dist::Space{D, T}) where {M, T, D}
    @inbounds G = grads[j]
    v = u_j
    @inbounds for d in 1:D
        v += dist[d] * G[d]
    end
    return v
end

# What `MOODu3` and `MOODk` read of the second differences of the previous stage over the stencil of particle `p_idx`
# (`nbs` the neighbour states, `_second_difference`): their extrema `Lmin`, `Lmax` over the particle and its neighbours,
# the extrema of their magnitudes `minAbs`, `maxAbs` over the particle and its nearest neighbours (within
# `_U2_RATIO_RADIUS` spacings), and `near`, the largest range of `U` over the stencils of the particle and its neighbours
@inline function _second_differences(p_idx::Int, U_prev::AbstractVector{State{M, T}}, nbs, nb_slice, pg::ParticleGrid, g) where {M, T}
    ranges, indices, weights = pg.neighbor.ranges, pg.neighbor.indices, get_weights(pg)
    dists   = get_distances(pg)
    near_sq = (T(_U2_RATIO_RADIUS) * minimum(pg.meta.dx))^2
    grads = cached_gradients(g)
    L_i, near = _second_difference(p_idx, U_prev, nbs, ranges, weights, dists, grads)
    Lmin, Lmax = L_i, L_i
    minAbs = abs.(L_i); maxAbs = minAbs
    @inbounds for k in nb_slice
        L_j, r_j = _second_difference(indices[k], U_prev, nbs, ranges, weights, dists, grads)
        near = math_max.(near, r_j)
        Lmin = math_min.(Lmin, L_j); Lmax = math_max.(Lmax, L_j)
        if sum(abs2, dists[k]) <= near_sq
            minAbs = math_min.(minAbs, abs.(L_j)); maxAbs = math_max.(maxAbs, abs.(L_j))
        end
    end
    return Lmin, Lmax, minAbs, maxAbs, near
end
# The components that are a smooth extremum to `MOODu3` and `MOODk` (the second differences have one sign over the
# stencil and comparable magnitudes among the nearest neighbours; a negative `ratio` switches the test off), and the
# reason bits of a component that is none
@inline _smooth_extrema(ratio::T, Lmin, Lmax, minAbs, maxAbs) where {T} =
    (ratio >= zero(T)) .& ((Lmin .> zero(T)) .| (Lmax .< zero(T))) .& (minAbs .>= ratio .* maxAbs)
@inline _extremum_bits(ratio, Lmin_m, Lmax_m) =
    ratio < zero(ratio) ? MOOD_EXTREMUM_OFF :
    (Lmin_m > zero(Lmin_m) || Lmax_m < zero(Lmax_m)) ? MOOD_EXTREMUM_RATIO : MOOD_EXTREMUM_SIGN
# The violation of every component of the candidate `newRho` against the extrema of the stencil, `max(U* − max, min − U*, 0)`
@inline _violations(newRho::State{M, T}, minU, maxU) where {M, T} =
    ntuple(mm -> max(newRho[mm] - maxU[mm], minU[mm] - newRho[mm], zero(T)), Val(M))

# The two parts of the tolerance of `MOODu3` for the reference state `rho_i` (see its docstring): gate · Δt · |N| and
# the cap relative to the scale of the state; zero without a step or cached gradients
@inline _u3_tolerance(c::MOODu3, g, p_idx, rho_i::State, scale::State, pg, aux::Nothing, eq) = (zero(rho_i), zero(rho_i))
@inline function _u3_tolerance(c::MOODu3{T}, g, p_idx, rho_i::State{M, T}, scale::State{M, T}, pg, aux::Tuple{T, T}, eq) where {M, T}
    grads = cached_gradients(g)
    grads === nothing && return (zero(rho_i), zero(rho_i))
    @inbounds G = grads[p_idx]
    return (aux[1] * nonadvective_rate(eq, rho_i, G), aux[2] * scale)
end

@inline _u3_fails(c::MOODu3, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, aux, eq) =
    first(_u3_check(c, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, aux, eq, nothing))
@inline function _u3_check(c::MOODu3{T}, g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T},
                           nb_slice::OrdinalRange{Int, Int}, newRho::State{M, T}, pg::ParticleGrid{D, M, T},
                           U_prev::AbstractVector{State{M, T}}, aux, eq, ev) where {D, M, T}
    δ   = c.d
    nbs = neighbour_states(U_prev, pg)
    minU, maxU = findLocalExtrema(rho_i, nb_slice, nbs)
    scale  = state_scale(eq, rho_i)
    floor_ = (8 * eps(T)) * scale                           # round-off of the state is not a violation
    v = _violations(newRho, minU, maxU)
    violating = ntuple(mm -> abs(maxU[mm] - minU[mm]) >= δ^3 && v[mm] > max(δ, floor_[mm]), Val(M))
    any(violating) || return false, ev

    # The second differences of the previous stage over the stencil: their size tells a smooth stencil from a jump or
    # a kink (where the tolerance is capped or dropped), their signs and ratios a smooth extremum
    Lmin, Lmax, minAbs, maxAbs, near = _second_differences(p_idx, U_prev, nbs, nb_slice, pg, g)
    rate, cap = _u3_tolerance(c, g, p_idx, rho_i, scale, pg, aux, eq)
    # A component is rough where its second differences are neither small against its range over the stencil nor against
    # its scale, and a smooth extremum where they have one sign and comparable magnitudes (rough as well: both the second
    # differences and the range are ∝ h² there). The stencil holds a jump where a rough component that is no smooth
    # extremum varies by more than `jump` times its scale nearby. The gradients behind the rate mean nothing next to a
    # jump of any component: no tolerance there at all.
    # (broadcasts, no closures: the variables of the loop above are reassigned, a closure would box them)
    Labs     = math_max.(abs.(Lmin), abs.(Lmax))
    rough    = (Labs .> c.smooth .* (maxU .- minU)) .& (Labs .> c.noise .* scale)
    extremum = _smooth_extrema(c.ratio, Lmin, Lmax, minAbs, maxAbs)
    jump     = any(rough .& (.!extremum) .& (near .> c.jump .* scale))
    flagged  = false
    for mm in 1:M
        violating[mm] || continue
        # 1. the tolerance: what the equation does to the state besides transporting it, capped where the component is
        #    rough and zero next to a jump
        τ = jump ? zero(T) : rough[mm] ? min(rate[mm], cap[mm]) : rate[mm]
        v[mm] <= τ && continue
        # 2. a smooth extremum
        extremum[mm] && continue
        # rejected (the reasons: how the stencil was classed, whether there was a tolerance, why it is no smooth extremum)
        bits = MOOD_DMP | (jump ? MOOD_NEAR_JUMP : rough[mm] ? MOOD_ROUGH : MOOD_SMOOTH) |
               ((!jump && τ <= zero(T)) ? MOOD_NO_TOLERANCE : 0x0000) | _extremum_bits(c.ratio, Lmin[mm], Lmax[mm])
        ev = _note(ev, mm, bits, v[mm], minU[mm], maxU[mm], scale[mm], τ, max(δ, floor_[mm]))
        ev === nothing && return true, nothing
        flagged = true
    end
    return flagged, ev
end

"""
    MOODk(d; relative = 0.02, relax = 1, flat = 1e-5, ratio = 1/2, smooth = 0.05, rough = 4,
          relative_wall = 0) <: MOODCriterion

The discrete maximum principle for a kinetic model: a state whose components are the values of one distribution at
discrete velocities (a discrete-velocity BGK model, a relaxation system), each transported at its own velocity and
coupled to the others only through a relaxation term. Every component is judged against itself: the tolerance of a
component is a share of its own variation over the stencil, and the scale that tells what is noise is the scale of the
particle's whole distribution, not of the component. `MOODu2` and `MOODu3` measure a component against its own magnitude
or against the non-advective terms of the equation; the tails of a distribution are orders of magnitude below its bulk
and a kinetic model has no such terms, which makes both strict wherever a component varies, also in smooth flow.

A component `m` of the candidate of particle `i` violates by `v = max(U* − max, min − U*, 0)` against the extrema of
the previous stage over the stencil (as `MOODu1`: `v ≤ d` and stencils that are constant up to `d³` are never flagged;
a violation below a few units of round-off of the scale `S` isn't one either). With `r = max − min` the range of the
component over the stencil and `S` the largest component of the distribution of particle `i` (over all components, in
the block pipeline over all blocks), a violating component is accepted if

1. **it is within the tolerance** `v ≤ τ` with

       τ = relative · r + relax · |ΔI| + (r if r ≤ flat · S)       where the component is smooth,
       τ = relative_wall · r + relax · |ΔI|                        where it is rough next to a boundary and `relative_wall > 0`,
       τ = 0                                                       where it is rough otherwise,

   - `relative · r`: a high-order update of a resolved profile leaves the range of its stencil by a small share of
     that range (measured on vortices and shear layers of a BGK model: 0.2 to 2 %), a first-order one does not; the
     maximum principle of the transport is that of the first-order scheme.
   - `relax · |ΔI|`: the implicit part of the candidate, `ΔI = Σ_j c_j K_j` over the stages (`K_j` the implicit
     source of stage `j`). For a stage candidate `c_j = Δt a[i,j]` and for the final combination `c_j = Δt b[j]`,
     where `Δt` is the full step. An Euler substep uses only its reference stage's source times the substep
     length if implicit sources are applied explicitly. Without implicit sources the increment is zero.
     The relaxation moves a component towards its equilibrium whatever its neighbours are. In the layer in front
     of a moving or non-isothermal diffuse wall, the implicit terms of several stages can make a candidate leave
     its range in every step.
   - `r ≤ flat · S`: a component that is constant up to the noise level of the distribution may leave its range by
     that range (the grid noise of a gas at rest, of the tails).
   - A component is **rough** where the largest second difference over the stencil (as `MOODu3`) exceeds both
     `smooth · r` and the level `max(rough · (h/ℓ)^(3/2), flat) · S`, with `h` the particle spacing and `ℓ` the
     largest extent of the domain (`h/ℓ = N^(−1/D)` in a box of equal sides). At a jump or a kink the scheme produces
     its over- and undershoots systematically, and any tolerance accumulates over the steps: the bounds of the next
     check contain what the last one let through. A violation sits where the range of the component is small, so it
     is the level that decides in practice. It shrinks like `h^(3/2)`: the second differences of a kink shrink like
     `h`, those of a smooth profile like `h²`, so a kink that is rough stays rough under refinement and a resolved
     profile ends up smooth (a level fixed relative to `S` stops seeing the head of a rarefaction at some resolution).
     At a given resolution the two overlap: a layer a few spacings thick has the second differences of a weak kink.
     `rough` is that trade-off. Larger values keep marginally resolved layers at full order (a Kelvin–Helmholtz
     layer 6 spacings thick: from 2 on with `EPD1`, 16 with `EPD2`, whose drops reach two hops) and let the head of a
     rarefaction overshoot (at 16 by a third of what the scheme does without a criterion); with the default the
     density of a shock tube stays within `5e-4` of its bounds.
   - **Next to a boundary** (a boundary particle in the stencil) a rough component has the tolerance
     `relative_wall · r`, off by default. The components of a distribution are rough there by construction: the
     values a wall emits differ from those of the gas wherever the two are not in equilibrium (a jump that stays at
     the wall), and the mirrored values of the components that fly into the wall kink there; the scheme's over-
     and undershoots at such a stencil are a fraction of a percent of the range. Without a tolerance the particles
     along a diffuse wall drop in nearly every stage. Set it (the value of `relative` is the natural one) at walls
     that hold the gas by themselves ([`WallFaces`](@ref)): at a wall whose pairs take the mirrored ghost states at
     the order of the scheme, that constant lowering is also what limits the wall's mass defect, and the share lets
     the gas gain mass along the wall (see the page "MOOD at Boundaries").

2. **or it is a smooth extremum**: the second differences have one sign over the stencil and comparable magnitudes
   among the nearest neighbours (`ratio`, as `MOODu3`; `0` tests the sign alone, a negative value switches it off).

Otherwise the particle is flagged. `relative = 0`, `relax = 0` and `flat = 0` give the strict principle with the
smooth-extremum override.

The components are judged one by one (a rough component does not make the others strict), so the result does not
depend on how a distribution is cut into blocks. The stepper hands the criterion the scale `S` (a reduction over the
state of every particle) and the implicit terms; called without them (the plain functor) the scale is that of the
state it is given and the implicit part is zero. Positivity does not depend on the criterion (the admissibility check
is separate).
"""
struct MOODk{T} <: MOODCriterion
    d::T
    relative::T
    relax::T
    flat::T
    ratio::T
    smooth::T
    rough::T
    relative_wall::T
end
MOODk(d::T; relative::Real = T(K_RELATIVE_DEFAULT), relax::Real = T(K_RELAX_DEFAULT), flat::Real = T(K_FLAT_DEFAULT),
      ratio::Real = T(0.5), smooth::Real = T(K_SMOOTH_DEFAULT), rough::Real = T(K_ROUGH_DEFAULT),
      relative_wall::Real = 0) where {T <: Real} =
    MOODk{T}(d, T(relative), T(relax), T(flat), T(ratio), T(smooth), T(rough), T(relative_wall))
const K_RELATIVE_DEFAULT = 0.02
const K_RELAX_DEFAULT = 1.0
const K_FLAT_DEFAULT = 1e-5
const K_SMOOTH_DEFAULT = 0.05
const K_ROUGH_DEFAULT = 4.0

(m::MOOD{<:MOODStrategy, MOODk{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T} = first(_k_check(m.criterion, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, nothing, nothing, nothing))

@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODk}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _k_check(mood.criterion, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev)

# What the flag pass hands `MOODk` (`_kinetic_aux`): `(scales, Ks, cs, (h/ℓ)^(3/2))`, the scale of the distribution of
# every particle, the implicit terms `Σ_j c_j K_j` of the candidate (`Ks === nothing`: none) and the factor of the level
# of roughness (from the host: a power with a real exponent is no kernel arithmetic); `nothing` for the plain functor
@inline _k_scale(::Nothing, p, rho_i::State) = maximum(abs, rho_i)
@inline _k_scale(aux::Tuple, p, rho_i::State) = @inbounds aux[1][p]
@inline _k_increment(::Nothing, p, rho_i::State) = zero(rho_i)
@inline _k_increment(aux::Tuple{Any, Nothing, Any, Any}, p, rho_i::State) = zero(rho_i)
@inline _k_increment(aux::Tuple, p, rho_i::State) = abs.(_implicit_sum(zero(rho_i), p, aux[2], aux[3]))
# Σ_j c_j K_j[p] over the stages (a stage with coefficient zero is not read: its array may hold another step's values)
@inline _implicit_sum(acc, p, ::Tuple{}, ::Tuple{}) = acc
@inline _implicit_sum(acc, p, Ks::Tuple, cs::Tuple) =
    _implicit_sum(iszero(first(cs)) ? acc : acc + first(cs) * (@inbounds first(Ks)[p]), p, Base.tail(Ks), Base.tail(cs))
@inline _k_level(::Nothing, pg::ParticleGrid) = _level_factor(pg)
@inline _k_level(aux::Tuple, pg::ParticleGrid) = aux[4]
# (h / ℓ)^(3/2): the particle spacing over the largest extent of the domain (`N^(−1/D)` for a box of equal sides)
function _level_factor(pg::ParticleGrid{D, M, T}) where {D, M, T}
    x = minimum(pg.meta.dx) / maximum(pg.geometry.maxs - pg.geometry.mins)
    return T(x * sqrt(x))
end

@inline function _k_check(c::MOODk{T}, g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T},
                          nb_slice::OrdinalRange{Int, Int}, newRho::State{M, T}, pg::ParticleGrid{D, M, T},
                          U_prev::AbstractVector{State{M, T}}, aux, eq, ev) where {D, M, T}
    δ   = c.d
    nbs = neighbour_states(U_prev, pg)
    minU, maxU = findLocalExtrema(rho_i, nb_slice, nbs)
    S   = _k_scale(aux, p_idx, rho_i)
    thr = max(δ, (8 * eps(T)) * S)                          # round-off of the distribution is not a violation
    rng = maxU - minU
    v = _violations(newRho, minU, maxU)
    violating = ntuple(mm -> rng[mm] >= δ^3 && v[mm] > thr, Val(M))
    any(violating) || return false, ev

    # The second differences of the previous stage over the stencil (as `MOODu3`): their size against the range tells a
    # smooth stencil from a kink or a jump, their signs and ratios a smooth extremum
    Lmin, Lmax, minAbs, maxAbs, _ = _second_differences(p_idx, U_prev, nbs, nb_slice, pg, g)
    # (broadcasts, no closures: the variables of the loop above are reassigned, a closure would box them)
    Labs     = math_max.(abs.(Lmin), abs.(Lmax))
    level    = max(c.rough * _k_level(aux, pg), c.flat) * S
    rough    = (Labs .> c.smooth .* rng) .& (Labs .> level)
    extremum = _smooth_extrema(c.ratio, Lmin, Lmax, minAbs, maxAbs)
    incr     = _k_increment(aux, p_idx, rho_i)
    # the share of the range a rough component may leave it by next to a boundary (a boundary particle in the stencil,
    # looked up only if there is a share)
    at_wall  = c.relative_wall > zero(T) && _has_boundary_neighbour(pg, nb_slice)
    flagged  = false
    for mm in 1:M
        violating[mm] || continue
        # 1. the tolerance: a share of the range and the implicit part of the candidate; for a smooth component also
        #    the range itself where it is flat to the noise level of the distribution; none for a rough one away from
        #    a boundary (or without a share there)
        τ = !rough[mm] ? c.relative * rng[mm] + c.relax * incr[mm] + (rng[mm] <= c.flat * S ? rng[mm] : zero(T)) :
            at_wall    ? c.relative_wall * rng[mm] + c.relax * incr[mm] : zero(T)
        v[mm] <= τ && continue
        # 2. a smooth extremum
        extremum[mm] && continue
        bits = MOOD_DMP | (rough[mm] ? MOOD_ROUGH : MOOD_SMOOTH) | (τ <= zero(T) ? MOOD_NO_TOLERANCE : 0x0000) |
               ((rough[mm] && at_wall) ? MOOD_AT_BOUNDARY : 0x0000) | _extremum_bits(c.ratio, Lmin[mm], Lmax[mm])
        ev = _note(ev, mm, bits, v[mm], minU[mm], maxU[mm], S, τ, thr)
        ev === nothing && return true, nothing
        flagged = true
    end
    return flagged, ev
end

# Whether the stencil of a particle holds a boundary particle (a ghost of a wall, an inflow or outflow particle)
@inline function _has_boundary_neighbour(pg::ParticleGrid, nb_slice)
    isb, idx = pg.core.is_boundary, pg.neighbor.indices
    @inbounds for k in nb_slice
        isb[idx[k]] && return true
    end
    return false
end

# A criterion that asks the flag pass for the scale of every particle's state (`MOODWork.scale`) and for the implicit
# terms of the candidate
_needs_scale(::MOODCriterion) = false
_needs_scale(::MOODk) = true
# The scale of the state of particle `p`: its largest component, over the `nb` blocks of a block state (`Y` holds block
# `b` at `(b − 1) N + p`)
@inline function _scale_body!(p, out, Y, N, nb)
    s = zero(eltype(out))
    @inbounds for b in 1:nb
        s = max(s, maximum(abs, Y[(b - 1) * N + p]))
    end
    @inbounds out[p] = s
    return nothing
end
function _state_scales!(work, Y, N::Int, nb::Int)
    foreach_particle(_scale_body!, get_backend(), N, (parent(work.scale), Y, N, nb))
    return nothing
end
# `(scales, Ks, cs, (h/ℓ)^(3/2))` from the scales in `work.scale` (`_state_scales!`) and the implicit terms of the
# candidate (`_mood_implicit_parts`; per block on the block pipeline, `blk`, see `_check_aux`)
function _kinetic_aux(work, parts, pg::ParticleGrid, blk = nothing)
    Ks, cs = _implicit_terms(parts, blk)
    return (parent(work.scale), Ks, cs, _level_factor(pg))
end

# Radius (in particle spacings) of the neighbours whose curvature magnitudes `MOODu2` compares: the face neighbours of a
# lattice, for which Diot's ratio test was designed. Over a whole meshfree stencil (radius 2.5h and more) the
# curvature of a smooth solution changes by more than a factor 2 wherever it decays on a few spacings.
const _U2_RATIO_RADIUS = 1.5

# =========================================================================
# WORK BUFFERS + DETECTION
# =========================================================================


# Physical admissibility detection (PAD) of a candidate state; `nothing`: no equation given, no check.
@inline _admissible(::Nothing, U) = true
@inline _admissible(eq, U) = is_admissible(eq, U)

# Kernel body of the candidate check (see Backend.jl): a candidate is flagged if it is not admissible
# (PAD) or fails the criterion.
# `rec`: the record of the diagnostics (`nothing` without them, MOODDiagnostics.jl); with it the criterion is asked for an
# inadmissible candidate too.
@inline function _mood_flag!(p, mood, interp, pg, rho_prev, rho_cand, nb_slices, is_boundary, dirty, triggered, full, eq, range, rec)
    (is_boundary[p] || !(full || dirty[p])) && return nothing
    cand = rho_cand[p]
    ev   = _new_event(rec, cand)
    if !_admissible(eq, cand)
        triggered[p] = true
        ev === nothing && return nothing
        ev = _note_reason(ev, MOOD_INADMISSIBLE)
    end
    flagged, ev = _criterion_check(mood, interp, p, rho_prev[p], nb_slices[p], cand, pg, rho_prev, range, eq, ev)
    flagged && (triggered[p] = true)
    _record!(rec, p, ev, cand, mood.criterion, eq)
    return nothing
end

# Kernel body of the decrement: a flagged particle drops one order; one already at order 1 is un-flagged
# so it does not force its neighbours.
@inline function _mood_drop!(p, orders, triggered, changed, triggered_step, counters)
    triggered[p] || return nothing
    if orders[p] > 1
        orders[p] -= 1
        changed[p] = true
        triggered_step[p] = true              # diagnostic, accumulated per step
        _count_drop!(counters, 1, p)
    else
        triggered[p] = false
        _count_drop!(counters, 2, p)
    end
    return nothing
end

# Kernel body of the forcing pass: interior particles pull the order their triggered neighbours force. A forced
# particle dropped its order like a flagged one, so it is marked in the per-step diagnostic (`mood_flags`) and the
# orders it lost are counted as decrements (`drops` of the diagnostics): the flags used to show the flagged particles
# only (4 of the 12 particles a step left below the order of the scheme), the counter 8 of 24 decrements.
# (`triggered_step`, `counters`: `nothing` leaves the one or the other out)
@inline function _mood_force!(j, strategy, pg, is_boundary, triggered, snapshot, orders, changed, triggered_step, counters)
    is_boundary[j] && return nothing
    o = forced_order(strategy, j, pg, triggered, snapshot)
    if o < snapshot[j]
        orders[j]  = o
        changed[j] = true
        _mark_forced!(triggered_step, j)
        _count_drop!(counters, 1, j, snapshot[j] - o)
    end
    return nothing
end
@inline _mark_forced!(::Nothing, j) = nothing
@inline _mark_forced!(triggered_step, j) = (@inbounds triggered_step[j] = true; nothing)

# Kernel body of one hop of `expand_mask!`: a particle is marked if it or any neighbour was.
@inline function _expand_body!(j, scratch, mask, nb_slices, nb_indices)
    m = mask[j]
    if !m
        @inbounds for k in nb_slices[j]
            if mask[nb_indices[k]]
                m = true
                break
            end
        end
    end
    scratch[j] = m
    return nothing
end

"""
    expand_mask!(mask, scratch, pg, hops)

Marks every particle within `hops` topological hops of a marked one (boundary particles included;
the compute passes skip them). One kernel pass per hop.
"""
function expand_mask!(mask::AbstractVector{Bool}, scratch::AbstractVector{Bool}, pg::ParticleGrid, hops::Int)
    N  = pg.meta.N
    nb = pg.neighbor
    for _ in 1:hops
        foreach_particle(_expand_body!, get_backend(), N, (scratch, mask, nb.ranges, nb.indices))
        copyto!(mask, 1, scratch, 1, N)
    end
    return nothing
end

"""
    force_neighbours!(strategy, pg, triggered, snapshot, orders, changed, triggered_step = nothing, counters = nothing)

Forcing pass of `detect_and_drop!`: lowers interior particles to `forced_order` from the `snapshot`
and marks them in `changed`, and in `triggered_step` (the per-step mask behind `mood_flags`) if given; `counters`
are the drop counters of the MOOD diagnostics (`nothing` without them), which count the orders a forced particle lost.
"""
function force_neighbours!(strategy::MOODStrategy, pg::ParticleGrid, triggered, snapshot, orders, changed,
                           triggered_step = nothing, counters = nothing)
    foreach_particle(_mood_force!, get_backend(), pg.meta.N,
        (strategy, pg, pg.core.is_boundary, triggered, snapshot, orders, changed, triggered_step, counters))
    return nothing
end

"""
    detect_and_drop!(mood, work, interp, pg, rho_prev, rho_cand, full; eq = nothing, dt = nothing, parts = nothing) -> Bool

With an equation `eq`, a candidate state that is not admissible (`is_admissible(eq, U)`, e.g. a NaN or a
negative pressure) is flagged as well. `dt` is the step the candidate lies ahead of `rho_prev` (the tolerance of
`MOODu3` needs it and the equation). `parts = (K_j, c_j)` are the implicit terms `Σ_j c_j K_j` of the candidate (the
implicit sources of the stages and their coefficients), for [`BeforeImplicit`](@ref), the tolerance of [`MOODk`](@ref)
and the diagnostics (see [`MOODDiagnostics`](@ref)). Checks `rho_cand` against the neighbourhood of `rho_prev` (neighbour states read from `rho_prev`,
gradients cached in `interp`) for all interior particles (`full`) or only those in `work.dirty`.
Drops one order on every flagged particle, applies forcing halos from a snapshot, and records the
set of changed orders in `work.changed`. Returns `true` if any order changed. Three kernel passes
(check, decrement, forcing) and one reduction; nothing runs on the host.
"""
function detect_and_drop!(
    mood::MOOD, work::MOODWork, interp::DivergenceInterpolator, pg::ParticleGrid{D, M, T},
    rho_prev::AbstractVector, rho_cand::AbstractVector, full::Bool; eq = nothing, dt = nothing, parts = nothing
) where {D, M, T}
    mood.criterion isa NoMOOD && return false
    _needs_scale(mood.criterion) && _state_scales!(work, rho_prev, pg.meta.N, 1)
    _mood_reset!(work, pg.meta.N)
    _mood_flag_pass!(mood, work, interp, pg, rho_prev, rho_cand, full, eq, dt; parts = parts)
    return _mood_drop_pass!(mood, work, pg)
end

# The passes of `detect_and_drop!` on their own (the step driver runs them over its parts, `_parts_detect_and_drop!`: the
# block pipeline's flag pass per block, the cross-block check, then one drop pass)
function _mood_reset!(work::MOODWork, N::Int)
    fill!(view(parent(work.triggered), 1:N), false)
    fill!(view(parent(work.changed), 1:N), false)
    return nothing
end

# 1. Candidate check (per-particle writes only, accumulating into `triggered`); `_check_aux` (MOODCriteria.jl): the global
#    range of the plateau test of MOODu2, the tolerance data of MOODu3 (`_mood_aux`), the scales of MOODk
#    (`_kinetic_aux`, from `work.scale`, which `_state_scales!` fills before), the implicit terms of the candidate for
#    MOODk and `BeforeImplicit` (`parts`)
function _mood_flag_pass!(mood::MOOD, work::MOODWork, interp::DivergenceInterpolator, pg::ParticleGrid,
                          rho_prev::AbstractVector, rho_cand::AbstractVector, full::Bool, eq, dt = nothing; parts = nothing)
    N = pg.meta.N
    eq === nothing && _check_criterion_without_equation(mood.criterion)
    range = _check_aux(mood.criterion, work, rho_prev, pg, dt, parts)
    foreach_particle(_mood_flag!, get_backend(), N,
        (mood, interp, pg, rho_prev, rho_cand, pg.neighbor.ranges, pg.core.is_boundary, parent(work.dirty), parent(work.triggered),
         full, eq, range, _mood_record(work.diagnostics, parts)))
    _count_check!(work.diagnostics)
    return nothing
end

# 2. Decrement (particles already at order 1 are un-flagged so they don't force) and 3. forcing from a snapshot (no
#    cascade). Returns whether any order changed.
function _mood_drop_pass!(mood::MOOD, work::MOODWork, pg::ParticleGrid)
    N      = pg.meta.N
    orders = pg.core.particle_orders
    triggered, changed, snapshot = parent(work.triggered), parent(work.changed), parent(work.snapshot)
    triggered_step, counters = parent(work.triggered_step), _drop_counters(work.diagnostics)
    foreach_particle(_mood_drop!, get_backend(), N, (orders, triggered, changed, triggered_step, counters))
    any(view(changed, 1:N)) || return false
    forces_neighbours(mood.strategy) || return true
    copyto!(snapshot, 1, orders, 1, N)
    force_neighbours!(mood.strategy, pg, triggered, snapshot, orders, changed, triggered_step, counters)
    return true
end
