export MOODNAD, MOODsmin, MOODsprod, BeforeImplicit, ShockOnly, OnComponents

# =========================================================================
# CRITERIA FROM THE LITERATURE
# =========================================================================
# Detectors of other a posteriori limiters as MOOD criteria, to compare `MOODu3` and `MOODk` against. Each docstring
# gives the formula and the parameters of its source, and what differs here.

# What a criterion asks of the flag pass besides the states (traits; `_needs_scale` is in MOOD.jl):
# every implicit term of the candidate (`MOODk`: its tolerance; `BeforeImplicit`: the transport part),
_needs_implicit_parts(::MOODCriterion) = false
_needs_implicit_parts(::MOODk) = true
# the scheme's gradient cache at the reference stage (the block pipeline regathers it per block before the flag pass),
_reads_gradients(::MOODCriterion) = false
_reads_gradients(::Union{MOODu2, MOODu3, MOODk}) = true
# the whole state of a particle at once (a quantity across its components: not available per block of a block state)
_needs_whole_state(::MOODCriterion) = false
# whether it reports which components it rejects (what `OnComponents` selects from)
_reports_components(::MOODCriterion) = false
_reports_components(::Union{MOODu1, MOODu2, MOODu3, MOODk}) = true

# A particle that has dropped below the order of the scheme in this step: the "second pass" of a cascade
@inline _has_dropped(interp, pg, p) = @inbounds pg.core.particle_orders[p] < scheme_order(interp)

"""
    MOODNAD(delta0 = 1e-4; epsilon = 1e-3, epsilon2 = epsilon, primitive = false) <: MOODCriterion

The relaxed discrete maximum principle of the a posteriori subcell limiters, the "numerical admissibility detection"
(NAD). A component of the candidate is accepted if

    min − δ ≤ U* ≤ max + δ,        δ = max(delta0, ε · (max − min)),

with the extrema of the previous stage over the stencil; the particle is flagged if one component is not.

Parameters of the sources:

| source | `delta0` | `epsilon` | variables |
|:--|:--|:--|:--|
| Dumbser, Zanotti, Loubère, Diot, J. Comput. Phys. 278 (2014), eq. (24) | `0` | `1e-3` | all conserved |
| Tavelli, Dumbser (arXiv:1612.08866) | `2e-3` | `1e-3` | all conserved |
| Macca, Boscarino (arXiv:2309.13954) | `1e-4` … `1e-2` | `1e-3` … `1e-1` (per test) | the solved variables |
| the reference detector of eMOOD (arXiv:2610.20133, eq. 11) | `1e-4` | `1e-3`, and `1e-1` in the second pass | density and pressure |

`epsilon2` is the share for a particle that has already dropped an order in this step (the second pass of eMOOD's
cascade). `primitive = true` tests the primitive variables `cons2prim(eq, U)` instead of the conserved ones (needs the
equation and the whole state of a particle: not on the block pipeline); [`OnComponents`](@ref) selects among them.

`delta0` is absolute, in the units of the state. It is what accepts the noise of a nearly constant component, and it
has no natural value for a state whose components differ by orders of magnitude (a distribution function); with
`delta0 = 0` only round-off of the bounds is accepted. There is no smooth-extremum test.
"""
struct MOODNAD{T} <: MOODCriterion
    delta0::T
    epsilon::T
    epsilon2::T
    primitive::Bool
end
MOODNAD(delta0::T = 1e-4; epsilon::Real = 1e-3, epsilon2::Real = epsilon, primitive::Bool = false) where {T <: Real} =
    MOODNAD{T}(delta0, T(epsilon), T(epsilon2), primitive)
_needs_whole_state(c::MOODNAD) = c.primitive
_reports_components(::MOODNAD) = true

# The extrema of the checked variables over the stencil, and the candidate in them
@inline _nad_variables(c::MOODNAD, eq, U::State) = c.primitive ? cons2prim(eq, U) : U
@inline _nad_variables(::MOODNAD, ::Nothing, U::State) = U
@inline _diagnostic_variables(c::MOODNAD, eq, U::State) = _nad_variables(c, eq, U)
# Whether the transport-only state has the checked variables: the primitive ones need an admissible state (`cons2prim`
# of a negative density throws, e.g. `log`)
@inline _diagnostic_available(c::MOODNAD, eq, U::State) = !c.primitive || _admissible(eq, U)
@inline _nad_extrema(::MOODNAD, ::Nothing, rho_i::State, nb_slice, neighbour_fs) =
    findLocalExtrema(rho_i, nb_slice, neighbour_fs)
@inline function _nad_extrema(c::MOODNAD, eq, rho_i::State, nb_slice, neighbour_fs)
    c.primitive || return findLocalExtrema(rho_i, nb_slice, neighbour_fs)
    lo = cons2prim(eq, rho_i); hi = lo
    @inbounds for k in nb_slice
        w  = cons2prim(eq, neighbour_fs[k])
        lo = math_min.(lo, w); hi = math_max.(hi, w)
    end
    return lo, hi
end
@inline function _nad_check(c::MOODNAD{T}, interp, p, rho_i::State{M, T}, nb_slice, newRho::State{M, T}, pg, neighbour_fs, eq, ev) where {M, T}
    minU, maxU = _nad_extrema(c, eq, rho_i, nb_slice, neighbour_fs)
    cand = _nad_variables(c, eq, newRho)
    ε    = _has_dropped(interp, pg, p) ? c.epsilon2 : c.epsilon
    flagged = false
    for m in 1:M
        r = maxU[m] - minU[m]
        v = max(cand[m] - maxU[m], minU[m] - cand[m], zero(T))
        τ = max(c.delta0, ε * r)
        thr = (8 * eps(T)) * max(abs(minU[m]), abs(maxU[m]))        # round-off of the bounds is not a violation
        if v > max(τ, thr)
            ev = _note(ev, m, MOOD_DMP | MOOD_EXTREMUM_OFF | (τ <= zero(T) ? MOOD_NO_TOLERANCE : 0x0000), v, minU[m], maxU[m],
                       max(abs(minU[m]), abs(maxU[m])), τ, thr)
            ev === nothing && return true, nothing
            flagged = true
        end
    end
    return flagged, ev
end
(m::MOOD{<:MOODStrategy, MOODNAD{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T} = m.criterion.primitive ?
    throw(ArgumentError("MOODNAD with `primitive = true` needs the equation: it is checked by the stepper, not as a plain functor")) :
    first(_nad_check(m.criterion, g, p_idx, rho_i, nb_slice, newRho, pg, neighbour_states(U_prev, pg), nothing, nothing))
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODNAD}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _nad_check(mood.criterion, interp, p, rho_i, nb_slice, cand, pg, neighbour_states(U_prev, pg), eq, ev)

"""
    OnComponents(criterion, components) <: MOODCriterion

The criterion with its verdict restricted to some components: the particle is flagged only if the criterion rejects
one of `components` (a tuple of indices, or one index). The published detectors do not all test the same variables:
GP-MOOD applies its maximum principle (with the plateau and u2 tests) to the density alone, the reference detector of
eMOOD to density and pressure (`OnComponents(MOODNAD(…; primitive = true), (1, M))` for the Euler equations), Dumbser
et al. to every conserved variable.

Works around every criterion that reports the components it rejects (`MOODu1`, `MOODu2`, `MOODu3`, `MOODk`, `MOODNAD`,
and the wrappers around them), not around the entropy criteria, and not on the block pipeline (a block holds a part of
the state). The criterion still evaluates all components; the diagnostics record its event when a selected component
was rejected.
"""
struct OnComponents{C <: MOODCriterion, N} <: MOODCriterion
    criterion::C
    components::NTuple{N, Int}
    # (no components: the criterion would never flag, a silent switch-off)
    function OnComponents(criterion::C, components::NTuple{N, Int}) where {C <: MOODCriterion, N}
        N > 0 || throw(ArgumentError("OnComponents: no components selected (the criterion would never flag)"))
        return new{C, N}(criterion, components)
    end
end
OnComponents(criterion::MOODCriterion, component::Integer) = OnComponents(criterion, (Int(component),))
OnComponents(criterion::MOODCriterion, components) = OnComponents(criterion, Tuple(Int.(collect(components))))

"""
    BeforeImplicit(criterion) <: MOODCriterion

The criterion applied to the transport part of the candidate: the candidate without the implicit terms of its stage.
This is the check of Willems, Klar, Russo, Samaey, Tiwari (meshless MUSCL for the BGK equation, arXiv:2512.11598,
section 3.3), who test the discrete maximum principle on the distribution after the transport,

    g̃⁽ˢ⁾ = gⁿ − Δt Σ_{p<s} ã_sp transp(g⁽ᵖ⁾),

before the collision terms of the stage are added ("the transport in the BGK equation is scalar and linear, thus, for
the solution to be a weak solution, it must satisfy the DMP"). With `MOODu1` it is their criterion (55); with
`MOODu2(δ; plateau = 0)` the one with the u2 detection, which here differs in detail from their (58)–(60): the
curvatures are those the scheme cached for the previous stage (theirs: of the transported candidate), their ratio is
taken among the nearest neighbours (theirs: over the stencil), and they are compared with `δ` as the variation over a
spacing. Their `δ` is absolute: `1e-7` in 1-D, `1e-8` in 2-D.

The stepper hands the wrapper the implicit sources `K_j` of the stages and their coefficients: the checked state is
`U* − Δt Σ_j a_ij K_j` (all implicit terms of the stage, not only its own). For an explicit tableau, without implicit
sources or called as a plain functor it is the criterion itself. Around `MOODk` the tolerance for the implicit increment
is off. The admissibility check (PAD) stays on the full candidate.

What the framework does differently from the paper, whatever the criterion: the stage candidates of an IMEX tableau
are checked against the stencil at `Uⁿ` (theirs: at the previous stage), and a rejected particle drops one order and
the stage is formed again (theirs: first order at once, with a forward-Euler step from the previous stage); at second
order the drop is the same. On a moving grid in the content form the implicit terms carry the stage volumes, which the
subtraction ignores.
"""
struct BeforeImplicit{C <: MOODCriterion} <: MOODCriterion
    criterion::C
end

"""
    ShockOnly(criterion; sigma_v = 5, sigma_p = 5) <: MOODCriterion

The criterion only where the flow is strongly compressed or the pressure gradient is strong; everywhere else the
candidate is accepted without it. This is the compressibility–shock detection (CSD) of GP-MOOD (Bourgeois, Lee,
J. Comput. Phys. 471 (2022), arXiv:2110.08683, section 3.4), which accepts a candidate early, without the discrete
maximum principle, if at the state of the Runge–Kutta stage both

    ∇·V ≥ −σ_v      and      ∇̃p = Σ_d |∂_d p| / p ≤ σ_p                    (their eqs. 28, 29)

hold, "our default choice is heuristically set to 5 for both". The thresholds are dimensional (`σ_v` a rate, `σ_p` an
inverse length, in the units of the run), as in the paper. Here the two quantities come from
[`shock_sensor`](@ref)`(eq, U_i, ∇U_i)` with the gradient the scheme cached for the reference state (the paper: central
differences, with the smaller of the two neighbouring pressures in the denominator).

In GP-MOOD the criterion behind the CSD is the strict maximum principle on the density with a plateau test and the u2
detection (`OnComponents(MOODu2(δ; plateau = 0), 1)` is the closest here), with `EPD1`. A contact is no shock to the
sensor: what the criterion would hold there is let through. Needs an equation with a shock sensor
([`has_shock_sensor`](@ref)) and a scheme with cached gradients; reads the whole state of a particle, so it is not
available on the block pipeline. The admissibility check (PAD) stays as it is.
"""
struct ShockOnly{C <: MOODCriterion, T} <: MOODCriterion
    criterion::C
    sigma_v::T
    sigma_p::T
end
ShockOnly(criterion::MOODCriterion; sigma_v::Real = 5, sigma_p::Real = 5) =
    ShockOnly(criterion, promote(float(sigma_v), float(sigma_p))...)

# The traits of the wrappers follow the criterion they wrap
const _Wrapper = Union{OnComponents, BeforeImplicit, ShockOnly}
_check_criterion_without_equation(::MOODCriterion) = nothing
_check_criterion_without_equation(c::_Wrapper) = _check_criterion_without_equation(c.criterion)
function _check_criterion_without_equation(c::MOODNAD)
    c.primitive && throw(ArgumentError("MOODNAD with `primitive = true` needs the equation"))
    return nothing
end
_needs_scale(c::_Wrapper) = _needs_scale(c.criterion)
_needs_implicit_parts(c::Union{OnComponents, ShockOnly}) = _needs_implicit_parts(c.criterion)
_needs_implicit_parts(::BeforeImplicit) = true           # (the criterion inside sees the transport part: no implicit term left)
_reads_gradients(c::Union{OnComponents, BeforeImplicit}) = _reads_gradients(c.criterion)
_reads_gradients(::ShockOnly) = true
_needs_whole_state(c::Union{OnComponents, BeforeImplicit}) = _needs_whole_state(c.criterion)
_needs_whole_state(::ShockOnly) = true
_reports_components(c::_Wrapper) = _reports_components(c.criterion)
@inline _diagnostic_variables(c::_Wrapper, eq, U) = _diagnostic_variables(c.criterion, eq, U)
@inline _diagnostic_available(c::_Wrapper, eq, U) = _diagnostic_available(c.criterion, eq, U)
@inline _inner_mood(mood::MOOD) = MOOD(mood.strategy, mood.criterion.criterion, mood.diagnostics)

# --- OnComponents
function (m::MOOD{<:MOODStrategy, <:OnComponents})(g::DivergenceInterpolator, p_idx::Int, rho_i::State, nb_slice::OrdinalRange{Int, Int},
                                                 newRho::State, pg::ParticleGrid, U_prev::AbstractVector)
    _check_criterion_without_equation(m.criterion)
    return first(_criterion_check(m, g, p_idx, rho_i, nb_slice, newRho, pg, U_prev, nothing, nothing, nothing))
end
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:OnComponents}, interp, p, rho_i, nb_slice, cand::State{M}, pg, U_prev, aux, eq, ev) where {M}
    probe = ev === nothing ? _new_event(true, cand) : ev          # (the criterion says which components it rejects in its event)
    flagged, seen = _criterion_check(_inner_mood(mood), interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, probe)
    flagged || return false, ev
    comps = mood.criterion.components
    hit = false
    for m in 1:M
        hit |= seen.rejected[m] && _selected(comps, m)
    end
    return hit, (hit ? (ev === nothing ? nothing : seen) : ev)
end
@inline _selected(::Tuple{}, m) = false
@inline _selected(comps::Tuple, m) = first(comps) == m || _selected(Base.tail(comps), m)

# --- BeforeImplicit. `aux`: `(aux of the criterion, K_j, c_j)` with the implicit sources of the stages and their
# coefficients (`_mood_implicit_parts`); `nothing` for the plain functor
@inline _inner_aux(::Nothing) = nothing
@inline _inner_aux(aux::Tuple) = aux[1]
@inline _transport_part(::Nothing, p, cand) = cand
@inline _transport_part(aux::Tuple{Any, Nothing, Nothing}, p, cand) = cand
@inline _transport_part(aux::Tuple, p, cand) = _minus_implicit(cand, p, aux[2], aux[3])
@inline _minus_implicit(U, p, ::Tuple{}, ::Tuple{}) = U
@inline _minus_implicit(U, p, Ks::Tuple, cs::Tuple) =
    _minus_implicit(iszero(first(cs)) ? U : U - first(cs) * (@inbounds first(Ks)[p]), p, Base.tail(Ks), Base.tail(cs))

(m::MOOD{<:MOODStrategy, <:BeforeImplicit})(g::DivergenceInterpolator, p_idx::Int, rho_i::State, nb_slice::OrdinalRange{Int, Int},
                                            newRho::State, pg::ParticleGrid, U_prev::AbstractVector) =
    _inner_mood(m)(g, p_idx, rho_i, nb_slice, newRho, pg, U_prev)
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:BeforeImplicit}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _criterion_check(_inner_mood(mood), interp, p, rho_i, nb_slice, _transport_part(aux, p, cand), pg, U_prev, _inner_aux(aux), eq, ev)

# --- ShockOnly
(m::MOOD{<:MOODStrategy, <:ShockOnly})(args...) =
    throw(ArgumentError("ShockOnly needs the equation: it is checked by the stepper, not as a plain functor"))
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:ShockOnly}, interp, p, rho_i::State{M, T}, nb_slice, cand, pg, U_prev, aux, eq, ev) where {M, T}
    c = mood.criterion
    @inbounds G = cached_gradients(interp)[p]
    div_u, grad_p = shock_sensor(eq, rho_i, G)
    (div_u < -T(c.sigma_v) || grad_p > T(c.sigma_p)) || return false, ev        # weakly compressible and a weak pressure gradient
    return _criterion_check(_inner_mood(mood), interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev)
end

"""
    MOODsmin(tolerance = 0) <: MOODCriterion

The minimum principle of the specific entropy: the candidate is flagged if

    s(U*) < min_j s(U_j) − tolerance

over the particle and its stencil at the previous stage, with `s` = [`specific_entropy`](@ref)`(eq, U)`. For the Euler
equations this is the one local bound an exact solution satisfies in any set of variables (Tadmor 1986; the convex
limiting of Guermond, Nazarov, Popov, Tomas 2018 enforces it). It is not taken from one of the MOOD papers: an
entropy-based a posteriori test in the spirit of the entropy-preserving MOOD of Berthon and Desveaux (e-MOOD), which
checks discrete entropy inequalities, and not their test in detail. It replaces the maximum principle on the conserved
variables: smooth compression, vortices and shear layers do not lower the entropy, a new extremum that does is
rejected. Nothing bounds the density at a contact or the state where the entropy is uniform (a rarefaction into gas of
the same entropy), so use it with the admissibility check and compare, do not rely on it alone.

`tolerance` is absolute, in the units of `s` (which is `log(p / ρ^γ)` for HyperCloud's ideal gas); round-off of the
bound is always accepted. Needs an equation with a specific entropy ([`has_specific_entropy`](@ref)) and reads the
whole state of a particle: not available on the block pipeline. For a kinetic model the entropy is that of its moments, and the
principle is that of its Euler limit.
"""
struct MOODsmin{T} <: MOODCriterion
    tolerance::T
end
MOODsmin() = MOODsmin(0.0)
_needs_whole_state(::MOODsmin) = true

"""
    MOODsprod(beta; second = 5, scaling = :times_h) <: MOODCriterion

The entropy-production indicator of eMOOD (Umiński, Tsoutsanis, Sheikh Al-Shabab, Dawes, arXiv:2610.20133,
section 2.5.2), which there replaces both the positivity check and the relaxed maximum principle: the candidate is
flagged if the entropy of the particle changed by more than a threshold,

    Δs = |S(U*) − S(Uⁿ)|,        S = −ρ log(p / ((γ − 1) ρ^γ))                (their eq. 13),

with `S` = [`entropy_density`](@ref)`(eq, U)`.

- **Scaling.** The paper states the condition as `Δs / h̄ > β` (its eq. 12, `scaling = :over_h`) and then finds that
  this flags a growing share of the cells under refinement; its section 2.5.3 recommends `Δs · h̄ > β`, "used in all
  subsequent tests which involve mesh refinement" (`scaling = :times_h`, the default here). `:none` compares `Δs`
  itself. `h̄` is the mean cell size, here the particle spacing `(Π_d Δx_d)^(1/D)`.
- **Thresholds.** `β₁ = beta` in the first pass and `β₂ = second · beta` once the particle has dropped an order in
  this step; the paper uses `β₂ = 5 β₁`. It gives no values for `β₁`: it "is selected for each test case based on
  characteristic velocity, density, and pressure". There is no default.
- **Cascade and reference.** The paper drops from the high-order scheme to second order and then to first, and
  compares with the solution of the previous time step. Here a particle drops one order per rejection, and the
  reference is that of the check (the previous stage for the forward-Euler substeps of an SSP tableau, else `Uⁿ`).
  The admissibility check (PAD) stays on, and a state without an entropy is flagged.

In smooth flow the entropy density of a particle changes by transport, so the indicator bounds the change a particle
sees per step; an isentropic kink (the head of a rarefaction) is invisible to it. Needs an equation with an entropy
density ([`has_entropy_density`](@ref); any convex entropy, not only the gas's) and the whole state: not on the block
pipeline.
"""
struct MOODsprod{T} <: MOODCriterion
    beta::T
    second::T
    scaling::Int8          # 1: Δs · h̄,  0: Δs,  −1: Δs / h̄
end
function MOODsprod(beta::T; second::Real = 5, scaling::Symbol = :times_h) where {T <: Real}
    scaling in (:times_h, :none, :over_h) ||
        throw(ArgumentError("MOODsprod: `scaling` is :times_h (Δs · h̄, the paper's recommendation), :none or :over_h (its eq. 12), got $(repr(scaling))"))
    return MOODsprod{T}(beta, T(second), scaling === :times_h ? Int8(1) : scaling === :none ? Int8(0) : Int8(-1))
end
_needs_whole_state(::MOODsprod) = true
# (host data of the check: the mean particle spacing)
_mood_aux(c::MOODsprod{T}, U, pg::ParticleGrid{D}, dt) where {T, D} = T(prod(pg.meta.dx)^(1 / D))

(m::MOOD{<:MOODStrategy, <:Union{MOODsmin, MOODsprod}})(args...) =
    throw(ArgumentError("$(nameof(typeof(m.criterion))) needs the equation: it is checked by the stepper, not as a plain functor"))
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODsmin}, interp, p, rho_i::State{M, T}, nb_slice, cand, pg, U_prev, aux, eq, ev) where {M, T}
    nbs  = neighbour_states(U_prev, pg)
    smin = specific_entropy(eq, rho_i)
    @inbounds for k in nb_slice
        smin = min(smin, specific_entropy(eq, nbs[k]))
    end
    s   = specific_entropy(eq, cand)
    tol = T(mood.criterion.tolerance) + (8 * eps(T)) * max(abs(smin), one(T))
    flagged = !(s >= smin - tol)                             # (an entropy that is not a number: flagged)
    return flagged, (flagged ? _note_reason(ev, MOOD_ENTROPY) : ev)
end
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODsprod}, interp, p, rho_i::State{M, T}, nb_slice, cand, pg, U_prev, h::T, eq, ev) where {M, T}
    c  = mood.criterion
    ds = abs(entropy_density(eq, cand) - entropy_density(eq, rho_i))
    ds = c.scaling == 1 ? ds * h : c.scaling == -1 ? ds / h : ds
    β  = _has_dropped(interp, pg, p) ? c.beta * c.second : c.beta
    flagged = !(ds <= β)
    return flagged, (flagged ? _note_reason(ev, MOOD_ENTROPY) : ev)
end

# What the flag pass hands a criterion (`aux` of `_criterion_check`), for both pipelines: the scales and the implicit
# terms of `MOODk`, the host data of `_mood_aux`, and for `BeforeImplicit` its criterion's with the implicit terms of the
# candidate (`parts`: `_mood_implicit_parts`). `blk`: `nothing` for the standard stepper (one state), or `(ts, blocks, N)`
# for a launch of the block pipeline over the blocks `blocks` (the implicit terms per block, `PerBlock`; the plateau
# ranges of `MOODu2` per launch slot, `_block_global_ranges!`; the reference `U` holds all blocks)
_check_aux(c::MOODCriterion, work, U, pg::ParticleGrid, dt, parts, blk = nothing) =
    _needs_scale(c) ? _kinetic_aux(work, parts, pg, blk) : _mood_aux(c, U, pg, dt, blk)
_check_aux(c::Union{OnComponents, ShockOnly}, work, U, pg::ParticleGrid, dt, parts, blk = nothing) =
    _check_aux(c.criterion, work, U, pg, dt, parts, blk)
_check_aux(c::BeforeImplicit, work, U, pg::ParticleGrid, dt, parts, blk = nothing) =
    (_check_aux(c.criterion, work, U, pg, dt, nothing, blk), _implicit_terms(parts, blk)...)
# `(Ks, cs)` of `parts` as kernel arguments: the raw arrays of the implicit terms (per block on the block pipeline) and
# their coefficients; `(nothing, nothing)` without them
_implicit_terms(::Nothing, blk) = (nothing, nothing)
_implicit_terms(parts::Tuple, blk) = (map(K -> _per_block(blk, parent(K)), parts[1]), parts[2])
@inline _per_block(::Nothing, a) = a
@inline _per_block(blk, a) = PerBlock(a)
# The host data of a criterion: as for one state (`_mood_aux`), except the per-slot plateau ranges of `MOODu2` on blocks
_mood_aux(c::MOODCriterion, U, pg::ParticleGrid, dt, blk) = _mood_aux(c, U, pg, dt)
_mood_aux(c::MOODu2, U, pg::ParticleGrid, dt, (ts, blocks, N)::Tuple) = _block_global_ranges!(ts, c, U, blocks, N)

# The criterion with its parameters in the float type `T` of the state, which the stepper converts to when it is built:
# the checks take the parameters and the states in one float type, so a criterion in another one (`MOODu1(1e-3)` or
# `MOODNAD()` with a Float32 equation; the builders convert already) failed in the flag kernel with a MethodError, and
# `MOODsprod` with the message of the plain functor. A criterion in `T` comes back as it is, and so does one without
# real parameters or of another package.
_criterion_precision(c::MOODCriterion, ::Type{T}) where {T} = c
_criterion_precision(c::MOODu1, ::Type{T}) where {T} = MOODu1{T}(c.d)
_criterion_precision(c::MOODu2, ::Type{T}) where {T} = MOODu2{T}(c.d, c.plateau, c.ratio)
_criterion_precision(c::MOODu3, ::Type{T}) where {T} = MOODu3{T}(c.d, c.tolerance, c.gate, c.ratio, c.smooth, c.jump, c.noise)
_criterion_precision(c::MOODk, ::Type{T}) where {T} =
    MOODk{T}(c.d, c.relative, c.relax, c.flat, c.ratio, c.smooth, c.rough, c.relative_wall)
_criterion_precision(c::MOODNAD, ::Type{T}) where {T} = MOODNAD{T}(c.delta0, c.epsilon, c.epsilon2, c.primitive)
_criterion_precision(c::MOODsmin, ::Type{T}) where {T} = MOODsmin{T}(c.tolerance)
_criterion_precision(c::MOODsprod, ::Type{T}) where {T} = MOODsprod{T}(c.beta, c.second, c.scaling)
_criterion_precision(c::OnComponents, ::Type{T}) where {T} = OnComponents(_criterion_precision(c.criterion, T), c.components)
_criterion_precision(c::BeforeImplicit, ::Type{T}) where {T} = BeforeImplicit(_criterion_precision(c.criterion, T))
_criterion_precision(c::ShockOnly, ::Type{T}) where {T} = ShockOnly(_criterion_precision(c.criterion, T), T(c.sigma_v), T(c.sigma_p))
function _mood_precision(mood::MOOD, ::Type{T}) where {T}
    c = _criterion_precision(mood.criterion, T)
    return c === mood.criterion ? mood : MOOD(mood.strategy, c, mood.diagnostics)
end

# What a criterion needs of the equation and the scheme, checked when the stepper is built (inside a kernel there is no
# way to say it)
_is_block_equation(eq) = false
_check_criterion(::MOODCriterion, eq, interp) = nothing
function _check_criterion(c::Union{MOODsmin, MOODsprod, ShockOnly, MOODNAD}, eq, interp)
    name = nameof(typeof(c))
    _needs_whole_state(c) && _is_block_equation(eq) &&
        throw(ArgumentError("$name$(c isa MOODNAD ? " with `primitive = true`" : "") reads the whole state of a particle and is not available on the block pipeline"))
    if c isa ShockOnly
        has_shock_sensor(eq) || throw(ArgumentError("ShockOnly needs `shock_sensor` of the equation, which $(typeof(eq)) does not implement"))
        cached_gradients(interp) === nothing && throw(ArgumentError("ShockOnly needs a scheme with cached gradients (e.g. MUSCL)"))
        _check_criterion(c.criterion, eq, interp)
    elseif c isa MOODsmin
        has_specific_entropy(eq) || throw(ArgumentError("MOODsmin needs `specific_entropy` of the equation (`has_specific_entropy`), which $(typeof(eq)) does not implement"))
    elseif c isa MOODsprod
        has_entropy_density(eq) || throw(ArgumentError("MOODsprod needs `entropy_density` of the equation (`has_entropy_density`), which $(typeof(eq)) does not implement"))
    end
    return nothing
end
_check_criterion(c::BeforeImplicit, eq, interp) = _check_criterion(c.criterion, eq, interp)
function _check_criterion(c::OnComponents, eq::HyperbolicPDE{D, M}, interp) where {D, M}
    _reports_components(c.criterion) ||
        throw(ArgumentError("OnComponents needs a criterion that reports the components it rejects, not $(nameof(typeof(c.criterion)))"))
    _is_block_equation(eq) &&
        throw(ArgumentError("OnComponents selects components of the whole state of a particle and is not available on the block pipeline"))
    all(m -> 1 <= m <= M, c.components) ||
        throw(ArgumentError("OnComponents: the components $(c.components) are not within 1:$M"))
    return _check_criterion(c.criterion, eq, interp)
end
