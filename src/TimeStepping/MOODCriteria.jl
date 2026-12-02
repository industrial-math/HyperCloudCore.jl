export MOODNAD, MOODsmin, MOODsprod, BeforeImplicit, ShockOnly

# =========================================================================
# CRITERIA FROM THE LITERATURE
# =========================================================================
# Detectors of other a posteriori limiters as MOOD criteria, to compare `MOODu3` and `MOODk` against. Each states what
# it takes from its source and what is this implementation's reading of it.

# What a criterion asks of the flag pass besides the states (traits; `_needs_scale` is in MOOD.jl):
# the implicit increment of the candidate,
_needs_implicit(::MOODCriterion) = false
_needs_implicit(::MOODk) = true
# the scheme's gradient cache at the reference stage (the block pipeline regathers it per block before the flag pass),
_reads_gradients(::MOODCriterion) = false
_reads_gradients(::Union{MOODu2, MOODu3, MOODk}) = true
# the whole state of a particle at once (a quantity across its components: not available per block of a block state)
_needs_whole_state(::MOODCriterion) = false

"""
    MOODNAD(delta0 = 1e-4; epsilon = 1e-3) <: MOODCriterion

The relaxed discrete maximum principle of the a posteriori subcell limiters (the "numerical admissibility detection"
of Dumbser, Zanotti, Loubère, Diot, J. Comput. Phys. 278 (2014) 47–75; the same form in the detectors of
Boscheri–Dumbser and of Macca–Boscarino). A component of the candidate is accepted if

    min − δ ≤ U* ≤ max + δ,        δ = max(delta0, epsilon · (max − min)),

with the extrema of the previous stage over the stencil; the particle is flagged if one component is not.

`delta0` is absolute, in the units of the state: the papers use `1e-4` (and `epsilon = 1e-3`) for states of order one.
It is what accepts the noise of a nearly constant component, and it has no natural value for a state whose components
differ by orders of magnitude (a distribution function); with `delta0 = 0` only round-off of the bounds is accepted.
There is no smooth-extremum test. Reads nothing but the states: every pipeline and backend.
"""
struct MOODNAD{T} <: MOODCriterion
    delta0::T
    epsilon::T
end
MOODNAD(delta0::T = 1e-4; epsilon::Real = 1e-3) where {T <: Real} = MOODNAD{T}(delta0, T(epsilon))

@inline function _nad_check(c::MOODNAD{T}, rho_i::State{M, T}, nb_slice, newRho::State{M, T}, neighbour_fs, ev) where {M, T}
    minU, maxU = findLocalExtrema(rho_i, nb_slice, neighbour_fs)
    flagged = false
    for m in 1:M
        r = maxU[m] - minU[m]
        v = max(newRho[m] - maxU[m], minU[m] - newRho[m], zero(T))
        τ = max(c.delta0, c.epsilon * r)
        thr = (8 * eps(T)) * max(abs(minU[m]), abs(maxU[m]))        # round-off of the bounds is not a violation
        if v > max(τ, thr)
            ev = _note(ev, m, MOOD_DMP | MOOD_EXTREMUM_OFF | (τ <= zero(T) ? MOOD_NO_TOLERANCE : 0x0000), v, minU[m], maxU[m],
                       abs(rho_i[m]), τ, thr)
            ev === nothing && return true, nothing
            flagged = true
        end
    end
    return flagged, ev
end
(m::MOOD{<:MOODStrategy, MOODNAD{T}})(
    g::DivergenceInterpolator, p_idx::Int, rho_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    newRho::State{M, T}, pg::ParticleGrid{D, M, T}, U_prev::AbstractVector{State{M, T}}
) where {D, M, T} = first(_nad_check(m.criterion, rho_i, nb_slice, newRho, neighbour_states(U_prev, pg), nothing))
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODNAD}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _nad_check(mood.criterion, rho_i, nb_slice, cand, neighbour_states(U_prev, pg), ev)

"""
    BeforeImplicit(criterion) <: MOODCriterion

The criterion applied to the candidate without the implicit increment of its stage: the state after the transport and
the explicit terms, before the implicit solve. This is the check of Willems, Klar, Russo, Samaey, Tiwari (meshless MUSCL
for the BGK equation, arXiv:2512.11598), who test the discrete maximum principle on the transported distribution before
the collision ("the transport in the BGK equation is scalar and linear"); with `MOODu1` it is their criterion at second
order, with `MOODu2` (`plateau = 0`) the one with Diot's smooth-extremum test.

The stepper hands the wrapper the implicit source `K` of the stage and its coefficient `c` (the candidate minus `c K`
is what is checked); for an explicit tableau, without implicit sources, or called as a plain functor it is the
criterion itself. Around `MOODk` the tolerance for the implicit increment is off (there is no increment left to
tolerate). The admissibility check (PAD) stays on the full candidate.

`MOODk` with `relax = 1` accepts whatever this check around `MOODk` accepts (the violation of the candidate is at most
that of the transported state plus `|c K|`), not the other way round.
"""
struct BeforeImplicit{C <: MOODCriterion} <: MOODCriterion
    criterion::C
end
_needs_implicit(::BeforeImplicit) = true
_needs_scale(c::BeforeImplicit) = _needs_scale(c.criterion)
_reads_gradients(c::BeforeImplicit) = _reads_gradients(c.criterion)
_needs_whole_state(c::BeforeImplicit) = _needs_whole_state(c.criterion)

# `aux` of the wrapper: `(aux of the criterion, K, c)`; `nothing` for the plain functor
@inline _inner_aux(::Nothing) = nothing
@inline _inner_aux(aux::Tuple) = aux[1]
@inline _explicit_part(::Nothing, p, cand) = cand
@inline _explicit_part(aux::Tuple{Any, Nothing, Any}, p, cand) = cand
@inline _explicit_part(aux::Tuple, p, cand) = @inbounds cand - aux[3] * aux[2][p]
@inline _inner_mood(mood::MOOD) = MOOD(mood.strategy, mood.criterion.criterion, mood.diagnostics)

(m::MOOD{<:MOODStrategy, <:BeforeImplicit})(g::DivergenceInterpolator, p_idx::Int, rho_i::State, nb_slice::OrdinalRange{Int, Int},
                                            newRho::State, pg::ParticleGrid, U_prev::AbstractVector) =
    _inner_mood(m)(g, p_idx, rho_i, nb_slice, newRho, pg, U_prev)
@inline _criterion_check(mood::MOOD{<:MOODStrategy, <:BeforeImplicit}, interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev) =
    _criterion_check(_inner_mood(mood), interp, p, rho_i, nb_slice, _explicit_part(aux, p, cand), pg, U_prev, _inner_aux(aux), eq, ev)

"""
    ShockOnly(criterion; sigma_v = 0.05, sigma_p = 0.1) <: MOODCriterion

The criterion only where the flow is compressed across a pressure jump; everywhere else the candidate is accepted
without it. This is the compressibility–shock detection of GP-MOOD (Bourgeois, Lee, J. Comput. Phys. 471 (2022)), which
accepts a candidate without the discrete maximum principle "if the candidate solution does not reside inside a strong
shock", from the divergence of the velocity and the pressure gradient.

The sensor is [`shock_sensor`](@ref)`(eq, U_i, ∇U_i)` of the reference state with the gradient the scheme cached,
`(−div u / c, |∇p| / p)`; the criterion is asked where

    h · (−div u) / c > sigma_v      and      h · |∇p| / p > sigma_p

(`h` the particle spacing). The dimensionless form and the default thresholds are this implementation's: the paper's
thresholds `σ_v`, `σ_p` are tunable and its normalisation was not available here, so calibrate them before quoting a
comparison. A contact is no shock to the sensor (no pressure jump): what the criterion would hold there is let through.
Needs an equation with a shock sensor ([`has_shock_sensor`](@ref)) and a scheme with cached gradients; reads the whole
state of a particle, so it is not available on the block pipeline. The admissibility check (PAD) stays as it is.
"""
struct ShockOnly{C <: MOODCriterion, T} <: MOODCriterion
    criterion::C
    sigma_v::T
    sigma_p::T
end
ShockOnly(criterion::MOODCriterion; sigma_v::Real = 0.05, sigma_p::Real = 0.1) =
    ShockOnly(criterion, promote(float(sigma_v), float(sigma_p))...)
_needs_implicit(c::ShockOnly) = _needs_implicit(c.criterion)
_needs_scale(c::ShockOnly) = _needs_scale(c.criterion)
_reads_gradients(::ShockOnly) = true
_needs_whole_state(::ShockOnly) = true

(m::MOOD{<:MOODStrategy, <:ShockOnly})(args...) =
    throw(ArgumentError("ShockOnly needs the equation: it is checked by the stepper, not as a plain functor"))
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:ShockOnly}, interp, p, rho_i::State{M, T}, nb_slice, cand, pg, U_prev, aux, eq, ev) where {M, T}
    c = mood.criterion
    @inbounds G = cached_gradients(interp)[p]
    compression, jump = shock_sensor(eq, rho_i, G)
    h = minimum(pg.meta.dx)
    (h * compression > T(c.sigma_v) && h * jump > T(c.sigma_p)) || return false, ev
    return _criterion_check(_inner_mood(mood), interp, p, rho_i, nb_slice, cand, pg, U_prev, aux, eq, ev)
end

"""
    MOODsmin(tolerance = 0) <: MOODCriterion

The minimum principle of the specific entropy: the candidate is flagged if

    s(U*) < min_j s(U_j) − tolerance

over the particle and its stencil at the previous stage, with `s` = [`specific_entropy`](@ref)`(eq, U)`. For the Euler
equations this is the one local bound an exact solution satisfies in any set of variables (Tadmor 1986; the convex
limiting of Guermond, Nazarov, Popov, Tomas 2018 enforces it), and an entropy-based a posteriori test in the spirit of
the entropy-preserving MOOD of Berthon and Desveaux (e-MOOD), which checks discrete entropy inequalities; it is not
their test in detail. It replaces the maximum principle on the conserved variables: smooth compression, vortices and
shear layers do not lower the entropy, a new extremum that does is rejected. Nothing bounds the density at a contact or the state where the entropy is uniform (a rarefaction into
gas of the same entropy), so use it with the admissibility check and compare, do not rely on it alone.

`tolerance` is absolute, in the units of `s` (which is `log(p / ρ^γ)` for HyperCloud's ideal gas); round-off of the
bound is always accepted. Needs an equation with an entropy ([`has_specific_entropy`](@ref)) and reads the whole state
of a particle: not available on the block pipeline. For a kinetic model the entropy is that of its moments, and the
principle is that of its Euler limit.
"""
struct MOODsmin{T} <: MOODCriterion
    tolerance::T
end
MOODsmin() = MOODsmin(0.0)
_needs_whole_state(::MOODsmin) = true

"""
    MOODsprod(beta) <: MOODCriterion

An entropy-production detector: the candidate is flagged if its specific entropy differs from that of the particle at
the previous stage by more than `beta` per particle spacing,

    |s(U*) − s(U_i)| / h > beta,

`s` = [`specific_entropy`](@ref)`(eq, U)`, `h` the particle spacing. This is the indicator of eMOOD (Umiński,
Tsoutsanis, Sheikh Al-Shabab, Dawes, arXiv:2610.20133) as its summary states it, `|S(U*) − S(Uⁿ)| / h̄ > β`, which there
replaces the relaxed maximum principle. Which entropy the paper takes, its `h̄` on unstructured cells and its values
of `β` were not available here: this is the form with the specific entropy and the particle spacing, and `beta` has no
default. Check it against the paper before quoting a comparison.

In smooth flow the entropy of a particle changes by the advection of its gradient, `Δt |u·∇s|`, so the indicator is a
bound on the entropy jump a particle sees per step; an isentropic kink (the head of a rarefaction) is invisible to it.
Needs an equation with an entropy ([`has_specific_entropy`](@ref)) and the whole state: not on the block pipeline.
"""
struct MOODsprod{T} <: MOODCriterion
    beta::T
end
_needs_whole_state(::MOODsprod) = true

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
@inline function _criterion_check(mood::MOOD{<:MOODStrategy, <:MOODsprod}, interp, p, rho_i::State{M, T}, nb_slice, cand, pg, U_prev, aux, eq, ev) where {M, T}
    ds = abs(specific_entropy(eq, cand) - specific_entropy(eq, rho_i))
    flagged = !(ds <= T(mood.criterion.beta) * minimum(pg.meta.dx))
    return flagged, (flagged ? _note_reason(ev, MOOD_ENTROPY) : ev)
end

# What the flag pass hands a criterion (`aux` of `_criterion_check`): the scales and the implicit increment of `MOODk`,
# the host data of `_mood_aux`, and for the wrapper its own criterion's with the implicit increment
_check_aux(c::MOODCriterion, work, U, pg::ParticleGrid, dt, implicit) =
    _needs_scale(c) ? _kinetic_aux(work, implicit, pg) : _mood_aux(c, U, pg, dt)
_check_aux(c::ShockOnly, work, U, pg::ParticleGrid, dt, implicit) = _check_aux(c.criterion, work, U, pg, dt, implicit)
_check_aux(c::BeforeImplicit, work, U, pg::ParticleGrid{D, M, T}, dt, implicit) where {D, M, T} =
    (_check_aux(c.criterion, work, U, pg, dt, nothing), _implicit_pair(implicit, T)...)
_implicit_pair(::Nothing, ::Type{T}) where {T} = (nothing, zero(T))
_implicit_pair(implicit::Tuple, ::Type{T}) where {T} = (parent(implicit[1]), T(implicit[2]))

# What a criterion needs of the equation and the scheme, checked when the stepper is built (inside a kernel there is no
# way to say it)
_is_block_equation(eq) = false
_check_criterion(::MOODCriterion, eq, interp) = nothing
function _check_criterion(c::Union{MOODsmin, MOODsprod, ShockOnly}, eq, interp)
    name = nameof(typeof(c))
    _is_block_equation(eq) &&
        throw(ArgumentError("$name reads the whole state of a particle and is not available on the block pipeline"))
    if c isa ShockOnly
        has_shock_sensor(eq) || throw(ArgumentError("ShockOnly needs `shock_sensor` of the equation, which $(typeof(eq)) does not implement"))
        has_cached_gradients(interp) || throw(ArgumentError("ShockOnly needs a scheme with cached gradients (e.g. MUSCL)"))
        _check_criterion(c.criterion, eq, interp)
    else
        has_specific_entropy(eq) || throw(ArgumentError("$name needs `specific_entropy` of the equation, which $(typeof(eq)) does not implement"))
    end
    return nothing
end
_check_criterion(c::BeforeImplicit, eq, interp) = _check_criterion(c.criterion, eq, interp)
