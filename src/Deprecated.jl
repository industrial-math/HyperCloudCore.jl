# Deprecated names, kept for one release. Each old name still answers its callers (with a deprecation warning), and the
# default of its replacement falls back on the old hook, so that an equation or a scheme that still implements the old
# name keeps working. Those fallbacks run inside kernels, where nothing can warn: `_warn_deprecated_hooks`, called when
# a stepper is built, warns about them instead.

export velocity, block_velocity, has_entropy, _extract_order, _divergence_degree, _order_reach

# Whether `f` has a method for the argument types `S` other than its generic one (the method for `G`). Host-only.
_overrides(f, S::Type{<:Tuple}, G::Type{<:Tuple}) = which(f, S) !== which(f, G)

# -------------------------------------------------------------------------
# velocity → wave_speed
# -------------------------------------------------------------------------
const _SPEED_SIG = Tuple{HyperbolicPDE, State, Int}

"""
    velocity(eq::HyperbolicPDE, U::State, d::Int) -> SMatrix{1, 1, T}

Deprecated, use [`wave_speed`](@ref)`(eq, U, d)`: `velocity` was the `M × M` flux Jacobian, of which every scheme read
only the entry `[1, 1]`. An equation that implements `velocity` still works ([`wave_speed`](@ref) falls back on it);
for one that implements `wave_speed` (scalar), `velocity` returns that speed as a `1 × 1` matrix.
"""
function velocity(eq::HyperbolicPDE{D, M, T}, U::State, d::Int) where {D, M, T}
    (M == 1 && _overrides(wave_speed, Tuple{typeof(eq), typeof(U), Int}, _SPEED_SIG)) ||
        error("`wave_speed` not implemented for $(typeof(eq))")
    Base.depwarn("`velocity(eq, U, d)` is deprecated, use the scalar `wave_speed(eq, U, d)`", :velocity)
    return SMatrix{1, 1, T}(wave_speed(eq, U, d))
end

"""
    block_velocity(eq::HyperbolicPDE, U::State, d::Int, b::Int) -> SMatrix{1, 1, T}

Deprecated, use [`block_wave_speed`](@ref)`(eq, U, d, b)`. An equation that implements `block_velocity` still works
(`block_wave_speed` falls back on it); the default is the equation's own [`wave_speed`](@ref) as a `1 × 1` matrix.
"""
@inline block_velocity(eq::HyperbolicPDE, U::State, d::Int, b::Int) = SMatrix{1, 1}(wave_speed(eq, U, d))

# -------------------------------------------------------------------------
# has_entropy → has_specific_entropy, has_entropy_density
# -------------------------------------------------------------------------
"""
    has_entropy(eq) -> Bool

Deprecated, use [`has_specific_entropy`](@ref) (for [`MOODsmin`](@ref)) and [`has_entropy_density`](@ref) (for
[`MOODsprod`](@ref)): `has_entropy` declared both hooks at once. An equation that still declares `has_entropy(eq) = true`
has both traits; for one that declares the new traits, `has_entropy` is `true` where both are.
"""
function has_entropy(eq)
    Base.depwarn("`has_entropy` is deprecated, use `has_specific_entropy` and `has_entropy_density`", :has_entropy)
    return has_specific_entropy(eq) && has_entropy_density(eq)
end

# The default of the new traits: an equation that declares the old one (host-only, like the traits)
_declares_entropy(eq) = _overrides(has_entropy, Tuple{typeof(eq)}, Tuple{Any}) && has_entropy(eq)

# -------------------------------------------------------------------------
# The exported underscore names of the scheme contract: scheme_order, divergence_degree, order_reach
# -------------------------------------------------------------------------
"""
    _extract_order(interp::DivergenceInterpolator) -> Int

Deprecated, use [`scheme_order`](@ref). A scheme that implements `_extract_order` still works (`scheme_order` falls
back on it).
"""
function _extract_order(g::DivergenceInterpolator)
    _overrides(scheme_order, Tuple{typeof(g)}, Tuple{DivergenceInterpolator}) ||
        error("`scheme_order` not implemented for $(typeof(g))")
    Base.depwarn("`_extract_order` is deprecated, use `scheme_order`", :_extract_order)
    return scheme_order(g)
end

"""
    _divergence_degree(interp::DivergenceInterpolator) -> Int

Deprecated, use [`divergence_degree`](@ref). A scheme that implements `_divergence_degree` still works
(`divergence_degree` falls back on it).
"""
function _divergence_degree(g::DivergenceInterpolator)
    Base.depwarn("`_divergence_degree` is deprecated, use `divergence_degree`", :_divergence_degree)
    return divergence_degree(g)
end

"""
    _order_reach(interp::DivergenceInterpolator, strategy::MOODStrategy) -> Int

Deprecated, use [`order_reach`](@ref). A scheme that implements `_order_reach` still works (`order_reach` falls back
on it).
"""
function _order_reach(g::DivergenceInterpolator, s::MOODStrategy)
    Base.depwarn("`_order_reach` is deprecated, use `order_reach`", :_order_reach)
    return order_reach(g, s)
end

# -------------------------------------------------------------------------
# The warnings for the hooks an equation or a scheme still implements under their old names
# -------------------------------------------------------------------------
_deprecated_hook(old, new, of) =
    Base.depwarn("`$old` is deprecated, implement `$new` for $of instead (it falls back on `$old` for now)", :GeneralRKTimeStepper)

function _warn_deprecated_hooks(eq::HyperbolicPDE{D, M, T}, interp, strategy) where {D, M, T}
    S = Tuple{typeof(eq), State{M, T}, Int}
    _overrides(velocity, S, _SPEED_SIG) && !_overrides(wave_speed, S, _SPEED_SIG) &&
        _deprecated_hook("velocity(eq, U, d)", "wave_speed(eq, U, d)", typeof(eq))
    _overrides(has_entropy, Tuple{typeof(eq)}, Tuple{Any}) &&
        _deprecated_hook("has_entropy(eq)", "has_specific_entropy(eq) and has_entropy_density(eq)", typeof(eq))
    _warn_deprecated_block_hooks(eq)
    if interp isa DivergenceInterpolator
        G = Tuple{DivergenceInterpolator}
        _overrides(_extract_order, Tuple{typeof(interp)}, G) && !_overrides(scheme_order, Tuple{typeof(interp)}, G) &&
            _deprecated_hook("_extract_order(interp)", "scheme_order(interp)", typeof(interp))
        _overrides(_divergence_degree, Tuple{typeof(interp)}, G) && !_overrides(divergence_degree, Tuple{typeof(interp)}, G) &&
            _deprecated_hook("_divergence_degree(interp)", "divergence_degree(interp)", typeof(interp))
        R = Tuple{DivergenceInterpolator, MOODStrategy}
        S = Tuple{typeof(interp), typeof(strategy)}
        _overrides(_order_reach, S, R) && !_overrides(order_reach, S, R) &&
            _deprecated_hook("_order_reach(interp, strategy)", "order_reach(interp, strategy)", typeof(interp))
    end
    return nothing
end

_warn_deprecated_block_hooks(eq) = nothing
function _warn_deprecated_block_hooks(w::BlockOf{D, W, T}) where {D, W, T}
    S, G = Tuple{typeof(w.eq), State{W, T}, Int, Int}, Tuple{HyperbolicPDE, State, Int, Int}
    _overrides(block_velocity, S, G) && !_overrides(block_wave_speed, S, G) &&
        _deprecated_hook("block_velocity(eq, U, d, b)", "block_wave_speed(eq, U, d, b)", typeof(w.eq))
    return nothing
end
