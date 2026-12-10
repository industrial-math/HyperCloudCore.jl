# --- Limiter Builder ---
"""
    build_limiter(limiter_conf, context) -> AbstractSlopeLimiter
    build_limiter(::Val{name}, limiter_conf, context)

`Limiter` namespace. Selector `:name` (default `:none`): `:none` (`NoLimiter()`), `:minmod`,
`:superbee` (1-D only), `:VK` (Venkatakrishnan) or `:BJ` (Barth–Jespersen). Every limiter except `:none`
requires `:mode` (`:hard` limits all reconstruction coefficients, `:soft` only the first-order ones). See
[MUSCL Reconstruction and Limiting](@ref).
"""
function build_limiter end

function build_limiter(limiter_conf::Dict, context::Dict)
    name = get(limiter_conf, :name, :none)::Symbol
    return build_limiter(Val(name), limiter_conf, context)
end

build_limiter(name::Val, conf::Dict, context::Dict) = error("Unknown Limiter: $(typeof(name))")

function _limiter_mode(conf)
    mode = conf[:mode]
    (mode === :hard || mode === :soft) ||
        throw(ArgumentError(":Limiter_mode must be :hard or :soft, got $(repr(mode))"))
    return mode
end

function build_limiter(::Val{:none}, conf::Dict, context::Dict)
    haskey(conf, :mode) && _limiter_mode(conf)
    return NoLimiter()
end
build_limiter(::Val{:minmod}, conf::Dict, context::Dict) = MinmodLimiter(_limiter_mode(conf))
build_limiter(::Val{:superbee}, conf::Dict, context::Dict) = SuperbeeLimiter(_limiter_mode(conf))
build_limiter(::Val{:VK}, conf::Dict, context::Dict) = VenkatakrishnanLimiter(_limiter_mode(conf))
build_limiter(::Val{:BJ}, conf::Dict, context::Dict) = BarthJespersenLimiter(_limiter_mode(conf))
