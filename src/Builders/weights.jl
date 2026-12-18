# =========================================================================
# MODULAR WEIGHT BUILDER
# =========================================================================

"""
    build_weights(weight_conf, context) -> MLSWeightFunction
    build_weights(::Val{name}, weight_conf, context)

`Weight` namespace. Selector `:name`: `:exponential` ([`ExponentialWeightFunction`](@ref)) or `:inverse`
([`InverseWeightFunction`](@ref)). `:exponential` requires the shape parameter `:alpha`; `:inverse` has none (an
`:alpha` given with it is ignored with a one-time deprecation warning, so that saved configurations keep working and
keep their parameter hash). `:range` (required) is
the support radius in multiples of `context[:max_dx]` (set by [`build_particle_grid`](@ref), which calls this
builder); the absolute radius is stored in `context[:interp_range]`.

Add a weight function with a method `build_weights(::Val{:my_weight}, weight_conf, context)`.
"""
function build_weights end

function build_weights(weight_conf::Dict, context::Dict)
    if !haskey(weight_conf, :name)
        error("Weight configuration must include a strictly typed :name Symbol (e.g., :exponential, :inverse).")
    end
    if !haskey(weight_conf, :range)
        error("Weight configuration must include a strictly typed :range parameter for the interpolation scaling factor.")
    end
    
    weight_name = weight_conf[:name]::Symbol
    
    # Extract dependencies from the context
    T = real_type(context)
    max_dx = context[:max_dx]::T
    
    # Compute the absolute interpolation range directly in the weight builder
    # and save it to the context for standard API retrieval
    context[:interp_range] = T(weight_conf[:range]) * max_dx
    
    return build_weights(Val(weight_name), weight_conf, context)
end

# Generic fallback
build_weights(name::Val, weight_conf::Dict, context::Dict) = error("Unknown weight function: $(typeof(name))")

# --- Specific Weight Builders ---
function build_weights(::Val{:exponential}, weight_conf::Dict, context::Dict)
    T = real_type(context)
    interp_range = context[:interp_range]::T
    
    # Explicitly require alpha (no defaults!)
    alpha = T(weight_conf[:alpha])
    return ExponentialWeightFunction(alpha, interp_range)
end

function build_weights(::Val{:inverse}, weight_conf::Dict, context::Dict)
    T = real_type(context)
    interp_range = context[:interp_range]::T
    
    # The inverse kernel has no shape parameter: an `:alpha` (required up to 0.11, never used) is ignored
    haskey(weight_conf, :alpha) &&
        @warn "Weight configuration: `:alpha` has no effect on the `:inverse` weight and is deprecated; it is ignored " *
              "(drop it from the configuration)." maxlog=1 _id=:inverse_weight_alpha
    return InverseWeightFunction(interp_range)
end