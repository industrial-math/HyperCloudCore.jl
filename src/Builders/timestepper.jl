"""
    build_timestepper(context; time_conf = Dict()) -> GeneralRKTimeStepper

Requires `context[:Equation]`, `[:Scheme]`, `[:MOOD]`, `[:Tableau]`, `[:ExplicitSources]`,
`[:ImplicitSources]`. Optional `Time` keys: `full_search_per_stage`, `mood_substeps`
(default `true`: MOOD checks the Euler substeps of an SSP tableau, see [`GeneralRKTimeStepper`](@ref));
the volume estimator comes from `context[:VolumeEstimator]` if set (otherwise the stepper default),
the stage buffers live on `storage_type(context)`. With `context[:MemoryLimit]` (bytes) the buffers of
the grid, the scheme and the stepper are reserved under that limit (`reserve!`, with the optional
`context[:MemoryTolerance]` and `context[:SlotsPerParticle]`); the reservation is stored in
`context[:Memory]`.
"""
function build_timestepper end

function build_timestepper(context::Dict; time_conf::Dict = Dict{Symbol, Any}())
    # (removed: it restored the maximum order before every stage, had no test and no user; ignoring the key would
    # silently change what a configuration asks for)
    haskey(time_conf, :reset_orders_per_stage) &&
        throw(ArgumentError("the `Time` key `reset_orders_per_stage` has been removed: orders lowered by MOOD stay lowered for the rest of the step"))
    kwargs = (; full_search_per_stage  = get(time_conf, :full_search_per_stage, false)::Bool,
                mood_substeps          = get(time_conf, :mood_substeps, true)::Bool,
                storage                = storage_type(context))
    if haskey(context, :VolumeEstimator)
        kwargs = (; kwargs..., volume_estimator = context[:VolumeEstimator])
    end
    ts = GeneralRKTimeStepper(
        context[:Equation], context[:Scheme], context[:MOOD],
        context[:ExplicitSources], context[:ImplicitSources], context[:Tableau]::IMEXButcherTableau;
        kwargs...)
    if haskey(context, :MemoryLimit)
        pg = context[:Grid]::ParticleGrid
        rkw = (; limit = context[:MemoryLimit]::Integer)
        haskey(context, :MemoryTolerance)  && (rkw = (; rkw..., tolerance = context[:MemoryTolerance]::Real))
        haskey(context, :SlotsPerParticle) && (rkw = (; rkw..., slots_per_particle = context[:SlotsPerParticle]::Real))
        context[:Memory] = reserve!(pg, ts, context[:Scheme]; rkw...)
    end
    return ts
end
