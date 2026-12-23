# --- Particle adaptivity builder ---
"""
    build_adaptivity(adapt_conf, context) -> Union{ParticleAdaptivity, Nothing}

`Adapt` namespace. `nothing` unless `:enabled` is `true`; then a [`ParticleAdaptivity`](@ref) with the
optional keys `:max_gap` and `:clearance` (by the dimension: 1.6 and 0.7 up to 2-D), `:min_gap` (0.5), `:samples_per_dx` (2),
`:exclude_reduced_order` (`true`), `:max_events` (unlimited) and `:max_rounds` (8), see [Particle insertion and merging](@ref).
On a moving grid (`context[:Grid]`) the adaptivity re-estimates the volumes with
`context[:VolumeEstimator]` (set by [`build_particle_grid`](@ref); `ShepardVolumes()` if absent, as in
[`build_timestepper`](@ref)), the estimator the time stepper uses, so the remap's conservation survives the
next volume update. The builder reads the context without mutating it. If the context already holds
`context[:Scheme]`, enabled adaptivity rejects a MUSCL scheme using conservative plain weights.
"""
function build_adaptivity end

function build_adaptivity(conf::Dict, context::Dict)
    get(conf, :enabled, false) || return nothing
    scheme = get(context, :Scheme, nothing)
    w = _scheme_flux(scheme)
    w isa WallFaces && w.handback !== nothing && _handback_error("particle adaptivity is unsupported")
    if scheme isa MUSCL && scheme.projection_grid !== nothing
        _no_projection("requires particle adaptivity to be disabled")
    end
    T = real_type(context)
    pg = get(context, :Grid, nothing)
    pg isa ParticleGrid && _check_handback_adaptivity(pg)
    # a moving interior (grid mover): the stepper re-estimates volumes, the remap must use the same estimator; a static
    # cloud with moving pieces keeps the remap's volumes (estimators integrate the region at t = 0 and are refused)
    moving = pg isa ParticleGrid && !(pg.mover isa NoGridMover)
    return ParticleAdaptivity(T;
        max_gap               = get(conf, :max_gap, nothing),      # (by the dimension, see `ParticleAdaptivity`)
        min_gap               = get(conf, :min_gap, 0.5),
        clearance             = get(conf, :clearance, nothing),
        samples_per_dx        = get(conf, :samples_per_dx, 2),
        exclude_reduced_order = get(conf, :exclude_reduced_order, true),
        max_events            = get(conf, :max_events, typemax(Int)),
        max_rounds            = get(conf, :max_rounds, 8),
        volume_estimator      = moving ? get(context, :VolumeEstimator, ShepardVolumes()) : nothing)   # the stepper's default
end
