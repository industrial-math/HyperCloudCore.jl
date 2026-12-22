# --- Main Scheme Builder ---
"""
    build_scheme(scheme_conf, context) -> DivergenceInterpolator
    build_scheme(::Val{name}, scheme_conf, context)

`Scheme` namespace. Requires `real_type(context)`, `[:D]` and `[:M]`. Selector `:name`:

| `:name` | Scheme | Also reads |
|:--|:--|:--|
| `:MUSCL` | [`MUSCL`](@ref) | `context[:Flux]`, `context[:Limiter]`, `:streamed`, `:moment_correction` and `:conservative_plain_weights` (default `false`) |
| `:Upwind` | [`UpwindDivergence`](@ref) | `context[:Flux]`; `:upwind_alg_nd` (`:Classic`, `:Tiwari` or `:Praveen`) |
| `:Central` | [`CentralDivergence`](@ref) | |
| `:WENO` | [`WENO`](@ref) | |

All take the consistency order `:order` (required) and the divergence order `:MLS_order` (the `div_order`
keyword, default 0: follow the particle's order). The MUSCL builder allocates on [`storage_type`](@ref)`(context)`.
When assembling a run with conservative plain weights, pass earlier builder results in a `Dict{Symbol, Any}`:
if adaptivity was built first, supply it as `context[:Adaptivity]`; if the scheme was built first, supply it as
`context[:Scheme]` to [`build_adaptivity`](@ref).
If `context[:Flux]` uses `shared_wall_tags`, choose `:MUSCL`.

Add a scheme with a method `build_scheme(::Val{:my_scheme}, scheme_conf, context)` returning a
[`DivergenceInterpolator`](@ref) (see [API Contracts](@ref)).
"""
function build_scheme end

function build_scheme(conf::Dict, context::Dict)
    name = conf[:name]::Symbol
    name === :MUSCL || _check_shared_wall_scheme(get(context, :Flux, nothing), name)
    return build_scheme(Val(name), conf, context)
end

build_scheme(name::Val, conf::Dict, context::Dict) = error("Unknown Scheme: $(typeof(name))")

# What every scheme builder reads: the float type, `D`, `M`, the consistency order `:order` (required) and the
# divergence order `:MLS_order` (default 0)
_scheme_basics(conf::Dict, context::Dict) =
    (real_type(context), context[:D]::Int, context[:M]::Int, conf[:order]::Int, get(conf, :MLS_order, 0)::Int)

function build_scheme(::Val{:MUSCL}, conf::Dict, context::Dict)
    T, D, M, order, div_order = _scheme_basics(conf, context)
    streamed = get(conf, :streamed, false)::Bool
    moment_correction = get(conf, :moment_correction, false)::Bool
    projection = get(conf, :conservative_plain_weights, false)::Bool
    pg = get(context, :Grid, nothing)
    flux = context[:Flux]
    if flux isa WallFaces && flux.handback !== nothing
        order == 2 && streamed || _handback_error("requires streamed MUSCL2 without moment correction")
        get(context, :Adaptivity, nothing) === nothing || _handback_error("particle adaptivity is unsupported")
    elseif pg isa ParticleGrid
        _check_unwrapped_handback(pg)
    end
    if projection
        get(context, :Adaptivity, nothing) === nothing || _no_projection("requires particle adaptivity to be disabled")
        pg isa ParticleGrid && _is_moving(pg) && _no_projection("requires a static grid and stationary wall geometry")
    end
    return MUSCL(T, D, M, order, context[:Limiter], flux; div_order = div_order, storage = storage_type(context),
                 streamed = streamed, moment_correction = moment_correction, conservative_plain_weights = projection)
end

function build_scheme(::Val{:Upwind}, conf::Dict, context::Dict)
    pg = get(context, :Grid, nothing)
    pg isa ParticleGrid && _check_unwrapped_handback(pg)
    get(conf, :conservative_plain_weights, false) && _no_projection("requires the cached linear divergence fit of streamed MUSCL")
    T, D, M, order, div_order = _scheme_basics(conf, context)
    alg = conf[:upwind_alg_nd]
    alg isa Symbol && alg in (:Classic, :Tiwari, :Praveen) ||
        throw(ArgumentError(":upwind_alg_nd must be :Classic, :Tiwari or :Praveen, got $(repr(alg))"))
    alg === :Tiwari && M != 1 && throw(ArgumentError(":upwind_alg_nd = :Tiwari requires a scalar equation"))
    alg === :Praveen && (D != 2 || M != 1) &&
        throw(ArgumentError(":upwind_alg_nd = :Praveen requires a two-dimensional scalar equation"))
    return UpwindDivergence(T, D, M, order, alg, context[:Flux]; div_order = div_order)
end

function build_scheme(::Val{:Central}, conf::Dict, context::Dict)
    get(conf, :conservative_plain_weights, false) && _no_projection("requires the cached linear divergence fit of streamed MUSCL")
    _check_shared_wall_scheme(get(context, :Flux, nothing), :Central)
    T, D, M, order, div_order = _scheme_basics(conf, context)
    scheme = CentralDivergence(T, D, M, order; div_order = div_order)
    _warn_discarded_wall_faces(:Central, get(context, :Flux, nothing), get(context, :Grid, nothing))
    return scheme
end

function build_scheme(::Val{:WENO}, conf::Dict, context::Dict)
    get(conf, :conservative_plain_weights, false) && _no_projection("requires the cached linear divergence fit of streamed MUSCL")
    _check_shared_wall_scheme(get(context, :Flux, nothing), :WENO)
    T, D, M, order, div_order = _scheme_basics(conf, context)
    scheme = WENO(T, D, M, order; div_order = div_order)
    _warn_discarded_wall_faces(:WENO, get(context, :Flux, nothing), get(context, :Grid, nothing))
    return scheme
end

# --- Flux Builder ---
"""
    build_flux(flux_conf, context) -> NumericalFluxFunction
    build_flux(::Val{name}, flux_conf, context)

`Flux` namespace. Selector `:name`: `:Rusanov` ([`RusanovFlux`](@ref)), `:AlignedRusanov` ([`AlignedRusanovFlux`](@ref)) or `:Upwind` ([`UpwindFlux`](@ref)).
"""
function build_flux end

function build_flux(flux_conf::Dict, context::Dict)
    name = flux_conf[:name]::Symbol
    return build_flux(Val(name), flux_conf, context)
end

build_flux(name::Val, conf::Dict, context::Dict) = error("Unknown Flux: $(typeof(name))")
build_flux(::Val{:Rusanov}, conf::Dict, context::Dict) = RusanovFlux()
build_flux(::Val{:AlignedRusanov}, conf::Dict, context::Dict) = AlignedRusanovFlux()
build_flux(::Val{:Upwind}, conf::Dict, context::Dict)  = UpwindFlux()
