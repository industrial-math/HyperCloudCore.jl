# --- Grid Mover Builder ---
"""
    build_mover(grid_conf, context) -> GridMover
    build_mover(::Val{name}, grid_conf, context)

`Grid` namespace. Selector `:mover` (default `:none`):

| `:mover` | Mover | Keys |
|:--|:--|:--|
| `:none` | [`NoGridMover`](@ref) | |
| `:lagrangian` | [`LagrangianMover`](@ref) | |
| `:scaled_lagrangian` | [`ScaledLagrangianMover`](@ref) | `:mover_alpha` |
| `:sinusoidal` | [`PrescribedMover`](@ref) with [`SinusoidalVelocity`](@ref) | `:mover_amplitude` (needs `context[:Domain]`) |

The `:sinusoidal` velocity, ``w_d(x) = A \\sin(2\\pi (x_d - \\mathrm{min}_d) / L_d)``, is periodic on the domain.
The listed `:mover_*` keys can be shared across built-in movers. The selected mover reads its listed
parameters, which must be finite real numbers.
Custom movers dispatched on `Val` accept their own keys. Called by [`build_particle_grid`](@ref).
"""
function build_mover end

function build_mover(grid_conf::Dict, context::Dict)
    name = get(grid_conf, :mover, :none)
    name isa Symbol || _unknown_mover(name)
    return build_mover(Val(name), grid_conf, context)
end

_unknown_mover(name) =
    throw(ArgumentError(":Grid_mover must be :none, :lagrangian, :scaled_lagrangian, :sinusoidal or a registered mover Symbol, got $(repr(name))"))
build_mover(::Val{name}, conf::Dict, context::Dict) where {name} = _unknown_mover(name)

function _check_mover_keys(conf)
    for (key, value) in conf
        # A legacy domain object can be stored under any Grid key.
        value isa GeometricDomain && continue
        # Reserve mover_* and catch a repeated e in the selector or parameter prefix.
        key in (:mover, :mover_alpha, :mover_amplitude) && continue
        occursin(r"^move+r(?:_|$)", string(key)) || continue
        throw(ArgumentError("Unsupported $(repr(Symbol("Grid_", key))). " *
                            "Use :Grid_mover to select a mover, :Grid_mover_alpha for :scaled_lagrangian, " *
                            "or :Grid_mover_amplitude for :sinusoidal."))
    end
    return nothing
end

function _mover_parameter(conf, key, T)
    value = get(conf, key, nothing)
    value isa Real && isfinite(T(value)) ||
        throw(ArgumentError("$(repr(Symbol("Grid_", key))) must be a finite real number representable as $T, got $(repr(value))"))
    return T(value)
end

function build_mover(::Val{:none}, conf::Dict, context::Dict)
    _check_mover_keys(conf)
    return NoGridMover()
end
function build_mover(::Val{:lagrangian}, conf::Dict, context::Dict)
    _check_mover_keys(conf)
    return LagrangianMover()
end

function build_mover(::Val{:scaled_lagrangian}, conf::Dict, context::Dict)
    _check_mover_keys(conf)
    return ScaledLagrangianMover(_mover_parameter(conf, :mover_alpha, real_type(context)))
end

"""
    SinusoidalVelocity{D, T}(A, mins, Ls)

`w_d(x) = A sin(2π (x_d - mins_d) / Ls_d)`: the velocity field of the `:sinusoidal` mover. A bits-type callable
(a closure capturing `T` or `D` as values would not be isbits and could not enter a GPU kernel).
"""
struct SinusoidalVelocity{D, T}
    A::T
    mins::Space{D, T}
    Ls::Space{D, T}
end
@inline function (v::SinusoidalVelocity{D, T})(x, t) where {D, T}
    two_pi = T(2π)
    return Space{D, T}(ntuple(d -> v.A * sin(two_pi * (x[d] - v.mins[d]) / v.Ls[d]), Val(D)))
end

function build_mover(::Val{:sinusoidal}, conf::Dict, context::Dict)
    _check_mover_keys(conf)
    T    = real_type(context)
    A    = _mover_parameter(conf, :mover_amplitude, T)
    D    = context[:D]::Int
    geom = context[:Domain]
    mins = Space{D, T}(Tuple(geom.mins))
    Ls   = Space{D, T}(Tuple(geom.maxs .- geom.mins))
    return PrescribedMover(SinusoidalVelocity{D, T}(A, mins, Ls))
end
