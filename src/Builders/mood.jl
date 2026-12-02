# --- MOOD Criteria & Strategies ---
"Default `:plateau` of the `:U2` criterion (fraction of the global range below which a component is a plateau)."
const U2_PLATEAU_DEFAULT = 1e-3

"""
    build_mood_criterion(::Val{name}, mood_conf, context) -> MOODCriterion

The criterion of [`build_mood`](@ref) for `:criterion = name`: `:none` ([`NoMOOD`](@ref)), `:only`
([`OnlyMOOD`](@ref)), `:PAD` ([`MOODPAD`](@ref), admissibility only), `:U1` ([`MOODu1`](@ref)), `:U2` ([`MOODu2`](@ref)), `:U3`
([`MOODu3`](@ref)) or `:K` ([`MOODk`](@ref), for kinetic models). `:U1`, `:U2`, `:U3` and `:K` require `:delta_relax`, which is
multiplied by the cell volume `prod(context[:Grid].meta.dx)`, so they need the grid.
`:U2` also reads `:plateau` (default `1e-3`) and `:curvature_ratio` (default `0.5`), see [`MOODu2`](@ref).
`:U3` also reads `:tolerance` (default `0.3`), `:gate` (default `8`), `:curvature_ratio` (default `0.5`), `:smooth`
(default `0.05`), `:jump` (default `0.1`) and `:noise` (default `1e-3`), see [`MOODu3`](@ref).
`:K` also reads `:relative` (default `0.02`), `:relax` (default `1`), `:flat` (default `1e-5`), `:curvature_ratio` (default
`0.5`), `:smooth` (default `0.05`) and `:rough` (default `8`), see [`MOODk`](@ref).
"""
function build_mood_criterion end

build_mood_criterion(name::Val, conf::Dict, context::Dict) = error("Unknown MOOD criterion: $(typeof(name))")
build_mood_criterion(::Val{:none}, conf::Dict, context::Dict) = NoMOOD()
build_mood_criterion(::Val{:only}, conf::Dict, context::Dict) = OnlyMOOD()
build_mood_criterion(::Val{:PAD}, conf::Dict, context::Dict)  = MOODPAD()

function build_mood_criterion(::Val{:U1}, conf::Dict, context::Dict)
    T = real_type(context)
    pg = context[:Grid]
    
    vol_dx = prod(pg.meta.dx)
    
    # Strictly require the delta relax coefficient if U1/U2 is requested
    delta_relax = vol_dx * T(conf[:delta_relax]) 
    
    return MOODu1(delta_relax)
end

function build_mood_criterion(::Val{:U2}, conf::Dict, context::Dict)
    T = real_type(context)
    pg = context[:Grid]
    
    vol_dx = prod(pg.meta.dx)
    delta_relax = vol_dx * T(conf[:delta_relax]) 
    
    return MOODu2(delta_relax; plateau = T(get(conf, :plateau, U2_PLATEAU_DEFAULT)),
                  ratio = T(get(conf, :curvature_ratio, 0.5)))
end

"""
    build_mood_strategy(::Val{name}, mood_conf, context) -> MOODStrategy

The strategy of [`build_mood`](@ref) for `:strategy = name`: `:EPD0` ([`EPD0`](@ref)), `:SEPD0`
([`StrictEPD0`](@ref)), `:EPD1` ([`EPD1`](@ref)) or `:EPD2` ([`EPD2`](@ref)).
"""
function build_mood_strategy end

build_mood_strategy(name::Val, conf::Dict, context::Dict) = error("Unknown MOOD strategy: $(typeof(name))")
build_mood_strategy(::Val{:EPD0}, conf::Dict, context::Dict)   = EPD0()
build_mood_strategy(::Val{:SEPD0}, conf::Dict, context::Dict)  = StrictEPD0()
build_mood_strategy(::Val{:EPD1}, conf::Dict, context::Dict)   = EPD1()
build_mood_strategy(::Val{:EPD2}, conf::Dict, context::Dict)   = EPD2()

function build_mood_criterion(::Val{:U3}, conf::Dict, context::Dict)
    T  = real_type(context)
    pg = context[:Grid]
    delta_relax = prod(pg.meta.dx) * T(conf[:delta_relax])
    return MOODu3(delta_relax; tolerance = T(get(conf, :tolerance, U3_TOLERANCE_DEFAULT)), gate = T(get(conf, :gate, U3_GATE_DEFAULT)),
                  ratio = T(get(conf, :curvature_ratio, 0.5)), smooth = T(get(conf, :smooth, U3_SMOOTH_DEFAULT)),
                  jump = T(get(conf, :jump, U3_JUMP_DEFAULT)), noise = T(get(conf, :noise, U3_NOISE_DEFAULT)))
end

function build_mood_criterion(::Val{:K}, conf::Dict, context::Dict)
    T  = real_type(context)
    pg = context[:Grid]
    delta_relax = prod(pg.meta.dx) * T(conf[:delta_relax])
    return MOODk(delta_relax; relative = T(get(conf, :relative, K_RELATIVE_DEFAULT)), relax = T(get(conf, :relax, K_RELAX_DEFAULT)),
                 flat = T(get(conf, :flat, K_FLAT_DEFAULT)), ratio = T(get(conf, :curvature_ratio, 0.5)),
                 smooth = T(get(conf, :smooth, K_SMOOTH_DEFAULT)), rough = T(get(conf, :rough, K_ROUGH_DEFAULT)))
end

# --- MOOD Builder ---
"""
    build_mood(mood_conf, context) -> MOOD

`MOOD` namespace. `:criterion` and `:strategy` (both default `:none`) select
[`build_mood_criterion`](@ref) and [`build_mood_strategy`](@ref); with both `:none` MOOD is disabled
(`MOOD()`), otherwise both have to be set. `:diagnostics => true` (default `false`) makes the stepper record what MOOD
does and why ([`MOODDiagnostics`](@ref)). See
[Multi-Dimensional Optimal Order Detection (MOOD)](@ref).
"""
function build_mood end

function build_mood(mood_conf::Dict, context::Dict)
    crit_sym = get(mood_conf, :criterion, :none)::Symbol
    strat_sym = get(mood_conf, :strategy, :none)::Symbol

    if crit_sym === :none && strat_sym === :none
        return MOOD() 
    end
    
    criterion = build_mood_criterion(Val(crit_sym), mood_conf, context)
    strategy  = build_mood_strategy(Val(strat_sym), mood_conf, context)
    
    return MOOD(strategy, criterion; diagnostics = Bool(get(mood_conf, :diagnostics, false)))
end