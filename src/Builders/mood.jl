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
`0.5`), `:smooth` (default `0.05`), `:rough` (default `4`), `:relative_wall` and `:relative_rough` (default `0`), see
[`MOODk`](@ref).

Criteria from the literature, for comparisons: `:NAD` ([`MOODNAD`](@ref), the range-relaxed maximum principle; reads
`:delta0`, default `1e-4`, `:epsilon`, default `1e-3`, `:epsilon2`, default `:epsilon`, and `:primitive`, default
`false`, and no `:delta_relax`), `:SMIN` ([`MOODsmin`](@ref), the minimum principle of the specific entropy;
`:entropy_tolerance`, default `0`) and `:SPROD` ([`MOODsprod`](@ref), the entropy-production indicator of eMOOD;
`:beta` is mandatory, `:beta2_factor` defaults to `5`, `:entropy_scaling` to `:times_h`). [`build_mood`](@ref) wraps
any criterion on request (`:components`, `:shock_only`, `:before_implicit`).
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
    relative = T(get(conf, :relative, K_RELATIVE_DEFAULT))
    return MOODk(delta_relax; relative = relative, relax = T(get(conf, :relax, K_RELAX_DEFAULT)),
                 flat = T(get(conf, :flat, K_FLAT_DEFAULT)), ratio = T(get(conf, :curvature_ratio, 0.5)),
                 smooth = T(get(conf, :smooth, K_SMOOTH_DEFAULT)), rough = T(get(conf, :rough, K_ROUGH_DEFAULT)),
                 relative_wall = T(get(conf, :relative_wall, 0)), relative_rough = T(get(conf, :relative_rough, 0)))
end

function build_mood_criterion(::Val{:NAD}, conf::Dict, context::Dict)
    T = real_type(context)
    ε = T(get(conf, :epsilon, 1e-3))
    return MOODNAD(T(get(conf, :delta0, 1e-4)); epsilon = ε, epsilon2 = T(get(conf, :epsilon2, ε)), primitive = Bool(get(conf, :primitive, false)))
end
build_mood_criterion(::Val{:SMIN}, conf::Dict, context::Dict) = MOODsmin(real_type(context)(get(conf, :entropy_tolerance, 0)))
build_mood_criterion(::Val{:SPROD}, conf::Dict, context::Dict) =
    MOODsprod(real_type(context)(conf[:beta]); second = get(conf, :beta2_factor, 5), scaling = Symbol(get(conf, :entropy_scaling, :times_h)))

# --- MOOD Builder ---
"""
    build_mood(mood_conf, context) -> MOOD

`MOOD` namespace. `:criterion` and `:strategy` (both default `:none`) select
[`build_mood_criterion`](@ref) and [`build_mood_strategy`](@ref); with both `:none` MOOD is disabled
(`MOOD()`), otherwise both have to be set. `:diagnostics => true` (default `false`) makes the stepper record what MOOD
does and why ([`MOODDiagnostics`](@ref)).

Three keys wrap the criterion, whichever it is, in this order from the inside: `:components => (1, 4)` (or one index)
restricts its verdict to these components ([`OnComponents`](@ref)), `:shock_only => true` asks it only where the flow
is strongly compressed or the pressure gradient is strong ([`ShockOnly`](@ref), with `:sigma_v` and `:sigma_p`, both
default `5`), and `:before_implicit => true` applies it to the candidate without the implicit terms of its stage
([`BeforeImplicit`](@ref)). See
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
    comps = get(mood_conf, :components, nothing)
    comps === nothing || (criterion = OnComponents(criterion, comps))
    if Bool(get(mood_conf, :shock_only, false))
        T = real_type(context)
        criterion = ShockOnly(criterion, T(get(mood_conf, :sigma_v, 5)), T(get(mood_conf, :sigma_p, 5)))
    end
    Bool(get(mood_conf, :before_implicit, false)) && (criterion = BeforeImplicit(criterion))
    strategy  = build_mood_strategy(Val(strat_sym), mood_conf, context)
    
    return MOOD(strategy, criterion; diagnostics = Bool(get(mood_conf, :diagnostics, false)))
end