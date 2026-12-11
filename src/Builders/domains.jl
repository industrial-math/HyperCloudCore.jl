# =========================================================================
# MODULAR DOMAIN BUILDER
# =========================================================================

# --- Boundary Condition Parsing ---
"""
    parse_bc(domain_conf) -> Dict{Int, AbstractBoundaryCondition}

The `bc_map` of a domain from `domain_conf[:bc]` (or `:bc_map`): a dictionary `tag => bc`, where `bc` is an
[`AbstractBoundaryCondition`](@ref) instance, `:outflow`/`:OutflowBC`, `:fixed_dirichlet`/`:FixedDirichlet`,
or the name of a zero-argument constructor defined in HyperCloudCore or in `Main`. A string is parsed and
evaluated as Julia code first. Without the key the map is empty.
"""
function parse_bc end

function parse_bc(domain_conf::Dict)
    raw_bc = get(domain_conf, :bc, get(domain_conf, :bc_map, Dict{Int, AbstractBoundaryCondition}()))
    
    if raw_bc isa String
        raw_bc = eval(Meta.parse(raw_bc))
    end
    
    bc_map = Dict{Int, AbstractBoundaryCondition}()
    
    for (tag, bc_obj) in raw_bc
        if bc_obj isa AbstractBoundaryCondition
            bc_map[tag] = bc_obj
        else
            bc_sym = Symbol(bc_obj)
            if bc_sym === :outflow || bc_sym === :OutflowBC
                bc_map[tag] = OutflowBC()
            elseif bc_sym === :fixed_dirichlet || bc_sym === :FixedDirichlet
                bc_map[tag] = FixedDirichlet()
            else
                if isdefined(HyperCloudCore, bc_sym)
                    bc_map[tag] = getfield(HyperCloudCore, bc_sym)()
                elseif isdefined(Main, bc_sym)
                    bc_map[tag] = getfield(Main, bc_sym)()
                else
                    error("Boundary Condition '$bc_sym' could not be found.")
                end
            end
        end
    end
    
    return bc_map
end

# --- Main Domain Builder ---
"""
    build_domain(domain_conf, context) -> GeometricDomain
    build_domain(::Val{name}, domain_conf, context)

`Grid` namespace. Selector `:domain` (a `Symbol` or `String`):

- `:rectangular`: [`get_rectangular_domain`](@ref) on the box `:mins`, `:maxs`;
- `:spherical`: [`get_spherical_domain`](@ref) with the midpoint of the box as centre and half its first
  extent as radius. Both bounds need exactly `context[:D]` finite real coordinates, with each maximum
  strictly above its minimum. In 1-D, a bound can be a scalar;
- `:shape`: the [`AbstractShape`](@ref) in `:shape` (an instance, or a string of Julia code that evaluates to
  one, in which `T` is the run's float type: `"Ball((T(0), T(0)), T(0.5))"` works for Float32 and Float64), with
  `:mins`/`:maxs` where the shape is unbounded (optional otherwise; several statements separated by `;` work, and
  `T` shadows a global `T` of `Main`). A string is also what the parameter hash sees in full: the motion of a
  `Moving` piece is a function, which the hash of an instance does not see.

All read `:periodic` (`Bool` or `NTuple{D, Bool}`, default `false`) and the boundary conditions
(`:bc`, see [`parse_bc`](@ref)). Pass a pre-built [`GeometricDomain`](@ref) as `:domain`. For compatibility,
the first `GeometricDomain` in dictionary iteration order takes precedence over a selector. A warning
identifies the selected key when it is outside `:Grid_domain` or when several keys hold a domain.
The warning is limited to one per set of domain keys.
"""
function build_domain end

function build_domain(domain_conf::Dict, context::Dict)

    domain_keys = [key for (key, val) in domain_conf if val isa GeometricDomain]
    if !isempty(domain_keys)
        key = first(domain_keys)
        if length(domain_keys) > 1
            names = join((repr(Symbol("Grid_", k)) for k in domain_keys), ", ")
            id = (:hypercloud_grid_domain, Tuple(sort(domain_keys; by = string)))
            @warn "Multiple Grid keys hold a GeometricDomain ($names). Using $(repr(Symbol("Grid_", key)))." maxlog=1 _id=id
        elseif key !== :domain
            id = (:hypercloud_grid_domain, (key,))
            @warn "Using $(repr(Symbol("Grid_", key))) for the GeometricDomain. Use :Grid_domain to pass a pre-built domain." maxlog=1 _id=id
        end
        return domain_conf[key]
    end

    if !haskey(domain_conf, :domain)
        error("Domain configuration must strictly include a :domain key (e.g., :rectangular, :spherical).")
    end

    domain_name = Symbol(domain_conf[:domain])   # accepts Symbol or String
    return build_domain(Val(domain_name), domain_conf, context)
end

# Generic fallback
build_domain(name::Val, domain_conf::Dict, context::Dict) = error("Unknown domain shape: $(typeof(name))")

# --- Specific Domain Builders ---
function build_domain(::Val{:rectangular}, domain_conf::Dict, context::Dict)
    T = real_type(context)
    
    bc_map = parse_bc(domain_conf)
    
    # Directly pull periodicity (expected to be Bool or NTuple{D, Bool})
    is_per = get(domain_conf, :periodic, false)
    
    req_mins = Tuple(T.(domain_conf[:mins]))
    req_maxs = Tuple(T.(domain_conf[:maxs]))
    
    return get_rectangular_domain(T, req_mins, req_maxs; bc_map = bc_map, is_periodic = is_per)
end

# `;`-separated statements parse into (nested) `:toplevel` expressions, which `eval` runs outside an enclosing `let`
_toplevel_to_block(ex) = ex isa Expr && ex.head === :toplevel ? Expr(:block, map(_toplevel_to_block, ex.args)...) : ex

# Anonymous functions in the string (`Tagged(box, t -> t + 4)`, a motion `t -> RigidMotion(...)`) are wrapped in
# `_Latest`: `Core.eval` defines them in a world newer than the running build, and calling them from it was a
# MethodError ("method too new to be called from this world context"). Named functions defined in the string are
# not wrapped: define them in the session instead.
_wrap_closures(ex) = ex
function _wrap_closures(ex::Expr)
    ex.head === :quote && return ex
    args = map(_wrap_closures, ex.args)
    anonymous = ex.head === :-> || (ex.head === :function && !(args[1] isa Expr && args[1].head === :call))
    return anonymous ? Expr(:call, GlobalRef(@__MODULE__, :_Latest), Expr(ex.head, args...)) : Expr(ex.head, args...)
end

function build_domain(::Val{:shape}, domain_conf::Dict, context::Dict)
    haskey(domain_conf, :shape) || error("Domain :shape needs the key :shape (an AbstractShape)")
    shape = domain_conf[:shape]
    T = real_type(context)
    # A string is evaluated in `Main`, where the user's own shape types live (HyperCloudCore's shapes are visible
    # there through `using HyperCloud`/`using HyperCloudCore`); HyperCloudCore itself if `Main` doesn't know a name.
    # `T` is bound to the run's float type.
    if shape isa String
        body = Meta.parseall(shape)                       # statements separated by `;` or newlines
        bad = findfirst(a -> a isa Expr && a.head in (:incomplete, :error), body.args)
        bad === nothing ||
            throw(ArgumentError("Domain :shape: the string is not valid Julia code: " * sprint(showerror, body.args[bad].args[1])))
        body = _wrap_closures(_toplevel_to_block(body))
        ex = :(let T = $T; $body; end)
        shape = try
            Core.eval(Main, ex)
        catch e
            e isa UndefVarError || rethrow()
            eval(ex)
        end
    end
    shape isa AbstractShape || error("Domain :shape: :shape must be an AbstractShape, got $(typeof(shape))")
    eltype(shape) == T ||
        error("Domain :shape: the shape has element type $(eltype(shape)), the run uses $T; build the shape in $T")
    haskey(context, :D) && ndims(shape) != context[:D] &&
        error("Domain :shape: the shape is $(ndims(shape))-D, the run is $(context[:D])-D")
    bc_map = parse_bc(domain_conf)
    is_per = get(domain_conf, :periodic, false)
    mins = haskey(domain_conf, :mins) ? Tuple(T.(domain_conf[:mins])) : nothing
    maxs = haskey(domain_conf, :maxs) ? Tuple(T.(domain_conf[:maxs])) : nothing
    return GeometricDomain(shape; bc_map = bc_map, is_periodic = is_per, mins = mins, maxs = maxs)
end

function build_domain(::Val{:spherical}, domain_conf::Dict, context::Dict)
    T = real_type(context)
    D = context[:D]::Int

    req_mins = _spherical_bound(domain_conf, :mins, T, D)
    req_maxs = _spherical_bound(domain_conf, :maxs, T, D)
    extents = req_maxs .- req_mins
    all(extent -> isfinite(extent) && extent > zero(T), extents) ||
        throw(ArgumentError(":Grid_mins and :Grid_maxs for a spherical domain must give a positive finite extent along every axis"))
    radius = extents[1] / 2
    radius > zero(T) || throw(ArgumentError(":Grid_mins and :Grid_maxs must give a positive radius representable as $T"))

    bc_map = parse_bc(domain_conf)
    is_per = get(domain_conf, :periodic, false)

    center = ntuple(d -> (req_mins[d] + req_maxs[d]) / 2, Val(D))
    return get_spherical_domain(T, center, radius; bc_map = bc_map, is_periodic = is_per)
end

function _spherical_bound(conf, key, T, D)
    bound = get(conf, key, nothing)
    bound isa Real && (bound = (bound,))
    (bound isa Union{Tuple, AbstractVector} && length(bound) == D &&
     all(x -> x isa Real && isfinite(T(x)), bound)) ||
        throw(ArgumentError("$(repr(Symbol("Grid_", key))) for a spherical domain must contain $D finite real coordinates representable as $T, got $(repr(bound))"))
    return Tuple(T.(bound))
end
