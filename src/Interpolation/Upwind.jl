export UpwindDivergence
export TiwariAlgorithm, PraveenAlgorithm, ClassicAlgorithm, UpwindAlgorithm

"""
    UpwindAlgorithm

Abstract supertype of the algorithms of [`UpwindDivergence`](@ref). The algorithm is the `Algorithm` type parameter
of the scheme, chosen by the `algType` symbol of its constructor: [`ClassicAlgorithm`](@ref) (`:Classic`),
[`TiwariAlgorithm`](@ref) (`:Tiwari`) or [`PraveenAlgorithm`](@ref) (`:Praveen`). The algorithm types are never
instantiated; the functor of `UpwindDivergence` dispatches on them.
"""
abstract type UpwindAlgorithm end 

"""
    TiwariAlgorithm <: UpwindAlgorithm

Upwind algorithm `:Tiwari` of [`UpwindDivergence`](@ref), for scalar equations (`M = 1`) in any dimension. For every
direction `d`, with the advection speed `v_d = velocity(eq, U_i, d)[1, 1]`, only the upwind neighbours
(`v_d (x_j - x_i)_d ≤ 0`) enter a one-sided MLS gradient fit of the differences `U_j - U_i`, and the divergence is
`Σ_d v_d (∂_d u)_upwind`: the advective form `v ⋅ ∇u`, conservative only for constant `v`. A direction with fewer than
`D` upwind neighbours contributes zero.
"""
abstract type TiwariAlgorithm <: UpwindAlgorithm end 

"""
    PraveenAlgorithm <: UpwindAlgorithm

Upwind algorithm `:Praveen` of [`UpwindDivergence`](@ref) (Praveen's meshless upwind scheme), first order, for
scalar equations (`M = 1`) in 2-D only (other dimensions give a `MethodError` on the first call). The least-squares
coefficients `a_ij = N_i⁻¹ w_ij (x_j - x_i)` of the 2×2 weighted moment matrix `N_i` are split along the unit normal
`n` from `x_i` to `x_j` and its tangent `s`, and the divergence is
`2 Σ_j [(n ⋅ a_ij) min(v ⋅ n, 0) + min((s ⋅ a_ij)(v ⋅ s), 0)] (U_j - U_i)` with `v` the advection velocity at
particle `i`. It is zero for fewer than three neighbours or a singular moment matrix.
"""
abstract type PraveenAlgorithm <: UpwindAlgorithm end  
abstract type NonLinearPraveenAlgorithm <: UpwindAlgorithm end  

"""
    ClassicAlgorithm <: UpwindAlgorithm

Upwind algorithm `:Classic` of [`UpwindDivergence`](@ref), for any number of components and dimension. For every
neighbour `j` the numerical flux `F*_ij` of the scheme's flux function is evaluated between the unreconstructed
states `U_i` and `U_j` (left and right per direction by the sign of `(x_j - x_i)_d`), and the divergence is
`2 𝒟_i[F*_ij - F(U_i) + nc_jump_ij]`, with the MLS divergence fit `𝒟_i` and the PDE's non-conservative jump
(`evaluate_nc_jump`). The fit has an intercept, so the divergence is zero for a particle with fewer than `D + 1`
neighbours.
"""
abstract type ClassicAlgorithm <: UpwindAlgorithm end 

"""
    UpwindDivergence{D, M, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, Algorithm <: UpwindAlgorithm, NF} <: DivergenceInterpolator
    UpwindDivergence(::Type{T}, dimension::Int, M::Int, order::Int, algType::Symbol, flux::NumericalFluxFunction; div_order::Int=0)
    (upwind::UpwindDivergence)(eq, i, f_i, nb_slice, pg, U, ib, strategy)

Upwind divergence interpolator for evaluating flux derivatives in hyperbolic PDEs using directional physics-based algorithms.

# Constructors

    UpwindDivergence(::Type{T}, dimension::Int, M::Int, order::Int, algType::Symbol, flux::NumericalFluxFunction; div_order::Int=0)

- `T`: The numeric type (e.g., `Float64`).
- `dimension`: Spatial dimension.
- `M`: Number of state components.
- `order`: Maximum interpolation order. Must be `1` (upwind evaluates piecewise-constant states).
- `algType`: Symbol specifying the upwind strategy. Accepts `:Classic`, `:Tiwari` (scalar only), or `:Praveen` (scalar 2D only).
- `flux`: The numerical flux function instance to resolve interface states.
- `div_order`: Target order (defaults to `0`, dynamically bound to the available particle order).

# Callable / Functor

    (upwind::UpwindDivergence)(eq, i, f_i, nb_slice, pg, U, ib, strategy) -> State{M, T}

Evaluates the divergence at particle `i`. The behavior dispatched depends on the underlying `Algorithm`:
- **Classic Algorithm**: Computes interface fluxes via standard Riemann solver logic and non-conservative jump evaluation. Dynamically degrades interpolation order based on neighbor count.
- **Tiwari Algorithm**: Evaluates one-sided directional stencils masked by the advection velocity sign, calculating the divergence dimension-by-dimension. A direction whose upwind side has fewer than `D` neighbours (a grid edge without ghost layers on the inflow side) contributes zero: the particle keeps its value along that direction, a frozen-inflow condition, rather than a fit on downwind data.
- **Praveen Algorithm**: Uses a strictly first-order, stateless approach computing upwind fluxes via local moment matrices and edge normal/tangential velocities.

# Fields
- `interpolators`: Pre-allocated tuple of `Interpolator` instances up to `MAX_ORDER`.
- `flux`: The associated numerical flux function (`NF`).
"""
struct UpwindDivergence{D, M, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, Algorithm <: UpwindAlgorithm, NF} <: DivergenceInterpolator
    interpolators::INTERPS
    flux::NF
end

@inline update_size!(::UpwindDivergence, ::Int) = nothing
@inline update_content!(::UpwindDivergence, args...) = nothing
@inline _extract_order(::UpwindDivergence{D, M, T, MAX_ORDER}) where {D, M, T, MAX_ORDER} = MAX_ORDER

function UpwindDivergence(
    ::Type{T}, dimension::Int, M::Int, order::Int, 
    algType::Symbol, flux::NumericalFluxFunction; 
    div_order::Int=0
) where {T}
    @assert order == 1 "Upwind evaluates piecewise-constant states and is strictly 1st order."
    if div_order > order; div_order = order; end
    
    local alg_type
    if algType === :Classic
        alg_type = ClassicAlgorithm
    elseif algType === :Tiwari
        alg_type = TiwariAlgorithm
        @assert M == 1 "Tiwari Algorithm only supports Scalar Equations."
    elseif algType === :Praveen
        alg_type = PraveenAlgorithm 
        @assert M == 1 "Praveen Algorithm only supports Scalar Equations."
    else
        error("Algorithm type $algType not fully configured for workspace selection.")
    end

    B_LEN_VAL = basis_length(Val(dimension), Val(order))
    B_LEN = typeof(B_LEN_VAL).parameters[1] 

    interps = ntuple(Val(order)) do k
        Interpolator{dimension, k, 1}()
    end

    return UpwindDivergence{dimension, M, T, order, div_order, B_LEN, typeof(interps), alg_type, typeof(flux)}(
        interps, flux
    )
end

# --- Classic Algorithm ---
function (upwind::UpwindDivergence{D, M, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, ClassicAlgorithm, NF})(
    eq::HyperbolicPDE, i::Int, f_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    pg::ParticleGrid{D, M, T}, U::AbstractVector{State{M, T}}, ib::InteractionBuffer{D, M, T}, ::MOODStrategy
) where {D, M, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, NF}

    num_nb = length(nb_slice)
    p_order = pg.core.particle_orders[i]

    # The divergence fit (`_mls_divergence`) has an intercept: basis_count(D, q) + 1 unknowns, as in MUSCL's
    # `_divergence_index`. With only basis_count(D, q) neighbours the fit was rank deficient (Tikhonov retry) and
    # inconsistent.
    while p_order > 1
        req_nb = basis_count(D, p_order) + 1
        if num_nb >= req_nb; break; end
        p_order -= 1
    end

    if num_nb < basis_count(D, p_order) + 1
        return zero(State{M, T})
    end

    F_i = flux(eq, f_i)
    dist_all = get_distances(pg)
    f_nb = neighbour_states(U, pg)

    @inbounds for global_idx in nb_slice
        dist_k = dist_all[global_idx]
        f_j    = f_nb[global_idx]
        F_j    = flux(eq, f_j)
        
        f_L, f_R, F_L, F_R = sort_flux(f_i, f_j, F_i, F_j, dist_k)
        F_num = upwind.flux(f_L, f_R, F_L, F_R, eq)
        nc_jump = evaluate_nc_jump(eq, f_L, f_R, dist_k)
        
        ib.df_flux[global_idx] = F_num - F_i + nc_jump
    end
    
    div_idx = DIV_ORDER == 0 ? p_order : min(DIV_ORDER, p_order)
    
    div = compute_dynamic_divergence(
        upwind.interpolators, div_idx, 
        nb_slice, dist_all, get_weights(pg), 
        ib.df_flux, ib.df_scratch, pg.meta.dx
    )
    
    return T(2.0) * div
end

# --- Tiwari Algorithm ---
function (upwind::UpwindDivergence{D, 1, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, TiwariAlgorithm, NF})(
    eq::HyperbolicPDE, i::Int, f_i::State{1, T}, nb_slice::OrdinalRange{Int, Int},
    pg::ParticleGrid{D, 1, T}, U::AbstractVector{State{1, T}}, ib::InteractionBuffer{D, 1, T}, ::MOODStrategy
) where {D, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, NF}

    dist_all = get_distances(pg)
    w_all = get_weights(pg)
    df = neighbour_differences(U, pg, f_i)

    num_nb = length(nb_slice)
    p_order_base = pg.core.particle_orders[i]
    scale = pg.meta.dx
    
    div_tuple = ntuple(Val(D)) do d
        vel_d = velocity(eq, f_i, d)[1, 1] 
        
        stencil_size = 0 
        @inbounds for global_idx in nb_slice
            dist_k = dist_all[global_idx]
            if (vel_d * dist_k[d] <= zero(T)) 
                ib.mask[global_idx] = true
                stencil_size += 1
            else
                ib.mask[global_idx] = false
            end
        end

        p_order_d = p_order_base
        while p_order_d > 1
            req_nb = basis_count(D, p_order_d)
            if stencil_size >= req_nb; break; end
            p_order_d -= 1
        end

        if stencil_size < basis_count(D, p_order_d)
            return zero(State{1, T})
        end
        
        div_idx_d = DIV_ORDER == 0 ? p_order_d : min(DIV_ORDER, p_order_d)
        # Static basis length of MAX_ORDER (the dispatcher pads): a `Val` of the runtime order would be a
        # dynamic dispatch, which kernels cannot do.
        raw_grad = dispatch_interpolator(
            upwind.interpolators, div_idx_d,
            nb_slice, dist_all, w_all, df, ib.mask, scale[d], Val(B_LEN), State{1, T}
        )
        
        dF_dx = raw_grad[d]
        return dF_dx * vel_d
    end

    return sum(div_tuple) 
end

# --- Praveen Algorithm (Strictly 1st Order, Stateless) ---
function (upwind::UpwindDivergence{2, 1, T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, PraveenAlgorithm, NF})(
    eq::HyperbolicPDE, i::Int, f_i::State{1, T}, nb_slice::OrdinalRange{Int, Int},
    pg::ParticleGrid{2, 1, T}, U::AbstractVector{State{1, T}}, ib::InteractionBuffer{2, 1, T}, ::MOODStrategy
) where {T, MAX_ORDER, DIV_ORDER, B_LEN, INTERPS, NF}

    vel_x = velocity(eq, f_i, 1)[1, 1]
    vel_y = velocity(eq, f_i, 2)[1, 1]
    vel = Space{2, T}(vel_x, vel_y)

    dist_all = get_distances(pg)
    w_all = get_weights(pg)
    df = neighbour_differences(U, pg, f_i)

    num_nb = length(nb_slice)
    if num_nb < 3; return zero(State{1, T}); end 
    
    scale = min(pg.meta.dx[1], pg.meta.dx[2])
    if scale < T(1e-14); return zero(State{1, T}); end
    
    invL = one(T) / scale

    N_s = zero(SMatrix{2, 2, T, 4})
    @inbounds for global_idx in nb_slice
        w_k = w_all[global_idx]
        dist_s = dist_all[global_idx] * invL
        N_s += w_k * (dist_s * dist_s')
    end
    
    # Singular (collinear) neighbourhood, relative to the size of the moment matrix (the weights carry units for
    # `InverseWeightFunction`): det / tr² is a dimensionless conditioning measure in [0, 1/4]
    if abs(det(N_s)) <= 4 * eps(T) * tr(N_s)^2; return zero(State{1, T}); end

    div = zero(State{1, T})

    @inbounds for global_idx in nb_slice
        w_k = w_all[global_idx] 
        dist_k = dist_all[global_idx] 
        b_s = w_k * dist_k * invL
        c_s = N_s \ b_s
        coeff = c_s * invL

        hyp = norm(dist_k)
        if hyp <= eps(T) * scale
            nx, ny = one(T), zero(T)
        else
            nx, ny = dist_k[1]/hyp, dist_k[2]/hyp
        end
        sx = -ny 
        sy = nx 
        alfaBar = dot(SVector{2, T}(nx, ny), coeff)
        betaBar = dot(SVector{2, T}(sx, sy), coeff)

        vel_n = dot(vel, SVector{2, T}(nx, ny))
        vel_s = dot(vel, SVector{2, T}(sx, sy))

        bracketMinus1 = min(vel_n, zero(T))
        bracketMinus2 = min(betaBar * vel_s, zero(T))
        cij = alfaBar * bracketMinus1 + bracketMinus2
        
        div += cij * df[global_idx]
    end
    return T(2.0) * div
end