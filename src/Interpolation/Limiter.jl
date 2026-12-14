export BarthJespersenLimiter, VenkatakrishnanLimiter, SuperbeeLimiter, MinmodLimiter, NoLimiter
"""
    BarthJespersenLimiter(mode::Symbol = :soft)

Slope limiters used to enforce monotonicity during MUSCL interface reconstruction.
- `BarthJespersenLimiter`: Applies a standard strict minimum/maximum bounding.
- [`VenkatakrishnanLimiter`](@ref): Applies a differentiable, smooth relaxation of the Barth-Jespersen limiter bounds.
- [`SuperbeeLimiter`](@ref): A 1D-focused limiter applying the Superbee bounding function.
- [`MinmodLimiter`](@ref): A 1D-focused limiter returning the minimum modulus of the local slopes.
- [`NoLimiter`](@ref): The reconstruction is not limited.
- All limiters except `NoLimiter` can be instantiated with a specific `Mode` (such as `:soft` or `:hard`).

Barth-Jespersen bounds the reconstruction by the component-wise extrema `U_max`, `U_min` of particle `i` and its
neighbours: for every neighbour `j` the reconstructed increment `δ` at the midpoint `x_i + (x_j - x_i)/2` gives
`r = (U_max - U_i)/δ` (`δ > 0`) or `r = (U_min - U_i)/δ` (`δ < 0`), and the coefficient of each component is the
minimum of `φ(r) = min(1, r)` over the neighbours (increments at round-off level of `U_i` are skipped). With
`mode = :hard` all reconstruction coefficients are multiplied by it; with any other mode (`:soft`, the default)
only the `D` first-derivative coefficients.
"""
struct BarthJespersenLimiter{Mode} <: AbstractSlopeLimiter 
    BarthJespersenLimiter(mode::Symbol=:soft) = new{mode}()
end

"""
    VenkatakrishnanLimiter(mode::Symbol = :soft)

Bounding slope limiter like [`BarthJespersenLimiter`](@ref) (same extrema, midpoint increments and `mode`), with the
smooth limiter function `φ(r) = (r² + 2r) / (r² + r + 2)` for `r ≥ 0` (`φ = 0` for `r < 0`) in place of
`min(1, r)`. It is differentiable in `r`; the `ε` threshold of Venkatakrishnan's original limiter is not used.
"""
struct VenkatakrishnanLimiter{Mode} <: AbstractSlopeLimiter 
    VenkatakrishnanLimiter(mode::Symbol=:soft) = new{mode}()
end

"""
    SuperbeeLimiter(mode::Symbol = :soft)

One-dimensional slope limiter with the Superbee function `φ(r) = max(0, min(1, 2r), min(2, r))`. The one-sided
slopes `s_L`, `s_R` to the nearest neighbour on each side give the limited slope `φ(s_L / s_R) s_R` (zero if the
slopes differ in sign or a side has no neighbour); the reconstruction coefficients are scaled by its ratio to the
fitted slope, clamped to `[0, 1]`, so the limiter never steepens the fit. `mode` as for
[`BarthJespersenLimiter`](@ref). Only for `D = 1`: `MUSCL` throws an `ArgumentError` in more dimensions.
"""
struct SuperbeeLimiter{Mode} <: AbstractSlopeLimiter 
    SuperbeeLimiter(mode::Symbol=:soft) = new{mode}()
end

"""
    MinmodLimiter(mode::Symbol = :soft)

One-dimensional slope limiter with the minmod function `φ(r) = max(0, min(1, r))`: of the one-sided slopes to the
nearest neighbour on each side it takes the one of smaller modulus, zero if they differ in sign or a side has no
neighbour. The scaling of the reconstruction coefficients and `mode` are as for [`SuperbeeLimiter`](@ref). Only for
`D = 1`: `MUSCL` throws an `ArgumentError` in more dimensions.
"""
struct MinmodLimiter{Mode} <: AbstractSlopeLimiter 
    MinmodLimiter(mode::Symbol=:soft) = new{mode}()
end

"""
    NoLimiter()

No slope limiting: `MUSCL` uses the fitted reconstruction coefficients unchanged.
"""
struct NoLimiter <: AbstractSlopeLimiter end

# =========================================================================
# BASE LIMITER FUNCTIONS (Dispatched on Strategy!)
# =========================================================================

@inline _limit_slopes(::NoLimiter, raw_grad, args...) = raw_grad

@inline limiter_phi(::BarthJespersenLimiter, r::T) where {T} = math_min(one(T), r)

# (r² + 2r) / (r² + r + 2), divided by r² for r > 1: r² overflows Float32 from r ≈ 1.8e19 (Inf/Inf = NaN, which
# `min` then spreads over the whole limited gradient).
@inline function limiter_phi(::VenkatakrishnanLimiter, r::T) where {T}
    r_pos = math_max(zero(T), r)
    s     = one(T) / math_max(one(T), r_pos)
    small = (r_pos^2 + T(2) * r_pos) / (r_pos^2 + r_pos + T(2))
    large = (one(T) + T(2) * s) / (one(T) + s + T(2) * s^2)
    return ifelse(r_pos > one(T), large, small)
end

@inline function limiter_phi(::SuperbeeLimiter, r::T) where {T}
    min1 = math_min(one(T), T(2.0) * r)
    min2 = math_min(T(2.0), r)
    return math_max(zero(T), math_max(min1, min2))
end

@inline function limiter_phi(::MinmodLimiter, r::T) where {T}
    min1 = math_min(one(T), r)
    return math_max(zero(T), min1)
end

# Component-wise extrema of the target state and its neighbours. Static `SVector`s only:
# this runs inside the MUSCL pre-gather kernel, where an `MVector` would allocate on the
# host and does not compile on device backends.
@inline function _local_extrema(f_i::State{M, T}, f_neighbors, nb_slice) where {M, T}
    u_max = f_i
    u_min = f_i
    @inbounds for global_idx in nb_slice
        f_j = f_neighbors[global_idx]
        u_max = max.(u_max, f_j)
        u_min = min.(u_min, f_j)
    end
    return u_max, u_min
end

# The bounding coefficient of one equation from the increment `recon` towards `bound` (`u_max` for a positive, `u_min`
# for a negative increment). Increments at round-off level of `u_i` and of the bound they point to are left alone:
# relative to that scale rather than absolute, so a profile of height 1e-13 is limited like one of height 1. The bound
# the increment points to, not the whole local range: at a near-vacuum minimum next to O(1) data (`u_i ≈ u_min ≈ 0`,
# `u_max = 1`) a range-relative cut-off let round-off-level slopes take Float32 interface values below zero.
@inline function _side_phi(strategy, phi::T, recon::T, f::T, bound::T) where {T}
    tol = 16 * eps(T) * max(abs(f), abs(bound))
    return abs(recon) > tol ? min(phi, limiter_phi(strategy, (bound - f) / recon)) : phi
end

# The bounding coefficient of every equation tightened with one reconstructed interface increment (the bound it points to)
@inline _update_phi(strategy, phi::State{M, T}, delta_recon::State{M, T}, f_i::State{M, T}, u_max::State{M, T},
                    u_min::State{M, T}) where {M, T} =
    State{M, T}(ntuple(@inline(m -> _side_phi(strategy, phi[m], delta_recon[m], f_i[m], delta_recon[m] > zero(T) ? u_max[m] : u_min[m])),
                       Val(M)))

# Bounding coefficient per equation over all interfaces of the neighbourhood: `min_j φ(r_j)` with
# `r_j = (bound − u_i) / δ_j` over the reconstructed increments `δ_j` of the interfaces, capped at 1. Every increment
# towards the same bound has the same numerator, so the smallest ratio is that of the largest increment, and `φ` grows
# with `r` up to `φ(2) = 1` (Barth–Jespersen: `min(1, r)`; Venkatakrishnan: `(r² + 2r)/(r² + r + 2)` grows up to
# `r = 2 + 2√2` and stays ≥ 1 beyond 2): the minimum is `φ` of the largest increment of either sign, which pays two
# divisions per equation and particle instead of three per equation and interface (the divisions of the ratio and of
# Venkatakrishnan's `φ` were most of the pre-pass: 91 % of it on a 2-D BGK wave). An increment below the round-off
# threshold of its bound is skipped as before: a larger one of the same sign passes it whenever any does.
# In floating point this is exact for Barth–Jespersen (`min(1, r)` and the division are monotone) but only to round-off
# for Venkatakrishnan: its computed `φ` is not monotone to the last ulp, so `φ(r_min)` can lie up to 2 ulp above the
# smallest `φ(r_j)` of the interfaces (about 1 % of random samples, Float32 and Float64). It stays as close to the
# exact `φ(r_min)` as the minimum over the interfaces (within 3.6 ulp in those samples), so it bounds to round-off.
@inline function _bounding_phi(strategy, raw_grad::SVector{B_LEN, State{M, T}}, nb_slice, f_i::State{M, T},
                               u_max::State{M, T}, u_min::State{M, T}, distVec, ::Val{DEGREE}) where {B_LEN, M, T, DEGREE}
    d_hi = zero(State{M, T})
    d_lo = zero(State{M, T})
    @inbounds for global_idx in nb_slice
        p_interface = build_basis(Val(DEGREE), T(0.5) * distVec[global_idx])

        delta_recon = zero(State{M, T})
        for k in 1:B_LEN
            delta_recon += raw_grad[k] * p_interface[k]
        end

        d_hi = max.(d_hi, delta_recon)
        d_lo = min.(d_lo, delta_recon)
    end
    return _bounding_phi_sides(strategy, d_hi, d_lo, f_i, u_max, u_min)
end
# (a function of its own: the closure over the reassigned `d_hi`, `d_lo` boxed them)
@inline _bounding_phi_sides(strategy, d_hi::State{M, T}, d_lo::State{M, T}, f_i::State{M, T}, u_max::State{M, T},
                            u_min::State{M, T}) where {M, T} =
    State{M, T}(ntuple(@inline(m -> _side_phi(strategy, _side_phi(strategy, one(T), d_hi[m], f_i[m], u_max[m]), d_lo[m], f_i[m], u_min[m])),
                       Val(M)))

"""
    _limit_slopes(strategy, raw_grad, nb_slice, f_i, f_neighbors, pg, distVec, ::Val{DEGREE})

Applies the specified slope limiter strategy to the raw gradient of a target particle.

# Details
- For `BarthJespersen` and `Venkatakrishnan`, it evaluates local maxima and minima, reconstructs the interface state using the raw gradient, and computes a limiting coefficient `phi` for each target equation.
- For `Minmod` and `Superbee`, it computes left and right finite difference slopes based on neighbor distances and limits the gradient strictly along a 1D stencil.
- Returns a limited gradient vector where specific polynomial basis terms are scaled by the bounding coefficient `phi`.
- Runs inside the MUSCL pre-gather kernel: all per-equation scratch is static (`SVector`), nothing is allocated.
"""
@inline function _limit_slopes(
    strategy::Union{BarthJespersenLimiter{Mode}, VenkatakrishnanLimiter{Mode}},
    raw_grad::SVector{B_LEN, State{M, T}},
    nb_slice::OrdinalRange{Int, Int},
    f_i::State{M, T},
    f_neighbors::AbstractVector{State{M, T}}, 
    pg::ParticleGrid{D, M, T},
    distVec::AbstractVector{Space{D, T}},
    ::Val{DEGREE} 
) where {B_LEN, M, D, T, DEGREE, Mode}
    
    u_max, u_min = _local_extrema(f_i, f_neighbors, nb_slice)
    return _limit_with_extrema(strategy, raw_grad, nb_slice, f_i, u_max, u_min, distVec, Val(D), Val(DEGREE))
end

# The bounding limiters from the local extrema (`_local_extrema`, or taken in the pass of the cached fit,
# `apply_weights_extrema`: the same values)
@inline _uses_extrema(::Union{BarthJespersenLimiter, VenkatakrishnanLimiter}) = true
@inline _uses_extrema(::Any) = false
@inline function _limit_with_extrema(strategy::Union{BarthJespersenLimiter{Mode}, VenkatakrishnanLimiter{Mode}},
                                     raw_grad::SVector{B_LEN, State{M, T}}, nb_slice, f_i::State{M, T}, u_max::State{M, T},
                                     u_min::State{M, T}, distVec, ::Val{D}, ::Val{DEGREE}) where {B_LEN, M, T, D, DEGREE, Mode}
    phi_i = _bounding_phi(strategy, raw_grad, nb_slice, f_i, u_max, u_min, distVec, Val(DEGREE))
    return SVector{B_LEN, State{M, T}}(ntuple(Val(B_LEN)) do k
        @inline
        if Mode === :hard || k <= D
            raw_grad[k] .* phi_i
        else
            raw_grad[k]
        end
    end)
end

# =========================================================================
# 1D DIRECTIONAL LIMITERS (Minmod & Superbee)
# =========================================================================
# Sign tests instead of products: `sL * sR` underflows to zero for slopes below ~1e-154 (1e-19 in Float32)
@inline _same_sign(a, b) = !iszero(a) && !iszero(b) && signbit(a) == signbit(b)

# Minmod and Superbee limit along the 1-D stencil only: rejected when the scheme is built (the kernel-side error
# below stays as a guard for a scheme used on a grid of another dimension)
_check_limiter_dimension(limiter, D::Int) = nothing
function _check_limiter_dimension(limiter::Union{SuperbeeLimiter, MinmodLimiter}, D::Int)
    D == 1 || throw(ArgumentError("$(nameof(typeof(limiter))) is a one-dimensional limiter and cannot be used in $(D)-D; " *
                                  "use BarthJespersenLimiter or VenkatakrishnanLimiter instead."))
    return nothing
end

function _limit_slopes(strategy::Union{SuperbeeLimiter, MinmodLimiter}, raw_grad, nb_slice, f_i, f_neighbors,
                       pg::ParticleGrid{D}, distVec, ::Val) where {D}
    error("$(nameof(typeof(strategy))) is a one-dimensional limiter and cannot be used on a $(D)-D grid; " *
          "use BarthJespersenLimiter or VenkatakrishnanLimiter instead.")
end

function _limit_slopes(
    strategy::Union{SuperbeeLimiter{Mode}, MinmodLimiter{Mode}},
    raw_grad::SVector{B_LEN, State{M, T}},
    nb_slice::OrdinalRange{Int, Int},
    f_i::State{M, T},
    f_neighbors::AbstractVector{State{M, T}},
    pg::ParticleGrid{1, M, T},
    distVec::AbstractVector{Space{1, T}},
    ::Val{DEGREE}
) where {B_LEN, M, T, DEGREE, Mode}
    
    val_L, val_R = f_i, f_i
    dist_L, dist_R = zero(T), zero(T)
    # Nearest neighbour on each side; (nearly) coincident particles are skipped, relative to the spacing
    min_dist = T(1e-6) * pg.meta.dx[1]

    @inbounds for global_idx in nb_slice
        dx_k = distVec[global_idx][1]

        if dx_k > min_dist && (iszero(dist_R) || dx_k < dist_R)
            val_R = f_neighbors[global_idx]
            dist_R = dx_k
        elseif dx_k < -min_dist && (iszero(dist_L) || dx_k > dist_L)
            val_L = f_neighbors[global_idx]
            dist_L = dx_k
        end
    end

    slope_L = iszero(dist_L) ? zero(State{M, T}) : (f_i - val_L) / (-dist_L)
    slope_R = iszero(dist_R) ? zero(State{M, T}) : (val_R - f_i) / dist_R

    phi_scale = State{M, T}(ntuple(Val(M)) do m
        @inline
        sL = slope_L[m]
        sR = slope_R[m]
        orig_slope = raw_grad[1][m]

        if !_same_sign(sL, sR)
            zero(T)
        else
            new_slope = limiter_phi(strategy, sL / sR) * sR

            _same_sign(orig_slope, new_slope) ? clamp(new_slope / orig_slope, zero(T), one(T)) : zero(T)
        end
    end)
    
    limited_grad = SVector{B_LEN, State{M, T}}(ntuple(Val(B_LEN)) do k
        @inline
        if Mode === :hard || k <= 1 
            raw_grad[k] .* phi_scale
        else
            raw_grad[k] 
        end
    end)
    
    return limited_grad
end