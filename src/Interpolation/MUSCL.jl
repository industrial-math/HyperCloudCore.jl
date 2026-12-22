export MUSCL

# =========================================================================
# DIVERGENCE ORDER DISPATCH
# =========================================================================
# Interpolator-table entry (fit degree + 1) of the divergence for consistency order `o`. On (nearly)
# symmetric stencils the derivative of a least-squares fit of degree q is O(h^q) for even q (the next
# monomial d^(q+1) is odd and aliases into the gradient) but O(h^(q+1)) for odd q (the next monomial is
# even and orthogonal to it). Degree o - 1 therefore gives order o for even o only; odd orders use degree o
# (MUSCL3: 2nd → 3rd order, MUSCL5: 4th → 5th). In 3-D the bump stops at degree 3 (basis size).
@inline function _div_idx(::Val{D}, o::Int) where {D}
    o <= 2 && return 2
    return (isodd(o) && (D < 3 || o <= 3)) ? o + 1 : o
end
@inline _resolve_div_idx(::Val{0}, ::Val{D}, p_order) where {D} = _div_idx(Val(D), p_order)
@inline _resolve_div_idx(::Val{DO}, ::Val{D}, p_order) where {DO, D} = _div_idx(Val(D), DO)

# The divergence entry of a particle with `num_nb` neighbours. The fit of degree q (with its constant term)
# has basis_count(D, q) + 1 unknowns. The odd-order degree bump is only used on stencils with at least 1.5×
# as many neighbours (an exactly determined fit is fragile on moving grids: 1-D, R = 2.5Δx has 4 neighbours
# for the 4 unknowns of degree 3); any fit needs at least as many neighbours as unknowns.
@inline function _divergence_index(::Val{DO}, ::Val{D}, p_order::Int, num_nb::Int) where {DO, D}
    idx  = _resolve_div_idx(Val(DO), Val(D), p_order)
    base = max(2, DO == 0 ? p_order : DO)                         # entry without the odd-order bump
    if idx > base && 2 * num_nb < 3 * (basis_count(D, idx - 1) + 1)
        idx = base
    end
    while idx > 2 && num_nb < basis_count(D, idx - 1) + 1
        idx -= 1
    end
    return idx
end

# =========================================================================
# MUSCL STRUCTURE
# =========================================================================

"""
    MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER, INTERPS, L, NF} <: DivergenceInterpolator
    MUSCL(::Type{T}, dimension::Int, M::Int, max_order::Int, limiter, flux; div_order::Int=0)
    (muscl::MUSCL)(eq, i, f_i, nb_slice, pg, U, ib, strategy)

A divergence interpolator executing MUSCL-type interface reconstruction and flux evaluation. It dynamically tracks particle polynomial limits strictly via the underlying grid core.

# Constructors

    MUSCL(::Type{T}, dimension::Int, M::Int, max_order::Int, limiter, flux; div_order::Int=0)

- `T`: The numeric type (e.g., `Float64`).
- `dimension`: Spatial dimension.
- `M`: Number of state components.
- `max_order`: Maximum consistency order; the reconstruction has degree `max_order - 1.
- `limiter`: The slope/gradient limiter applied during the pre-gather pass to enforce monotonicity.
- `flux`: The numerical flux function used to resolve interface states.
- `div_order`: Target order for the final divergence calculation (defaults to `0`, adapting to the maximum available order). The divergence is fitted with degree `order - 1` for even and degree `order` for odd orders (see `_div_idx`), with a constant term so that its weights sum to zero.
- `streamed` (keyword, default `false`): accumulate the divergence in the flux pass with cached per-slot weights instead of buffering the flux differences and fitting them afterwards; same numbers up to round-off, no per-slot flux buffer, and the per-neighbour cost no longer grows with the number of fit terms (see [Streamed divergence](@ref)).
- `moment_correction` (keyword, default `false`): first-order schemes (`max_order = 1`) only. Adds the non-negative dissipation `Σ_d s_ij,d e^d_ij (U_j - U_i)` whose weights cancel the first moment of the Rusanov dissipation, so that the first-order scheme is consistent on irregular clouds (see [Moment-corrected first-order dissipation](@ref)). Ignored for higher orders.
- `conservative_plain_weights` (keyword, default `false`): project the cached linear divergence weights on a fixed cloud. Requires `streamed = true`. See [Conservative plain-pair weights](@ref).

# Callable / Functor

    (muscl::MUSCL)(eq, i, f_i, nb_slice, pg, U, ib, strategy) -> State{M, T}

Computes the divergence of the flux at particle `i`. Note that `MUSCL` relies on a pre-calculation pass (`update_content!`) to compute and limit the local gradients beforehand. The execution follows these steps:
- Retrieves the pre-calculated, limited gradients for particle `i` and its neighbors.
- Evaluates the reconstructed states at the midpoint between particles using distance-scaled spatial basis polynomials.
- Interface degrees are chosen by the MOOD strategy via `_get_interface_orders` (EPD0/StrictEPD0: own order per side; EPD1: edge minimum; EPD2: neighbourhood minimum).
- Resolves the interface using the provided numerical flux function.
- Computes the final divergence using the dynamically resolved divergence order.

# Fields
- `interpolators`: Pre-allocated tuple of interpolators up to `MAX_ORDER`, using `ConstantReconstruction` for the first-order base.
- `limiter`: The assigned slope limiter.
- `flux`: The associated numerical flux function (`NF`).
- `gradients`: A pre-allocated vector storing the reconstructed, limited spatial gradients for all particles.
- `grad_weights`, `div_weights`: cached inverse MLS moment matrices (`MLSWeights`) of the full-order reconstruction and divergence fits, refreshed by `prepare_geometry!` when the grid geometry changes. The divergence fit of each particle has the degree its stencil carries at full order (`_divergence_index`; zero-padded where the neighbour-count safeguard lowers it).
- `dweights`: per-slot derivative weights of the cached divergence fit, used by the streamed divergence and, through their signs, by [`AlignedRusanovFlux`](@ref) (refreshed with the divergence cache; `get_time_step` uses them too, so every scheme keeps them).
- `mweights`: per-slot moment-correction weights `e^d_ij ≥ 0` of a first-order scheme with `moment_correction` (refreshed with `dweights`; empty otherwise).
- `streamed`: `Val(true)` if the flux pass accumulates the divergence with `dweights` instead of writing the flux differences to the per-slot buffer and fitting them afterwards (keyword `streamed` of the constructor, see [Streamed divergence](@ref)).
- `moment`: `Val(true)` for `moment_correction`.

The per-particle caches are `Growable` buffers whose array type is the `storage` keyword of the constructor
(`Array` by default; `ROCArray` etc. for a grid built with `device_grid`).
"""
struct MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER, INTERPS, L, NF, VG <: AbstractVector{SVector{B_LEN, State{M, T}}}, WG, WD,
             VS <: AbstractVector{Space{D, T}}, SF <: Val, MC <: Val, CP} <: DivergenceInterpolator
    interpolators::INTERPS
    limiter::L
    flux::NF
    gradients::VG
    # Cached inverse MLS moment matrices for a frozen geometry (see `MLSWeights`): the full-order reconstruction and the
    # divergence fit. They are the same object when both use the same degree. Particles at reduced (MOOD)
    # order fall back to the direct solves.
    grad_weights::WG
    div_weights::WD
    # Derivative weights c_ij of the cached (full-order) divergence fit, one per neighbour slot (physical units, so
    # 2 V_i c_ij is the face vector): the streamed divergence accumulates Σ_j c_ij · ΔF_ij with them and
    # `AlignedRusanovFlux` sorts by their signs. Filled with the divergence cache (`update_divergence_weights!`),
    # empty when neither is used.
    dweights::VS
    # Moment-correction weights e^d_ij ≥ 0 per slot and axis (first-order schemes with `moment_correction`):
    # Σ_j e^d_ij x_ij = -Σ_j g^d_ij x_ij for the dissipation coefficients g^d_ij of the flux, so the
    # dissipation Σ_j Σ_d s_ij,d (g^d_ij + e^d_ij)(U_j - U_i) has no first moment. Empty otherwise.
    mweights::VS
    # `Val(true)`: the flux pass accumulates the divergence with the per-slot weights (no per-slot flux
    # buffer, no fit after the loop); `Val(false)`: the flux differences are written per slot and fitted.
    streamed::SF
    moment::MC
    projection_grid::CP    # weak grid reference, fixed-cloud and volume versions (host only)
end

# Interpolator-table entry the divergence uses at full order (see `_resolve_div_idx`).
@inline _full_div_idx(::Val{MAX_ORDER}, ::Val{DIV_ORDER}, ::Val{D}) where {MAX_ORDER, DIV_ORDER, D} =
    _div_idx(Val(D), DIV_ORDER == 0 ? MAX_ORDER : DIV_ORDER)

@inline scheme_order(::MUSCL{D, M, T, B_LEN, MAX_ORDER}) where {D, M, T, B_LEN, MAX_ORDER} = MAX_ORDER
# The scheme's numerical flux, and the scheme with another one (the same caches: the emission pass of `WallFaces`)
_scheme_flux(m::MUSCL) = m.flux
_with_flux(m::MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}, flux) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER} =
    MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}(m.interpolators, m.limiter, flux, m.gradients, m.grad_weights, m.div_weights, m.dweights,
                                                m.mweights, m.streamed, m.moment, m.projection_grid)

function MUSCL(
    ::Type{T}, dimension::Int, M::Int, max_order::Int,
    limiter, flux;
    div_order::Int=0, storage::Type{AT} = Array, streamed::Bool = false, moment_correction::Bool = false,
    conservative_plain_weights::Bool = false
) where {T, AT <: AbstractArray}
    @assert max_order >= 1 "MUSCL must have a maximum order of at least 1."
    @assert div_order >= 0 "Divergence order only supports 0 (adaptive) or positive values!"
    _check_limiter_dimension(limiter, dimension)
    
    if div_order > max_order; div_order = max_order; end
    
    max_degree = max(1, max_order - 1)
    B_LEN_VAL = basis_length(Val(dimension), Val(max_degree))
    B_LEN = typeof(B_LEN_VAL).parameters[1]

    # Entry k reconstructs with degree k - 1 (entry 1: piecewise constant). The divergence always uses
    # an entry ≥ 2 (`_resolve_div_idx`), so a first-order scheme still needs the degree-1 interpolator
    # for its divergence; without it the flux divergence was identically zero. Odd orders fit the
    # divergence one degree above the reconstruction (`_div_idx`), so the table can be one entry longer.
    full_div = _full_div_idx(Val(max_order), Val(div_order), Val(dimension))
    if conservative_plain_weights
        full_div == 2 || _no_projection("requires a linear divergence fit to preserve polynomial exactness")
        streamed || _no_projection("requires streamed divergence (streamed = true)")
        !(max_order == 1 && moment_correction) ||
            _no_projection("cannot be combined with first-order moment correction")
        # Give tied displacement axes the same reciprocal ordering as the wall pass.
        flux isa WallFaces || (flux = _PlainFaces(flux))
    end
    projection_grid = conservative_plain_weights ? Ref((WeakRef(nothing), -1, -1)) : nothing
    interps = ntuple(Val(max(2, max_order, full_div))) do k
        k == 1 ? ConstantReconstruction() : Interpolator{dimension, k - 1, 1}()
    end

    # Cached weights: the reconstruction degree at full order and the divergence degree at full order (the
    # divergence fit has a constant term, so it never shares the reconstruction matrices).
    div_degree = full_div - 1
    grad_weights = MLSWeights{B_LEN, max_degree, T}(AT)
    div_weights  = MLSWeights{typeof(basis_length(Val(dimension), Val(div_degree))).parameters[1] + 1, div_degree, T}(AT; intercept = true)

    return MUSCL{dimension, M, T, B_LEN, max_order, div_order}(interps, limiter, flux, Growable{SVector{B_LEN, State{M, T}}}(AT),
                                                              grad_weights, div_weights, Growable{Space{dimension, T}}(AT),
                                                              Growable{Space{dimension, T}}(AT), Val(streamed), Val(moment_correction), projection_grid)
end

# Infers the storage types (host vectors, or device views when adapted for a kernel).
MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}(interps, limiter, flux, gradients, grad_weights, div_weights, dweights, mweights, streamed, moment, projection_grid = nothing) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER} =
    MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER, typeof(interps), typeof(limiter), typeof(flux), typeof(gradients),
          typeof(grad_weights), typeof(div_weights), typeof(dweights), typeof(streamed), typeof(moment), typeof(projection_grid)}(
        interps, limiter, flux, gradients, grad_weights, div_weights, dweights, mweights, streamed, moment, projection_grid)

"`true` if the scheme accumulates its divergence in the flux pass (keyword `streamed`)."
@inline _streamed(m::MUSCL) = m.streamed isa Val{true}

# `true` for a first-order scheme with `moment_correction` (the correction is not applied at higher orders).
@inline _moment_active(m::MUSCL{D, M, T, B_LEN, MAX_ORDER}) where {D, M, T, B_LEN, MAX_ORDER} =
    MAX_ORDER == 1 && m.moment isa Val{true}

# A streamed scheme never touches the per-slot flux buffers of the stepper.
@inline uses_slot_buffers(m::MUSCL) = !_streamed(m)

# The divergence degree of a particle at full order: the full-degree fit, or the degree the neighbour-count safeguard
# of `_divergence_index` lowers it to on a small stencil (1-D MUSCL3 with R = 2.5Δx: degree 2 instead of 3).
struct _FullOrderDivDegree{DO, D, MAX_ORDER} end
@inline (::_FullOrderDivDegree{DO, D, MO})(num_nb::Int) where {DO, D, MO} = _divergence_index(Val(DO), Val(D), MO, num_nb) - 1

function prepare_geometry!(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}, pg::ParticleGrid) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}
    if muscl.flux isa WallFaces
        _check_handback_scheme(muscl.flux.handback, muscl)
    else
        _check_unwrapped_handback(pg)
    end
    projection = muscl.projection_grid
    wd = muscl.div_weights
    reproject = false
    if projection !== nothing
        _is_moving(pg) && _no_projection("requires a static grid and stationary wall geometry")
        grid, cloud, volumes = projection[]
        if grid.value === pg.meta
            cloud == _fixed_cloud_version(pg.meta) ||
                _no_projection("requires a fixed particle cloud (grid geometry changed after the projection)")
            reproject = volumes != pg.meta.volume_version
        end
    end
    update_weights!(muscl.grad_weights, pg)
    v0 = wd.version[]
    # Every particle's divergence fit at full order is cached, also where the safeguard lowers its degree: the
    # flux pass then hits the cache, and `dweights` (streamed divergence, aligned flux, CFL estimate) are the weights
    # of the fit in use
    wd === muscl.grad_weights || update_weights!(wd, pg, _FullOrderDivDegree{DIV_ORDER, D, MAX_ORDER}())
    # the per-slot weights serve the streamed divergence, the aligned flux, the moment correction and the
    # CFL estimate (`_cfl_slot_weights`): kept for every scheme
    refreshed = reproject || v0 != wd.version[] || length(muscl.dweights) < length(pg.neighbor.indices)
    if refreshed
        w = muscl.flux
        w isa WallFaces && _check_handback_fits!(w.handback, w, muscl, pg)
        update_divergence_weights!(muscl, pg)
        _moment_active(muscl) && update_moment_weights!(muscl, pg)
        _warn_unwrapped_walls(muscl.flux, pg)
    end
    # (walls that close their pairs, see `WallFaces`: the roles of the particles next to them and the partners' face vectors)
    if projection !== nothing && refreshed
        try
            _prepare_projected_weights!(muscl.flux, pg, muscl.dweights, wd.ok)
        catch
            wd.version[] = -1
            rethrow()
        end
        projection[] = (WeakRef(pg.meta), _fixed_cloud_version(pg.meta), pg.meta.volume_version)
    else
        _prepare_wall_faces!(muscl.flux, pg, muscl.dweights)
    end
    return nothing
end

"""
    update_divergence_weights!(muscl::MUSCL, pg::ParticleGrid)

The derivative weights of the cached full-order divergence fit (of the degree each stencil carries) for every neighbour slot (`dweights`), from the
current divergence cache: rows 2..D+1 of `inv(N) w_j p̃_j`, scaled to physical units. Zero where the cache
has no factorisation for the particle (such a particle takes a dynamic fit, whose weights are solved per slot).
Called by `prepare_geometry!` when the cache was refreshed, for streamed schemes and the aligned flux.
"""
function update_divergence_weights!(muscl::MUSCL{D, M, T}, pg::ParticleGrid{D, M, T}) where {D, M, T}
    wd = muscl.div_weights
    nb = pg.neighbor
    ensure_capacity!(muscl.dweights, length(nb.indices))
    foreach_particle(_weights_body!, get_backend(), pg.meta.N,
        (muscl.dweights, wd.inv_moment, wd.ok, nb.ranges, nb.distances, nb.weights, _cache_invL(wd),
         _fit_degree(wd), Val(_has_intercept(wd)), Val(D)))
    return nothing
end

@inline _fit_degree(::AbstractMLSWeights{B, IO, T}) where {B, IO, T} = Val(IO)

# Kernel body (see Backend.jl): per-slot derivative weights of particle `i` (D·B flops per slot with the
# derivative rows of the cached inverse).
@inline function _weights_body!(i, dweights, inv_moment, ok, ranges, dists, wts, invL, val_io, val_c::Val{C}, valD::Val{D}) where {C, D}
    if ok[i]
        R = _derivative_rows(inv_moment[i], valD, Val(C ? 1 : 0))
        @inbounds for k in ranges[i]
            dweights[k] = (R * (wts[k] * _fit_basis(val_c, val_io, dists[k] * invL))) * invL
        end
    else
        @inbounds for k in ranges[i]
            dweights[k] = zero(eltype(dweights))
        end
    end
    return nothing
end

"""
    update_moment_weights!(muscl::MUSCL, pg::ParticleGrid)

The moment-correction weights `e^d_ij ≥ 0` of a first-order scheme with `moment_correction` (`mweights`),
from `dweights` and the geometry. The Rusanov dissipation of axis `d` enters particle `i` with the coefficient
`s_ij,d g^d_ij`, `g^d_ij = |c^d_ij|` for [`AlignedRusanovFlux`](@ref) (`c^d_ij sign(x^d_ij)` for the geometric
sorting), whose first moment `β^d_i = Σ_j g^d_ij x_ij` does not vanish on an irregular cloud. Per axis,
`e^d_ij = (x̃_ij · μ)₊` with the `μ` that solves `Σ_j e^d_ij x_ij = -β^d_i` (a convex problem in `D`
unknowns, semismooth Newton; it has a solution whenever `-β^d_i` lies in the cone of the offsets, e.g. for
every particle surrounded by its neighbours). Zero for a particle where it has none or without a cached
factorisation. The weights of a particle are scaled down so that `Σ_j Σ_d e^d_ij ≤ Σ_j Σ_d |c^d_ij|`
(`_MOMENT_CAP`): at most twice the dissipation, so near-degenerate one-sided stencils at boundaries are only
partly corrected instead of getting a huge dissipation (interior particles of clouds with jitter up to 0.4
stay below the cap). Called by `prepare_geometry!` with the divergence weights.
"""
function update_moment_weights!(muscl::MUSCL{D, M, T}, pg::ParticleGrid{D, M, T}) where {D, M, T}
    nb = pg.neighbor
    ensure_capacity!(muscl.mweights, length(nb.indices))
    foreach_particle(_mweights_body!, get_backend(), pg.meta.N,
        (muscl.mweights, muscl.dweights, nb.ranges, nb.distances, _cache_invL(muscl.div_weights), muscl.flux, Val(D)))
    return nothing
end

# The dissipation coefficient of axis `d` for divergence weight `c` (without the speed): `sort_flux` puts `i`
# on the left where the sorting direction is positive, so the Rusanov dissipation enters with `c_d` there and
# with `-c_d` elsewhere.
@inline _dissipation_coefficient(flux, c::Space{D, T}, dist::Space{D, T}) where {D, T} =
    Space{D, T}(ntuple(d -> (_dissipation_direction(flux, c, dist, true)[d] > zero(T) ? c[d] : -c[d]), Val(D)))

# Upper bound of Σ_j Σ_d e^d_ij relative to the dissipation Σ_j Σ_d |c^d_ij| of a particle.
const _MOMENT_CAP = 1

# Kernel body (see Backend.jl): moment-correction weights of particle `i`, one `D`-dimensional solve per axis.
@inline function _mweights_body!(i, mweights, dweights, ranges, dists, invL, flux, ::Val{D}) where {D}
    T  = eltype(eltype(mweights))
    rg = ranges[i]
    mus = ntuple(Val(D)) do d
        b = zero(SVector{D, T})
        @inbounds for k in rg
            b += _dissipation_coefficient(flux, dweights[k], dists[k])[d] * (dists[k] * invL)
        end
        _moment_mu(-b, rg, dists, invL)
    end
    sum_e, sum_g = zero(T), zero(T)
    @inbounds for k in rg
        x = dists[k] * invL
        sum_e += sum(d -> max(zero(T), dot(x, mus[d])), 1:D)
        sum_g += sum(abs, dweights[k])
    end
    scale = sum_e > T(_MOMENT_CAP) * sum_g ? T(_MOMENT_CAP) * sum_g / sum_e : one(T)
    @inbounds for k in rg
        x = dists[k] * invL
        mweights[k] = Space{D, T}(ntuple(d -> scale * max(zero(T), dot(x, mus[d])), Val(D)))
    end
    return nothing
end

# `μ` with Σ_k (x̃_k · μ)₊ x̃_k = b over the scaled offsets of the slots `rg`: the minimiser of the convex
# Φ(μ) = ½ Σ_k (x̃_k · μ)₊² - b · μ, by Newton steps on the active slots (x̃_k · μ > 0) with backtracking. Φ is
# bounded below iff b lies in the cone of the offsets; zero (no correction) if no solution is found.
@inline function _moment_mu(b::SVector{D, T}, rg, dists, invL) where {D, T}
    nb2 = sum(abs2, b)
    nb2 > zero(T) || return zero(SVector{D, T})
    H = zero(SMatrix{D, D, T, D * D})
    @inbounds for k in rg
        x = dists[k] * invL
        H += x * x'
    end
    C = _cholesky_sym(H)
    _pivots_ok(C, H) || return zero(SVector{D, T})
    μ   = T(2) * (C \ b)                       # about half of the offsets are active
    tol = sqrt(eps(T))
    for _ in 1:30
        H = zero(SMatrix{D, D, T, D * D})
        g = -b
        φ = -dot(b, μ)
        @inbounds for k in rg
            x = dists[k] * invL
            t = dot(x, μ)
            if t > zero(T)
                H += x * x'
                g += t * x
                φ += t * t / 2
            end
        end
        sum(abs2, g) <= tol * tol * nb2 && return μ
        C = _cholesky_sym(H)
        _pivots_ok(C, H) || return zero(SVector{D, T})   # no active slot spans the space: no solution here
        Δ  = C \ g
        gΔ = dot(g, Δ)
        λ  = one(T)
        for _ in 1:40                           # Armijo backtracking on Φ
            μn = μ - λ * Δ
            φn = -dot(b, μn)
            @inbounds for k in rg
                t = dot(dists[k] * invL, μn)
                t > zero(T) && (φn += t * t / 2)
            end
            φn <= φ - λ * gΔ / 4 && break
            λ /= 2
        end
        μ = μ - λ * Δ
    end
    return zero(SVector{D, T})
end

# The direction that sorts the interface states of slot `k`: the distance for every flux but
# `AlignedRusanovFlux`, which uses the signs of `w_k`, the divergence weights the slot's flux difference is
# multiplied with, on the pairs where either particle is below the full order and on every pair of a
# first-order scheme (K = 1) (`below`). Whether the aligned sorting applies is symmetric in the pair, the
# orientation is not: `i` uses sign(c_ij), `j` sign(c_ji), which agree only where the two weights have
# opposite signs (1-D, lattices; not every slot of a jittered 2-D cloud). Elsewhere the geometric sorting keeps
# the error constant of the plain flux.
@inline _dissipation_direction(::NumericalFluxFunction, w_k, dist_k, below::Bool) = dist_k
@inline _dissipation_direction(::AlignedRusanovFlux, w_k, dist_k, below::Bool) = below ? sign.(w_k) : dist_k

function update_size!(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER}, N_particles::Int) where {D, M, T, B_LEN, MAX_ORDER}
    ensure_capacity!(muscl.gradients, N_particles)
    fill!(muscl.gradients, zero(eltype(muscl.gradients)))
    return nothing
end

# =========================================================================
# PRE-GATHER PASS: CALCULATE AND STORE GRADIENTS
# =========================================================================

@inline update_content!(muscl::MUSCL{D, M, T}, i::Int, f_i::State{M, T}, nb_slice::OrdinalRange{Int, Int}, pg::ParticleGrid{D, M, T},
                        U::AbstractVector{State{M, T}}, ib::InteractionBuffer{D, M, T}) where {D, M, T} =
    _update_content!(muscl, Val(:all), i, f_i, nb_slice, pg, U, ib)
# The pre-pass of particle `i` on the path `P` (see `_muscl_divergence`): a particle of the other pass of a split is skipped
@inline function _update_content!(
    muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER}, ::Val{P}, i::Int, f_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    pg::ParticleGrid{D, M, T}, U::AbstractVector{State{M, T}}, ib::InteractionBuffer{D, M, T}
) where {D, M, T, B_LEN, MAX_ORDER, P}
    df = neighbour_differences(U, pg, f_i)
    num_nb = length(nb_slice)
    p_order = pg.core.particle_orders[i]

    # A starved neighbourhood (fewer neighbours than the basis_count(D, p - 1) unknowns of the reconstruction)
    # lowers the order to the highest one it supports, stored in the core arrays for the flux pass (it went straight
    # to order 1 before, e.g. a 2-D particle with 4 neighbours lost its linear reconstruction for want of a quadratic)
    while p_order > 1 && num_nb < basis_count(D, p_order - 1)
        p_order -= 1
    end
    p_order < pg.core.particle_orders[i] && (pg.core.particle_orders[i] = p_order)

    dist_all = get_distances(pg)
    w_all = get_weights(pg)

    wg = muscl.grad_weights
    cached = p_order == MAX_ORDER && p_order > 1 && is_current(wg, pg) && wg.ok[i]
    P === :common && !cached && return nothing
    P === :rare && cached && return nothing
    if cached && _uses_extrema(muscl.limiter)
        # the cached fit and the extrema of the bounding limiters in one pass over the neighbours' states
        raw_grad, u_max, u_min = apply_weights_extrema(wg, i, nb_slice, dist_all, w_all, U, pg.neighbor.indices, f_i)
        muscl.gradients[i] = _limit_with_extrema(muscl.limiter, raw_grad, nb_slice, f_i, u_max, u_min, dist_all, Val(D), Val(MAX_ORDER - 1))
        return nothing
    end
    raw_grad = if cached
        apply_weights(wg, i, nb_slice, dist_all, w_all, df)   # cached full-order fit
    else
        scale_val = minimum(pg.meta.dx)
        if P === :rare
            # The out-of-line dispatch copies the kernel arguments (2456 B of stack with wall faces).
            @inline dispatch_interpolator(muscl.interpolators, p_order, nb_slice, dist_all, w_all, df, scale_val, Val(B_LEN), State{M, T})
        else
            dispatch_interpolator(muscl.interpolators, p_order, nb_slice, dist_all, w_all, df, scale_val, Val(B_LEN), State{M, T})
        end
    end

    if p_order == 1
        muscl.gradients[i] = raw_grad
    else
        muscl.gradients[i] = _limit_slopes(muscl.limiter, raw_grad, nb_slice, f_i, neighbour_states(U, pg), pg, dist_all, Val(MAX_ORDER - 1))
    end
    return nothing
end

# =========================================================================
# FLUX PASS: RECONSTRUCT INTERFACES AND COMPUTE DIVERGENCE
# =========================================================================

@inline (muscl::MUSCL{D, M, T})(eq::HyperbolicPDE, i::Int, f_i::State{M, T}, nb_slice::OrdinalRange{Int, Int}, pg::ParticleGrid{D, M, T},
                                 U::AbstractVector{State{M, T}}, ib::InteractionBuffer{D, M, T}, strategy::MOODStrategy) where {D, M, T} =
    _muscl_divergence(muscl, Val(:all), eq, i, f_i, nb_slice, pg, U, ib, strategy)

# The divergence of particle `i` on the path `P`: `:all`, or a split pass (see `_CommonPath`): `:common`, the particles
# whose fit is the cached full-order one (the other branches are not compiled), `:rare`, the others; a particle of the other
# pass gets `nothing` (the caller skips it)
@inline function _muscl_divergence(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}, ::Val{P},
    eq::HyperbolicPDE, i::Int, f_i::State{M, T}, nb_slice::OrdinalRange{Int, Int},
    pg::ParticleGrid{D, M, T}, U::AbstractVector{State{M, T}}, ib::InteractionBuffer{D, M, T}, strategy::MOODStrategy
) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER, P}

    if isempty(nb_slice)
        return P === :common ? nothing : zero(State{M, T})          # (the rare pass, which compiles the full code, takes it)
    end

    eff_order_i = pg.core.particle_orders[i]
    div_idx = _divergence_index(Val(DIV_ORDER), Val(D), eff_order_i, length(nb_slice))
    wd      = muscl.div_weights
    # the cache holds every particle's fit at full order, of the degree its stencil carries (`_FullOrderDivDegree`); the
    # same test as `_muscl_cached`, written out (the call cost the CPU path 3–6 % of an Euler step)
    cached  = is_current(wd, pg) && wd.ok[i] && div_idx == _divergence_index(Val(DIV_ORDER), Val(D), MAX_ORDER, length(nb_slice))
    P === :common && !cached && return nothing
    P === :rare && cached && return nothing

    # Without the cached fit the aligned flux needs the weights of the dynamic fit in every slot, so it takes the
    # per-slot path also when the scheme is buffered (same fit as `compute_dynamic_divergence`). A frame with the
    # pair-antisymmetrised dissipation (`_pairwise_dissipation`, the Lagrangian frame) needs the per-slot weights too.
    per_slot = _streamed(muscl) || _pairwise_dissipation(eq)
    div = if per_slot && cached
        _flux_loop(muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i, CachedWeights())
    elseif (per_slot || _per_slot_weights(muscl.flux)) && !cached
        _dispatch_streamed_dynamic(div_idx, Val(_full_div_idx(Val(MAX_ORDER), Val(DIV_ORDER), Val(D))),
                                   muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i)
    else
        extra = _flux_loop(muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i, BufferedFlux())
        fit = if cached
            apply_weights_divergence(wd, i, nb_slice, get_distances(pg), get_weights(pg), ib.df_flux)   # cached full-order fit
        elseif P === :rare && (eq isa BlockOf || (eq isa ALEFrame && eq.eq isa BlockOf))
            # Inlining cut the buffered block frame from 2744 B to 272 B. Whole-state fits spill more when inlined.
            @inline compute_dynamic_divergence(muscl.interpolators, div_idx, nb_slice, get_distances(pg), get_weights(pg),
                                               ib.df_flux, ib.df_scratch, pg.meta.dx)
        else
            compute_dynamic_divergence(muscl.interpolators, div_idx, nb_slice, get_distances(pg), get_weights(pg),
                                       ib.df_flux, ib.df_scratch, pg.meta.dx)
        end
        _moment_active(muscl) ? fit + extra : fit
    end

    return T(2.0) * div
end

# =========================================================================
# THE RARE PATHS OUT OF THE HOT KERNELS
#
# A GPU allocates a kernel's registers for its heaviest path. The flux and pre-pass kernels of MUSCL carry the dynamic fits
# (a moment matrix assembled and factorised per particle) for the particles without a cached fit (a starved stencil, an order
# MOOD lowered), which are few or none, and that code set the register count, and with it the occupancy, of every particle
# (255 registers and spills for the flux pass of a block width of 8). On a device the passes run twice instead: over the
# particles with the cached fit with a kernel that has only that path (`_CommonPath`), then over the others with the full
# code (`_RarePath`: its warps without such a particle return at once). Every particle computes what it computed before.
# =========================================================================
"`interp` on the particles with the cached fit only (a split pass, see above); the others are skipped."
struct _CommonPath{I} <: DivergenceInterpolator
    interp::I
end
"`interp` on the particles without the cached fit only (the second pass of a split, see `_CommonPath`)."
struct _RarePath{I} <: DivergenceInterpolator
    interp::I
end
const _PathOf = Union{_CommonPath, _RarePath}
# Whether the flux pass of particle `i` uses the cached full-order fit (the cache holds every particle's fit at full order,
# of the degree its stencil carries, `_FullOrderDivDegree`)
@inline function _muscl_cached(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}, i::Int, nb_slice, pg) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}
    isempty(nb_slice) && return false
    wd = muscl.div_weights
    @inbounds return is_current(wd, pg) && wd.ok[i] &&
        _divergence_index(Val(DIV_ORDER), Val(D), pg.core.particle_orders[i], length(nb_slice)) ==
        _divergence_index(Val(DIV_ORDER), Val(D), MAX_ORDER, length(nb_slice))
end
# Whether the flux pass of particle `i` belongs to this pass (decided before the pass writes anything for it)
@inline _in_pass(::Any, i, nb_slice, pg) = true
@inline _in_pass(p::_CommonPath, i, nb_slice, pg) = _muscl_cached(p.interp, i, nb_slice, pg)
@inline _in_pass(p::_RarePath, i, nb_slice, pg) = !_muscl_cached(p.interp, i, nb_slice, pg)
_path(::_CommonPath) = Val(:common)
_path(::_RarePath) = Val(:rare)
_with_interp(::_CommonPath, x) = _CommonPath(x)
_with_interp(::_RarePath, x) = _RarePath(x)
Adapt.adapt_structure(to, p::_PathOf) = _with_interp(p, adapt(to, p.interp))
@inline (p::_PathOf)(eq::HyperbolicPDE, i::Int, f_i, nb_slice, pg, U, ib, strategy) =
    _muscl_divergence(p.interp, _path(p), eq, i, f_i, nb_slice, pg, U, ib, strategy)
@inline update_content!(p::_PathOf, i::Int, f_i, nb_slice, pg, U, ib) = _update_content!(p.interp, _path(p), i, f_i, nb_slice, pg, U, ib)
@inline _conservative_ale(p::_PathOf) = _conservative_ale(p.interp)
# (`_moving_frame` asks the scheme only for `_conservative_ale`: a method for the passes was ambiguous with the Lagrangian movers')
# the scheme with its slot's gradient cache in a launch over blocks (`_slot_view` of the scheme, `BlockStepper.jl`)
@inline _slot_view(x::Tuple{<:_PathOf, <:AbstractVector}, off::Int, len::Int) = _with_interp(x[1], _slot_view((x[1].interp, x[2]), off, len))

# Whether the passes of MUSCL run split (see above): on a device backend; `_SPLIT_PATHS[]` overrides it (tests)
const _SPLIT_PATHS = Ref{Union{Nothing, Bool}}(nothing)
_split_paths(::Any, backend) = false
_split_paths(::MUSCL, backend) = something(_SPLIT_PATHS[], backend isa KABackend)
# `foreach_particle(body, backend, N, args)` once per pass of a split, with the pass in place of the scheme `args[K]`
# (the callers launch directly without a split: no closures and no extra call, which allocated in every step on a CPU)
function _foreach_particle_paths(body::F, backend, N::Int, args::Tuple, ::Val{K}) where {F, K}
    foreach_particle(body, backend, N, _replace_at(args, Val(K), _CommonPath(args[K])))
    foreach_particle(body, backend, N, _replace_at(args, Val(K), _RarePath(args[K])))
    return nothing
end
# The scheme with another numerical flux, sharing every cache (gradients, weights): the flux pass of the particles away
# from closing walls runs with the flux that `WallFaces` wraps (`_wall_flux_pass!`)
@inline _with_flux(m::MUSCL{D, M, T, B, MO, DO, I, L, NF, VG, WG, WD, VS, SF, MC, CP}, f::F) where {D, M, T, B, MO, DO, I, L, NF, VG, WG, WD, VS, SF, MC, CP, F} =
    MUSCL{D, M, T, B, MO, DO, I, L, F, VG, WG, WD, VS, SF, MC, CP}(m.interpolators, m.limiter, f, m.gradients, m.grad_weights, m.div_weights,
                                                                m.dweights, m.mweights, m.streamed, m.moment, m.projection_grid)
# `args` with `args[K] = x`
@generated function _replace_at(args::Tuple, ::Val{K}, x) where {K}
    return Expr(:tuple, (j == K ? :x : :(args[$j]) for j in 1:length(args.parameters))...)
end

# MUSCL adds the volume term of a `LagrangianFrame` to its pair fluxes (`ale_volume_term` in `_flux_loop`), so the
# stepper gives it the conservative frame on Lagrangian grids (`_moving_frame`)
@inline _conservative_ale(::MUSCL) = true

# The slot of particle `j` that lists `i` (0 if none: a one-sided pair)
@inline function _reverse_slot(indices, ranges, j::Int, i::Int)
    @inbounds for k in ranges[j]
        indices[k] == i && return k
    end
    return 0
end

# What the flux loop does with the flux difference ΔF_ij = F*_ij - F_i + jump of a slot: write it to the
# per-slot buffer for the fit afterwards, or accumulate the divergence Σ_j c_ij · ΔF_ij with per-slot weights
# c_ij (cached, or solved from the Cholesky factor of the particle's own moment matrix of degree q).
# `_slot_weight` gives c_ij once per slot, for the contraction and the aligned orientation. A buffered slot
# is only aligned on the cached fit (the dynamic one takes the per-slot path), whose weights are `dweights`.
struct BufferedFlux end
struct CachedWeights end
struct DynamicWeights{q, C, T}
    chol::C
    invL::T
end
DynamicWeights{q}(chol::C, invL::T) where {q, C, T} = DynamicWeights{q, C, T}(chol, invL)

@inline _slot_weight(::BufferedFlux, muscl::MUSCL{D, M, T}, k, dist_k, pg) where {D, M, T} =
    _per_slot_weights(muscl.flux) ? (@inbounds muscl.dweights[k]) : zero(Space{D, T})
@inline _slot_weight(::CachedWeights, muscl, k, dist_k, pg) = @inbounds muscl.dweights[k]
@inline function _slot_weight(dw::DynamicWeights{q}, muscl::MUSCL{D, M, T}, k, dist_k, pg) where {q, D, M, T}
    c = dw.chol \ ((@inbounds get_weights(pg)[k]) * _intercept_basis(Val(q), dist_k * dw.invL))
    return Space{D, T}(ntuple(d -> c[d + 1], Val(D))) * dw.invL
end

@inline function _consume(::BufferedFlux, ib, k, w_k, dF::Flux{D, M, T}) where {D, M, T}
    @inbounds ib.df_flux[k] = dF
    return zero(State{M, T})
end
@inline _consume(::Union{CachedWeights, DynamicWeights}, ib, k, w_k, dF::Flux) = _contract(w_k, dF)
# (unrolled over the axes, in the order of the loop: a run-time axis index into the `Flux` put it into local memory on a GPU)
@inline _contract(w::Space{D, T}, F::Flux{D, M, T}) where {D, M, T} =
    _axes_fold(@inline(d -> (@inbounds w[d]) * (@inbounds F[d])), zero(State{M, T}), Val(D))

# The pass over the neighbours of particle `i`: interface reconstructions and numerical flux per slot, then `_consume` for the flux difference. Returns the accumulated divergence (zero when the
# flux differences are buffered) plus the moment correction of a first-order scheme.
@inline function _flux_loop(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER}, eq, i, f_i::State{M, T}, nb_slice, pg, U, ib, strategy,
                            eff_order_i, how) where {D, M, T, B_LEN, MAX_ORDER}
    # (linear transport with the per-component upwind flux, the cached weights: the upwind value per axis, see below)
    _transport_loop_on() && how isa CachedWeights && _upwind_transport(muscl, eq) &&
        return _transport_loop(muscl, eq, i, f_i, nb_slice, pg, U, strategy, eff_order_i)
    grad_i     = @inbounds muscl.gradients[i]
    F_i        = flux(eq, f_i)
    dist_all   = get_distances(pg)
    nb_indices = pg.neighbor.indices
    orders     = pg.core.particle_orders
    degree     = Val(max(1, MAX_ORDER - 1))   # reconstruction degree; matches B_LEN of the cached gradients
    acc        = zero(State{M, T})
    pairwise   = _pairwise_dissipation(eq) && !(how isa BufferedFlux)
    vol        = _frame_volumes(eq, pg)
    acc_w      = zero(T)                      # Σ_j c_ij ⋅ (w_ij − w_i): the particle's volume rate (Lagrangian frame)
    isb        = pg.core.is_boundary
    ranges     = pg.neighbor.ranges
    dw         = muscl.dweights
    # closed wall pairs (`WallFaces`; nothing happens for another flux): what the particle needs for its pairs with the
    # ghosts of such a wall, and what it accumulates for the closure
    wall_i     = _wall_particle(muscl.flux, eq, pg, U, i)
    wall_acc   = _wall_zero(muscl.flux, eq)
    side_i     = _interface_side(strategy, pg, i)     # (what the interface orders of its pairs need of the particle)

    # The wall pass walks the full neighbour row, so its ordinal also indexes the compact reverse row.
    @inbounds for (q, global_idx) in enumerate(nb_slice)
        dist_k = dist_all[global_idx]
        j_idx  = nb_indices[global_idx]
        if _wall_skips(muscl.flux, pg, j_idx)       # (the emission pass of `WallFaces`: only the ghosts of its walls)
            acc += _consume(how, ib, global_idx, zero(Space{D, T}), zero(Flux{D, M, T}))
            continue
        end
        f_j    = U[j_idx]
        grad_j = muscl.gradients[j_idx]

        p_interface_i_raw = build_basis(degree,  T(0.5) * dist_k)
        p_interface_j_raw = build_basis(degree, -T(0.5) * dist_k)

        # Interface degrees resolved by the MOOD strategy (EPD0 / EPD1 / EPD2 / ...)
        interface_order_i, interface_order_j = _pair_orders(strategy, pg, side_i, i, j_idx)

        p_interface_i = mask_basis(p_interface_i_raw, interface_order_i, Val(D))
        p_interface_j = mask_basis(p_interface_j_raw, interface_order_j, Val(D))

        fij = f_i + sum(grad_i .* p_interface_i)
        fji = f_j + sum(grad_j .* p_interface_j)

        w_k   = _slot_weight(how, muscl, global_idx, dist_k, pg)
        below = MAX_ORDER == 1 || eff_order_i < MAX_ORDER || orders[j_idx] < MAX_ORDER   # K = 1: every edge
        dir   = _dissipation_direction(muscl.flux, w_k, dist_k, below)
        # (a pair with the ghost of a wall that closes its pairs: the wall's emission on the ghost's side)
        fij, fji, wall_k = _wall_states(muscl.flux, eq, pg, U, i, j_idx, wall_i, fij, fji, w_k, dir)

        F_ij = flux(eq, fij)
        F_ji = flux(eq, fji)

        f_L, f_R, F_L, F_R = sort_flux(fij, fji, F_ij, F_ji, dir)
        F_num   = muscl.flux(f_L, f_R, F_L, F_R, eq)
        # (what the wall faces' residual needs of the pair besides: the cached full-order slot weights, the distance, whether
        # it is below the full order and the sorted fluxes; nothing reads them for another flux. The weights go in as the
        # buffer, read at the slot only by the faces: without the divergence cache `dw` is empty)
        wall_acc = _wall_accumulate(muscl.flux, wall_acc, eq, pg, i, j_idx, global_idx, q, wall_i, wall_k, w_k, dir, F_num, f_L, f_R,
                                    (dw, dist_k, below, F_L, F_R))

        dwv = _frame_dw(eq, f_i, fij, fji)                                   # w_ij − w_i (zero outside the Lagrangian frame)
        # the volume term (w_ij − w_i) ⊗ U_i of the point-value form; a frame that tracks the volume rate carries the
        # volume change in the stage volumes instead (content form) and gets none
        vterm = _tracks_volume(eq) ? zero(Flux{D, M, T}) : Flux{D, M, T}(ntuple(d -> dwv[d] * f_i, Val(D)))
        acc += _consume(how, ib, global_idx, w_k, F_num - F_i + vterm)
        acc_w += sum(w_k .* dwv)
        if pairwise && !(_aligned_dissipation(muscl.flux) && below) && !isb[j_idx] && vol[i] > zero(T)
            # The dissipation of the pair with the antisymmetrised face vector ½(V_i c_ij − V_j c_ji) (its volume-weighted
            # coefficient is opposite on the two sides: the dissipation conserves Σ V U), the central part with the
            # consistent weight w_k: the correction (c̃_ij − w_k) ⋅ (F*_ij − ½(F_L + F_R)). The partner's weight is its
            # cached full-order one (a reduced-order partner leaves the pair slightly asymmetric). Pairs the aligned flux
            # orients (either particle below full order) keep their LED weights; one-sided pairs and wall pairs stay.
            kji = _reverse_slot(nb_indices, ranges, j_idx, i)
            if kji != 0
                diss = F_num - Flux{D, M, T}(ntuple(d -> T(0.5) * (F_L[d] + F_R[d]), Val(D)))
                c̃   = T(0.5) * (w_k - (vol[j_idx] / vol[i]) * (@inbounds dw[kji]))
                acc += _contract(c̃ - w_k, diss)
            end
        end
        if _moment_active(muscl)          # first order: -½ Σ_d s_ij,d e^d_ij (U_j - U_i), doubled by the caller
            e_k  = muscl.mweights[global_idx]
            s_ij = max_eigenvalues(eq, f_L, f_R)
            jump = fji - fij
            diss = (T(0.5) * sum(s_ij .* e_k)) * jump
            acc -= diss
            wall_acc = _wall_moment(muscl.flux, wall_acc, eq, pg, i, j_idx, q, s_ij, diss, jump, muscl.mweights)
        end
    end
    _store_volume_rate!(eq, i, acc_w)
    _wall_store!(muscl.flux, eq, i, wall_acc)
    return acc
end

# THE FLUX LOOP OF LINEAR TRANSPORT. For a block with tabulated transport speeds `a_d` (`BlockOf` with its row of the
# stepper's table: a discrete-velocity model) the per-component Rusanov flux (`RusanovFlux`, `UpwindFlux`,
# `AlignedRusanovFlux`) is the exact upwind flux, `½ (a f_L + a f_R − |a| (f_R − f_L)) = a f_up` with `f_up = f_L` for
# `a > 0` and `f_R` for `a < 0`, and `F_i = a f_i`: the flux difference of a slot along axis `d` is `a_d f_up,d − a_d f_i`,
# `f_up,d` the particle's own interface value where `a_d` and the sorting direction (`dir`, the distance or the weight
# signs of the aligned flux, see `sort_flux`) have the same sign, the neighbour's otherwise. Per slot and component that is
# the two reconstructions, a select, a subtraction and a product per axis, instead of the two physical fluxes, the sorted
# states and fluxes and the Rusanov combination (24 against 10 operations per slot and component in 2-D). The same
# numbers up to round-off. Static grids (no frame), streamed with the cached weights, no moment correction, no walls
# that close their pairs (their fluxes are other types).
# (a switch for tests and benchmarks, read in the kernels: `@eval HyperCloudCore _transport_loop_on() = false` recompiles them)
@inline _transport_loop_on() = true
@inline _upwind_transport(muscl::MUSCL, eq) = _upwind_kind(muscl.flux) && !_moment_active(muscl) && _tabulated_transport(eq)
@inline _upwind_kind(::Union{RusanovFlux, UpwindFlux, AlignedRusanovFlux}) = true
@inline _upwind_kind(::Any) = false
@inline _tabulated_transport(::Any) = false        # (a `BlockOf` with its table's row: `true`, BlockStepper.jl)

@inline function _transport_loop(muscl::MUSCL{D, M, T, B_LEN, MAX_ORDER}, eq, i, f_i::State{M, T}, nb_slice, pg, U, strategy,
                                 eff_order_i) where {D, M, T, B_LEN, MAX_ORDER}
    grad_i     = @inbounds muscl.gradients[i]
    dist_all   = get_distances(pg)
    nb_indices = pg.neighbor.indices
    orders     = pg.core.particle_orders
    degree     = Val(max(1, MAX_ORDER - 1))
    a          = eq.speeds
    acc        = zero(State{M, T})
    side_i     = _interface_side(strategy, pg, i)
    @inbounds for global_idx in nb_slice
        dist_k = dist_all[global_idx]
        j_idx  = nb_indices[global_idx]
        f_j    = U[j_idx]
        grad_j = muscl.gradients[j_idx]
        interface_order_i, interface_order_j = _pair_orders(strategy, pg, side_i, i, j_idx)
        p_interface_i = mask_basis(build_basis(degree,  T(0.5) * dist_k), interface_order_i, Val(D))
        p_interface_j = mask_basis(build_basis(degree, -T(0.5) * dist_k), interface_order_j, Val(D))
        fij = f_i + sum(grad_i .* p_interface_i)
        fji = f_j + sum(grad_j .* p_interface_j)
        w_k   = muscl.dweights[global_idx]
        below = MAX_ORDER == 1 || eff_order_i < MAX_ORDER || orders[j_idx] < MAX_ORDER
        dir   = _dissipation_direction(muscl.flux, w_k, dist_k, below)
        acc  += _axes_fold(@inline(d -> (@inbounds w_k[d]) * _upwind_difference(a[d], dir[d] > zero(T), fij, fji, f_i)),
                           zero(State{M, T}), Val(D))
    end
    return acc
end
# `a f_up − a f_i` per component: the own value `fij` where the speed and the sorting direction have the same sign (for
# `a = 0` either value, times zero). The products are formed per term, as in the flux difference `F_num − F_i` of the
# general loop: the difference of two states of opposite sign near `floatmax` overflows where the fluxes do not (Float32,
# a slow speed and extreme states: `a (f_up − f_i)` was `Inf` where the general loop is finite).
@inline _upwind_difference(a::State{M, T}, pos::Bool, fij::State{M, T}, fji::State{M, T}, f_i::State{M, T}) where {M, T} =
    State{M, T}(ntuple(@inline(m -> (@inbounds a[m]) * ifelse(((@inbounds a[m]) > zero(T)) == pos, (@inbounds fij[m]), (@inbounds fji[m])) -
                                    (@inbounds a[m]) * (@inbounds f_i[m])), Val(M)))

# Streamed divergence of a particle whose fit is not the cached full-order one (a reduced order with another divergence degree, or no
# factorisation in the cache), for streamed schemes and the aligned flux: the moment matrix of its degree is
# assembled and factorised once, and every slot's weights are solved inside the flux loop. The per-slot buffer
# is never used. A singular moment matrix gives a zero divergence, as in `compute_dynamic_divergence`.
@generated function _dispatch_streamed_dynamic(div_idx::Int, ::Val{IMAX}, muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i) where {IMAX}
    expr = :(_streamed_dynamic(Val($(IMAX - 1)), muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i))
    for idx in (IMAX - 1):-1:2
        expr = :(div_idx == $idx ? _streamed_dynamic(Val($(idx - 1)), muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i) : $expr)
    end
    return Expr(:block, Expr(:meta, :inline), expr)
end

@inline _streamed_dynamic(::Val{q}, muscl::MUSCL{D, M, T}, args...) where {q, D, M, T} =
    _streamed_dynamic_b(basis_length(Val(D), Val(q)), Val(q), muscl, args...)

@inline function _streamed_dynamic_b(::Val{B0}, ::Val{q}, muscl::MUSCL{D, M, T}, eq, i, f_i, nb_slice, pg, U, ib, strategy,
                                     eff_order_i) where {B0, q, D, M, T}
    how, ok = _dynamic_weights(Val(B0), Val(q), muscl, nb_slice, pg)
    ok || return zero(State{M, T})
    return _flux_loop(muscl, eq, i, f_i, nb_slice, pg, U, ib, strategy, eff_order_i, how)
end
# The slot weights of the dynamic fit of degree `q` over the slots `nb_slice` (the moment matrix assembled and factorised once,
# every slot's weights solved from it, `_slot_weight`), and whether the moment matrix could be factorised
@inline function _dynamic_weights(::Val{B0}, ::Val{q}, muscl::MUSCL{D, M, T}, nb_slice, pg) where {B0, q, D, M, T}
    B    = B0 + 1
    invL = one(T) / minimum(pg.meta.dx)
    dists, wts = get_distances(pg), get_weights(pg)
    N_s = zero(SMatrix{B, B, T, B * B})
    @inbounds for k in nb_slice
        p = _intercept_basis(Val(q), dists[k] * invL)
        N_s += wts[k] * (p * p')
    end
    C, ok = _cholesky_moment(N_s)
    return DynamicWeights{q}(C, invL), ok
end

# The slot weights of particle `i` for a pass outside the flux loop that contracts flux differences of some of its slots
# itself (the passes of `WallFaces`): `f(how, args...)` with the weights the flux pass of the particle uses (the cached ones
# where `cached`, `_muscl_cached`, else those of its dynamic fit); `z` where the dynamic fit is singular (the flux pass gives
# the particle a zero divergence then). `path` is `Val(:all)` or one pass of a split (`Val(:common)` compiles only the cached
# weights, `Val(:rare)` only the dynamic ones, see `_CommonPath`); the caller skips the particles of the other pass (`_on_path`).
@inline function _with_slot_weights(f::F, ::Val{P}, cached::Bool, muscl::MUSCL{D, M, T, B, MO, DO}, i::Int, nb_slice, pg, z,
                                    args::Tuple) where {F, P, D, M, T, B, MO, DO}
    P === :common && return f(CachedWeights(), args...)
    (P === :all && cached) && return f(CachedWeights(), args...)
    div_idx = @inbounds _divergence_index(Val(DO), Val(D), pg.core.particle_orders[i], length(nb_slice))
    return _dispatch_dynamic_weights(f, div_idx, Val(_full_div_idx(Val(MO), Val(DO), Val(D))), muscl, nb_slice, pg, z, args)
end
@inline _on_path(::Val{:all}, cached::Bool) = true
@inline _on_path(::Val{:common}, cached::Bool) = cached
@inline _on_path(::Val{:rare}, cached::Bool) = !cached
@generated function _dispatch_dynamic_weights(f, div_idx::Int, ::Val{IMAX}, muscl, nb_slice, pg, z, args) where {IMAX}
    expr = :(_dynamic_weights_call(f, Val($(IMAX - 1)), muscl, nb_slice, pg, z, args))
    for idx in (IMAX - 1):-1:2
        expr = :(div_idx == $idx ? _dynamic_weights_call(f, Val($(idx - 1)), muscl, nb_slice, pg, z, args) : $expr)
    end
    return Expr(:block, Expr(:meta, :inline), expr)
end
@inline function _dynamic_weights_call(f::F, ::Val{q}, muscl::MUSCL{D}, nb_slice, pg, z, args::Tuple) where {F, q, D}
    how, ok = _dynamic_weights(basis_length(Val(D), Val(q)), Val(q), muscl, nb_slice, pg)
    ok || return z
    return f(how, args...)
end

include("MUSCL_hooks.jl")
