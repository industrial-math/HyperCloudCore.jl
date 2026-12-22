export VolumeEstimator, ShepardVolumes, MLSVolumes, update_volumes!, interior_mass, domain_volume, total_mass

# =========================================================================
# PARTICLE VOLUMES — a partition-of-unity quadrature on the point cloud
# =========================================================================
#
# Collocation particles carry no mass. To make inserting/merging particles exactly conservative
# (and to have a well-defined discrete mass at all) every particle gets a positive weight V_i with
#
#     Σ_i V_i = |Ω|,        Σ_i V_i f(x_i) ≈ ∫_Ω f dx .
#
# V_i = ∫_Ω φ_i(x) dx for shape functions φ_i forming a partition of unity (Σ_i φ_i ≡ 1).
# No Voronoi tessellation is stored or built; only the scalar V_i lives on `pg.core.volumes`.
#
#   ShepardVolumes   φ_i(x) = w(|x−x_i|) / Σ_k w(|x−x_k|).   Particle-based evaluation, one
#                    neighbour sweep. Default, cheap enough to recompute after every step of a moving
#                    grid. V_i = Δx^D on a uniform periodic lattice (the rectangle rule); otherwise
#                    biased, independently of the resolution, where the spacing varies (moving grids,
#                    jittered clouds), and first order on bounded boxes (see below).
#   MLSVolumes{P}    φ_i = reproducing-kernel (MLS) shape functions of degree P, integrated on a
#                    throwaway background lattice. Σ_i φ_i(y) q(x_i) = q(y) for polynomials q of
#                    degree ≤ P, so the quadrature would be of order P+1; measured, that holds on
#                    periodic clouds for P ≥ 1 (P = 0: first order on jittered clouds), not on bounded
#                    boxes (below). Costs a serial lattice sweep (3–20 time steps when re-estimated
#                    every step).
#
# Bounded regions: only the interior particles carry volume, Σ_interior V = |Ω| exactly, and the ghost particles
# outside Ω get none (V = 0), so Σ V U is the content of the region. Up to 0.8 the ghosts got volumes as well and
# the renormalisation ran over all particles, so the interior volumes summed to less than |Ω| by the ghosts'
# share (4 % in 1-D at h = 1/160, 30-40 % on a 2-D box at N = 20) and the quadrature over the interior was off
# by that much. Shepard's interior quadrature is first order on a box (a particle on the wall gets a whole cell:
# about 0.1-0.5 h relative, 4.4e-3 for exp(x + y) on the unit square at N = 40); MLS forms its partition from the
# interior particles only, so its reproduction holds up to the wall, and the quadrature is of order 2 for every P
# in 1-D and 2-D (the lattice's midpoint rule). Measured against ∫_Ω f for non-harmonic f (R = 2.5Δx,
# docs/src/particle_grids/volumes.md; a harmonic f such as exp(x) cos(y) cancels the leading terms).

"""
    VolumeEstimator

Abstract supertype of the particle volume estimators, which compute the partition-of-unity quadrature weights
`pg.core.volumes` (`Σ_interior V_i = |Ω|`, zero for the ghost particles): [`ShepardVolumes`](@ref) and
[`MLSVolumes`](@ref). A new estimator implements `update_volumes!(pg, est)` ([`update_volumes!`](@ref));
`ParticleGrid`, the time stepper (moving grids) and the particle adaptivity call it.
"""
abstract type VolumeEstimator end

"""
    ShepardVolumes(; sweeps = 1)

Kernel-density volumes `V_i ∝ 1 / S_i`, `S_i = w(0) + Σ_j w_ij`, followed by `sweeps`
partition-of-unity smoothing sweeps `V_i ← Σ_j (w_ij / S_j) V_j` (which preserve Σ V exactly),
and a final renormalisation so that the interior volumes sum to `|Ω|` (ghost particles get no volume).
Requires a kernel that is finite at zero distance (`ExponentialWeightFunction`; `InverseWeightFunction` is
not suitable).

Exact (`V_i = Δx^D`) on a uniform periodic lattice. On a bounded box the quadrature `Σ V_i f(x_i)` over the
interior is first order (a particle on the wall gets a whole cell). On a jittered periodic cloud it does not
converge reliably. On a cloud
whose spacing varies smoothly (a moving grid) `S_i` is a
lattice sum over a fixed number of neighbours, which is not proportional to the local density, so
`Σ V_i f(x_i)` has a bias that depends on the local stretch and does **not** shrink with the resolution; use
[`MLSVolumes`](@ref) where the discrete mass of a moving grid matters, at a higher cost per update. The measured
errors are on the [Verification](@ref "Particle volumes") page.
"""
struct ShepardVolumes <: VolumeEstimator
    sweeps::Int
end
ShepardVolumes(; sweeps::Int = 1) = ShepardVolumes(sweeps)

"""
    MLSVolumes(P; samples_per_dx = 2)

`V_i = ∫_Ω φ_i dx` with MLS shape functions reproducing polynomials of degree `P`, integrated by a
midpoint rule on a background lattice with `samples_per_dx` points per particle spacing (the
lattice is not stored). `P = 0` is the background-integrated Shepard partition.

The shape functions reproduce polynomials of degree `P`, and on periodic clouds the quadrature `Σ V_i f(x_i)`
converges at about order `P + 1` for `P ≥ 1`, also on jittered and moving clouds (the discrete mass of a moving
grid converges; `P = 0` is first order on jittered clouds). On a bounded region the partition is formed by the
interior particles only (ghosts get no volume), so the reproduction holds up to the wall, and the interior
volumes sum to `|Ω|` exactly. The quadrature is then limited by the lattice's midpoint rule: order 2 in 1-D and
2-D for every `P` (`P = 1` is the least accurate on a box; errors on the [Verification](@ref "Particle volumes")
page). The lattice sweep
is a serial host loop: as the re-estimation of a moving grid it costs about 3 (1-D) to 20 (2-D) explicit time
steps of a low-order scheme. On a device grid it runs on a host copy (only the volumes are copied back).
"""
struct MLSVolumes{P} <: VolumeEstimator
    samples_per_dx::Int
end
MLSVolumes(P::Int; samples_per_dx::Int = 2) = MLSVolumes{P}(samples_per_dx)

# -------------------------------------------------------------------------
# Domain volume |Ω|
# -------------------------------------------------------------------------
"""
    domain_volume(geom::GeometricDomain) -> T

Volume of the physical region. Analytic for boxes and balls, [`shape_volume`](@ref) of the shape of every
other shape-based domain (a lattice integration unless the shape defines its volume); define a method for
custom geometry labels without a shape (or integrate `geom.is_interior` on a lattice).
"""
domain_volume(geom::GeometricDomain{Val{:rectangular}}) = prod(geom.maxs .- geom.mins)

function domain_volume(geom::GeometricDomain{Val{:spherical}, D, T}) where {D, T}
    r = (geom.maxs[1] - geom.mins[1]) / 2
    return D == 1 ? 2r : D == 2 ? T(π) * r^2 : T(4π / 3) * r^3
end

domain_volume(geom::GeometricDomain{GEO}) where {GEO} =
    geom.shape === nothing ?
        error("domain_volume is not defined for geometry label $GEO; add a method or integrate `geom.is_interior`.") :
        geom.volume

domain_volume(pg::ParticleGrid) = domain_volume(pg.geometry)

"""
    total_mass(pg, U = pg.rhos) -> State{M, T}

Discrete conserved content `Σ_i V_i U_i` over all particles of the current cloud (`U` a state array over the cloud). Ghost particles carry no
volume, so this is the content of the region (see also [`interior_mass`](@ref), which skips them explicitly).
"""
function total_mass(pg::ParticleGrid{D, M, T}, U::AbstractVector{State{M, T}} = pg.rhos) where {D, M, T}
    N = pg.meta.N
    N == 0 && return zero(State{M, T})
    return mapreduce((v, u) -> v * u, +, view(pg.core.volumes, 1:N), view(U, 1:N); init = zero(State{M, T}))
end

"""
    interior_mass(pg, U = pg.rhos) -> State{M, T}

`Σ V_i U_i` over the interior particles (boundary/ghost particles excluded): the content of the domain, which the
adaptivity keeps exact. Equal to [`total_mass`](@ref) as long as the ghost volumes are zero (every estimator sets
them so). A reduction like `total_mass`, so it works on device grids as well.
"""
function interior_mass(pg::ParticleGrid{D, M, T}, U::AbstractVector{State{M, T}} = pg.rhos) where {D, M, T}
    N = pg.meta.N
    N == 0 && return zero(State{M, T})
    z = zero(State{M, T})
    isb, V, Up = parent(pg.core.is_boundary), parent(pg.core.volumes), parent(U)
    (isb isa Array && V isa Array && Up isa Array) && return _interior_mass_host(isb, V, Up, N, z)
    return mapreduce((b, v, u) -> b ? z : v * u, +, view(pg.core.is_boundary, 1:N), view(pg.core.volumes, 1:N),
                     view(U, 1:N); init = z)
end
# The same sum, in the same order, as a loop over host arrays (the reduction over three zipped views cost a tenth of a
# particle-management call, which takes this sum three times)
function _interior_mass_host(isb::Array{Bool}, V::Array{T}, U::Array{State{M, T}}, N::Int, z::State{M, T}) where {M, T}
    acc = z
    @inbounds for i in 1:N
        acc += isb[i] ? z : V[i] * U[i]
    end
    return acc
end

# -------------------------------------------------------------------------
# Point queries on the spatial hash (valid after `pg.neighbor(pg)`)
# -------------------------------------------------------------------------
@inline function _wrapped_diff(a::Space{D, T}, b::Space{D, T}, L::Space{D, T}, invL::Space{D, T}) where {D, T}
    return Space{D, T}(ntuple(Val(D)) do d
        @inline
        dx = a[d] - b[d]
        dx - L[d] * round(dx * invL[d])
    end)
end

"""
    _collect_near!(pg, y, R_sq, idx, dvec) -> n

Fills `idx[1:n]` with the particles within `√R_sq` of the point `y` and `dvec[1:n]` with the
wrapped offsets `x_j − y`. Walks every coarse bin that intersects the search ball (not just the
3ᴰ neighbouring bins), so any radius is allowed; periodic axes wrap, others clamp. Valid after
`pg.neighbor(pg)` has (re)built the bins.
"""
function _collect_near!(pg::ParticleGrid{D, M, T}, y::Space{D, T}, R_sq::T,
                        idx::Vector{Int}, dvec::Vector{Space{D, T}}) where {D, M, T}
    bins   = pg.bins
    pos    = pg.core.positions
    L, Li  = pg.domain.L_wrap, pg.domain.invL_wrap
    is_per = pg.domain.is_periodic
    dims   = bins.coarse_dims
    r      = sqrt(R_sq)
    all(isfinite, y) || return 0                      # (a blown-up position has no neighbours; its bin range would throw)

    n = 0
    @inbounds for I in _point_bin_region(y, r, bins.mins, bins.coarse_size, dims, is_per)
        b = _point_bin_index(I, dims, is_per)
        @inbounds for s in bins.cell_start[b]:(bins.cell_start[b + 1] - 1)
            j = bins.cell_particles[s]
            d = _wrapped_diff(pos[j], y, L, Li)
            if sum(abs2, d) <= R_sq
                n += 1
                if n > length(idx); push!(idx, j); push!(dvec, d); else; idx[n] = j; dvec[n] = d; end
            end
        end
    end
    return n
end

# Use the same bin window and order for host point queries and device sweep queries.
@inline function _point_bin_region(y::Space{D}, r, mins, size, dims, is_per) where {D}
    ranges = ntuple(Val(D)) do d
        @inline
        if is_per[d]
            lo = floor(Int, (y[d] - r - mins[d]) / size[d]) + 1
            hi = floor(Int, (y[d] + r - mins[d]) / size[d]) + 1
            span = min(hi - lo + 1, dims[d])          # never visit a bin twice
            lo:(lo + span - 1)
        else
            # As when binning the particles, keep off-canvas coordinates in the edge bins.
            _bin_coordinate(y[d] - r, mins[d], size[d], dims[d]):_bin_coordinate(y[d] + r, mins[d], size[d], dims[d])
        end
    end
    return CartesianIndices(ranges)
end

@inline function _point_bin_index(I::CartesianIndex{D}, dims, is_per) where {D}
    cart = ntuple(@inline(d -> is_per[d] ? mod1(I[d], dims[d]) : I[d]), Val(D))
    @inbounds return LinearIndices(dims)[CartesianIndex(cart)]
end

# Wrap a point into the primary cell on periodic axes (no-op otherwise)
@inline _wrap_point(pg::ParticleGrid, y::Space) = _wrap_coords(y, pg.domain.is_periodic, pg.domain.L, pg.domain.canvas_mins)
@inline function _wrap_coords(y::Space{D, T}, is_per, Lv, mins) where {D, T}
    return Space{D, T}(ntuple(d -> is_per[d] ? mins[d] + mod(y[d] - mins[d], Lv[d]) : y[d], Val(D)))
end

# -------------------------------------------------------------------------
# Shepard volumes
# -------------------------------------------------------------------------
"""
    update_volumes!(pg::ParticleGrid, est::VolumeEstimator) -> nothing

Recompute the particle volumes `pg.core.volumes[1:pg.meta.N]` of the current cloud with the estimator `est`
([`ShepardVolumes`](@ref) or [`MLSVolumes`](@ref)). Negative volumes are clamped to zero, the ghost particles get
zero, and the interior volumes are rescaled to sum to `domain_volume(pg)` ([`domain_volume`](@ref)).
`ShepardVolumes` reads the current neighbour lists and weights (run the neighbour search first) and runs as kernels
on every backend; with a weight function that is not bounded at zero distance it warns and uses uniform volumes.
`MLSVolumes` sweeps a background lattice on the host (a device grid is copied to the host and back).
"""
function update_volumes!(pg::ParticleGrid{D, M, T}, est::ShepardVolumes) where {D, M, T}
    N   = pg.meta.N
    N == 0 && return nothing
    pg.meta.volume_version += 1
    pg.meta.mls_volumes = false
    nb  = pg.neighbor
    V   = pg.core.volumes
    S   = pg.shared.float_buffer
    Vt  = pg.shared.float_buffer2
    wf  = nb.weight_func
    w0  = wf(zero(T))
    if !isfinite(w0) || w0 > T(1e8) * wf(pg.meta.dx[1]^2)
        # Singular kernel (e.g. InverseWeightFunction): the Shepard partition degenerates to a delta.
        @warn "ShepardVolumes needs a kernel that is bounded at zero distance; using uniform volumes |Ω|/N_interior on the interior particles." maxlog = 1
        fill!(view(V, 1:N), one(T))
        _renormalise_volumes!(pg)                       # |Ω| / N_interior inside, zero for the ghosts
        return nothing
    end

    backend = get_backend()
    foreach_particle(_shepard_sums!, backend, N, (S, V, nb.ranges, nb.weights, w0, one(T)))
    for _ in 1:est.sweeps
        foreach_particle(_shepard_sweep!, backend, N, (Vt, V, S, nb.ranges, nb.indices, nb.weights, w0))
        copyto!(V, 1, Vt, 1, N)
    end

    _renormalise_volumes!(pg)
    return nothing
end

# Kernel bodies of the Shepard partition (see Backend.jl).
@inline function _shepard_sums!(i, S, V, ranges, weights, w0, one_T)
    s = w0
    @inbounds for k in ranges[i]; s += weights[k]; end
    S[i] = s
    V[i] = one_T / s
    return nothing
end

@inline function _shepard_sweep!(i, Vt, V, S, ranges, indices, weights, w0)
    acc = w0 / S[i] * V[i]
    @inbounds for k in ranges[i]
        j = indices[k]
        acc += weights[k] / S[j] * V[j]
    end
    Vt[i] = acc
    return nothing
end

# Zeroes the ghost volumes, clamps negative ones and rescales the interior volumes to Σ V = |Ω| (broadcasts and a
# reduction: runs on a device grid).
function _renormalise_volumes!(pg::ParticleGrid{D, M, T}) where {D, M, T}
    N   = pg.meta.N
    V   = view(pg.core.volumes, 1:N)
    isb = view(pg.core.is_boundary, 1:N)
    V  .= ifelse.(isb, zero(T), max.(V, zero(T)))
    V_int = sum(V)
    V_int > zero(T) || return nothing
    V .*= domain_volume(pg) / V_int
    return nothing
end

# -------------------------------------------------------------------------
# MLS (reproducing-kernel) volumes on a background lattice
# -------------------------------------------------------------------------
@inline _full_basis(::Val{0}, d::Space{D, T}) where {D, T} = SVector{1, T}(one(T))
@inline _full_basis(::Val{P}, d::Space{D, T}) where {P, D, T} = vcat(SVector{1, T}(one(T)), build_basis(Val(P), d))

# Both MLS volume paths use the same midpoint quadrature lattice.
function _volume_quadrature(geom::GeometricDomain{GEO, D}, target_spacing) where {GEO, D}
    nq = ntuple(d -> max(1, round(Int, (geom.maxs[d] - geom.mins[d]) / target_spacing)), Val(D))
    h  = ntuple(d -> (geom.maxs[d] - geom.mins[d]) / nq[d], Val(D))
    return nq, h, prod(h)
end

function update_volumes!(pg::ParticleGrid{D, M, T}, est::MLSVolumes{P}) where {D, M, T, P}
    N    = pg.meta.N
    N == 0 && return nothing
    pg.meta.volume_version += 1
    pg.meta.mls_volumes = true
    parent(pg.core.positions) isa Array || return _update_volumes_on_host!(pg, est)
    V    = pg.core.volumes
    fill!(view(V, 1:N), zero(T))
    geom = pg.geometry
    wf   = pg.neighbor.weight_func
    R_sq = pg.meta.R^2
    invL = one(T) / minimum(pg.meta.dx)
    nq, h, ω = _volume_quadrature(geom, minimum(pg.meta.dx) / est.samples_per_dx)

    B_full = (P == 0 ? 0 : typeof(basis_length(Val(D), Val(P))).parameters[1]) + 1
    idx  = Int[]
    dvec = Space{D, T}[]

    isb  = pg.core.is_boundary
    for I in CartesianIndices(nq)
        y = Space{D, T}(ntuple(d -> geom.mins[d] + (I[d] - T(0.5)) * h[d], Val(D)))
        geom.is_interior(y) || continue
        n = _collect_near!(pg, y, R_sq, idx, dvec)
        # The partition of unity over Ω is formed by the interior particles only: a ghost's shape function would
        # take a share of Ω that no interior particle integrates (the ghosts summed to 4 % of |Ω| in 1-D at h = 1/160),
        # and its negative parts had to be clamped. Without them the quadrature is exact for degree-P polynomials up to
        # the wall (one-sided reproduction), and the ghost volumes are zero.
        n = _drop_ghosts!(idx, dvec, n, isb)
        n == 0 && continue
        _accumulate_mls_shapes!(V, idx, dvec, n, wf, Val(P), Val(B_full), invL, ω)
    end

    _renormalise_volumes!(pg)
    return nothing
end

"""
    _local_volumes(pg, est::VolumeEstimator, ids) -> Vector or nothing

The volumes `est` gives the particles `ids` of the host grid `pg`, without changing the grid, or `nothing` for an
estimator that only evaluates the whole cloud. `MLSVolumes`: the lattice points within `R` of the particles (the
lattice of `update_volumes!`, every point once), without the renormalisation of the whole cloud to `|Ω|`; a negative
volume is clamped to zero.
"""
_local_volumes(pg::ParticleGrid, est::VolumeEstimator, ids) = nothing

function _local_volumes(pg::ParticleGrid{D, M, T}, est::MLSVolumes{P}, ids::AbstractVector{Int}) where {D, M, T, P}
    parent(pg.core.positions) isa Array || return nothing
    N    = pg.meta.N
    geom = pg.geometry
    wf   = pg.neighbor.weight_func
    R    = pg.meta.R
    R_sq = R^2
    invL = one(T) / minimum(pg.meta.dx)
    nq, h, ω = _volume_quadrature(geom, minimum(pg.meta.dx) / est.samples_per_dx)
    is_per = pg.domain.is_periodic
    B_full = (P == 0 ? 0 : typeof(basis_length(Val(D), Val(P))).parameters[1]) + 1
    idx, dvec = Int[], Space{D, T}[]
    isb  = pg.core.is_boundary
    pos  = pg.core.positions
    Vs   = zeros(T, N)
    seen = Set{NTuple{D, Int}}()
    for i in ids
        x  = pos[i]
        lo = ntuple(d -> floor(Int, (x[d] - R - geom.mins[d]) / h[d]), Val(D))            # (index of the point at (I - ½) h)
        hi = ntuple(d -> ceil(Int, (x[d] + R - geom.mins[d]) / h[d]) + 1, Val(D))
        for J in CartesianIndices(ntuple(d -> lo[d]:hi[d], Val(D)))
            I = ntuple(d -> is_per[d] ? mod1(J[d], nq[d]) : J[d], Val(D))
            all(d -> 1 <= I[d] <= nq[d], 1:D) || continue
            I in seen && continue
            push!(seen, I)
            y = Space{D, T}(ntuple(d -> geom.mins[d] + (I[d] - T(0.5)) * h[d], Val(D)))
            geom.is_interior(y) || continue
            n = _collect_near!(pg, y, R_sq, idx, dvec)
            n = _drop_ghosts!(idx, dvec, n, isb)
            n == 0 && continue
            _accumulate_mls_shapes!(Vs, idx, dvec, n, wf, Val(P), Val(B_full), invL, ω)
        end
    end
    return [max(Vs[i], zero(T)) for i in ids]
end

# The lattice sweep of `MLSVolumes` is a host loop (point queries on the cell list). On a device grid (a moving
# grid re-estimates every step) it runs on a host copy of the grid and only the volumes are copied back.
function _update_volumes_on_host!(pg::ParticleGrid, est::VolumeEstimator)
    N  = pg.meta.N
    hg = device_grid(Array, pg)
    update_volumes!(hg, est)
    copyto!(parent(pg.core.volumes), 1, parent(hg.core.volumes), 1, N)
    return nothing
end

# Compacts the first `n` entries of the point query to the interior particles.
function _drop_ghosts!(idx, dvec, n, isb)
    m = 0
    @inbounds for k in 1:n
        isb[idx[k]] && continue
        m += 1
        idx[m], dvec[m] = idx[k], dvec[k]
    end
    return m
end

# φ_i(y) = w_i p_i' a,  (Σ_k w_k p_k p_k') a = e_1,  p_k = (1, basis((x_k − y)/dx))
@inline function _accumulate_mls_shapes!(V, idx, dvec, n, wf, ::Val{P}, ::Val{B}, invL::T, ω::T) where {P, B, T}
    Mm = zero(SMatrix{B, B, T, B * B})
    @inbounds for k in 1:n
        p = _full_basis(Val(P), dvec[k] * invL)
        Mm += wf(sum(abs2, dvec[k])) * (p * p')
    end
    C, ok = _cholesky_moment(Mm)                  # regularised only if the neighbourhood is degenerate
    if !ok
        # Degenerate neighbourhood: fall back to the Shepard partition at this point
        s = zero(T)
        @inbounds for k in 1:n; s += wf(sum(abs2, dvec[k])); end
        @inbounds for k in 1:n; V[idx[k]] += ω * wf(sum(abs2, dvec[k])) / s; end
        return nothing
    end
    e1 = SVector{B, T}(ntuple(b -> b == 1 ? one(T) : zero(T), Val(B)))
    a  = C \ e1
    @inbounds for k in 1:n
        p = _full_basis(Val(P), dvec[k] * invL)
        V[idx[k]] += ω * wf(sum(abs2, dvec[k])) * dot(p, a)
    end
    return nothing
end
