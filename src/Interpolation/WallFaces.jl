export WallFaces, wall_faces, closes_wall_pairs, wall_face, wall_half_fluxes, wall_pair_state, wall_pair_emission,
       wall_pair_outflow, wall_mass, wall_species

# =========================================================================
# WALL FACES — pairs with the ghosts of a wall, closed by themselves
# =========================================================================
#
# The scheme's budget of a conserved quantity with the content Σ_i V_i U_i (face vectors S_ij = 2 V_i c_ij, zero-sum
# weights, no volume for a ghost) is exact:
#
#     d/dt Σ V U = −Σ_i Σ_{ghost g} S_ig ⋅ F*_ig  −  Σ_{pairs of interior particles} (S_ij + S_ji) ⋅ F*_ij .
#
# A wall that holds the gas has to make both sums vanish for the mass, and a ghost particle cannot: it carries one
# state (the mirror image across its face, with an emission balanced along its normal at its wall point), while the
# flux through a pair has the pair's own direction and weight. Next to a corner the ghost is also the neighbour of
# particles on another face's side, and the pair exchanges mass through the solid (the orifice of the mixture study:
# 86 % of the scheme's mass rate through the 4 % of the ghost pairs that cross another face than the ghost's).
#
# `WallFaces` wraps the scheme's numerical flux and treats the two sums one by one:
#
# 1. A pair with a ghost of a wall that closes its pairs (`closes_wall_pairs`) is a wall face of its own: the particle's
#    side is its own state, the ghost's side the wall's emission with the density that returns what the particle sends
#    through this pair (`wall_pair_state`). The ghost's state enters the fluxes no more (it still enters the gradients
#    and the stencils of the limiter and of MOOD).
# 2. The pair defects of the interior pairs live where the volumes vary, which is next to the walls. Their sum over the
#    band (the interior particles with a layer particle in the stencil; layer: with a ghost of a closing wall in the
#    stencil) is handed back by scaling what the wall emits into a layer particle by 1 + μ:
#        r_q = mass[ Σ_j σ (S_qj + S_jq) ⋅ F*_qj ]   (σ = ½ inside the band, 1 at its edge),      e_p = 2 V_p Σ_g a_pg,
#        μ_p = Σ_{layer q in the stencil of p, and p} r̃_q / Z_q,      Z_q = Σ_{layer p' in the stencil of q, and q} e_p',
#    where a_pg is what p sends through its pair with g and r̃ the residuals after the band particles outside the layer
#    have handed theirs to the layer particles of their stencil (in proportion to e). So Σ_p μ_p e_p = Σ_q r_q: the layer
#    gets back what the band lost. The pieces do not vanish particle by particle for a consistent solution (they cancel
#    over the depth of the layer), hence the spreading over the stencil.
#
# The content is measured with the grid's volumes: they have to be a quadrature up to the wall (`MLSVolumes`). The
# default `ShepardVolumes` give a particle on a wall a whole cell, and what is conserved with them is not the mass.

"""
    closes_wall_pairs(bc_or_op) -> Bool

Whether the pairs of an interior particle with the boundary particles of this condition are closed by themselves
([`WallFaces`](@ref)): `false` by default. A [`MirrorBC`](@ref) answers for its operator.
"""
closes_wall_pairs(::Any) = false
closes_wall_pairs(bc::MirrorBC) = closes_wall_pairs(bc.op)

"""
    wall_face(op, eq) -> P

The parameters of a wall face of the operator `op` for the equation `eq` (a bits type, the same for every closing
condition of a run: one entry per boundary tag in the kernels). Implemented by the physics package for the operators
whose [`closes_wall_pairs`](@ref) can be `true`.
"""
function wall_face end

"""
    wall_species(eq) -> Int

The number of quantities a closed wall conserves one by one (the species of a mixture; `1` for a single gas).
"""
function wall_species end

"""
    wall_half_fluxes(eq, U::State) -> SVector

What the equation needs of a particle's state to close its wall pairs (for a kinetic model the half-range mass fluxes
along the axes, per species). Evaluated once per layer particle and handed to `wall_pair_state`, `wall_pair_emission`
and `wall_pair_outflow`.

In the block pipeline `wall_half_fluxes(eq, Y, N, nb, p)` gives them for particle `p` of the block-major state array
`Y` (a pass over the blocks of the particle, as `block_moments`), the pair functions take `BlockOf(eq, b)` and the block
of the state, `wall_mass(::BlockOf, U)` is the scalar of the block's species and `wall_block_species(eq, b)` names it.
"""
function wall_half_fluxes end
"The conserved quantity (species) the block `b` of a block equation belongs to, see [`wall_half_fluxes`](@ref)."
wall_block_species(eq, b::Int) = 1
"""
    wall_half_zero(eq) -> SVector

The zero of [`wall_half_fluxes`](@ref) (its type is that of the per-particle array of the block pipeline).
"""
function wall_half_zero end

"""
    wall_pair_state(face, eq, U_i::State, half, c::Space, dir::Space) -> State

The ghost side of the pair of particle `i` (state `U_i`, `half = wall_half_fluxes(eq, U_i)`) with a ghost of the wall
`face`: the wall's emission with the density that makes the conserved flux of the pair vanish, `c ⋅ F*` with the
slot weight `c` and the sorting direction `dir` of the numerical flux (the particle's side is `U_i`). Where the pair
sends nothing (the weights of a one-sided stencil can point that way) the ghost side is `U_i`: no exchange.
"""
function wall_pair_state end

"""
    wall_pair_emission(face, eq, U_i::State, half, c, dir, μ::SVector) -> State

The emitted part of [`wall_pair_state`](@ref) (zero where the pair sends nothing), scaled per conserved quantity
by `μ`: what the closure adds on the ghost's side of the pair.
"""
function wall_pair_emission end

"""
    wall_pair_outflow(face, eq, half, c, dir) -> SVector{L}

What the particle sends through the pair per conserved quantity, `c ⋅ F*(U_i, 0)` (zero where the pair is not closed).
"""
function wall_pair_outflow end

"""
    wall_mass(eq, U::State) -> SVector{L}

The conserved quantities of a state (the number densities of the species), linear in `U`.
"""
function wall_mass end

# Host-side state of the wall faces (not part of the kernel form)
mutable struct _WallFacesHost
    version::Int                 # the geometry version the roles belong to
    applied::Vector{Any}         # per stage: the factor μ that the stage's right-hand side holds (same storage as `mu`)
    keys::Vector{UInt}           # the right-hand-side arrays they belong to
    cut::Int                     # factors cut by the cap, over the run
    passes::Int
    layer::Any                   # block pipeline: the list of the layer particles (a `Growable` on the faces' storage)
    nlayer::Int
end

"""
    WallFaces(flux, …) <: NumericalFluxFunction

The numerical flux `flux` with the pairs of the walls that close their pairs treated as wall faces, and the closure for
the pair defects next to them (see the page "Wall Faces"); built by [`wall_faces`](@ref). The factor `μ` of the closure
is kept in `[-1, cap]` (a wall emits no less than nothing; `μ` is 0.05 on average and about 1 at most on the orifice of
the mixture study); what the bounds cut is not handed back.

Walls at rest on a static grid: a region with moving pieces and a grid mover are refused.
"""
struct WallFaces{F <: NumericalFluxFunction, EMIT, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P},
                 VU <: AbstractVector{UInt8}, VH <: AbstractVector, VS <: AbstractVector{T}, VR <: AbstractVector{SVector{L, T}}, VD <: AbstractVector, H} <: NumericalFluxFunction
    inner::F
    closing::VB          # per boundary tag
    faces::VP            # per boundary tag
    role::VU             # per particle: 0, 1 (band), 2 (layer)
    rev::VD              # per neighbour slot of a band particle: σ and the partner's face vector 2 V_j c_ji (σ = 0: the slot does not count)
    half::VH             # block pipeline: the half fluxes of the layer particles (reduced over the blocks before the flux pass)
    slot::VS             # block pipeline: the residual of the block of a launch slot (per slot and particle)
    resid::VR            # r_q
    out::VR              # Σ_g a_pg
    zz::VR               # Z_q (layer) or the handing-over sum (band outside the layer)
    r2::VR               # r̃_q
    mu::VR               # the factor the emission pass applies now
    cap::T
    first::Int           # block pipeline: the block whose flux pass stores `out` (the first block of the state's range)
    host::H
end
WallFaces{F, EMIT}(inner::F, closing::VB, faces::VP, role::VU, rev::VD, half::VH, slot::VS, resid::VR, out, zz, r2, mu, cap::T, first::Int, host::H) where
    {F, EMIT, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P}, VU <: AbstractVector{UInt8}, VD, VH, VS <: AbstractVector{T},
     VR <: AbstractVector{SVector{L, T}}, H} =
    WallFaces{F, EMIT, P, L, T, VB, VP, VU, VH, VS, VR, VD, H}(inner, closing, faces, role, rev, half, slot, resid, out, zz, r2, mu, cap, first, host)

# The same faces in the emission mode: the flux pass then gives the emitted part of the closed pairs, scaled by `mu`
_emission(w::WallFaces{F}) where {F} =
    WallFaces{F, true}(w.inner, w.closing, w.faces, w.role, w.rev, w.half, w.slot, w.resid, w.out, w.zz, w.r2, w.mu, w.cap, w.first, w.host)

Adapt.adapt_structure(to, w::WallFaces{F, EMIT}) where {F, EMIT} =
    WallFaces{F, EMIT}(w.inner, adapt(to, w.closing), adapt(to, w.faces), adapt(to, w.role), adapt(to, w.rev), adapt(to, w.half), adapt(to, w.slot),
                       adapt(to, w.resid), adapt(to, w.out), adapt(to, w.zz), adapt(to, w.r2), adapt(to, w.mu), w.cap, w.first, nothing)
# (the faces of a launch slot of the block pipeline: the slot's residual array, see `_slot_view` of the scheme)
@inline _slot_view(w::WallFaces{F, EMIT}, off::Int, len::Int) where {F, EMIT} =
    WallFaces{F, EMIT}(w.inner, w.closing, w.faces, w.role, w.rev, w.half, (@inbounds view(w.slot, (off + 1):(off + len))), w.resid, w.out, w.zz, w.r2, w.mu,
                       w.cap, w.first, w.host)

# The flux itself is the wrapped one
@inline (w::WallFaces)(f_L, f_R, F_L, F_R, eq) = w.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(w::WallFaces) = _aligned_dissipation(w.inner)
@inline _dissipation_direction(w::WallFaces, w_k, dist_k, below::Bool) = _dissipation_direction(w.inner, w_k, dist_k, below)
# Whether the flux pass needs the weight of every slot (also where the divergence is a fit over buffered flux differences)
@inline _per_slot_weights(f::NumericalFluxFunction) = _aligned_dissipation(f)
@inline _per_slot_weights(::WallFaces) = true

_wall_op(bc::MirrorBC) = bc.op
_wall_op(bc) = bc

"""
    wall_faces(flux, eq, pg; storage = Array, cap = 4, first_block = 1) -> NumericalFluxFunction

`flux` with the wall faces of the conditions of `pg` that close their pairs ([`WallFaces`](@ref)), or `flux` itself
when none does. `eq` is the equation of the run (the block equation in the block pipeline), `storage` the array type
of the per-particle arrays, `cap` the upper bound of the factor of the closure, `first_block` the first block of
the state's range in the block pipeline.
"""
function wall_faces(flux::NumericalFluxFunction, eq, pg::ParticleGrid{D, M, T}; storage::Type{AT} = Array, cap::Real = 4,
                    first_block::Int = 1) where {D, M, T, AT <: AbstractArray}
    geom = pg.geometry
    hasproperty(geom, :bc_map) || return flux
    tags = sort!([tag for (tag, bc) in geom.bc_map if closes_wall_pairs(bc)])
    isempty(tags) && return flux
    flux isa WallFaces && throw(ArgumentError("wall_faces: the flux has wall faces already"))
    (has_moving_pieces(geom) || !(pg.mover isa NoGridMover)) &&
        throw(ArgumentError("wall faces (conditions that close their wall pairs) are not available for moving walls or moving grids yet"))
    faces = [wall_face(_wall_op(geom.bc_map[tag]), eq) for tag in tags]
    P = typeof(first(faces))
    (isbitstype(P) && all(f -> typeof(f) === P, faces)) ||
        throw(ArgumentError("wall_faces: the faces of all closing conditions must have one bits type, got $(unique(typeof.(faces)))"))
    nt = last(tags)
    closing = zeros(Bool, nt); facev = fill(first(faces), nt)
    for (tag, f) in zip(tags, faces)
        tag >= 1 || throw(ArgumentError("wall_faces: boundary tags are positive, got $tag"))
        closing[tag] = true; facev[tag] = f
    end
    L = wall_species(eq)::Int
    R = SVector{L, T}
    return WallFaces{typeof(flux), false}(flux, adapt(AT, closing), adapt(AT, facev), Growable{UInt8}(AT), Growable{SVector{D + 1, T}}(AT),
                                          Growable{typeof(wall_half_zero(eq))}(AT),
                                          Growable{T}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), T(cap),
                                          first_block, _WallFacesHost(-1, Any[], UInt[], 0, 0, nothing, 0))
end

# -------------------------------------------------------------------------
# In the flux pass (`_flux_loop`)
# -------------------------------------------------------------------------
# What a particle needs for its wall pairs: its role and its half fluxes (`nothing` for another flux)
@inline _wall_particle(::NumericalFluxFunction, eq, pg, U, i) = nothing
@inline function _wall_particle(w::WallFaces, eq, pg, U, i)
    @inbounds role = w.role[i]
    @inbounds Ui = U[i]
    return (role, Ui, _wall_half(w, eq, i, Ui, role))
end
# (a layer particle; the others get zeros, which are never used. The block pipeline reduces them over the blocks
# before the flux pass, `_wall_half_body!`)
@inline _wall_half(w::WallFaces, eq, i, Ui, role::UInt8) = role == 0x02 ? wall_half_fluxes(eq, Ui) : wall_half_zero(eq)
@inline _unblock(eq) = eq

@inline function _closing_tag(w::WallFaces, pg, j::Int)
    @inbounds begin
        pg.core.is_boundary[j] || return 0
        tag = pg.core.tags[j]
        return (1 <= tag <= length(w.closing) && w.closing[tag]) ? tag : 0
    end
end

# The two interface states of the pair of `i` with `j`
@inline _wall_states(::NumericalFluxFunction, eq, pg, U, i, j, wall_i, fij, fji, c, dir) = (fij, fji)
@inline function _wall_states(w::WallFaces{F, false}, eq, pg, U, i, j, wall_i, fij, fji, c, dir) where {F}
    tag = _closing_tag(w, pg, j)
    tag == 0 && return fij, fji
    _, Ui, half = wall_i
    return Ui, wall_pair_state((@inbounds w.faces[tag]), eq, Ui, half, c, dir)
end
# (the emission mode: nothing but the emitted part of the closed pairs, scaled by the particle's factor)
@inline function _wall_states(w::WallFaces{F, true}, eq, pg, U, i, j, wall_i, fij, fji, c, dir) where {F}
    z = zero(fij)
    tag = _closing_tag(w, pg, j)
    tag == 0 && return z, z
    _, Ui, half = wall_i
    return z, wall_pair_emission((@inbounds w.faces[tag]), eq, Ui, half, c, dir, (@inbounds w.mu[i]))
end

# What the particle accumulates over its slots: the residual of its interior pairs (a band particle) and what it sends
# through its closed pairs
@inline _wall_zero(::NumericalFluxFunction, eq) = nothing
@inline _wall_zero(w::WallFaces{F, false}, eq) where {F} = (zero(eltype(w.resid)), zero(eltype(w.out)))
@inline _wall_zero(w::WallFaces{F, true}, eq) where {F} = nothing

@inline _wall_accumulate(::NumericalFluxFunction, acc, eq, pg, i, j, k, wall_i, c, dir, F_num) = acc
@inline function _wall_accumulate(w::WallFaces{F, false}, acc, eq, pg, i, j, k, wall_i, c::Space{D, T}, dir, F_num) where {F, D, T}
    role, _, half = wall_i
    role == 0x00 && return acc
    r, out = acc
    @inbounds if pg.core.is_boundary[j]
        tag = _closing_tag(w, pg, j)
        tag == 0 || (out += wall_pair_outflow(w.faces[tag], _unblock(eq), half, c, dir))
    else
        rv = w.rev[k]                                               # (σ, 2 V_j c_ji): geometry, see `_wall_rev_body!`
        σ = rv[1]
        if σ > zero(T)
            Vi = pg.core.volumes[i]
            for a in 1:D
                r += (σ * (T(2) * Vi * c[a] + rv[a + 1])) * wall_mass(eq, F_num[a])      # the pair's defect S_ij + S_ji
            end
        end
    end
    return (r, out)
end
# Whether the slot is skipped by the flux pass: in the emission mode every slot but those of the ghosts of a closing wall
@inline _wall_skips(::NumericalFluxFunction, pg, j) = false
@inline _wall_skips(w::WallFaces{F, true}, pg, j) where {F} = _closing_tag(w, pg, j) == 0

@inline _wall_store!(::NumericalFluxFunction, eq, i, acc) = nothing

# In a moving frame the pairs are not closed: `wall_faces` refuses a moving grid, but the kernels of a static run
# compile the frame's branch of the flux pass as well
const _WallFrame = Union{ALEFrame, LagrangianFrame}
@inline _wall_particle(w::WallFaces, eq::_WallFrame, pg, U, i) = nothing
@inline _wall_zero(w::WallFaces{F, false}, eq::_WallFrame) where {F} = nothing
@inline _wall_states(w::WallFaces{F, false}, eq, pg, U, i, j, ::Nothing, fij, fji, c, dir) where {F} = (fij, fji)
@inline _wall_states(w::WallFaces{F, true}, eq, pg, U, i, j, ::Nothing, fij, fji, c, dir) where {F} = (fij, fji)
@inline _wall_accumulate(w::WallFaces{F, false}, acc, eq, pg, i, j, k, ::Nothing, c::Space{D, T}, dir, F_num) where {F, D, T} = acc
@inline _wall_store!(w::WallFaces{F, false}, eq, i, ::Nothing) where {F} = nothing
@inline function _wall_store!(w::WallFaces{F, false}, eq, i, acc) where {F}
    @inbounds w.resid[i] = acc[1]
    @inbounds w.out[i]   = acc[2]
    return nothing
end

# -------------------------------------------------------------------------
# The roles of the particles (once per geometry)
# -------------------------------------------------------------------------
_scheme_flux(::Any) = nothing

# Sizes the per-particle arrays, classifies the particles and tabulates the partners' face vectors of the band's slots
# (geometry: once per cloud); called before a flux pass (`prepare_geometry!`, after the scheme's slot weights `dw`)
_prepare_wall_faces!(::Any, pg, dw) = nothing
function _prepare_wall_faces!(w::WallFaces, pg::ParticleGrid, dw)
    N = pg.meta.N
    host = w.host
    (host.version == pg.meta.geometry_version && length(w.role) >= N) && return nothing
    for a in (w.role, w.half, w.resid, w.out, w.zz, w.r2, w.mu)
        ensure_capacity!(a, N)
    end
    ensure_capacity!(w.rev, length(pg.neighbor.indices))
    backend = get_backend()
    args = (w.role, w.closing, pg.core.is_boundary, pg.core.tags, pg.neighbor.indices, pg.neighbor.ranges)
    foreach_particle(_wall_layer_body!, backend, N, args)
    foreach_particle(_wall_band_body!, backend, N, args)
    foreach_particle(_wall_rev_body!, backend, N, (w.rev, w.role, pg.core.is_boundary, pg.core.volumes, pg.neighbor.indices, pg.neighbor.ranges, dw))
    fill!(view(parent(w.resid), 1:N), zero(eltype(w.resid))); fill!(view(parent(w.out), 1:N), zero(eltype(w.out)))
    fill!(view(parent(w.mu), 1:N), zero(eltype(w.mu)))
    foreach(g -> fill!(parent(g), zero(eltype(g))), host.applied)     # (the factors the stages' right-hand sides hold: none on a new cloud)
    host.version = pg.meta.geometry_version
    host.layer = nothing
    return nothing
end
# (σ, 2 V_j c_ji) of every interior slot of a band particle: σ = ½ for the pair of two band particles, which both of them
# count, 1 at the band's edge, 0 where the slot does not count (a ghost, a one-sided pair). The partner's weight is its
# cached full-order one (a partner at a reduced order leaves the pair slightly off, as in the Lagrangian frame).
@inline function _wall_rev_body!(p, rev::AbstractVector{SVector{N1, T}}, role, is_boundary, V, indices, ranges, dw) where {N1, T}
    @inbounds begin
        role[p] == 0x00 && return nothing
        for k in ranges[p]
            j = indices[k]
            kji = is_boundary[j] ? 0 : _reverse_slot(indices, ranges, j, p)
            σ = kji == 0 ? zero(T) : role[j] == 0x00 ? one(T) : T(0.5)
            c = kji == 0 ? zero(eltype(dw)) : (T(2) * V[j]) * dw[kji]
            rev[k] = SVector{N1, T}(ntuple(a -> a == 1 ? σ : c[a - 1], Val(N1)))
        end
    end
    return nothing
end
@inline function _wall_layer_body!(p, role, closing, is_boundary, tags, indices, ranges)
    @inbounds begin
        r = 0x00
        if !is_boundary[p]
            for k in ranges[p]
                j = indices[k]
                if is_boundary[j]
                    tag = tags[j]
                    (1 <= tag <= length(closing) && closing[tag]) && (r = 0x02; break)
                end
            end
        end
        role[p] = r
    end
    return nothing
end
# (reads the neighbours' roles while the pass turns zeros into ones: only the twos, written before, are asked for)
@inline function _wall_band_body!(p, role, closing, is_boundary, tags, indices, ranges)
    @inbounds begin
        (is_boundary[p] || role[p] == 0x02) && return nothing
        for k in ranges[p]
            role[indices[k]] == 0x02 && (role[p] = 0x01; break)
        end
    end
    return nothing
end

# -------------------------------------------------------------------------
# The closure after a flux pass
# -------------------------------------------------------------------------
# Z_q of a layer particle (its own e and that of the layer particles of its stencil) and the handing-over sum of a band
# particle outside the layer (the layer particles of its stencil), with e = 2 V Σ_g a
@inline function _wall_zz_body!(q, zz, out, role, V, indices, ranges)
    @inbounds begin
        rq = role[q]
        rq == 0x00 && return nothing
        z = rq == 0x02 ? (2 * V[q]) * out[q] : zero(eltype(zz))
        for k in ranges[q]
            p = indices[k]
            role[p] == 0x02 && (z += (2 * V[p]) * out[p])
        end
        zz[q] = z
    end
    return nothing
end
# r̃ of a layer particle: its own residual and its share of those of the band particles outside the layer in its stencil
@inline function _wall_handover_body!(p, r2, resid, out, zz, role, V, indices, ranges)
    @inbounds begin
        role[p] == 0x02 || return nothing
        e = (2 * V[p]) * out[p]
        r = resid[p]
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x01 || continue
            r += _safe_ratio.(resid[q], zz[q]) .* e
        end
        r2[p] = r
    end
    return nothing
end
@inline _safe_ratio(a::T, b::T) where {T} = b > zero(T) ? a / b : zero(T)
# The factor of a layer particle; `mu` gets what the emission pass has to apply now (the factor minus what the
# right-hand side holds already: all of it after a full pass and for a particle whose fluxes were recomputed)
@inline function _wall_mu_body!(p, mu, applied, r2, zz, role, indices, ranges, cap, dirty, full)
    @inbounds begin
        role[p] == 0x02 || return nothing
        μ = _safe_ratio.(r2[p], zz[p])
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x02 && (μ += _safe_ratio.(r2[q], zz[q]))
        end
        μ = clamp.(μ, -one(cap), cap)                 # (a wall emits no less than nothing)
        mu[p] = (full || dirty[p]) ? μ : μ - applied[p]
        applied[p] = μ
    end
    return nothing
end
# The emission pass: the scheme's own divergence of the emitted parts of the closed pairs, scaled (the same weights and
# the same path as the flux pass)
@inline function _wall_emit_body!(p, eq, Y, K_E, role, nb_slices, ib, interp, strategy, pg, zero_state)
    @inbounds begin
        role[p] == 0x02 || return nothing
        K_E[p] -= interp(eq, p, zero_state, nb_slices[p], pg, Y, ib, strategy)
    end
    return nothing
end

# The array of the factors that a stage's right-hand side holds, by the stage's key (`_wall_key`)
function _wall_applied!(w::WallFaces, key::UInt, N::Int)
    host = w.host
    i = findfirst(==(key), host.keys)
    if i === nothing
        a = Growable(similar(parent(w.mu), 0))
        push!(host.keys, key); push!(host.applied, a)
        i = length(host.keys)
    end
    a = host.applied[i]
    if length(a) < N
        ensure_capacity!(a, N)
        fill!(view(parent(a), 1:N), zero(eltype(a)))
    end
    return a
end

# The key of the right-hand side `K_E` among the stage arrays of a stepper: its stage, or the array itself for another one
function _wall_key(K_stages, K_E)
    i = findfirst(K -> K === K_E || parent(K) === K_E || K === parent(K_E), K_stages)
    return i === nothing ? objectid(K_E) : UInt(i)
end
# The factors after a flux pass: `w.mu` holds what the emission pass has to apply to the right-hand side with the key `key`
function _wall_factors!(w::WallFaces, pg::ParticleGrid, key::UInt, dirty, full::Bool)
    N = pg.meta.N
    backend = get_backend()
    idx = pg.neighbor.indices; ranges = pg.neighbor.ranges; V = pg.core.volumes
    foreach_particle(_wall_zz_body!, backend, N, (w.zz, w.out, w.role, V, idx, ranges))
    foreach_particle(_wall_handover_body!, backend, N, (w.r2, w.resid, w.out, w.zz, w.role, V, idx, ranges))
    applied = _wall_applied!(w, key, N)
    foreach_particle(_wall_mu_body!, backend, N, (w.mu, applied, w.r2, w.zz, w.role, idx, ranges, w.cap, dirty, full))
    w.host.passes += 1
    return nothing
end

_wall_closure!(::Any, ts, eq, pg, K_E, Y, full::Bool) = nothing
function _wall_closure!(w::WallFaces{F, false}, ts, eq, pg::ParticleGrid{D, M, T}, K_E, Y, full::Bool) where {F, D, M, T}
    _wall_factors!(w, pg, _wall_key(ts.K_E_stages, K_E), ts.work.dirty, full)
    interp = _with_flux(ts.divergence_interpolator, _emission(w))
    foreach_particle(_wall_emit_body!, get_backend(), pg.meta.N,
        (eq, Y, K_E, w.role, pg.neighbor.ranges, ts.int_buffer, interp, ts.mood.strategy, pg, zero(State{M, T})))
    return nothing
end

# -------------------------------------------------------------------------
# The block pipeline (`_launch_flux!` of the block stepper)
# -------------------------------------------------------------------------
# The list of the layer particles (the emission pass runs over them only)
function _wall_layer_list!(w::WallFaces, pg::ParticleGrid)
    host = w.host
    host.layer === nothing || return (host.layer, host.nlayer)
    N = pg.meta.N
    role = Array(view(parent(w.role), 1:N))
    idx = Int[i for i in 1:N if role[i] == 0x02]
    g = Growable(similar(parent(w.role), Int, 0))
    ensure_capacity!(g, max(length(idx), 1))
    isempty(idx) || copyto!(g, 1, idx, 1, length(idx))
    host.layer = g; host.nlayer = length(idx)
    return (g, length(idx))
end
# Before the flux pass of a stage state `Y` (block-major, `nb` blocks of `N`): the half fluxes of the layer particles,
# and the residuals to accumulate anew (all of them, or those of the particles whose fluxes are recomputed)
function _wall_before_flux!(w::WallFaces, eq, pg::ParticleGrid, Y, nb::Int, slots::Int, dirty, full::Bool)
    N = pg.meta.N
    ensure_capacity!(w.slot, slots * N)
    foreach_particle(_wall_half_body!, get_backend(), N, (w.half, w.resid, w.role, eq, Y, N, nb, dirty, full))
    return nothing
end
@inline function _wall_half_body!(p, half, resid, role, eq, Y, N, nb, dirty, full)
    @inbounds begin
        r = role[p]
        r == 0x00 && return nothing
        (full || dirty[p]) && (resid[p] = zero(eltype(resid)))
        r == 0x02 && (half[p] = wall_half_fluxes(eq, Y, N, nb, p))
    end
    return nothing
end
# After the flux launch of the blocks `b0 … b0 + nslots − 1` (global block `b + off`): their residuals into the
# particle's, per species
@inline function _wall_gather_body!(p, resid::AbstractVector{SVector{L, T}}, slot, role, eq, N, b0, nslots, off, dirty, full) where {L, T}
    @inbounds begin
        (role[p] != 0x00 && (full || dirty[p])) || return nothing
        r = resid[p]
        for c in 1:nslots
            sp = wall_block_species(eq, b0 + c - 1 + off)
            x = slot[(c - 1) * N + p]
            r += SVector{L, T}(ntuple(s -> s == sp ? x : zero(T), Val(L)))
        end
        resid[p] = r
    end
    return nothing
end
