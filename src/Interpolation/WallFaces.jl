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

# --- walls that move, and faces that depend on the gas -------------------------------------------------------------
"""
    wall_face_local(op) -> Bool

Whether the wall face of the operator depends on the gas next to it (a wall at the temperature of the gas): `false` by
default. Such a face, and the face of every moving piece, is completed per particle
([`wall_local_face`](@ref HyperCloudCore.wall_local_face)).
"""
wall_face_local(::Any) = false
wall_face_local(bc::MirrorBC) = wall_face_local(bc.op)

"""
    wall_local_face(face, eq, U_i::State, half, w::Space) -> Q
    wall_local_zero(eq) -> Q

For a wall that moves or whose face depends on the gas ([`wall_face_local`](@ref HyperCloudCore.wall_face_local)): what
the pairs of particle `i` need of the wall besides the `face` of its tag (a bits value: the wall's emission at the
wall's velocity `w` next to the particle, the velocity of the wall's piece at the point between the particle and the
wall's nearest ghost, and at its temperature there). `wall_local_zero` gives a value of the type for the particles
without such a wall. The pair functions then take two more arguments,
`wall_pair_state(face, eq, U_i, half, c, dir, local, w_pair)` (and `wall_pair_emission`, `wall_pair_outflow` alike),
with `w_pair` the wall's velocity at the midpoint of the pair.

A pair with a moving wall is closed in the frame of the wall: what the particle sends relative to the wall returns, and
the pair carries the flux of the wall's motion, [`wall_pair_target`](@ref HyperCloudCore.wall_pair_target).

In the block pipeline `wall_local_face(face, eq, Y, N, nb, p, half, w)` reduces over the blocks of particle `p`.
"""
function wall_local_face end
"The value [`wall_local_face`](@ref HyperCloudCore.wall_local_face) has for a particle without such a wall (its type is that of the per-particle array)."
function wall_local_zero end

"""
    wall_pair_target(face, eq, half, c, dir, local, w_pair) -> SVector{L}

What the pair of a particle with a ghost of a moving wall has to carry per conserved quantity, `c ⋅ w n` with the wall's
velocity `w` at the pair and the density `n` of the pair's interface states: the gas in front of an advancing wall is
compressed by it, and the content `Σ V U` of the cloud changes by this flux between the sweeps of the region, which take
the swept volume away. Zero for a wall at rest.
"""
function wall_pair_target end

# Host-side state of the wall faces (not part of the kernel form)
mutable struct _WallFacesHost
    moving::Vector{Tuple{Int, Int}}   # (tag, piece) of the closing tags of moving pieces: their motion is refreshed before every pass
    version::Int                 # the geometry version the roles belong to
    applied::Vector{Any}         # per stage: the factor μ that the stage's right-hand side holds (same storage as `mu`)
    keys::Vector{UInt}           # the right-hand-side arrays they belong to
    passes::Int                  # closures made (a diagnostic)
    layer::Any                   # block pipeline: the list of the layer particles (a `Growable` on the faces' storage)
    nlayer::Int
    split::Any                   # the particles away from the walls and those of the band (`_wall_split_lists!`)
end

"""
    WallFaces(flux, …) <: NumericalFluxFunction

The numerical flux `flux` with the pairs of the walls that close their pairs treated as wall faces, and the closure for
the pair defects next to them (see the page "Wall Faces"); built by [`wall_faces`](@ref). The factor `μ` of the closure
is kept in `[-1, cap]` (a wall emits no less than nothing; `μ` is 0.05 on average and about 1 at most on the orifice of
the mixture study); what the bounds cut is not handed back.

The interior cloud is static (a grid mover is refused); the walls may move (`Moving` pieces, free bodies): the pairs of
a moving wall are closed in the wall's frame, and its faces follow its motion (`LOC`: the grid has such a wall, or one
whose face depends on the gas).
"""
struct WallFaces{F <: NumericalFluxFunction, EMIT, LOC, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P},
                 VU <: AbstractVector{UInt8}, VH <: AbstractVector, VS <: AbstractVector{T}, VR <: AbstractVector{SVector{L, T}}, VD <: AbstractVector,
                 VL <: AbstractVector, VM <: AbstractVector, VW <: AbstractVector{Int32}, H} <: NumericalFluxFunction
    inner::F
    closing::VB          # per boundary tag
    loctag::VB           # per boundary tag: a face completed per particle (a moving piece, a face that depends on the gas)
    faces::VP            # per boundary tag
    motion::VM           # per boundary tag: the rigid motion of the tag's piece at the time of the pass, (v, Ω, c) (zero: at rest)
    wtag::VW             # per band particle: the tag of the wall with local faces next to it (0: none), in whose frame its residual is taken
    role::VU             # per particle: 0, 1 (band), 2 (layer)
    rev::VD              # per neighbour slot of a band particle: σ and the partner's face vector 2 V_j c_ji (σ = 0: the slot does not count)
    half::VH             # block pipeline: the half fluxes of the layer particles (reduced over the blocks before the flux pass)
    loc::VL              # block pipeline: the local faces of the layer particles (alike)
    slot::VS             # block pipeline: the residual of the block of a launch slot (per slot and particle)
    resid::VR            # r_q
    out::VR              # Σ_g a_pg
    tgt::VR              # block pipeline: what the pairs with moving walls have to carry (stored by one block, taken off the residual)
    zz::VR               # Z_q (layer) or the handing-over sum (band outside the layer)
    r2::VR               # r̃_q
    mu::VR               # the factor the emission pass applies now
    cap::T
    first::Int           # block pipeline: the block whose flux pass stores `out` (the first block of the state's range)
    host::H
end
WallFaces{F, EMIT, LOC}(inner::F, closing::VB, loctag::VB, faces::VP, motion::VM, wtag::VW, role::VU, rev::VD, half::VH, loc::VL, slot::VS, resid::VR,
                        out, tgt, zz, r2, mu, cap::T, first::Int, host::H) where
    {F, EMIT, LOC, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P}, VM, VW, VU <: AbstractVector{UInt8}, VD, VH, VL,
     VS <: AbstractVector{T}, VR <: AbstractVector{SVector{L, T}}, H} =
    WallFaces{F, EMIT, LOC, P, L, T, VB, VP, VU, VH, VS, VR, VD, VL, VM, VW, H}(inner, closing, loctag, faces, motion, wtag, role, rev, half, loc, slot,
                                                                               resid, out, tgt, zz, r2, mu, cap, first, host)

# The same faces in the emission mode: the flux pass then gives the emitted part of the closed pairs, scaled by `mu`
_emission(w::WallFaces{F, EMIT, LOC}) where {F, EMIT, LOC} =
    WallFaces{F, true, LOC}(w.inner, w.closing, w.loctag, w.faces, w.motion, w.wtag, w.role, w.rev, w.half, w.loc, w.slot, w.resid, w.out, w.tgt, w.zz,
                            w.r2, w.mu, w.cap, w.first, w.host)

Adapt.adapt_structure(to, w::WallFaces{F, EMIT, LOC}) where {F, EMIT, LOC} =
    WallFaces{F, EMIT, LOC}(w.inner, adapt(to, w.closing), adapt(to, w.loctag), adapt(to, w.faces), adapt(to, w.motion), adapt(to, w.wtag),
                            adapt(to, w.role), adapt(to, w.rev), adapt(to, w.half), adapt(to, w.loc), adapt(to, w.slot), adapt(to, w.resid),
                            adapt(to, w.out), adapt(to, w.tgt), adapt(to, w.zz), adapt(to, w.r2), adapt(to, w.mu), w.cap, w.first, nothing)
# (the faces of a launch slot of the block pipeline: the slot's residual array, see `_slot_view` of the scheme)
@inline _slot_view(w::WallFaces{F, EMIT, LOC}, off::Int, len::Int) where {F, EMIT, LOC} =
    WallFaces{F, EMIT, LOC}(w.inner, w.closing, w.loctag, w.faces, w.motion, w.wtag, w.role, w.rev, w.half, w.loc,
                            (@inbounds view(w.slot, (off + 1):(off + len))), w.resid, w.out, w.tgt, w.zz, w.r2, w.mu, w.cap, w.first, w.host)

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
    pg.mover isa NoGridMover ||
        throw(ArgumentError("wall faces (conditions that close their wall pairs) are not available on a moving grid (the walls may move, the cloud may not)"))
    ops    = [_wall_op(geom.bc_map[tag]) for tag in tags]
    pieces = [_piece_of_tag(geom, tag) for tag in tags]
    faces  = [wall_face(op, eq) for op in ops]
    P = typeof(first(faces))
    (isbitstype(P) && all(f -> typeof(f) === P, faces)) ||
        throw(ArgumentError("wall_faces: the faces of all closing conditions must have one bits type, got $(unique(typeof.(faces)))"))
    nt = last(tags)
    closing = zeros(Bool, nt); loctag = zeros(Bool, nt); facev = fill(first(faces), nt)
    moving = Tuple{Int, Int}[]
    for (tag, f, op, k) in zip(tags, faces, ops, pieces)
        tag >= 1 || throw(ArgumentError("wall_faces: boundary tags are positive, got $tag"))
        closing[tag] = true; facev[tag] = f
        loctag[tag] = k != 0 || wall_face_local(op)
        k != 0 && push!(moving, (tag, k))
    end
    motion = zeros(SVector{2D + D * D, T}, nt)
    L = wall_species(eq)::Int
    R = SVector{L, T}
    LOC = any(loctag)
    loc = LOC ? Growable{typeof(wall_local_zero(eq))}(AT) : Growable{Bool}(AT)
    return WallFaces{typeof(flux), false, LOC}(flux, adapt(AT, closing), adapt(AT, loctag), adapt(AT, facev), adapt(AT, motion), Growable{Int32}(AT),
                                               Growable{UInt8}(AT), Growable{SVector{D + 1, T}}(AT), Growable{typeof(wall_half_zero(eq))}(AT), loc,
                                               Growable{T}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT),
                                               Growable{R}(AT), T(cap), first_block, _WallFacesHost(moving, -1, Any[], UInt[], 0, nothing, 0, nothing))
end
# The velocity of the piece of `tag` at `x` (zero for a wall at rest)
@inline function _wall_velocity(w::WallFaces, tag::Int, x::Space{D, T}) where {D, T}
    m = @inbounds w.motion[tag]
    v = Space{D, T}(ntuple(d -> m[d], Val(D)))
    c = Space{D, T}(ntuple(d -> m[D + D * D + d], Val(D)))
    r = x - c
    return v + Space{D, T}(ntuple(a -> sum(ntuple(b -> m[D + (b - 1) * D + a] * r[b], Val(D))), Val(D)))      # v + Ω (x − c)
end
# The moving piece a tag belongs to (0: none)
_piece_of_tag(geom, tag::Int) = (hasproperty(geom, :piece_of_tag) && tag + 1 <= length(geom.piece_of_tag)) ? Int(geom.piece_of_tag[tag + 1]) : 0

# -------------------------------------------------------------------------
# In the flux pass (`_flux_loop`)
# -------------------------------------------------------------------------
# What a particle needs for its wall pairs: its role and its half fluxes (`nothing` for another flux)
@inline _wall_particle(::NumericalFluxFunction, eq, pg, U, i) = nothing
@inline function _wall_particle(w::WallFaces, eq, pg, U, i)
    @inbounds role = w.role[i]
    @inbounds Ui = U[i]
    half = _wall_half(w, eq, i, Ui, role)
    return (role, Ui, half, _wall_local(w, eq, pg, i, Ui, half, role), _wall_tag(w, i))
end
@inline _wall_tag(w::WallFaces{F, EMIT, false}, i) where {F, EMIT} = 0
@inline _wall_tag(w::WallFaces{F, EMIT, true}, i) where {F, EMIT} = Int(@inbounds w.wtag[i])
# The local face of a layer particle next to a wall that moves or whose face depends on the gas (`nothing` without
# such walls; the block pipeline reduces it over the blocks before the flux pass, as the half fluxes)
@inline _wall_local(w::WallFaces{F, EMIT, false}, eq, pg, i, Ui, half, role::UInt8) where {F, EMIT} = nothing
@inline function _wall_local(w::WallFaces{F, EMIT, true}, eq, pg, i, Ui, half, role::UInt8) where {F, EMIT}
    role == 0x02 || return wall_local_zero(eq)
    tag, x = _local_wall_point(w, pg, i)
    tag == 0 && return wall_local_zero(eq)
    return wall_local_face((@inbounds w.faces[tag]), eq, Ui, half, _wall_velocity(w, tag, x))
end
# The nearest ghost of such a wall in the stencil of particle `i`: its tag and the midpoint of the pair (0: none)
@inline function _local_wall_point(w::WallFaces, pg::ParticleGrid{D, M, T}, i::Int) where {D, M, T}
    pos, idx = pg.core.positions, pg.neighbor.indices
    best = T(Inf); tag = 0; x = zero(Space{D, T})
    @inbounds xi = pos[i]
    @inbounds for k in pg.neighbor.ranges[i]
        j  = idx[k]
        tg = _closing_tag(w, pg, j)
        (tg != 0 && w.loctag[tg]) || continue
        d2 = sum(abs2, pos[j] - xi)
        if d2 < best
            best = d2; tag = tg; x = T(0.5) * (pos[j] + xi)
        end
    end
    return tag, x
end
@inline _pair_point(pg::ParticleGrid{D, M, T}, i::Int, j::Int) where {D, M, T} = @inbounds T(0.5) * (pg.core.positions[i] + pg.core.positions[j])
# The pair functions of the physics package, with the local face where the wall has one
@inline _pair_state(w::WallFaces{F, EMIT, false}, tag, eq, pg, i, j, Ui, half, loc, c, dir) where {F, EMIT} =
    wall_pair_state((@inbounds w.faces[tag]), eq, Ui, half, c, dir)
@inline _pair_state(w::WallFaces{F, EMIT, true}, tag, eq, pg, i, j, Ui, half, loc, c, dir) where {F, EMIT} =
    (@inbounds w.loctag[tag]) ? wall_pair_state((@inbounds w.faces[tag]), eq, Ui, half, c, dir, loc, _wall_velocity(w, tag, _pair_point(pg, i, j))) :
                                wall_pair_state((@inbounds w.faces[tag]), eq, Ui, half, c, dir)
@inline _pair_emission(w::WallFaces{F, EMIT, false}, tag, eq, pg, i, j, Ui, half, loc, c, dir, μ) where {F, EMIT} =
    wall_pair_emission((@inbounds w.faces[tag]), eq, Ui, half, c, dir, μ)
@inline _pair_emission(w::WallFaces{F, EMIT, true}, tag, eq, pg, i, j, Ui, half, loc, c, dir, μ) where {F, EMIT} =
    (@inbounds w.loctag[tag]) ? wall_pair_emission((@inbounds w.faces[tag]), eq, Ui, half, c, dir, μ, loc, _wall_velocity(w, tag, _pair_point(pg, i, j))) :
                                wall_pair_emission((@inbounds w.faces[tag]), eq, Ui, half, c, dir, μ)
@inline _pair_outflow(w::WallFaces{F, EMIT, false}, tag, eq, pg, i, j, half, loc, c, dir) where {F, EMIT} =
    wall_pair_outflow((@inbounds w.faces[tag]), eq, half, c, dir)
@inline _pair_outflow(w::WallFaces{F, EMIT, true}, tag, eq, pg, i, j, half, loc, c, dir) where {F, EMIT} =
    (@inbounds w.loctag[tag]) ? wall_pair_outflow((@inbounds w.faces[tag]), eq, half, c, dir, loc, _wall_velocity(w, tag, _pair_point(pg, i, j))) :
                                wall_pair_outflow((@inbounds w.faces[tag]), eq, half, c, dir)
@inline _pair_target(w::WallFaces{F, EMIT, false}, tag, eq, pg, i, j, half, loc, c, dir) where {F, EMIT} = zero(eltype(w.out))
@inline _pair_target(w::WallFaces{F, EMIT, true}, tag, eq, pg, i, j, half, loc, c, dir) where {F, EMIT} =
    (@inbounds w.loctag[tag]) ? wall_pair_target((@inbounds w.faces[tag]), eq, half, c, dir, loc, _wall_velocity(w, tag, _pair_point(pg, i, j))) :
                                zero(eltype(w.out))
# The flux of an interior pair that enters the residual of a band particle: next to a moving wall the flux relative to
# the wall, F* − w n* (`n*` the mean density of the two interface states). The pair defects next to a wall carry a part
# of the boundary term: for a wall at rest that part meets a flux that vanishes at the wall, for a moving one it carries
# its share of the flux of the wall's motion, which has to stay (a gas moving with the wall has no residual at all)
@inline _relative_mass(w::WallFaces{F, EMIT, false}, eq, pg, i, j, wt, a, F_a, f_L, f_R) where {F, EMIT} = wall_mass(eq, F_a)
@inline function _relative_mass(w::WallFaces{F, EMIT, true}, eq, pg::ParticleGrid{D, M, T}, i, j, wt, a, F_a, f_L, f_R) where {F, EMIT, D, M, T}
    wt == 0 && return wall_mass(eq, F_a)
    wv = _wall_velocity(w, wt, _pair_point(pg, i, j))
    return wall_mass(eq, F_a) - (T(0.5) * wv[a]) * (wall_mass(eq, f_L[a]) + wall_mass(eq, f_R[a]))   # (the states are sorted per axis)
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
    _, Ui, half, loc = wall_i
    return Ui, _pair_state(w, tag, eq, pg, i, j, Ui, half, loc, c, dir)
end
# (the emission mode: nothing but the emitted part of the closed pairs, scaled by the particle's factor)
@inline function _wall_states(w::WallFaces{F, true}, eq, pg, U, i, j, wall_i, fij, fji, c, dir) where {F}
    z = zero(fij)
    tag = _closing_tag(w, pg, j)
    tag == 0 && return z, z
    _, Ui, half, loc = wall_i
    return z, _pair_emission(w, tag, eq, pg, i, j, Ui, half, loc, c, dir, (@inbounds w.mu[i]))
end

# What the particle accumulates over its slots: the residual of its interior pairs (a band particle) and of its pairs
# with the wall's ghosts (what they carry beyond what they have to: nothing for a closed pair, the flux of a pair that
# could not be closed), what it sends through its closed pairs, and what the pairs with a moving wall have to carry
@inline _wall_zero(::NumericalFluxFunction, eq) = nothing
@inline _wall_zero(w::WallFaces{F, false}, eq) where {F} = (zero(eltype(w.resid)), zero(eltype(w.out)), zero(eltype(w.out)))
@inline _wall_zero(w::WallFaces{F, true}, eq) where {F} = nothing

@inline _wall_accumulate(::NumericalFluxFunction, acc, eq, pg, i, j, k, wall_i, c, dir, F_num, f_L, f_R) = acc
@inline function _wall_accumulate(w::WallFaces{F, false}, acc, eq, pg, i, j, k, wall_i, c::Space{D, T}, dir, F_num, f_L, f_R) where {F, D, T}
    role, _, half, loc, wt = wall_i
    role == 0x00 && return acc
    r, out, tgt = acc
    @inbounds if pg.core.is_boundary[j]
        tag = _closing_tag(w, pg, j)
        if tag != 0
            V2  = T(2) * pg.core.volumes[i]
            out += _pair_outflow(w, tag, _unblock(eq), pg, i, j, half, loc, c, dir)
            tgt += V2 * _pair_target(w, tag, _unblock(eq), pg, i, j, half, loc, c, dir)
            for a in 1:D
                r += (V2 * c[a]) * wall_mass(eq, F_num[a])          # S_ig ⋅ F*_ig: what the pair carries
            end
        end
    else
        rv = w.rev[k]                                               # (σ, 2 V_j c_ji): geometry, see `_wall_rev_body!`
        σ = rv[1]
        if σ > zero(T)
            Vi = pg.core.volumes[i]
            for a in 1:D
                r += (σ * (T(2) * Vi * c[a] + rv[a + 1])) * _relative_mass(w, eq, pg, i, j, wt, a, F_num[a], f_L, f_R)   # the pair's defect S_ij + S_ji
            end
        end
    end
    return (r, out, tgt)
end
# Whether the slot is skipped by the flux pass: in the emission mode every slot but those of the ghosts of a closing wall
@inline _wall_skips(::NumericalFluxFunction, pg, j) = false
@inline _wall_skips(w::WallFaces{F, true}, pg, j) where {F} = _closing_tag(w, pg, j) == 0

@inline _wall_store!(::NumericalFluxFunction, eq, i, acc) = nothing

# The faces as the band outside the layer sees them (`_wall_flux_pass!`): the wrapped flux for every pair (no ghost of a
# closing wall in these stencils), and the residual of the interior pairs as the only accumulator
struct _BandFaces{W <: WallFaces} <: NumericalFluxFunction
    w::W
end
Adapt.adapt_structure(to, b::_BandFaces) = _BandFaces(adapt(to, b.w))
@inline _slot_view(b::_BandFaces, off::Int, len::Int) = _BandFaces(_slot_view(b.w, off, len))
@inline (b::_BandFaces)(f_L, f_R, F_L, F_R, eq) = b.w.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(b::_BandFaces) = _aligned_dissipation(b.w.inner)
@inline _dissipation_direction(b::_BandFaces, w_k, dist_k, below::Bool) = _dissipation_direction(b.w.inner, w_k, dist_k, below)
@inline _per_slot_weights(::_BandFaces) = true
@inline _wall_particle(b::_BandFaces, eq, pg, U, i) = _wall_tag(b.w, i)           # (the tag of the nearest moving wall)
@inline _wall_zero(b::_BandFaces, eq) = zero(eltype(b.w.resid))
@inline _wall_states(::_BandFaces, eq, pg, U, i, j, wt, fij, fji, c, dir) = (fij, fji)
@inline function _wall_accumulate(b::_BandFaces, r, eq, pg, i, j, k, wt, c::Space{D, T}, dir, F_num, f_L, f_R) where {D, T}
    w = b.w
    @inbounds if !pg.core.is_boundary[j]
        rv = w.rev[k]                                               # as `_wall_accumulate` of the faces: the pair's defect
        σ = rv[1]
        if σ > zero(T)
            Vi = pg.core.volumes[i]
            for a in 1:D
                r += (σ * (T(2) * Vi * c[a] + rv[a + 1])) * _relative_mass(w, eq, pg, i, j, wt, a, F_num[a], f_L, f_R)
            end
        end
    end
    return r
end
@inline _wall_store!(b::_BandFaces, eq, i, r) = (@inbounds b.w.resid[i] = r; nothing)   # (its outflow and target stay zero)
@inline _wall_zero(b::_BandFaces, eq::ALEFrame) = _wall_zero(b, eq.eq)
@inline _wall_accumulate(b::_BandFaces, r, eq::ALEFrame, pg, i, j, k, wt, c::Space{D, T}, dir, F_num, f_L, f_R) where {D, T} =
    _wall_accumulate(b, r, eq.eq, pg, i, j, k, wt, c, dir, F_num, f_L, f_R)
@inline _wall_store!(b::_BandFaces, eq::ALEFrame, i, r) = _wall_store!(b, eq.eq, i, r)

# The frames of the moving-grid path. With moving walls the stepper takes that path with the frame velocity zero for
# the interior particles (`ALEFrame(eq, 0)`): the pairs are those of the equation itself. In the Lagrangian frame the
# pairs are not closed (`wall_faces` refuses a grid mover, but the kernels of a static run compile that branch too).
@inline _wall_particle(w::WallFaces, eq::ALEFrame, pg, U, i) = _wall_particle(w, eq.eq, pg, U, i)
@inline _wall_zero(w::WallFaces{F, false}, eq::ALEFrame) where {F} = _wall_zero(w, eq.eq)
@inline _wall_states(w::WallFaces{F, false}, eq::ALEFrame, pg, U, i, j, wall_i, fij, fji, c, dir) where {F} =
    _wall_states(w, eq.eq, pg, U, i, j, wall_i, fij, fji, c, dir)
@inline _wall_states(w::WallFaces{F, true}, eq::ALEFrame, pg, U, i, j, wall_i, fij, fji, c, dir) where {F} =
    _wall_states(w, eq.eq, pg, U, i, j, wall_i, fij, fji, c, dir)
@inline _wall_accumulate(w::WallFaces{F, false}, acc, eq::ALEFrame, pg, i, j, k, wall_i, c::Space{D, T}, dir, F_num, f_L, f_R) where {F, D, T} =
    _wall_accumulate(w, acc, eq.eq, pg, i, j, k, wall_i, c, dir, F_num, f_L, f_R)
@inline _wall_store!(w::WallFaces{F, false}, eq::ALEFrame, i, acc) where {F} = _wall_store!(w, eq.eq, i, acc)
@inline _wall_particle(w::WallFaces, eq::LagrangianFrame, pg, U, i) = nothing
@inline _wall_zero(w::WallFaces{F, false}, eq::LagrangianFrame) where {F} = nothing
@inline _wall_states(w::WallFaces{F, false}, eq::LagrangianFrame, pg, U, i, j, ::Nothing, fij, fji, c, dir) where {F} = (fij, fji)
@inline _wall_states(w::WallFaces{F, true}, eq::LagrangianFrame, pg, U, i, j, ::Nothing, fij, fji, c, dir) where {F} = (fij, fji)
@inline _wall_accumulate(w::WallFaces{F, false}, acc, eq::LagrangianFrame, pg, i, j, k, ::Nothing, c::Space{D, T}, dir, F_num, f_L, f_R) where {F, D, T} = acc
@inline _wall_store!(w::WallFaces{F, false}, eq::LagrangianFrame, i, ::Nothing) where {F} = nothing
@inline function _wall_store!(w::WallFaces{F, false}, eq, i, acc) where {F}
    @inbounds w.resid[i] = acc[1] - acc[3]
    @inbounds w.out[i]   = acc[2]
    return nothing
end

# -------------------------------------------------------------------------
# The roles of the particles (once per geometry)
# -------------------------------------------------------------------------
_scheme_flux(::Any) = nothing

# Wall faces work through MUSCL's flux pass and the closure after it: inside another scheme the wrapped flux ran as an
# ordinary flux and the walls were silently not conservative
function _check_wall_scheme(interp)
    (hasproperty(interp, :flux) && getproperty(interp, :flux) isa WallFaces && !(interp isa MUSCL)) &&
        throw(ArgumentError("wall faces (`wall_faces`, conservative walls) need a MUSCL scheme: the closure runs in its flux pass; " *
                            "got $(nameof(typeof(interp)))"))
    return nothing
end
# A grid whose conditions close their wall pairs with a scheme whose flux has no wall faces: the walls are the ordinary
# ghost walls (warned once; checked when the scheme's geometry changes)
_warn_unwrapped_walls(::WallFaces, pg) = nothing
function _warn_unwrapped_walls(::Any, pg)
    geom = pg.geometry
    (hasproperty(geom, :bc_map) && any(closes_wall_pairs, values(geom.bc_map))) &&
        @warn "The grid has boundary conditions that close their wall pairs, but the scheme's flux has no wall faces: the " *
              "walls are not conservative. Wrap the flux with `wall_faces(flux, eq, pg)`." maxlog = 1
    return nothing
end

# Sizes the per-particle arrays, classifies the particles and tabulates the partners' face vectors of the band's slots
# (geometry: once per cloud); called before a flux pass (`prepare_geometry!`, after the scheme's slot weights `dw`)
_prepare_wall_faces!(::Any, pg, dw) = nothing
function _prepare_wall_faces!(w::WallFaces, pg::ParticleGrid, dw)
    N = pg.meta.N
    host = w.host
    _refresh_wall_motion!(w, pg)
    (host.version == pg.meta.geometry_version && length(w.role) >= N) && return nothing
    for a in (w.role, w.wtag, w.half, w.loc, w.resid, w.out, w.tgt, w.zz, w.r2, w.mu)
        ensure_capacity!(a, N)
    end
    ensure_capacity!(w.rev, length(pg.neighbor.indices))
    backend = get_backend()
    args = (w.role, w.closing, pg.core.is_boundary, pg.core.tags, pg.neighbor.indices, pg.neighbor.ranges)
    foreach_particle(_wall_layer_body!, backend, N, args)
    foreach_particle(_wall_band_body!, backend, N, args)
    _wall_tags!(w, pg, backend, N)
    foreach_particle(_wall_rev_body!, backend, N, (w.rev, w.role, pg.core.is_boundary, pg.core.volumes, pg.neighbor.indices, pg.neighbor.ranges, dw))
    fill!(view(parent(w.resid), 1:N), zero(eltype(w.resid))); fill!(view(parent(w.out), 1:N), zero(eltype(w.out)))
    fill!(view(parent(w.mu), 1:N), zero(eltype(w.mu)))
    foreach(g -> fill!(parent(g), zero(eltype(g))), host.applied)     # (the factors the stages' right-hand sides hold: none on a new cloud)
    host.version = pg.meta.geometry_version
    host.layer = nothing
    host.split = nothing
    return nothing
end
# The motion of the moving pieces at the time of the pass (the boundary time of the grid: the ghosts were placed there):
# the velocity of a free body changes from step to step also where its pose does not
function _refresh_wall_motion!(w::WallFaces, pg::ParticleGrid{D, M, T}) where {D, M, T}
    host = w.host
    isempty(host.moving) && return nothing
    motion = Array(w.motion)
    for (tag, k) in host.moving
        m = pose(pg.geometry.pieces[k], pg.meta.boundary_time)
        motion[tag] = SVector{2D + D * D, T}(m.v..., m.Ω..., m.c...)
    end
    copyto!(w.motion, motion)
    return nothing
end
# The tag of the wall with local faces (a moving piece; at rest its motion is zero) next to every band particle: for a
# layer particle that of the nearest ghost of such a wall
# in its stencil, for a band particle outside the layer that of the nearest layer particle that has one
_wall_tags!(w::WallFaces{F, EMIT, false}, pg, backend, N) where {F, EMIT} = nothing
function _wall_tags!(w::WallFaces{F, EMIT, true}, pg, backend, N) where {F, EMIT}
    foreach_particle(_wall_tag_layer_body!, backend, N, (w, pg))
    foreach_particle(_wall_tag_band_body!, backend, N, (w.wtag, w.role, pg.core.positions, pg.neighbor.indices, pg.neighbor.ranges))
    return nothing
end
@inline function _wall_tag_layer_body!(p, w, pg)
    @inbounds w.wtag[p] = w.role[p] == 0x02 ? Int32(_local_wall_point(w, pg, p)[1]) : Int32(0)
    return nothing
end
# (reads the tags of the layer particles, which the pass before wrote, and writes those of the others)
@inline function _wall_tag_band_body!(p, wtag, role, pos, indices, ranges)
    @inbounds begin
        role[p] == 0x01 || return nothing
        best = typemax(eltype(eltype(pos))); tag = Int32(0)
        for k in ranges[p]
            j = indices[k]
            (role[j] == 0x02 && wtag[j] != 0) || continue
            d2 = sum(abs2, pos[j] - pos[p])
            if d2 < best
                best = d2; tag = wtag[j]
            end
        end
        wtag[p] = tag
    end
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
# particle outside the layer (the layer particles of its stencil), with e = 2 V Σ_g a.
# The layer particles in the stencil of a band particle may all send nothing (their pairs with the ghosts cannot be closed:
# the far ghost of a fit of degree 3 has a weight against its offset, and the outermost layer particle sees no other
# ghost). The band particle then hands its residual to them in equal parts, marked by the negative count; they pass it
# on with their own. Dropped, it was the whole defect of the closed tube at divergence degree 3 (1e-4 of the content).
@inline function _wall_zz_body!(q, zz::AbstractVector{SVector{L, T}}, out, role, V, indices, ranges) where {L, T}
    @inbounds begin
        rq = role[q]
        rq == 0x00 && return nothing
        z = rq == 0x02 ? (2 * V[q]) * out[q] : zero(eltype(zz))
        n = 0
        for k in ranges[q]
            p = indices[k]
            role[p] == 0x02 && (z += (2 * V[p]) * out[p]; n += 1)
        end
        zz[q] = rq == 0x01 ? _mark_unclosed(z, -T(n)) : z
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
            r += _hand_over.(resid[q], zz[q], e)
        end
        r2[p] = r
    end
    return nothing
end
@inline _safe_ratio(a::T, b::T) where {T} = b > zero(T) ? a / b : zero(T)
# The share of the residual `a` of a band particle for a layer particle with the weight `e` (`z`: the sum of the weights
# of the band particle's layer neighbours, or minus their number where none of them has a weight)
# (not a closure over the counter `n` of the body: a captured variable that is assigned more than once is boxed, which
# no device kernel compiles)
@inline _mark_unclosed(z::SVector{L, T}, m::T) where {L, T} = map(x -> ifelse(x > zero(x), x, m), z)
@inline _hand_over(a::T, z::T, e::T) where {T} = z > zero(T) ? (a / z) * e : z < zero(T) ? a / -z : zero(T)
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
# The flux pass in two launches: the particles away from the closing walls (role 0) with the flux the faces wrap, those
# of the band and the layer with the faces. Their stencils hold no ghost of a closing wall, so the wrapped flux gives them
# the same pairs; the divergence takes the scheme's own path (the cached fit, or the dynamic one) instead of the per-slot
# weights of the faces: the same weights, summed in another order. On a device the wall-face path in every work-item cost
# registers and local memory (the half fluxes, the local face and the accumulators held through the slot loop): the flux
# pass of the lid cavity on a V100 took 3.6 ms per launch against 0.17 ms with ordinary walls, nearly all of it in
# work-items of particles that have no wall pair at all.
# The band outside the layer (role 1) runs a third launch with `_BandFaces`: no ghost of a closing wall in its stencils,
# so it only accumulates the residual of its interior pairs, without the half fluxes, the local face and the outflow
# that the layer's work-items hold.
# The lists: every particle of role 0 (ghosts included: the standard pass writes their rows), the interior ones of role 0
# (the block pipeline zeroes the ghosts' rows in a pass of its own), the band outside the layer and the layer.
function _wall_split_lists!(w::WallFaces, pg::ParticleGrid)
    host = w.host
    host.split === nothing || return host.split
    N = pg.meta.N
    role = Array(view(parent(w.role), 1:N))
    isb  = Array(view(parent(pg.core.is_boundary), 1:N))
    mk(idx) = (g = Growable(similar(parent(w.role), Int, 0)); ensure_capacity!(g, max(length(idx), 1));
               isempty(idx) || copyto!(g, 1, idx, 1, length(idx)); (g, length(idx)))
    host.split = (plain = mk(Int[i for i in 1:N if role[i] == 0x00]), plain_interior = mk(Int[i for i in 1:N if role[i] == 0x00 && !isb[i]]),
                  band = mk(Int[i for i in 1:N if role[i] == 0x01]), layer = _wall_layer_list!(w, pg))
    return host.split
end
# The standard pipeline's flux pass with closing walls (the scheme is `args[K]`; `split`: the two paths of a device)
function _wall_flux_pass!(body::F, backend, w::WallFaces, pg, args::Tuple, ::Val{K}, split::Bool) where {F, K}
    lists = _wall_split_lists!(w, pg)
    _listed_paths(body, backend, lists.plain..., _replace_at(args, Val(K), _with_flux(args[K], w.inner)), Val(K), split)
    _listed_paths(body, backend, lists.band..., _replace_at(args, Val(K), _with_flux(args[K], _BandFaces(w))), Val(K), split)
    _listed_paths(body, backend, lists.layer..., args, Val(K), split)
    return nothing
end
function _listed_paths(body::F, backend, idx, n::Int, args::Tuple, ::Val{K}, split::Bool) where {F, K}
    if split
        foreach_listed(body, backend, idx, n, _replace_at(args, Val(K), _CommonPath(args[K])))
        foreach_listed(body, backend, idx, n, _replace_at(args, Val(K), _RarePath(args[K])))
    else
        foreach_listed(body, backend, idx, n, args)
    end
    return nothing
end

# Before the flux pass of a stage state `Y` (block-major, `nb` blocks of `N`): the half fluxes of the layer particles,
# and the residuals to accumulate anew (all of them, or those of the particles whose fluxes are recomputed)
function _wall_before_flux!(w::WallFaces, eq, pg::ParticleGrid, Y, nb::Int, slots::Int, dirty, full::Bool)
    N = pg.meta.N
    ensure_capacity!(w.slot, slots * N)
    foreach_particle(_wall_half_body!, get_backend(), N, (w, pg, eq, Y, N, nb, dirty, full))
    return nothing
end
@inline function _wall_half_body!(p, w, pg, eq, Y, N, nb, dirty, full)
    @inbounds begin
        r = w.role[p]
        r == 0x00 && return nothing
        (full || dirty[p]) && (w.resid[p] = zero(eltype(w.resid)))
        if r == 0x02
            half = wall_half_fluxes(eq, Y, N, nb, p)
            w.half[p] = half
            _wall_local_block!(w, pg, eq, Y, N, nb, p, half)
        end
    end
    return nothing
end
@inline _wall_local_block!(w::WallFaces{F, EMIT, false}, pg, eq, Y, N, nb, p, half) where {F, EMIT} = nothing
@inline function _wall_local_block!(w::WallFaces{F, EMIT, true}, pg, eq, Y, N, nb, p, half) where {F, EMIT}
    tag, x = _local_wall_point(w, pg, p)
    @inbounds w.loc[p] = tag == 0 ? wall_local_zero(eq) : wall_local_face(w.faces[tag], eq, Y, N, nb, p, half, _wall_velocity(w, tag, x))
    return nothing
end
# After the flux launch of the blocks `b0 … b0 + nslots − 1` (global block `b + off`): their residuals into the
# particle's, per species
@inline function _wall_gather_body!(p, resid::AbstractVector{SVector{L, T}}, slot, role, eq, N, b0, nslots, off, dirty, full, tgt, first) where {L, T}
    @inbounds begin
        (role[p] != 0x00 && (full || dirty[p])) || return nothing
        r = resid[p]
        for c in 1:nslots
            b  = b0 + c - 1 + off
            sp = wall_block_species(eq, b)
            x = slot[(c - 1) * N + p]
            r += SVector{L, T}(ntuple(s -> s == sp ? x : zero(T), Val(L)))
            (b == first && role[p] == 0x02) && (r -= tgt[p])        # (what the pairs with moving walls have to carry: once per particle)
        end
        resid[p] = r
    end
    return nothing
end
