export WallFaces, wall_faces, closes_wall_pairs, wall_face, wall_emission, wall_mass, wall_species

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
#    side is its own state U_i, the ghost's side the wall's emission E (`wall_emission`, from the physics package) with
#    the density λ that returns what the particle sends through this pair. For a numerical flux that is linear in the
#    states the mass flux of the pair is a + λ b with
#        a = mass[c ⋅ F*(U_i, 0)]   (what the particle sends),      b = mass[c ⋅ F*(0, E)]   (what the wall sends),
#    (the states sorted per axis as the pass sorts them), so λ = −a / b; a pair with a ≤ 0 or b ≥ 0 cannot be closed
#    (the weights of a one-sided stencil can point that way) and keeps U_i on both sides. Both numbers are sums over the
#    axes of the "half mass fluxes" mass[F*_d(U, 0)] and mass[F*_d(0, U)] of the two states, which the faces evaluate
#    with the run's own flux once per layer particle and pass (`_wall_halves`), so the pass of the wall pairs
#    (`_wall_pair_body!`) gets λ of a pair from 2 D numbers per conserved quantity and side. The ghost's state enters the
#    fluxes no more (it still enters the
#    gradients and the stencils of the limiter and of MOOD).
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
# A wall that moves sweeps the flux of its normal motion w_n = (w_g ⋅ ν_g) ν_g (g the pair's own ghost, ν_g its outward
# normal, w_g the velocity of the ghost's piece at the ghost): a and b are the half mass fluxes of the flux of
# `ALEFrame(eq, w_n)`, so that what the particle sends relative to the advancing wall returns, with the emission of the
# ghost's wall; in the frame of the cloud the pair carries (c ⋅ w_n) n* with the density n* of the gas at the wall, plus
# the difference of the flux's dissipation between the two frames. An open pair and the band's residual leave out w_n n
# (the band: w_n of the particle's nearest ghost), and the residuals are handed back with what the emission adds with
# the run's flux (exact, Σ μ e = Σ r, also with several walls of different emissions and motions). The tangential motion
# carries nothing (it is in the emission, the Maxwellian at the wall's velocity): a wall sliding along itself is the wall
# at rest. What the budget leaves out (open pairs, sorting ties, defects outside the band, the moment correction of a
# first-order scheme) is on the page "Wall Faces". (Up to 0.10.1 the frame was that of the whole velocity w: a gas under a
# sliding lid gained 5.6 %/time.)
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
condition of a run: one entry per boundary tag in the kernels), handed to [`wall_emission`](@ref). Implemented by the
physics package for the operators whose [`closes_wall_pairs`](@ref) can be `true`; the default forwards to the
[`parent_equation`](@ref) of a block equation.
"""
wall_face(op, eq) = _parent_wall_face(parent_equation(eq), op, eq)
_parent_wall_face(::Nothing, op, eq) = throw(ArgumentError("`wall_face` is not implemented for $(typeof(op)) on $(typeof(eq))"))
_parent_wall_face(parent, op, eq) = wall_face(op, parent)

"""
    wall_species(eq) -> Int

The number `L` of quantities a closed wall conserves one by one (the species of a mixture; `1` for a single gas). The
default forwards to the [`parent_equation`](@ref) of a block equation.
"""
wall_species(eq) = _parent_wall_species(parent_equation(eq), eq)
_parent_wall_species(::Nothing, eq) = throw(ArgumentError("`wall_species` is not implemented for $(typeof(eq))"))
_parent_wall_species(parent, eq) = wall_species(parent)

"""
    wall_mass(eq, U::State) -> SVector{L}

The conserved quantities of a state (the number densities of the species), linear in `U`; also applied to the
components of a flux. In the block pipeline `wall_mass(BlockOf(eq, b), U)` is the scalar of the block's species
([`wall_block_species`](@ref HyperCloudCore.wall_block_species)).
"""
function wall_mass end

"The conserved quantity (species) the block `b` of a block equation belongs to, see [`wall_mass`](@ref)."
wall_block_species(eq, b::Int) = 1

"""
    wall_emission(face, eq, loc) -> State

What the wall emits, up to its density: the closure scales it per conserved quantity by the density `λ` that returns
what the particle sends through a pair (any normalisation; unit density by convention). `loc` is `nothing` for a wall
at rest whose face does not depend on the gas, otherwise the local face of the particle
([`wall_local_face`](@ref HyperCloudCore.wall_local_face)). A zero state where the wall cannot emit: its pairs are then
not closed. Called in kernels (once per pair with a ghost of the wall in the passes of the wall pairs and of the
emission, and for the half fluxes once per particle and pass), so it must not allocate.

In the block pipeline `wall_emission(face, BlockOf(eq, b), loc)` gives the block `b` of the emission.
"""
function wall_emission end

"""
    wall_scale(eq, U::State, s::SVector{L}) -> State

`U` with the components of the conserved quantity `l` scaled by `s[l]` (for a mixture: the block of every species by
its own factor). The default for one quantity is `s[1] * U`; a standard-form equation with `L > 1` implements it. In
the block pipeline the faces scale a block by the factor of its species themselves.
"""
wall_scale(eq, U::State, s::SVector{1}) = (@inbounds s[1]) * U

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
    wall_local_face(face, eq, U_i::State, w::Space) -> Q

For a wall that moves or whose face depends on the gas ([`wall_face_local`](@ref HyperCloudCore.wall_face_local)): what
[`wall_emission`](@ref) needs of the wall next to particle `i` besides the `face` of its tag (a bits value of one type
for every particle; for a kinetic wall its Maxwellian at the velocity `w` of the wall's piece next to the particle, and
at the temperature of the gas `U_i` where the wall takes it). Evaluated once per layer particle and pass, at the point
between the particle and its nearest ghost of such a wall, and in the same pass again
for a pair whose ghost has another wall, another velocity or another normal motion (a corner, a rotating piece), at the
point between the particle and that ghost. The pairs of the particle with the ghosts of a moving wall are closed in the
frame of the normal motion of each pair's ghost (`ALEFrame(eq, (w ⋅ ν) ν)`, see the page "Wall Faces"). The faces also
call it once on a zero state for the type `Q`: it must not throw there (a wall that cannot emit then is fine).

In the block pipeline `wall_local_face(face, eq, Y, N, nb, p, w)` reduces over the blocks of particle `p` of the
block-major state array `Y`.
"""
function wall_local_face end

# Host-side state of the wall faces (not part of the kernel form)
mutable struct _WallFacesHost
    moving::Vector{Tuple{Int, Int}}   # (tag, piece) of the closing tags of moving pieces: their motion is refreshed before every pass
    version::Int                 # the geometry version the roles belong to
    applied::Vector{Any}         # per stage: the factor μ that the stage's right-hand side holds (same storage as `mu`)
    keys::Vector{UInt}           # the right-hand-side arrays they belong to
    passes::Int                  # closures made (a diagnostic)
    layer::Any                   # the list of the layer particles (a `Growable` on the faces' storage)
    nlayer::Int
    split::Any                   # the particles away from the walls and those of the band (`_wall_split_lists!`)
    blocks::Bool                 # built for the block pipeline
end

"""
    WallFaces(flux, …) <: NumericalFluxFunction

The numerical flux `flux` with the pairs of the walls that close their pairs treated as wall faces, and the closure for
the pair defects next to them (see the page "Wall Faces"); built by [`wall_faces`](@ref). The closure needs a flux that
is linear in the states (the upwind transport of a discrete-velocity model; checked on the walls' emissions when the
faces are built). The factor `μ` of the closure is kept in `[-1, cap]` (a wall emits no less than nothing; `μ` is 0.05
on average and about 1 at most on the orifice of the mixture study); what the bounds cut is not handed back.

The interior cloud is static (a grid mover is refused); the walls may move (`Moving` pieces, free bodies): the pairs of
a moving wall carry the flux its normal motion sweeps (none of its tangential motion), and its faces follow its motion
(`LOC`: the grid has such a wall, or one whose face depends on the gas).
"""
struct WallFaces{F <: NumericalFluxFunction, EMIT, LOC, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P}, VE <: AbstractVector,
                 VM <: AbstractVector, VW <: AbstractVector{Int32}, VU <: AbstractVector{UInt8}, VD <: AbstractVector, VH <: AbstractVector,
                 VQ <: AbstractVector, VL <: AbstractVector, VS <: AbstractVector{T}, VR <: AbstractVector{SVector{L, T}}, VT <: AbstractVector, H} <: NumericalFluxFunction
    inner::F
    closing::VB          # per boundary tag
    loctag::VB           # per boundary tag: a face completed per particle (a moving piece, a face that depends on the gas)
    faces::VP            # per boundary tag
    ehalf::VE            # per boundary tag: the half mass fluxes of the tag's emission (a tag without local faces)
    motion::VM           # per boundary tag: the rigid motion of the tag's piece at the time of the pass, (v, Ω, c) (zero: at rest)
    wghost::VW           # per band particle: the nearest ghost of a wall with local faces (0: none), whose normal motion its residual leaves out
    role::VU             # per particle: 0, 1 (band), 2 (layer)
    rev::VD              # per neighbour slot of a band particle: σ and the partner's face vector 2 V_j c_ji (σ = 0: the slot does not count)
    half::VH             # per layer particle: the half mass fluxes of its state (`_wall_halves`, before the flux pass)
    lhalf::VQ            # per layer particle next to a wall with local faces: the half mass fluxes of its state and its emission in the frame of the normal motion of its nearest ghost of such a wall, and of its emission (the pairs of the other ghosts take theirs, `_pair_closure`)
    loc::VL              # per layer particle next to a wall with local faces: its local face
    ghalf::VQ            # per neighbour slot (only with moving walls): `lhalf` of a pair with another frame than the stored one (`_wall_slot_halves!`)
    gloc::VL             # per neighbour slot (only with moving walls): the local face of such a pair
    slot::VS             # block pipeline: the residual of the block of a launch slot (per slot and particle)
    resid::VR            # r_q
    out::VR              # Σ_g a_pg
    zz::VR               # Z_q (layer) or the handing-over sum (band outside the layer)
    r2::VR               # r̃_q
    mu::VR               # the factor the emission pass applies now
    mtab::VT             # block pipeline, per block of the equation: (m_b, s_b), wall_mass(BlockOf(eq, b), U) = m_b ⋅ U of the species s_b
    cap::T
    first::Int           # block pipeline: the block whose flux pass stores `out` (the first block of the state's range)
    host::H
end
# (generated: inferred for concrete arguments only. Inferred for abstract ones, as a caller with a scheme of an abstract
# type does when it adapts or rewraps the flux, the 20 type parameters cost ~150 s of compilation)
@inline @generated function WallFaces{F, EMIT, LOC}(inner::F, closing, loctag, faces, ehalf, motion, wghost, role, rev, half, lhalf, loc, ghalf, gloc,
                                                    slot, resid, out, zz, r2, mu, mtab, cap::T, first::Int, host::H) where {F, EMIT, LOC, T, H}
    return :(WallFaces{F, EMIT, LOC, $(eltype(faces)), $(length(eltype(resid))), T, $closing, $faces, $ehalf, $motion, $wghost, $role, $rev,
                       $half, $lhalf, $loc, $slot, $resid, $mtab, H}(inner, closing, loctag, faces, ehalf, motion, wghost, role, rev, half, lhalf,
                                                                     loc, ghalf, gloc, slot, resid, out, zz, r2, mu, mtab, cap, first, host))
end

# The same faces with another slot array and host part (`EMIT` is `false`: the emission mode of the flux pass is gone, the
# emission has a pass of its own, `_wall_emit_body!`)
@inline _wall_with(w::WallFaces{F, E0, LOC}, ::Val{EMIT}, slot, host) where {F, E0, LOC, EMIT} =
    WallFaces{F, EMIT, LOC}(w.inner, w.closing, w.loctag, w.faces, w.ehalf, w.motion, w.wghost, w.role, w.rev, w.half, w.lhalf, w.loc, w.ghalf, w.gloc, slot,
                            w.resid, w.out, w.zz, w.r2, w.mu, w.mtab, w.cap, w.first, host)

Adapt.adapt_structure(to, w::WallFaces{F, EMIT, LOC}) where {F, EMIT, LOC} =
    WallFaces{F, EMIT, LOC}(w.inner, adapt(to, w.closing), adapt(to, w.loctag), adapt(to, w.faces), adapt(to, w.ehalf), adapt(to, w.motion),
                            adapt(to, w.wghost), adapt(to, w.role), adapt(to, w.rev), adapt(to, w.half), adapt(to, w.lhalf), adapt(to, w.loc),
                            adapt(to, w.ghalf), adapt(to, w.gloc),
                            adapt(to, w.slot), adapt(to, w.resid), adapt(to, w.out), adapt(to, w.zz), adapt(to, w.r2), adapt(to, w.mu),
                            adapt(to, w.mtab), w.cap, w.first, nothing)
# (the faces of a launch slot of the block pipeline: the slot's residual array, see `_slot_view` of the scheme)
@inline _slot_view(w::WallFaces{F, EMIT}, off::Int, len::Int) where {F, EMIT} =
    _wall_with(w, Val(EMIT), (@inbounds view(w.slot, (off + 1):(off + len))), w.host)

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
    wall_faces(flux, eq, pg; storage = Array, cap = 4, first_block = 1, blocks = num_blocks(eq) > 1) -> NumericalFluxFunction

`flux` with the wall faces of the conditions of `pg` that close their pairs ([`WallFaces`](@ref)), or `flux` itself
when none does. `eq` is the equation of the run (the block equation in the block pipeline), `storage` the array type
of the per-particle arrays, `cap` the upper bound of the factor of the closure, `first_block` the first block of
the state's range in the block pipeline, `blocks` whether the faces run in the block pipeline (the physics package's
functions are then called in their block forms).

Throws an `ArgumentError` when the closure cannot work: a moving grid, faces of different types, or a flux that is not
linear in the states on the emission of a wall (`F*(E, E) = F*(E, 0) + F*(0, E)` and `F*(2E, 0) = 2 F*(E, 0)`).
"""
function wall_faces(flux::NumericalFluxFunction, eq, pg::ParticleGrid{D, M, T}; storage::Type{AT} = Array, cap::Real = 4,
                    first_block::Int = 1, blocks::Bool = num_blocks(eq) > 1) where {D, M, T, AT <: AbstractArray}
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
    L = wall_species(eq)::Int
    H = 2D * L
    nt = last(tags)
    closing = zeros(Bool, nt); loctag = zeros(Bool, nt); facev = fill(first(faces), nt); ehalf = zeros(SVector{H, T}, nt)
    moving = Tuple{Int, Int}[]
    for (tag, f, op, k) in zip(tags, faces, ops, pieces)
        tag >= 1 || throw(ArgumentError("wall_faces: boundary tags are positive, got $tag"))
        closing[tag] = true; facev[tag] = f
        loctag[tag] = k != 0 || wall_face_local(op)
        k != 0 && push!(moving, (tag, k))
        loctag[tag] || (ehalf[tag] = _emission_halves(flux, f, eq, nothing, blocks, Val(D), Val(L), T))
    end
    motion = zeros(SVector{2D + D * D, T}, nt)
    R = SVector{L, T}
    LOC = any(loctag)
    if LOC
        f0 = facev[findfirst(loctag)]
        q0 = blocks ? wall_local_face(f0, eq, zeros(State{M, T}, num_blocks(eq)), 1, num_blocks(eq), 1, zero(Space{D, T})) :
                      wall_local_face(f0, eq, zero(State{M, T}), zero(Space{D, T}))
        isbitstype(typeof(q0)) || throw(ArgumentError("wall_faces: the local face (`wall_local_face`) must be a bits value, got $(typeof(q0))"))
        _emission_halves(flux, f0, eq, q0, blocks, Val(D), Val(L), T)          # (the check of the flux on the emission it gives)
        loc = Growable{typeof(q0)}(AT); lhalf = Growable{SVector{3H, T}}(AT)
        gloc = Growable{typeof(q0)}(AT); ghalf = Growable{SVector{3H, T}}(AT)
    else
        loc = Growable{Bool}(AT); lhalf = Growable{Bool}(AT); gloc = Growable{Bool}(AT); ghalf = Growable{Bool}(AT)
    end
    mtab = blocks ? _mass_table(eq, facev[first(tags)], Val(M), T) : Tuple{State{M, T}, Int}[]
    return WallFaces{typeof(flux), false, LOC}(flux, adapt(AT, closing), adapt(AT, loctag), adapt(AT, facev), adapt(AT, ehalf), adapt(AT, motion),
                                               Growable{Int32}(AT), Growable{UInt8}(AT), Growable{SVector{D + 1, T}}(AT), Growable{SVector{H, T}}(AT),
                                               lhalf, loc, ghalf, gloc, Growable{T}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT),
                                               Growable{R}(AT), adapt(AT, mtab), T(cap), first_block,
                                               _WallFacesHost(moving, -1, Any[], UInt[], 0, nothing, 0, nothing, blocks))
end
# The block pipeline's table of the conserved quantity of every block: `wall_mass(BlockOf(eq, b), U)` is linear in `U`, so it
# is `m_b ⋅ U`, and the species `wall_block_species(eq, b)`. The kernels read them from the table instead of evaluating the
# physics package's functions: those take the block's velocity weights and species from the equation at a run-time index,
# and a device kernel copies its whole argument tuple to local memory for an index into it (3.6 kB per work-item of the
# flux pass next to the walls of the He–Ar lid cavity). Checked on the emission of a wall.
function _mass_table(eq, face, ::Val{M}, ::Type{T}) where {M, T}
    tab = map(1:num_blocks(eq)) do b
        e = BlockOf(eq, b)
        m = State{M, T}(ntuple(j -> T(wall_mass(e, State{M, T}(ntuple(k -> k == j ? one(T) : zero(T), Val(M))))), Val(M)))
        E = wall_emission(face, e, nothing)
        (!all(isfinite, E) || abs(_tab_mass(m, E) - wall_mass(e, E)) <= sqrt(eps(T)) * max(sum(abs, E) * maximum(abs, m), floatmin(T))) ||
            throw(ArgumentError("wall_faces: `wall_mass` of block $b is not linear in the state (checked on the emission of a wall)"))
        (m, Int(wall_block_species(eq, b)))
    end
    return tab
end
@inline function _tab_mass(m::State{M, T}, U::State{M, T}) where {M, T}
    n = zero(T)
    @inbounds for j in 1:M
        n += m[j] * U[j]
    end
    return n
end
# The conserved quantities of a block from the table (the `meq` of `_halves`)
struct _TabMass{S}
    m::S
    sp::Int
end
@inline function _mass_vec(t::_TabMass, U, ::Val{L}) where {L}
    n = _tab_mass(t.m, U)
    return SVector{L, typeof(n)}(ntuple(@inline(l -> l == t.sp ? n : zero(n)), Val(L)))
end

# The half mass fluxes of the emission of a face (summed over the blocks in the block pipeline), after the check that the
# flux is linear on it
function _emission_halves(inner, face, eq, loc, blocks::Bool, ::Val{D}, ::Val{L}, ::Type{T}) where {D, L, T}
    h = zero(SVector{2D * L, T})
    for b in 1:(blocks ? num_blocks(eq) : 1)
        e = blocks ? BlockOf(eq, b) : eq
        E = wall_emission(face, e, loc)
        _check_linear_flux(inner, e, E)
        h += _halves(inner, e, e, E, Val(L))
    end
    return h
end
function _check_linear_flux(inner, eq::HyperbolicPDE{D, M, T}, E::State{M, T}) where {D, M, T}
    (all(isfinite, E) && !iszero(E)) || return nothing
    fl(a, b) = inner(Flux{D, M, T}(ntuple(_ -> a, Val(D))), Flux{D, M, T}(ntuple(_ -> b, Val(D))), flux(eq, a), flux(eq, b), eq)
    z = zero(E)
    p, m = fl(E, z), fl(z, E)
    scale = maximum(d -> maximum(abs, p[d]) + maximum(abs, m[d]), 1:D)
    tol = sqrt(eps(T)) * max(scale, floatmin(T))
    sum_ok   = all(d -> all(isfinite, p[d]) && all(isfinite, m[d]) && maximum(abs, fl(E, E)[d] - p[d] - m[d]) <= tol, 1:D)
    scale_ok = all(d -> maximum(abs, fl(T(2) * E, z)[d] - T(2) * p[d]) <= tol, 1:D)
    (sum_ok && scale_ok) ||
        throw(ArgumentError("wall faces need a numerical flux that is linear in the states (F*(U, V) = F*(U, 0) + F*(0, V), as the upwind flux " *
                            "of a discrete-velocity transport): $(nameof(typeof(inner))) on $(nameof(typeof(eq))) is not, on the emission of a wall"))
    return nothing
end

# The velocity of the piece of `tag` at `x` (zero for a wall at rest)
@inline function _wall_velocity(w::WallFaces, tag::Int, x::Space{D, T}) where {D, T}
    m = @inbounds w.motion[tag]
    v = Space{D, T}(ntuple(@inline(d -> m[d]), Val(D)))
    c = Space{D, T}(ntuple(@inline(d -> m[D + D * D + d]), Val(D)))
    r = x - c
    return v + Space{D, T}(ntuple(@inline(a -> sum(ntuple(@inline(b -> m[D + (b - 1) * D + a] * r[b]), Val(D)))), Val(D)))      # v + Ω (x − c)
end
# The moving piece a tag belongs to (0: none)
_piece_of_tag(geom, tag::Int) = (hasproperty(geom, :piece_of_tag) && tag + 1 <= length(geom.piece_of_tag)) ? Int(geom.piece_of_tag[tag + 1]) : 0

# -------------------------------------------------------------------------
# The half mass fluxes (before the flux pass)
# -------------------------------------------------------------------------
# What a state sends along each axis with the numerical flux `inner` of `feq` (the equation, or its frame): per conserved
# quantity of `meq` (2 D numbers each, species after species) mass[F*_d(U, 0)] (U the left state: what it sends along
# +d) and mass[F*_d(0, U)] (what it sends along −d, negative)
@inline function _halves(inner, feq::HyperbolicPDE{D, M, T}, meq, U::State{M, T}, ::Val{L}) where {D, M, T, L}
    z  = zero(U)
    fU = Flux{D, M, T}(ntuple(@inline(_ -> U), Val(D)))
    fZ = Flux{D, M, T}(ntuple(@inline(_ -> z), Val(D)))
    FU = flux(feq, U)
    FZ = flux(feq, z)
    Fp = inner(fU, fZ, FU, FZ, feq)
    Fm = inner(fZ, fU, FZ, FU, feq)
    # (`@inline` closures: one the device compiler does not inline is a call that takes the equation, and with it the
    # kernel's arguments, by reference, which a kernel then copies to local memory)
    mp = ntuple(@inline(d -> _mass_vec(meq, (@inbounds Fp[d]), Val(L))), Val(D))
    mm = ntuple(@inline(d -> _mass_vec(meq, (@inbounds Fm[d]), Val(L))), Val(D))
    return SVector{2D * L, T}(ntuple(@inline(j -> _half_entry(mp, mm, j, Val(D))), Val(2D * L)))
end
@inline function _half_entry(mp, mm, j::Int, ::Val{D}) where {D}
    s = (j - 1) ÷ (2D) + 1
    r = (j - 1) % (2D)
    return @inbounds iseven(r) ? mp[r ÷ 2 + 1][s] : mm[r ÷ 2 + 1][s]
end
# The conserved quantities of a state as an `SVector{L}` (a block: its species' entry, see `BlockStepper.jl`)
@inline _mass_vec(eq, U, ::Val{L}) where {L} = wall_mass(eq, U)::SVector{L}

# The standard pipeline: the half fluxes (and the local faces) of the layer particles of the stage state `U`
function _wall_prepare_layer!(w::WallFaces, eq, pg, U)
    w.host.blocks && throw(ArgumentError("wall faces built for the block pipeline (`blocks = true`) in a standard stepper"))
    layer = _wall_layer_list!(w, pg)
    foreach_listed(_wall_pre_body!, get_backend(), layer..., (w, pg, eq, U))
    _wall_slot_halves!(w, pg, eq, U, get_backend(), layer)
    return nothing
end
@inline function _wall_pre_body!(p, w::WallFaces{F, EMIT, LOC, P, L}, pg, eq, U) where {F, EMIT, LOC, P, L}
    @inbounds Ui = U[p]
    @inbounds w.half[p] = _halves(w.inner, eq, eq, Ui, Val(L))
    _wall_local_std!(w, pg, eq, Ui, p)
    return nothing
end
@inline _wall_local_std!(w::WallFaces{F, EMIT, false}, pg, eq, Ui, p) where {F, EMIT} = nothing
@inline function _wall_local_std!(w::WallFaces{F, EMIT, true, P, L}, pg, eq, Ui, p) where {F, EMIT, P, L}
    tag, x, g = _local_wall_point(w, pg, p)
    tag == 0 && return nothing
    loc, h = _ghost_halves(w, pg, eq, Ui, p, g, tag)
    @inbounds w.loc[p] = loc
    @inbounds w.lhalf[p] = h
    return nothing
end
# With moving walls: the half fluxes and the local face of every pair of a layer particle whose ghost has another frame
# than the stored one (`_same_frame`), per neighbour slot, once per pass (the passes of the wall pairs and of the emission
# read them, `_pair_closure`; the block pipeline's work-items of every block would otherwise take them anew, each summing
# over all blocks). A launch of its own over the (layer particle, slot) pairs after the pass of the layer particles: a
# rotating or curved wall gives every pair its own frame, and in one work-item per particle the pairs ran one after the
# other (on a V100 the pass of the L body of the lid cavity, 400 velocities, took ten times as long as with one pair per
# particle). `ctx` the stage state: the states of the standard form, or `(Y, table, N, nb)` of the block pipeline
# (`_ghost_halves`); `max_nb` bounds the slots of a particle (a particle with more takes the rest in its last work-item).
function _wall_slot_halves!(w::WallFaces, pg, eq, ctx, backend, layer)
    _wall_has_slot_halves(w) || return nothing                 # (no moving wall: every pair has the stored frame)
    idx, n = layer
    nc = max(pg.meta.max_nb, 1)
    foreach_pairs(_wall_slot_body!, backend, n, nc, (idx, w, pg, eq, ctx, nc))
    return nothing
end
@inline function _wall_slot_body!(q, c, idx, w, pg, eq, ctx, nc)
    @inbounds begin
        p = idx[q]
        w.wghost[p] == 0 && return nothing                     # (no wall with local faces in the stencil)
        r = pg.neighbor.ranges[p]
        c <= length(r) || return nothing
        # (the last work-item takes the slots beyond `max_nb` as well, which a searched grid does not have; one call site,
        # so that the device compiler inlines the half fluxes once)
        for m in c:(c == nc ? length(r) : c)
            _wall_slot_halves_at!(w, pg, eq, ctx, p, r[m])
        end
    end
    return nothing
end
@inline function _wall_slot_halves_at!(w::WallFaces, pg, eq, ctx, p::Int, k::Int)
    @inbounds begin
        j   = pg.neighbor.indices[k]
        tag = _closing_tag(w, pg, j)
        (tag != 0 && w.loctag[tag] && !_same_frame(w, pg, p, j, tag)) || return nothing
        loc, h = _ghost_halves(w, pg, eq, _slot_ctx(ctx, p), p, j, tag)
        w.gloc[k] = loc
        w.ghalf[k] = h
    end
    return nothing
end
@inline _slot_ctx(U::AbstractVector, p::Int) = @inbounds U[p]
@inline _slot_ctx(ctx::Tuple, p::Int) = ctx
# (host side: the faces have a moving wall, so a pair can have another frame than its particle's nearest ghost)
_wall_has_slot_halves(w::WallFaces{F, EMIT, LOC}) where {F, EMIT, LOC} = LOC && !isempty(w.host.moving)
# The local face of the pair of layer particle `p` with the ghost `j` of `tag` (a wall with local faces), with the wall's
# velocity at the pair's midpoint, and the half mass fluxes the pair is closed with (3H numbers): the particle's and the
# emission's in the frame of the normal motion of the ghost's wall at the ghost (`_normal_motion`), and the emission's
# with the run's flux. The standard form takes the particle's state `Ui`, the block form `(Y, table, N, nb)` (the stage
# state, block-major, the stepper's table of transport speeds, the particles and the blocks) and the block equation,
# and sums over the particle's blocks. Called by the pass of the half fluxes only (`_wall_local_std!`,
# `_wall_local_block_body!`, `_wall_slot_halves!`).
@inline function _ghost_halves(w::WallFaces{F, EMIT, true, P, L}, pg::ParticleGrid{D, M, T}, eq, Ui::State, p::Int, j::Int,
                               tag::Int) where {F, EMIT, P, L, D, M, T}
    x    = T(0.5) * ((@inbounds pg.core.positions[j]) + (@inbounds pg.core.positions[p]))
    face = @inbounds w.faces[tag]
    loc  = wall_local_face(face, eq, Ui, _wall_velocity(w, tag, x))
    fr   = ALEFrame(eq, _normal_motion(w, pg, j, tag))
    E    = wall_emission(face, eq, loc)
    return loc, vcat(_halves(w.inner, fr, eq, Ui, Val(L)), _halves(w.inner, fr, eq, E, Val(L)), _halves(w.inner, eq, eq, E, Val(L)))
end
@inline function _ghost_halves(w::WallFaces{F, EMIT, true, P, L}, pg::ParticleGrid{D, M, T}, eq, ctx::Tuple, p::Int, j::Int,
                               tag::Int) where {F, EMIT, P, L, D, M, T}
    Y, table, N, nb = ctx
    x    = T(0.5) * ((@inbounds pg.core.positions[j]) + (@inbounds pg.core.positions[p]))
    wn   = _normal_motion(w, pg, j, tag)
    face = @inbounds w.faces[tag]
    loc  = wall_local_face(face, eq, Y, N, nb, p, _wall_velocity(w, tag, x))
    hp = zero(eltype(w.half)); he = hp; hl = hp
    @inbounds for b in 1:nb
        g  = b + w.first - 1
        e  = _blockof(eq, table, g)
        fr = ALEFrame(e, wn)
        me = _TabMass(w.mtab[g]...)
        E  = wall_emission(face, e, loc)
        hp += _halves(w.inner, fr, me, Y[(b - 1) * N + p], Val(L))
        he += _halves(w.inner, fr, me, E, Val(L))
        hl += _halves(w.inner, e, me, E, Val(L))
    end
    return loc, vcat(hp, he, hl)
end

# -------------------------------------------------------------------------
# The pairs with the ghosts of a closing wall
# -------------------------------------------------------------------------
# The normal motion its interior pairs leave out of a band particle's residual (`_relative_mass`): that of its nearest ghost
# of a wall with local faces (`_normal_motion`), zero where there is none (the plain flux, `false`). (Its wall pairs are
# closed in the frame of their own ghosts, `_pair_closure`; the residual of a band particle is one sum, handed back
# through the emission of all walls next to it, so near a corner of two walls with different normal motions the swept
# share of the band's defects is taken with the nearest wall's.)
@inline _wall_frame(w::WallFaces{F, EMIT, false}, pg, i) where {F, EMIT} = false
@inline function _wall_frame(w::WallFaces{F, EMIT, true}, pg::ParticleGrid{D, M, T}, i) where {F, EMIT, D, M, T}
    g = Int(@inbounds w.wghost[i])
    g == 0 && return zero(Space{D, T})
    return _normal_motion(w, pg, g, Int(@inbounds pg.core.tags[g]))
end
# The normal part (w ⋅ ν) ν of the velocity of the wall of the ghost `g` of `tag` (ν its outward unit normal, the wall's
# velocity taken at the ghost: for a rigid motion w ⋅ ν there is that of the ghost's wall point, which a spinning disc
# gives as zero)
# (zero for a wall at rest without reading the normal: a grid without a shape has none, `NaN`)
@inline function _normal_motion(w::WallFaces, pg::ParticleGrid{D, M, T}, g::Int, tag::Int) where {D, M, T}
    v = _wall_velocity(w, tag, (@inbounds pg.core.positions[g]))
    iszero(v) && return zero(Space{D, T})
    ν = @inbounds pg.core.normals[g]
    return dot(v, ν) * ν
end
# The nearest ghost of a wall with local faces in the stencil of particle `i`: its tag, the midpoint of the pair and its
# index (0: none)
@inline function _local_wall_point(w::WallFaces, pg::ParticleGrid{D, M, T}, i::Int) where {D, M, T}
    pos, idx = pg.core.positions, pg.neighbor.indices
    best = T(Inf); tag = 0; x = zero(Space{D, T}); g = 0
    @inbounds xi = pos[i]
    @inbounds for k in pg.neighbor.ranges[i]
        j  = idx[k]
        tg = _closing_tag(w, pg, j)
        (tg != 0 && w.loctag[tg]) || continue
        d2 = sum(abs2, pos[j] - xi)
        if d2 < best
            best = d2; tag = tg; x = T(0.5) * (pos[j] + xi); g = j
        end
    end
    return tag, x, g
end

# The closure of the pair of layer particle `i` with the ghost `j` of the closing `tag` (slot weight `c`, sorting direction
# `dir`: the particle is the left state of the axes with dir_d > 0; `k` the pair's neighbour slot): per conserved quantity the density λ = −a / b of the emission (zero where the pair cannot be closed),
# whether it is open (1), what the wall returns through it (zero where open), and the local face of the pair's emission
# (`_wall_emitted`). At a wall with local faces a and b are the half fluxes in the frame of the normal motion
# (w ⋅ ν) ν of the pair's own ghost (`_normal_motion`): what the particle sends relative to the advancing or receding wall
# returns, so that the pair carries the flux the normal motion sweeps, with the density of the gas at the wall; the
# tangential motion carries nothing (it is in the emission, the Maxwellian at the wall's velocity). The emission is that
# of the ghost's wall. The layer particle's stored half fluxes and local face (`lhalf`, `loc`: those of its nearest ghost
# of such a wall) serve every pair whose ghost has the same wall, velocity and normal motion (a flat face that
# translates, a wall at rest); the others (a corner of two walls, two faces of a body, a rotating or curved moving wall)
# read theirs from the pair's slot (`ghalf`, `gloc`), which the pass of the half fluxes filled (`_wall_slot_halves!`).
@inline _pair_closure(w::WallFaces{F, EMIT, false, P, L}, pg, i, j, k, tag, c, dir) where {F, EMIT, P, L} =
    (_face_closure((@inbounds w.half[i]), (@inbounds w.ehalf[tag]), (@inbounds w.ehalf[tag]), c, dir, Val(L))..., nothing)
@inline function _pair_closure(w::WallFaces{F, EMIT, true, P, L, T}, pg, i, j, k, tag, c, dir) where {F, EMIT, P, L, T}
    loc0 = @inbounds w.loc[i]
    (@inbounds w.loctag[tag]) ||
        return (_face_closure((@inbounds w.half[i]), (@inbounds w.ehalf[tag]), (@inbounds w.ehalf[tag]), c, dir, Val(L))..., loc0)
    h, loc = _same_frame(w, pg, i, j, tag) ? ((@inbounds w.lhalf[i]), loc0) : ((@inbounds w.ghalf[k]), (@inbounds w.gloc[k]))
    H = length(eltype(w.half))
    hp = SVector{H, T}(ntuple(@inline(k -> (@inbounds h[k])), Val(H)))
    he = SVector{H, T}(ntuple(@inline(k -> (@inbounds h[H + k])), Val(H)))
    hl = SVector{H, T}(ntuple(@inline(k -> (@inbounds h[2H + k])), Val(H)))
    return (_face_closure(hp, he, hl, c, dir, Val(L))..., loc)
end
# Whether the pair of layer particle `i` with the ghost `j` of `tag` is closed with the particle's stored half fluxes and
# local face, those of its nearest ghost `g` of a wall with local faces: the same ghost, or one of the same wall with the
# same velocity at the pair's midpoint and the same normal motion (then `_ghost_halves` gives the stored numbers bit for bit)
@inline function _same_frame(w::WallFaces, pg::ParticleGrid{D, M, T}, i::Int, j::Int, tag::Int) where {D, M, T}
    g = Int(@inbounds w.wghost[i])
    j == g && return true
    (g != 0 && Int(@inbounds pg.core.tags[g]) == tag) || return false
    pos = pg.core.positions
    @inbounds xi = pos[i]
    @inbounds same_v = _same_vec(_wall_velocity(w, tag, T(0.5) * (pos[j] + xi)), _wall_velocity(w, tag, T(0.5) * (pos[g] + xi)))
    return same_v && _same_vec(_normal_motion(w, pg, j, tag), _normal_motion(w, pg, g, tag))
end
# `a == b` of two short vectors, unrolled (`==` of static vectors leaves a loop with a run-time index, which a device kernel
# keeps in local memory)
@generated function _same_vec(a::Space{D, T}, b::Space{D, T}) where {D, T}
    ex = :(true)
    for d in 1:D
        ex = :($ex & ((@inbounds a[$d]) == (@inbounds b[$d])))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
# (`hp`, `he` the half fluxes the pair is closed with, `hl` those of the emission with the run's flux: the wall returns
# −λ b_l, what the emission pass adds per unit of the factor; `a` itself where the two agree, at a wall at rest)
@inline function _face_closure(hp, he, hl, c::Space{D, T}, dir::Space{D, T}, ::Val{L}) where {D, T, L}
    q = ntuple(@inline(s -> _face_closure_q(hp, he, hl, c, dir, s)), Val(L))
    return SVector{L, T}(map(@inline(x -> x[1]), q)), SVector{L, T}(map(@inline(x -> x[2]), q)), SVector{L, T}(map(@inline(x -> x[3]), q))
end
@inline function _face_closure_q(hp, he, hl, c::Space{D, T}, dir::Space{D, T}, s::Int) where {D, T}
    o = (s - 1) * 2D
    a = zero(T); b = zero(T); bl = zero(T)
    @inbounds for d in 1:D
        if dir[d] > zero(T)
            a += c[d] * hp[o + 2d - 1]; b += c[d] * he[o + 2d];     bl += c[d] * hl[o + 2d]
        else
            a += c[d] * hp[o + 2d];     b += c[d] * he[o + 2d - 1]; bl += c[d] * hl[o + 2d - 1]
        end
    end
    closed = a > zero(T) && b < zero(T)
    λ = closed ? -a / b : zero(T)
    return (λ, closed ? zero(T) : one(T), closed ? (bl == b ? a : -λ * bl) : zero(T))
end
# The same for one pair on the host, from the states (tests and checks of a physics package): the ghost side of the pair
# of a particle in the state `Ui` (standard form) with a ghost of the wall `face`, the densities and what the wall
# returns; `loc` the particle's local face, and for a moving wall its velocity `w` and its outward unit normal `ν` at the
# pair (default: `dir` normalised): closed in the frame of the normal motion (w ⋅ ν) ν
function _wall_pair_ghost(inner, eq, face, Ui::State, c, dir, loc = nothing, w = nothing, ν = nothing)
    L = wall_species(eq)
    E = wall_emission(face, eq, loc)
    nu = ν === nothing ? dir / norm(dir) : ν
    feq = w === nothing ? eq : ALEFrame(eq, dot(w, nu) * nu)
    λ, χ, a = _face_closure(_halves(inner, feq, eq, Ui, Val(L)), _halves(inner, feq, eq, E, Val(L)), _halves(inner, eq, eq, E, Val(L)), c, dir, Val(L))
    return (all(iszero, λ) ? Ui : wall_scale(eq, E, λ) + wall_scale(eq, Ui, χ)), λ, a
end
# The emission of the wall of `tag` into a pair of particle `i` (`loc` the pair's local face, from `_pair_closure`)
@inline _wall_emitted(w::WallFaces{F, EMIT, false}, eq, i, tag, loc) where {F, EMIT} = wall_emission((@inbounds w.faces[tag]), eq, nothing)
@inline _wall_emitted(w::WallFaces{F, EMIT, true}, eq, i, tag, loc) where {F, EMIT} =
    (@inbounds w.loctag[tag]) ? wall_emission((@inbounds w.faces[tag]), eq, loc) : wall_emission((@inbounds w.faces[tag]), eq, nothing)
# `U` scaled per conserved quantity (a block: by the factor of its species), and the factor of the quantities of a state
# (a block: of its species), see `BlockStepper.jl`
# (a block: by the factor of its species, from the table of the faces; see `BlockStepper.jl`), and the conserved quantities
# of a state (a block: from the table)
@inline _scale(w, eq, U, s) = wall_scale(eq, U, s)
@inline _mask(w, eq, χ) = χ
@inline _wmass(w, eq, x) = wall_mass(eq, x)

@inline function _closing_tag(w::WallFaces, pg, j::Int)
    @inbounds begin
        pg.core.is_boundary[j] || return 0
        tag = pg.core.tags[j]
        return (1 <= tag <= length(w.closing) && w.closing[tag]) ? tag : 0
    end
end

# The wall pairs of the layer, after the flux pass (which skipped them, `_BandFaces`), over the layer particles whose
# fluxes were computed (`muscl` the run's scheme, `path` a pass of a split, see `_with_slot_weights`): per pair with a
# ghost of a closing wall the particle's side is its own state U_i, the ghost's side the scaled emission λE + χU_i (a pair
# that cannot be closed keeps U_i on both sides: no exchange). The pass adds the pairs' flux differences
# c_pg ⋅ (F*(U_i, λE + χU_i) − F(U_i)) to the divergence, as the flux loop would have, and stores what the closure needs:
# what the particle sends through its closed pairs (`out`) and, added to the residual of its interior pairs, what the
# pairs that could not be closed carry relative to the wall. No reconstruction, no MOOD order and no scheme dispatch: the
# kernel of the flux pass carries no wall state.
@inline function _wall_pair_body!(p, eq, Y, K_E, w, muscl, pg, dirty, full, path, zero_state)
    @inbounds begin
        (full || dirty[p]) || return nothing
        nb = pg.neighbor.ranges[p]
        isempty(nb) && return nothing
        cached = _muscl_cached(muscl, p, nb, pg)
        _on_path(path, cached) || return nothing
        z = (zero_state, _wall_resid_zero(w, eq), zero(eltype(w.out)))
        acc, r, out = _with_slot_weights(_wall_pair_slots, path, cached, muscl, p, nb, pg, z, (w, muscl, eq, Y, p, nb, pg, z))
        K_E[p] -= (one(eltype(zero_state)) + one(eltype(zero_state))) * acc     # (2 Σ, as the scheme's divergence)
        _wall_pair_store!(w, eq, p, r, out)
    end
    return nothing
end
@inline function _wall_pair_slots(how, w::WallFaces, muscl, eq, Y, p::Int, nb, pg, z)
    MO = scheme_order(muscl)
    acc, r, out = z
    Ui   = @inbounds Y[p]
    T    = eltype(Ui)
    F_i  = flux(eq, Ui)
    V2   = T(2) * (@inbounds pg.core.volumes[p])
    dist = get_distances(pg)
    idx  = pg.neighbor.indices
    ord  = pg.core.particle_orders
    eff  = @inbounds ord[p]
    @inbounds for k in nb
        j   = idx[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        d_k   = dist[k]
        c     = _slot_weight(how, muscl, k, d_k, pg)
        below = MO == 1 || eff < MO || ord[j] < MO
        dir   = _dissipation_direction(w.inner, c, d_k, below)
        λ, χ, a, loc = _pair_closure(w, pg, p, j, k, tag, c, dir)
        g = all(iszero, λ) ? Ui : _scale(w, eq, _wall_emitted(w, eq, p, tag, loc), λ) + _scale(w, eq, Ui, χ)
        f_L, f_R, F_L, F_R = sort_flux(Ui, g, F_i, flux(eq, g), dir)
        F_num = w.inner(f_L, f_R, F_L, F_R, eq)
        acc += _contract(c, F_num - F_i)
        out += a
        if !iszero(χ)                                           # (a pair that is not closed, for some quantity)
            m  = _mask(w, eq, χ)
            wn = _ghost_frame(w, pg, j, tag)
            r = _axes_fold(@inline(d -> (V2 * c[d]) * (m .* _relative_mass(w, eq, wn, d, F_num[d], f_L, f_R))), r,
                           Val(length(c)))                      # S_ig ⋅ F*_ig less what the pair has to carry
        end
        if _moment_active(muscl)          # (the moment correction of a first-order scheme, as in `_flux_loop`)
            acc -= (T(0.5) * sum(max_eigenvalues(eq, f_L, f_R) .* muscl.mweights[k])) * (g - Ui)
        end
    end
    return acc, r, out
end
# `r + f(1) + … + f(D)`, unrolled (the axis a static index: a run-time index into the fluxes and states of a pair puts them in
# local memory on a device)
@generated function _axes_fold(f::F, r, ::Val{D}) where {F, D}
    ex = :r
    for d in 1:D
        ex = :($ex + f($d))
    end
    return Expr(:block, Expr(:meta, :inline), ex)
end
# (the residual and the outflow of a layer particle: the residual of its interior pairs is in `resid` already, from the flux
# pass; the block pipeline: the block's residual in the launch slot's array, the outflow stored by one block, see
# `BlockStepper.jl`)
@inline _wall_resid_zero(w::WallFaces, eq) = zero(eltype(w.resid))
@inline function _wall_pair_store!(w::WallFaces, eq, p, r, out)
    @inbounds w.resid[p] += r
    @inbounds w.out[p] = out
    return nothing
end

# The flux of a pair that enters the residual (an interior pair of a band particle, a wall pair that could not be closed):
# next to a moving wall less what the pair has to carry of the wall's normal motion, F* − (w ⋅ ν) ν n* with the mean
# density n* = ½ (n_L + n_R) of the two interface states (`wn` = (w ⋅ ν) ν, `_wall_frame`, `_ghost_frame`). The pair
# defects next to a wall carry a part of the boundary term: at a wall at rest that part meets a flux that vanishes at the
# wall, at a moving one it carries its share of the swept flux, which has to stay; of the tangential motion nothing
# (a gas sliding with the wall carries nothing through it). For an interior pair the two states are two reconstructions of
# the gas at the pair's midpoint, for an open wall pair both are U_i.
@inline _relative_mass(w::WallFaces{F, EMIT, false}, eq, wn, a, F_a, f_L, f_R) where {F, EMIT} = _wmass(w, eq, F_a)
@inline function _relative_mass(w::WallFaces{F, EMIT, true}, eq, wn::Space{D, T}, a, F_a, f_L, f_R) where {F, EMIT, D, T}
    return _wmass(w, eq, F_a) - (T(0.5) * wn[a]) * (_wmass(w, eq, f_L[a]) + _wmass(w, eq, f_R[a]))   # (the states are sorted per axis)
end
# The normal motion an open pair with the ghost `j` of `tag` has to carry: where the wall has local faces that of the
# ghost's wall at the ghost (the frame a closed pair of it is closed in, `_pair_closure`)
@inline _ghost_frame(w::WallFaces{F, EMIT, false}, pg, j, tag) where {F, EMIT} = false
@inline _ghost_frame(w::WallFaces{F, EMIT, true}, pg::ParticleGrid{D, M, T}, j, tag) where {F, EMIT, D, M, T} =
    (@inbounds w.loctag[tag]) ? _normal_motion(w, pg, j, tag) : zero(Space{D, T})

# -------------------------------------------------------------------------
# In the flux pass (`_flux_loop`)
# -------------------------------------------------------------------------
# The hooks of the flux loop: what a particle carries through its slot loop, the interface states of a pair, what it
# accumulates and stores, and whether it skips a slot. Nothing for an ordinary flux (and the plain flux the faces wrap).
@inline _wall_particle(::NumericalFluxFunction, eq, pg, U, i) = nothing
@inline _wall_states(::NumericalFluxFunction, eq, pg, U, i, j, wall_i, fij, fji, c, dir) = (fij, fji, nothing)
@inline _wall_zero(::NumericalFluxFunction, eq) = nothing
@inline _wall_accumulate(::NumericalFluxFunction, acc, eq, pg, i, j, k, wall_i, wall_k, c, dir, F_num, f_L, f_R) = acc
@inline _wall_skips(::NumericalFluxFunction, pg, j) = false
@inline _wall_store!(::NumericalFluxFunction, eq, i, acc) = nothing

# The faces as the flux pass of the particles next to the walls sees them (the band and the layer, `_wall_flux_pass!`):
# the wrapped flux for every interior pair, the slots of the ghosts of closing walls skipped (their pairs are the layer's
# wall pairs, `_wall_pair_body!`, after the pass), and the residual of the interior pairs as the only accumulator. A
# work-item carries the tag of the moving wall next to its particle and one residual.
struct _BandFaces{W <: WallFaces} <: NumericalFluxFunction
    w::W
end
Adapt.adapt_structure(to, b::_BandFaces) = _BandFaces(adapt(to, b.w))
@inline _slot_view(b::_BandFaces, off::Int, len::Int) = _BandFaces(_slot_view(b.w, off, len))
@inline (b::_BandFaces)(f_L, f_R, F_L, F_R, eq) = b.w.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(b::_BandFaces) = _aligned_dissipation(b.w.inner)
@inline _dissipation_direction(b::_BandFaces, w_k, dist_k, below::Bool) = _dissipation_direction(b.w.inner, w_k, dist_k, below)
@inline _per_slot_weights(::_BandFaces) = true
@inline _wall_particle(b::_BandFaces, eq, pg, U, i) = _wall_frame(b.w, pg, i)    # (the normal motion of the nearest moving wall)
@inline _wall_zero(b::_BandFaces, eq) = _wall_resid_zero(b.w, eq)
@inline _wall_states(::_BandFaces, eq, pg, U, i, j, wt, fij, fji, c, dir) = (fij, fji, nothing)
@inline _wall_skips(b::_BandFaces, pg, j) = _closing_tag(b.w, pg, j) != 0
@inline function _wall_accumulate(b::_BandFaces, r, eq, pg, i, j, k, wn, wall_k, c::Space{D, T}, dir, F_num, f_L, f_R) where {D, T}
    w = b.w
    @inbounds if !pg.core.is_boundary[j]
        rv = w.rev[k]                                               # (σ, 2 V_j c_ji): geometry, see `_wall_rev_body!`
        σ = rv[1]
        if σ > zero(T)
            Vi = pg.core.volumes[i]
            r = _axes_fold(@inline(d -> (σ * (T(2) * Vi * c[d] + rv[d + 1])) * _relative_mass(w, eq, wn, d, F_num[d], f_L, f_R)),
                           r, Val(D))                           # the pair's defect S_ij + S_ji
        end
    end
    return r
end
@inline _wall_store!(b::_BandFaces, eq, i, r) = (@inbounds b.w.resid[i] = r; nothing)   # (the wall pairs add theirs after the pass)
# (with moving walls the stepper takes the moving-grid path with the frame velocity zero, `ALEFrame(eq, 0)`: the pairs
# are those of the equation itself)
@inline _wall_zero(b::_BandFaces, eq::ALEFrame) = _wall_zero(b, eq.eq)
@inline _wall_accumulate(b::_BandFaces, r, eq::ALEFrame, pg, i, j, k, wn, wall_k, c::Space{D, T}, dir, F_num, f_L, f_R) where {D, T} =
    _wall_accumulate(b, r, eq.eq, pg, i, j, k, wn, wall_k, c, dir, F_num, f_L, f_R)
@inline _wall_store!(b::_BandFaces, eq::ALEFrame, i, r) = _wall_store!(b, eq.eq, i, r)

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
    for a in (w.role, w.wghost, w.half, w.lhalf, w.loc, w.resid, w.out, w.zz, w.r2, w.mu)
        ensure_capacity!(a, N)
    end
    ensure_capacity!(w.rev, length(pg.neighbor.indices))
    _wall_has_slot_halves(w) && (ensure_capacity!(w.ghalf, length(pg.neighbor.indices)); ensure_capacity!(w.gloc, length(pg.neighbor.indices)))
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
# The nearest ghost of a wall with local faces (a moving piece; at rest its motion is zero) next to every band particle:
# for a layer particle the nearest one in its stencil, for a band particle outside the layer that of the nearest layer
# particle that has one
_wall_tags!(w::WallFaces{F, EMIT, false}, pg, backend, N) where {F, EMIT} = nothing
function _wall_tags!(w::WallFaces{F, EMIT, true}, pg, backend, N) where {F, EMIT}
    foreach_particle(_wall_tag_layer_body!, backend, N, (w, pg))
    foreach_particle(_wall_tag_band_body!, backend, N, (w.wghost, w.role, pg.core.positions, pg.neighbor.indices, pg.neighbor.ranges))
    return nothing
end
@inline function _wall_tag_layer_body!(p, w, pg)
    @inbounds w.wghost[p] = w.role[p] == 0x02 ? Int32(_local_wall_point(w, pg, p)[3]) : Int32(0)
    return nothing
end
# (reads the ghosts of the layer particles, which the pass before wrote, and writes those of the others)
@inline function _wall_tag_band_body!(p, wghost, role, pos, indices, ranges)
    @inbounds begin
        role[p] == 0x01 || return nothing
        best = typemax(eltype(eltype(pos))); g = Int32(0)
        for k in ranges[p]
            j = indices[k]
            (role[j] == 0x02 && wghost[j] != 0) || continue
            d2 = sum(abs2, pos[j] - pos[p])
            if d2 < best
                best = d2; g = wghost[j]
            end
        end
        wghost[p] = g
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
            rev[k] = SVector{N1, T}(ntuple(@inline(a -> a == 1 ? σ : c[a - 1]), Val(N1)))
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
# right-hand side holds already: all of it after a full pass and for a particle whose fluxes were recomputed).
# A partial pass (MOOD lowered orders) changes the residuals next to the particles it recomputes, and through the factors
# the emission into layer particles up to two stencils away, beyond the dirty mask of the orders' reach: a particle whose
# factor changed joins the mask (`dirty`), so that MOOD checks its candidate again (it read only its own entry here).
@inline function _wall_mu_body!(p, mu, applied, r2, zz, role, indices, ranges, cap, dirty, full)
    @inbounds begin
        role[p] == 0x02 || return nothing
        μ = _safe_ratio.(r2[p], zz[p])
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x02 && (μ += _safe_ratio.(r2[q], zz[q]))
        end
        μ = clamp.(μ, -one(cap), cap)                 # (a wall emits no less than nothing)
        if full || dirty[p]
            mu[p] = μ
        else
            Δ = μ - applied[p]
            mu[p] = Δ
            all(iszero, Δ) || (dirty[p] = true)
        end
        applied[p] = μ
    end
    return nothing
end
# The emission pass, over the layer particles (`muscl` the run's scheme, whose slot weights the flux pass used; `path` a pass
# of a split, `_with_slot_weights`): what the wall emits into particle `p` through its closed pairs, scaled by the particle's
# factor, K_E[p] −= 2 Σ_g c_pg ⋅ F*(0, μ_p λ_pg E) with the states sorted per axis as in the flux pass. Only the slots of
# the ghosts of closing walls are visited; no reconstruction, no MOOD order, no scheme dispatch. (It ran the whole flux
# loop of MUSCL with every other slot skipped before: on a V100 0.133 s per step of the lid cavity with the He–Ar mixture,
# seven times the flux pass with ordinary walls.)
@inline function _wall_emit_body!(p, eq, K_E, w, muscl, pg, path, zero_state)
    @inbounds begin
        nb = pg.neighbor.ranges[p]
        isempty(nb) && return nothing
        cached = _muscl_cached(muscl, p, nb, pg)
        _on_path(path, cached) || return nothing
        acc = _with_slot_weights(_wall_emit_slots, path, cached, muscl, p, nb, pg, zero_state, (w, muscl, eq, p, nb, pg, zero_state))
        K_E[p] -= (one(eltype(zero_state)) + one(eltype(zero_state))) * acc     # (2 Σ, as the scheme's divergence)
    end
    return nothing
end
@inline function _wall_emit_slots(how, w::WallFaces, muscl, eq, p::Int, nb, pg, z::State{M, T}) where {M, T}
    MO   = scheme_order(muscl)
    acc  = z
    Fz   = flux(eq, z)
    μ    = @inbounds w.mu[p]
    dist = get_distances(pg)
    idx  = pg.neighbor.indices
    ord  = pg.core.particle_orders
    eff  = @inbounds ord[p]
    @inbounds for k in nb
        j   = idx[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        d_k   = dist[k]
        c     = _slot_weight(how, muscl, k, d_k, pg)
        below = MO == 1 || eff < MO || ord[j] < MO
        dir   = _dissipation_direction(w.inner, c, d_k, below)
        λ, _, _, loc = _pair_closure(w, pg, p, j, k, tag, c, dir)
        s = λ .* μ
        all(iszero, s) && continue
        E = _scale(w, eq, _wall_emitted(w, eq, p, tag, loc), s)
        f_L, f_R, F_L, F_R = sort_flux(z, E, Fz, flux(eq, E), dir)
        F_num = w.inner(f_L, f_R, F_L, F_R, eq)
        acc += _contract(c, F_num - Fz)
        if _moment_active(muscl)          # (the moment correction of a first-order scheme, as in `_flux_loop`; its terms are
            # not in the closure's residuals: with it the content is not closed, see the page "Wall Faces")
            acc -= (T(0.5) * sum(max_eigenvalues(eq, f_L, f_R) .* muscl.mweights[k])) * E
        end
    end
    return acc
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
    interp = ts.divergence_interpolator
    _wall_listed_paths(_wall_emit_body!, get_backend(), interp, _wall_layer_list!(w, pg), (eq, K_E, w, interp, pg, Val(:all), zero(State{M, T})), Val(6))
    return nothing
end
# A pass of the wall faces over the listed particles that contracts flux differences with the scheme's slot weights: on a
# device in the two passes of a split (`args[K]` the path, see `_with_slot_weights`)
function _wall_listed_paths(body::F, backend, interp, list, args::Tuple, ::Val{K}) where {F, K}
    if _split_paths(interp, backend)
        foreach_listed(body, backend, list..., _replace_at(args, Val(K), Val(:common)))
        foreach_listed(body, backend, list..., _replace_at(args, Val(K), Val(:rare)))
    else
        foreach_listed(body, backend, list..., args)
    end
    return nothing
end

# -------------------------------------------------------------------------
# The block pipeline (`_launch_flux!` of the block stepper)
# -------------------------------------------------------------------------
# The list of the layer particles (the pass of the half fluxes and the emission pass run over them only)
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
# The flux pass in two launches and the wall pairs: the particles away from the closing walls (role 0) with the flux the
# faces wrap, those next to them (the band and the layer) with `_BandFaces`, which skips the slots of the ghosts of
# closing walls, and then the layer's pairs with those ghosts in a pass of their own (`_wall_pair_body!`). The stencils of
# the particles away from the walls hold no ghost of a closing wall, so the wrapped flux gives them the same pairs; their
# divergence takes the scheme's own path (the cached fit, or the dynamic one) instead of the per-slot weights: the same
# weights, summed in another order. On a device every wall hook compiled into the flux kernel costs registers and local
# memory in each of its work-items (the flux pass of the lid cavity on a V100 took 3.6 ms per launch against 0.17 ms with
# ordinary walls while the faces ran in every work-item; then the layer's launch, with the ghost states and two
# accumulators, still spilled 6–9 kB per work-item). The work-items of the band and the layer now carry the tag of the
# moving wall next to them and the residual of their interior pairs, and nothing of the ghosts.
# The lists: every particle of role 0 (ghosts included: the standard pass writes their rows), the interior ones of role 0
# (the block pipeline zeroes the ghosts' rows in a pass of its own), those next to the walls (band and layer) and the layer.
function _wall_split_lists!(w::WallFaces, pg::ParticleGrid)
    host = w.host
    host.split === nothing || return host.split
    N = pg.meta.N
    role = Array(view(parent(w.role), 1:N))
    isb  = Array(view(parent(pg.core.is_boundary), 1:N))
    mk(idx) = (g = Growable(similar(parent(w.role), Int, 0)); ensure_capacity!(g, max(length(idx), 1));
               isempty(idx) || copyto!(g, 1, idx, 1, length(idx)); (g, length(idx)))
    host.split = (plain = mk(Int[i for i in 1:N if role[i] == 0x00]), plain_interior = mk(Int[i for i in 1:N if role[i] == 0x00 && !isb[i]]),
                  near = mk(Int[i for i in 1:N if role[i] != 0x00]), layer = _wall_layer_list!(w, pg))
    return host.split
end
# The standard pipeline's flux pass with closing walls (the scheme is `args[K]`; `split`: the two paths of a device;
# `pair`: the equation, the stage state and right-hand side, the particles whose fluxes are computed, `full` and a zero
# state, for the wall pairs of the layer)
function _wall_flux_pass!(body::F, backend, w::WallFaces, pg, args::Tuple, ::Val{K}, split::Bool, pair::Tuple) where {F, K}
    eq, Y, K_E, dirty, full, zero_state = pair
    _wall_prepare_layer!(w, eq, pg, Y)
    lists = _wall_split_lists!(w, pg)
    interp = args[K]
    _listed_paths(body, backend, lists.plain..., _replace_at(args, Val(K), _with_flux(interp, w.inner)), Val(K), split)
    _listed_paths(body, backend, lists.near..., _replace_at(args, Val(K), _with_flux(interp, _BandFaces(w))), Val(K), split)
    _wall_listed_paths(_wall_pair_body!, backend, interp, lists.layer, (eq, Y, K_E, w, interp, pg, dirty, full, Val(:all), zero_state), Val(9))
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

# Before the flux pass of a stage state `Y` (block-major, `nb` blocks of `N`): the residuals to accumulate anew (those of
# the particles next to the walls whose fluxes are computed), the half fluxes of the layer particles (reduced over the
# blocks) and, next to a wall with local faces, their local faces, the half fluxes of their emission and their conserved quantities. Three small
# launches over the lists: the half fluxes carry the particle's blocks and the equation, the local faces the stencil walk
# to the nearest ghost and the wall's motion besides (a third of the layer's work-items in the lid cavity have no wall
# with local faces next to them at all).
function _wall_before_flux!(w::WallFaces, eq, table, pg::ParticleGrid, Y, nb::Int, slots::Int, dirty, full::Bool)
    w.host.blocks || throw(ArgumentError("wall faces built for the standard pipeline in a block stepper: build them with `blocks = true`"))
    N = pg.meta.N
    ensure_capacity!(w.slot, slots * N)
    backend = get_backend()
    lists = _wall_split_lists!(w, pg)
    foreach_listed(_wall_reset_body!, backend, lists.near..., (w.resid, dirty, full))
    foreach_listed(_wall_half_body!, backend, lists.layer..., (w, eq, table, Y, N, nb))
    _wall_local_blocks!(w, pg, eq, table, Y, N, nb, backend, lists.layer)
    return nothing
end
@inline function _wall_reset_body!(p, resid, dirty, full)
    @inbounds (full || dirty[p]) && (resid[p] = zero(eltype(resid)))
    return nothing
end
# (the block's flux from the stepper's table of transport speeds, its mass from the faces' table: no run-time index into the
# equation, see `_mass_table`)
@inline function _wall_half_body!(p, w::WallFaces{F, EMIT, LOC, P, L}, eq, table, Y, N, nb) where {F, EMIT, LOC, P, L}
    @inbounds begin
        h = zero(eltype(w.half))
        for b in 1:nb
            g = b + w.first - 1
            h += _halves(w.inner, _blockof(eq, table, g), _TabMass(w.mtab[g]...), Y[(b - 1) * N + p], Val(L))
        end
        w.half[p] = h
    end
    return nothing
end
_wall_local_blocks!(w::WallFaces{F, EMIT, false}, pg, eq, table, Y, N, nb, backend, layer) where {F, EMIT} = nothing
function _wall_local_blocks!(w::WallFaces{F, EMIT, true}, pg, eq, table, Y, N, nb, backend, layer) where {F, EMIT}
    foreach_listed(_wall_local_block_body!, backend, layer..., (w, pg, eq, table, Y, N, nb))
    _wall_slot_halves!(w, pg, eq, (Y, table, N, nb), backend, layer)
    return nothing
end
@inline function _wall_local_block_body!(p, w::WallFaces{F, EMIT, true, P, L}, pg, eq, table, Y, N, nb) where {F, EMIT, P, L}
    @inbounds w.wghost[p] == 0 && return nothing               # (no wall with local faces in the stencil, `_wall_tag_layer_body!`)
    tag, x, gh = _local_wall_point(w, pg, p)
    tag == 0 && return nothing
    loc, h = _ghost_halves(w, pg, eq, (Y, table, N, nb), p, gh, tag)
    @inbounds w.loc[p] = loc
    @inbounds w.lhalf[p] = h
    return nothing
end
# After the flux launch of the blocks `b0 … b0 + nslots − 1` (global block `b + off`): their residuals into the
# particle's, per species
@inline function _wall_gather_body!(p, resid::AbstractVector{SVector{L, T}}, slot, role, eq, N, b0, nslots, off, dirty, full) where {L, T}
    @inbounds begin
        (role[p] != 0x00 && (full || dirty[p])) || return nothing
        r = resid[p]
        for c in 1:nslots
            b  = b0 + c - 1 + off
            sp = wall_block_species(eq, b)
            x = slot[(c - 1) * N + p]
            r += SVector{L, T}(ntuple(@inline(s -> s == sp ? x : zero(T)), Val(L)))
        end
        resid[p] = r
    end
    return nothing
end
