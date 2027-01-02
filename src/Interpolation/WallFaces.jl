export wall_closure_mode, mirror_handback_support, mirror_handback_velocity, handback_plain_defect
export WallFaces, wall_faces, closes_wall_pairs, wall_face, wall_emission, wall_mass, wall_species

# =========================================================================
# WALL FACES — pairs with the ghosts of a wall, closed by themselves
# =========================================================================
#
# The scheme's budget of a conserved quantity with the content Σ_i V_i U_i (face vectors S_ij = 2 V_i c_ij, zero-sum
# weights, no volume for a ghost) takes the two directed fluxes of each interior pair:
#
#     d/dt Σ V U = −Σ_i Σ_{ghost g} S_ig ⋅ F*_ig  −  Σ_{pairs of interior particles} (S_ij ⋅ F*_ij + S_ji ⋅ F*_ji).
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
#    (the states sorted per axis as the pass sorts them), so λ = −a / b. A pair with a ≤ 0, b ≥ 0, or non-finite λ
#    stays open and keeps U_i on both sides. Both numbers are sums over the
#    axes of the "half mass fluxes" mass[F*_d(U, 0)] and mass[F*_d(0, U)] of the two states, which the faces evaluate
#    with the run's own flux once per layer particle and pass (`_wall_halves`), so the pass of the wall pairs
#    (`_wall_pair_body!`) gets λ of a pair from 2 D numbers per conserved quantity and side. The ghost's state enters the
#    fluxes no more (it still enters the
#    gradients and the stencils of the limiter and of MOOD).
#    On a selected shared face, the normal halves are summed over its ghost slots before taking the ratio. Tangential
#    transport uses U_i on both sides and its raw mass flux enters the residual of that layer particle.
# 2. The pair defects of the interior pairs live where the volumes vary, which is next to the walls. Their sum over the
#    band (layer: the interior particles with a ghost of a closing wall in the stencil; band: those with a layer particle
#    in the stencil; outer ring: those with a band particle in the stencil) is handed back by scaling what the wall emits
#    into a layer particle by 1 + μ:
#        r_q = mass[ Σ_j (S_qj ⋅ F*_qj + (σ S̄_jq − (1 − σ) S̄_qj) ⋅ F_ref) ],     e_p = 2 V_p Σ_g a_pg,
#        μ_p = Σ_{layer q in the stencil of p, and p} r̃_q / Z_q,      Z_q = Σ_{layer p' in the stencil of q, and q} e_p',
#    where S̄ is the cached face vector and σ = ½ between accounted particles, 1 at the outer edge. The two slots of an
#    accounted pair use a common reference ordering, so the cached terms cancel and both actual fluxes enter the budget.
#    At the outer edge the reference ordering and cached weight are those of the plain partner.
#    Here a_pg is what p sends through its pair with g and r̃ the residuals after the outer ring has handed its residuals
#    to the band particles of its stencil (in equal parts), and the band particles outside the layer theirs to the layer
#    particles of their stencil (in proportion to e). With positive receiving sums and unclipped factors,
#    Σ_p μ_p e_p = Σ_q r_q: the layer gets back what the band lost.
#    The pieces do not vanish particle by particle for a consistent solution (they cancel over the depth of the layer),
#    hence the spreading over the stencil. The residual accounts for both directed fluxes of a pair in the three rings
#    (`_band_residual`). At the outer edge a plain partner is counted at its cached weight. Pairs behind the outer ring
#    are assumed conservative (S_ij + S_ji = 0 on flat volumes with antisymmetric weights).
#
# A wall that moves is closed in its own frame: a and b are the half mass fluxes of the flux of `ALEFrame(eq, w)`, w the
# velocity of the wall's piece next to the particle, which makes the relative flux of the pair vanish. For a
# discrete-velocity transport that is the impermeability of a diffuse wall in its frame, the velocities that hit it being
# those with (v − w) ⋅ n > 0. The pair then carries, in the frame of the cloud, the flux of the wall's motion, by which the
# content of the cloud changes between the sweeps of the region.
#
# The content is measured with the grid's volumes: they have to be a quadrature up to the wall (`MLSVolumes`). The
# default `ShepardVolumes` give a particle on a wall a whole cell, and what is conserved with them is not the mass.

"""
    closes_wall_pairs(bc_or_op) -> Bool

Whether the pairs of an interior particle with the boundary particles of this condition are closed by themselves
([`WallFaces`](@ref)): `false` by default. A [`MirrorBC`](@ref) answers for its operator.
For a bits operator the result must depend only on its stored values.
"""
closes_wall_pairs(::Any) = false
closes_wall_pairs(bc::MirrorBC) = closes_wall_pairs(bc.op)

"""
    wall_closure_mode(bc_or_op) -> Symbol

Select the conservative wall policy. The default derives `:pairwise` or `:none` from
[`closes_wall_pairs`](@ref). A [`MirrorBC`](@ref) uses its own `closes_wall_pairs` hook for
the legacy modes and forwards other policies from its operator. Return `:mirror_handback`
on all physical wall tags to opt in to reconstructed mirror transport with stage residual hand-back.
"""
wall_closure_mode(op) = closes_wall_pairs(op) ? :pairwise : :none
function wall_closure_mode(bc::MirrorBC)
    mode = wall_closure_mode(bc.op)
    mode in (:none, :pairwise) || return mode
    return closes_wall_pairs(bc) ? :pairwise : :none
end

"""
    mirror_handback_support(op, eq) -> true or reason

Capability hook for [`wall_closure_mode`](@ref) equal to `:mirror_handback`. Return `true` only for
fixed-temperature, full-accommodation diffuse reflection of a single gas with diagonal lab-frame
transport and linear, positive mass quadrature. Auxiliary populations may carry zero mass.
Supply transport speeds and finite, nonnegative unit-density wall emission. For unsupported combinations return a string identifying the cause.
"""
mirror_handback_support(op, eq) = "requires fixed-temperature full-accommodation diffuse reflection of a single discrete-velocity gas"

"""
    mirror_handback_velocity(op, eq) -> nothing or Space

The constant lab-frame sliding velocity of an operator supporting `:mirror_handback`, or `nothing`
for zero velocity or a [`wall_velocity_field`](@ref). The constant must be tangent at every active
ghost of its tag.
"""
mirror_handback_velocity(op, eq) = nothing

"""
    wall_face(op, eq) -> P

The parameters of a wall face of the operator `op` for the equation `eq` (a bits type, the same for every closing
condition of a run: one entry per boundary tag in the kernels), handed to [`wall_emission`](@ref). Implemented by the
physics package for the operators whose [`closes_wall_pairs`](@ref) can be `true`; the default forwards to the
[`parent_equation`](@ref) of a block equation.
For a bits operator the result must depend only on its stored values and the fixed equation.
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
what the particle sends through a pair (any normalisation; unit density by convention). `loc` is `nothing` for a
constant face at rest, the ghost-specific parameters for a static velocity field, or the layer particle's local face
for a moving wall or a face that depends on the gas ([`wall_local_face`](@ref HyperCloudCore.wall_local_face)).
An unrealizable emission returns a zero state. Static velocity-field setup rejects an emission with zero mass.
Other faces skip closure of the affected pairs. This hook runs in kernels and must not allocate.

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
For a bits operator the result must depend only on its stored values.
"""
wall_face_local(::Any) = false
wall_face_local(bc::MirrorBC) = wall_face_local(bc.op)

"""
    wall_local_face(face, eq, U_i::State, w::Space) -> Q
    wall_local_face(face, eq, w::Space) -> Q

For a wall that moves or whose face depends on the gas ([`wall_face_local`](@ref HyperCloudCore.wall_face_local)): what
[`wall_emission`](@ref) needs of the wall next to particle `i` besides the `face` of its tag (a bits value of one type
for every particle; for a kinetic wall its Maxwellian at the velocity `w` of the wall's piece next to the particle, and
at the temperature of the gas `U_i` where the wall takes it). Evaluated once per layer particle and pass, at the point
between the particle and the wall's nearest ghost. The pairs of the particle with the ghosts of such walls are closed
in the frame of `w` (`ALEFrame(eq, w)`). The faces also call it once on a zero state for the type `Q`: it must not throw
there (a wall that cannot emit then is fine).

In the block pipeline `wall_local_face(face, eq, Y, N, nb, p, w)` reduces over the blocks of particle `p` of the
block-major state array `Y`.

For a fixed-temperature face with a [`wall_velocity_field`](@ref), the state-free
overload receives the tangential sliding velocity at each ghost's wall point.
Return bits parameters for [`wall_emission`](@ref), in the static grid frame.
The method must also return the same bits type at zero velocity, even if the
emission would vanish there. An unrealizable emission returns zero mass.
"""
function wall_local_face end

# Host-side state of the wall faces (not part of the kernel form)
mutable struct _WallFacesHost{VI <: AbstractVector{Int}, SF, HS}
    closing_tags::Vector{Int}    # built closing tags, also available when the kernel mask is on a device
    moving::Vector{Tuple{Int, Int}}   # (tag, piece) of the closing tags of moving pieces: their motion is refreshed before every pass
    version::Int                 # the geometry version of the reverse face vectors
    rows_version::Int            # the geometry version of the role and reverse-row layout
    rows_owner::WeakRef          # the neighbour ranges that own that layout
    rev_start::VI                # first reverse slot of each particle (0 outside the three wall rings)
    rev_slots::Int
    rev_stride::Int
    volume_version::Int          # the particle volumes used by the reverse face vectors
    weight_owner::WeakRef        # the slot weights used by the reverse face vectors
    applied::Vector{Any}         # per stage: the factor μ that the stage's right-hand side holds (same storage as `mu`)
    keys::Vector{UInt}           # the right-hand-side arrays they belong to
    passes::Int                  # closures made (a diagnostic)
    layer::Any                   # the list of the layer particles (a `Growable` on the faces' storage)
    nlayer::Int
    split::Any                   # the particles away from the walls and those of the band (`_wall_split_lists!`)
    blocks::Bool                 # built for the block pipeline
    field_setup::SF              # host launch data for the static per-ghost emissions
    checked_conditions::Vector{Pair{Int, AbstractBoundaryCondition}}
    handback_setup::HS
    trace::Any                   # opt-in stage observer (host only, `wall_mass_trace!`)
end

"""
    WallFaces(flux, …) <: NumericalFluxFunction

The numerical flux `flux` with the pairs of the walls that close their pairs treated as wall faces, and the closure for
the pair defects next to them (see the page "Wall Faces"); built by [`wall_faces`](@ref). The closure needs a flux that
is linear in the states (the upwind transport of a discrete-velocity model; checked on the walls' emissions when the
faces are built). The factor `μ` of the closure is kept in `[-1, cap]` (a wall emits no less than nothing; `μ` is 0.05
on average and about 1 at most on the orifice of the mixture study); what the bounds cut is not handed back.

The interior cloud is static (a grid mover is refused); the walls may move (`Moving` pieces, free bodies): the pairs of
a moving wall are closed in the wall's frame, and its faces follow its motion (`LOC`: the grid has such a wall, or one
whose face depends on the gas).
"""
struct WallFaces{F <: NumericalFluxFunction, SHARED, LOC, P, L, T, VB <: AbstractVector{Bool}, VP <: AbstractVector{P}, VE <: AbstractVector,
                 VM <: AbstractVector, VW <: AbstractVector{Int32}, VU <: AbstractVector{UInt8}, VD <: AbstractVector, VH <: AbstractVector,
                 VQ <: AbstractVector, VL <: AbstractVector, VS <: AbstractVector{T}, VR <: AbstractVector{SVector{L, T}}, VT <: AbstractVector, SF, H, HB} <: NumericalFluxFunction
    inner::F
    closing::VB          # per boundary tag
    loctag::VB           # per boundary tag: a face completed per particle (a moving piece, a face that depends on the gas)
    faces::VP            # per boundary tag
    ehalf::VE            # per boundary tag: the half mass fluxes of the tag's emission (a tag without local faces)
    motion::VM           # per boundary tag: the rigid motion of the tag's piece at the time of the pass, (v, Ω, c) (zero: at rest)
    wtag::VW             # per band particle: the tag of the wall with local faces next to it (0: none), in whose frame its residual is taken
    role::VU             # per particle: 0, 1 (band), 2 (layer), 3 (the outer ring behind the band)
    rev::VD              # per neighbour slot of each particle in the three wall rings: σ and the partner's face vector 2 V_j c_ji (σ = 0: the slot does not count)
    half::VH             # per layer particle: the half mass fluxes of its state (`_wall_halves`, before the flux pass)
    lhalf::VQ            # per layer particle next to a wall with local faces: those of its state and of its emission in the wall's frame
    loc::VL              # per layer particle next to a wall with local faces: its local face
    slot::VS             # block pipeline: the residual of the block of a launch slot (per slot and particle)
    resid::VR            # r_q
    out::VR              # Σ_g a_pg
    zz::VR               # Z_q (layer) or the handing-over sum (band outside the layer)
    r2::VR               # r̃_q
    mu::VR               # the factor the emission pass applies now
    mtab::VT             # block pipeline, per block of the equation: (m_b, s_b), wall_mass(BlockOf(eq, b), U) = m_b ⋅ U of the species s_b
    cap::T
    first::Int           # block pipeline: the block whose flux pass stores `out` (the first block of the state's range)
    static_field::SF     # nothing, or the field tags and their per-ghost emission parameters and half fluxes
    host::H
    handback::HB          # nothing for pairwise closure
end
# (generated: inferred for concrete arguments only. Inferred for abstract ones, as a caller with a scheme of an abstract
# type does when it adapts or rewraps the flux, the 20 type parameters cost ~150 s of compilation)
@inline @generated function WallFaces{F, SHARED, LOC}(inner::F, closing, loctag, faces, ehalf, motion, wtag, role, rev, half, lhalf, loc, slot,
                                                    resid, out, zz, r2, mu, mtab, cap::T, first::Int, static_field::SF, host::H, handback::HB) where {F, SHARED, LOC, T, SF, H, HB}
    return :(WallFaces{F, SHARED, LOC, $(eltype(faces)), $(length(eltype(resid))), T, $closing, $faces, $ehalf, $motion, $wtag, $role, $rev,
                       $half, $lhalf, $loc, $slot, $resid, $mtab, SF, H, HB}(inner, closing, loctag, faces, ehalf, motion, wtag, role, rev, half, lhalf,
                                                                     loc, slot, resid, out, zz, r2, mu, mtab, cap, first, static_field, host, handback))
end

# The same faces with another slot array and host part. SHARED is false or the selected box face bit mask.
@inline _wall_with(w::WallFaces{F, SHARED, LOC}, slot, host, rev = w.rev) where {F, SHARED, LOC} =
    WallFaces{F, SHARED, LOC}(w.inner, w.closing, w.loctag, w.faces, w.ehalf, w.motion, w.wtag, w.role, rev, w.half, w.lhalf, w.loc, slot,
                            w.resid, w.out, w.zz, w.r2, w.mu, w.mtab, w.cap, w.first, w.static_field, host, w.handback)

Adapt.adapt_structure(to, w::WallFaces{F, SHARED, LOC}) where {F, SHARED, LOC} =
    WallFaces{F, SHARED, LOC}(w.inner, adapt(to, w.closing), adapt(to, w.loctag), adapt(to, w.faces), adapt(to, w.ehalf), adapt(to, w.motion),
                            adapt(to, w.wtag), adapt(to, w.role), adapt(to, w.rev), adapt(to, w.half), adapt(to, w.lhalf), adapt(to, w.loc),
                            adapt(to, w.slot), adapt(to, w.resid), adapt(to, w.out), adapt(to, w.zz), adapt(to, w.r2), adapt(to, w.mu),
                            adapt(to, w.mtab), w.cap, w.first, adapt(to, w.static_field), nothing, adapt(to, w.handback))
# (the faces of a launch slot of the block pipeline: the slot's residual array, see `_slot_view` of the scheme)
@inline _slot_view(w::WallFaces, off::Int, len::Int) =
    _wall_with(w, (@inbounds view(w.slot, (off + 1):(off + len))), w.host)

# The flux itself is the wrapped one
@inline (w::WallFaces)(f_L, f_R, F_L, F_R, eq) = w.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(w::WallFaces) = _aligned_dissipation(w.inner)
@inline _dissipation_direction(w::WallFaces, w_k, dist_k, below::Bool) = _dissipation_direction(w.inner, w_k, _untied(dist_k), below)
# Whether the flux pass needs the weight of every slot (also where the divergence is a fit over buffered flux differences)
@inline _per_slot_weights(f::NumericalFluxFunction) = _aligned_dissipation(f)
@inline _per_slot_weights(::WallFaces) = true

_wall_op(bc::MirrorBC) = bc.op
_wall_op(bc) = bc

_shared_wall_mode(::Tuple{}, ::ParticleGrid) = false
function _shared_wall_mode(tags, pg::ParticleGrid{D}) where {D}
    tags isa Tuple && all(t -> t isa Integer && !(t isa Bool) && t > 0, tags) && allunique(tags) ||
        throw(ArgumentError("shared_wall_tags must be a tuple of distinct positive integer face tags, e.g. (3, 4)"))
    geom = pg.geometry
    pg.mover isa NoGridMover ||
        throw(ArgumentError("shared_wall_tags needs a static particle grid. Set the grid mover to none or omit the selection"))
    geom isa GeometricDomain && isempty(geom.pieces) ||
        throw(ArgumentError("shared_wall_tags needs a fixed Cuboid without moving pieces or free bodies"))
    D in (2, 3) && geom.shape isa Cuboid && geom.get_tag isa _ShapeTag{<:Cuboid} ||
        throw(ArgumentError("shared_wall_tags needs a 2-D or 3-D Cuboid with its standard face tags"))
    any(bc -> wall_velocity_field(bc) !== nothing, values(geom.bc_map)) &&
        throw(ArgumentError("shared_wall_tags is incompatible with a wall velocity field"))
    any(bc -> closes_wall_pairs(bc) && wall_face_local(bc), values(geom.bc_map)) &&
        throw(ArgumentError("shared_wall_tags is incompatible with local closing faces. Use fixed wall temperatures or omit the selection"))
    mask = UInt8(0)
    for tag in tags
        tag <= 2D || throw(ArgumentError("Face tag $tag in shared_wall_tags is outside the Cuboid's range 1:$(2D)"))
        axis = cld(Int(tag), 2)
        (geom.is_periodic[axis] || geom.shape.open[axis]) &&
            throw(ArgumentError("Face tag $tag in shared_wall_tags belongs to a periodic or open axis"))
        closes_wall_pairs(get(geom.bc_map, Int(tag), nothing)) ||
            throw(ArgumentError("Face tag $tag in shared_wall_tags must have a boundary condition that closes its wall pairs"))
        mask |= UInt8(1) << (Int(tag) - 1)
    end
    return mask
end

"""
    wall_faces(flux, eq, pg; storage = Array, cap = 4, first_block = 1, blocks = num_blocks(eq) > 1,
               shared_wall_tags = (), handback_plain_tolerance = :strict) -> NumericalFluxFunction

Wrap `flux` with the conservative wall policy selected by the boundary conditions of `pg` ([`WallFaces`](@ref)).
Return `flux` unchanged when no tag selects a policy. `eq` is the equation of the run (the block equation in the block pipeline), `storage` the array type
of the per-particle arrays, `cap` the upper bound of the factor of the closure, `first_block` the first block of
the state's range in the block pipeline, `blocks` whether the faces run in the block pipeline (the physics package's
functions are then called in their block forms). For pairwise closure with [`BlockDevices`](@ref), build a separate
set of faces for each part and pass its first global block index as `first_block`.

The experimental `shared_wall_tags` tuple chooses conservative faces of a fixed 2-D or 3-D Cuboid. On each
selected face, a layer particle shares one emission density per species across its ghost slots. An accepted
group closes the signed normal mass flux before the local band correction. Tangential transport continues
with the particle state on both sides. Local return can perturb a matching state on jittered clouds. The option
requires MUSCL without active moment correction and a single device. Use `()` for the pairwise closure.

A static grid can select `:mirror_handback` through [`wall_closure_mode`](@ref) on
every active mirror wall. This policy keeps reconstructed mirror transport and returns the
stage mass defect through the physical entering half of the emission. Other active tags may be
open faces ([`FixedDirichlet`](@ref), [`OutflowBC`](@ref)), whose ghost slots stay ordinary boundary
fluxes: mass is then conserved up to the flux through the open faces. It requires a supported
single-gas diffuse model, MLS volumes, streamed MUSCL2 with Rusanov or AlignedRusanov,
disabled MOOD and one device.
It rejects a nonempty `shared_wall_tags`.

`handback_plain_tolerance` decides what hand-back does with plain pairs (interior pairs outside the wall rings,
not booked by its ledger) whose volume-weighted divergence weights do not oppose, as on a jittered cloud without
`conservative_plain_weights`. `:strict` (the default) refuses them with an error when the weights are prepared. A
nonnegative real `tol` accepts them: mass is then conserved up to the unbooked plain-pair fluxes, and when the
measured relative defect (see [`handback_plain_defect`](@ref)) exceeds `tol` and some pair fails the strict test,
the closure warns once (equality, `rel == tol`, does not warn; both are compared as stored, in the grid's
precision). `Inf` never warns, and a cloud that passes the strict test never warns. The option is stored in the
closure's host setup. Its value is always validated (also when no tag selects hand-back), but it has no effect on
other wall policies and does not change the projection flag of the scheme.

Throws an `ArgumentError` when the closure cannot work: a moving grid, faces of different types, or a flux that is not
linear in the states on the emission of a wall (`F*(E, E) = F*(E, 0) + F*(0, E)` and `F*(2E, 0) = 2 F*(E, 0)`).
"""
function wall_faces(flux::NumericalFluxFunction, eq, pg::ParticleGrid{D, M, T}; storage::Type{AT} = Array, cap::Real = 4,
                    first_block::Int = 1, blocks::Bool = num_blocks(eq) > 1, shared_wall_tags = (),
                    handback_plain_tolerance = :strict) where {D, M, T, AT <: AbstractArray}
    plain_tolerance = _handback_plain_tolerance(handback_plain_tolerance, T)
    geom = pg.geometry
    hasproperty(geom, :bc_map) || return flux
    selected = _handback_selection(pg, eq, flux, shared_wall_tags, first_block, blocks, T(cap); plain_tolerance)
    shared = _shared_wall_mode(shared_wall_tags, pg)
    backend = _launch_backend(pg)
    for (tag, bc) in geom.bc_map
        _validate_wall_velocity!(bc, eq, pg, tag, backend)
    end
    tags = selected === nothing ? sort!([tag for (tag, bc) in geom.bc_map if wall_closure_mode(bc) === :pairwise]) : selected.tags
    isempty(tags) && return flux
    flux isa WallFaces && throw(ArgumentError("wall_faces: the flux has wall faces already"))
    pg.mover isa NoGridMover ||
        throw(ArgumentError("wall faces (conditions that close their wall pairs) are not available on a moving grid (the walls may move, the cloud may not)"))
    ops    = [_wall_op(geom.bc_map[tag]) for tag in tags]
    pieces = [_piece_of_tag(geom, tag) for tag in tags]
    for (tag, op) in zip(tags, ops)
        wall_velocity_field(op) !== nothing && wall_face_local(op) &&
            throw(ArgumentError("wall velocity field on tag $tag needs a prescribed temperature for conservative wall faces"))
    end
    faces  = [wall_face(op, eq) for op in ops]
    P = typeof(first(faces))
    (isbitstype(P) && all(f -> typeof(f) === P, faces)) ||
        throw(ArgumentError("wall_faces: the faces of all closing conditions must have one bits type, got $(unique(typeof.(faces)))"))
    L = wall_species(eq)::Int
    H = 2D * L
    nt = last(tags)
    closing = zeros(Bool, nt); loctag = zeros(Bool, nt); facev = fill(first(faces), nt); ehalf = zeros(SVector{H, T}, nt)
    moving = Tuple{Int, Int}[]
    fields = Tuple{Int, Any, Any, P}[]
    for (tag, f, op, k) in zip(tags, faces, ops, pieces)
        tag >= 1 || throw(ArgumentError("wall_faces: boundary tags are positive, got $tag"))
        closing[tag] = true; facev[tag] = f
        loctag[tag] = k != 0 || wall_face_local(op)
        k != 0 && push!(moving, (tag, k))
        field = wall_velocity_field(op)
        if field !== nothing
            push!(fields, (tag, field, isbits(op) ? op : nothing, f))
        elseif !loctag[tag]
            ehalf[tag] = _emission_halves(flux, f, eq, nothing, blocks, Val(D), Val(L), T)
        end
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
        loc = Growable{typeof(q0)}(AT); lhalf = Growable{SVector{2H, T}}(AT)
    else
        loc = Growable{Bool}(AT); lhalf = Growable{Bool}(AT)
    end
    first_tag = first(tags)
    # Use the same sample as the flux check when the first tag needs a local face.
    # A field tag is checked on its cached emission at an active ghost foot instead.
    sample = loctag[first_tag] ? q0 : nothing
    mtab = blocks ? _mass_table(eq, facev[first_tag], Val(M), T, sample; check_emission = wall_velocity_field(first(ops)) === nothing) :
                    Tuple{State{M, T}, Int}[]
    if !blocks && selected !== nothing
        mtab = [(_handback_mass_weights(eq, Val(M), T), 1)]
    end
    field_cache, field_setup = _wall_field_setup(fields, eq, blocks, nt, eltype(ehalf), zero(Space{D, T}), AT)
    handback_setup, handback = _handback_storage(selected, eq, field_setup, blocks, T, AT)
    w = WallFaces{typeof(flux), shared, LOC}(flux, adapt(AT, closing), adapt(AT, loctag), adapt(AT, facev), adapt(AT, ehalf), adapt(AT, motion),
                                               Growable{Int32}(AT), Growable{UInt8}(AT), Growable{SVector{D + 1, T}}(AT), Growable{SVector{H, T}}(AT),
                                               lhalf, loc, Growable{T}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT), Growable{R}(AT),
                                               Growable{R}(AT), adapt(AT, mtab), T(cap), first_block, field_cache,
                                               _WallFacesHost(tags, moving, -1, -1, WeakRef(nothing), Growable{Int}(AT), 0, 1, -1,
                                                              WeakRef(nothing), Any[], UInt[], 0, nothing, 0, nothing, blocks, field_setup,
                                                              Pair{Int, AbstractBoundaryCondition}[], handback_setup, nothing), handback)
    if w.handback === nothing
        _refresh_wall_field!(w, pg, backend)
    else
        _prepare_handback_emission!(w.handback, w, pg, backend)
    end
    return w
end
function _wall_field_setup(fields, eq, blocks, nt, ::Type{H}, zero_w, AT) where {H}
    isempty(fields) && return nothing, nothing
    Q = nothing
    tags = fill(false, nt)
    for (tag, _, _, face) in fields
        applicable(wall_local_face, face, eq, zero_w) ||
            throw(ArgumentError("wall velocity field on tag $tag needs wall_local_face(face, eq, w::Space)"))
        q = wall_local_face(face, eq, zero_w)
        Q === nothing && (Q = typeof(q))
        isbits(q) && typeof(q) === Q ||
            throw(ArgumentError("wall velocity field on tag $tag needs one common bits type for wall_local_face"))
        tags[tag] = true
    end
    cache = (; tags = adapt(AT, tags), params = Growable{Q}(AT), halves = Growable{H}(AT))
    setup = (; fields, tags, eq, keq = kernel_tables(AT, eq), table = blocks ? _block_table(eq, AT) : nothing, version = Ref(-1))
    return cache, setup
end

_wall_field_changed(tag) =
    throw(ArgumentError("wall velocity field or closing face on tag $tag changed. Rebuild the flux with wall_faces"))

# A map can be edited without a geometry change. On a hit, static tags only
# need a comparison of the saved and live conditions.
@inline function _check_wall_field_map!(w::WallFaces, pg)
    geom = pg.geometry
    # Identical conditions can belong to different pieces on a second grid.
    _check_moving_wall_fields(geom)
    bc_map = geom.bc_map
    checked = w.host.checked_conditions
    _same_wall_conditions(checked, bc_map) && return nothing
    empty!(checked)
    if _validate_wall_field_map!(w, bc_map)
        append!(checked, bc_map)
    end
    return nothing
end

@inline function _same_wall_conditions(checked, bc_map)
    # An empty snapshot also represents a failed or uncacheable validation.
    0 < length(checked) == length(bc_map) || return false
    for (tag, bc) in checked
        get(bc_map, tag, nothing) === bc || return false
    end
    return true
end

function _same_wall_field_face(bc, field, checked_op, face, eq)
    (closes_wall_pairs(bc) || wall_closure_mode(bc) === :mirror_handback) && wall_velocity_field(bc) === field || return false
    current = _wall_op(bc)
    return (checked_op !== nothing && current === checked_op) ||
           (!wall_face_local(current) && wall_face(current, eq) === face)
end

function _validate_wall_field_map!(w::WallFaces{F, SHARED}, bc_map) where {F, SHARED}
    setup = w.host.field_setup
    if setup !== nothing
        for (tag, field, op, face) in setup.fields
            _same_wall_field_face(get(bc_map, tag, nothing), field, op, face, setup.eq) || _wall_field_changed(tag)
        end
    end
    cacheable = true
    for (tag, bc) in bc_map
        w.handback === nothing && wall_closure_mode(bc) === :mirror_handback &&
            _handback_error("wall mode on tag $tag changed. Rebuild wall_faces and the stepper")
        # A custom condition with mutable data may change in place without editing the map.
        cacheable &= isbits(bc)
        setup !== nothing && 1 <= tag <= length(setup.tags) && setup.tags[tag] && continue
        _check_new_wall_field(bc, tag, w.host.closing_tags, SHARED)
    end
    return cacheable
end

function _check_new_wall_field(bc, tag, closing_tags, shared)
    wall_velocity_field(bc) === nothing && return nothing
    shared === false ||
        throw(ArgumentError("wall velocity field on tag $tag is incompatible with shared_wall_tags. Rebuild the flux with wall_faces"))
    # A tag built as closing still has conservative pairs even if its live condition is mirror-only.
    (closes_wall_pairs(bc) || tag in closing_tags) && _wall_field_changed(tag)
    return nothing
end

function _check_wall_field_step!(::Any, eq, pg)
    _check_unwrapped_handback(pg)
    return _check_moving_wall_fields(pg.geometry)
end
function _check_wall_field_step!(w::WallFaces, eq, pg)
    _check_handback_grid!(w.handback, w, eq, pg)
    setup = w.host.field_setup
    (setup === nothing || eq === setup.eq) ||
        throw(ArgumentError("the equation for the wall velocity field changed. Rebuild the flux with wall_faces and recreate the stepper"))
    return _check_wall_field_map!(w, pg)
end

function _refresh_wall_field!(w::WallFaces, pg, backend)
    _check_wall_field_map!(w, pg)
    return _refresh_wall_field!(w.static_field, w, pg, backend)
end
_refresh_wall_field!(::Nothing, w, pg::ParticleGrid, backend) = nothing
function _refresh_wall_field!(cache, w, pg::ParticleGrid{D, M, T}, backend) where {D, M, T}
    setup = w.host.field_setup
    version = pg.meta.geometry_version
    N = pg.meta.N
    setup.version[] == version && length(cache.params) >= N && length(cache.halves) >= N && return nothing
    setup.version[] = -1
    if _exact_run(pg)
        _set_exact!(cache.params)
        _set_exact!(cache.halves)
    end
    ensure_capacity!(cache.params, N)
    ensure_capacity!(cache.halves, N)
    status = pg.shared.int_buffer
    flags = view(parent(status), 1:N)
    L = length(eltype(w.resid))
    for (tag, field, _, face) in setup.fields
        _tabulate_wall_field!(cache, w, pg, backend, status, tag, field, face, setup, Val(L))
        any(<(0), flags) &&
            throw(ArgumentError("invalid wall velocity or unrealizable wall emission on tag $tag"))
        # Check the numerical flux on a representative active emission, as for constant tags.
        j = maximum(flags; init = 0)
        if j != 0
            loc = Vector{eltype(cache.params)}(undef, 1)
            copyto!(loc, 1, parent(cache.params), j, 1)
            _emission_halves(w.inner, face, setup.eq, only(loc), w.host.blocks, Val(D), Val(L), T)
            if w.host.blocks
                for (b, (m, _)) in enumerate(Array(w.mtab))
                    e = BlockOf(setup.eq, b)
                    _check_tab_mass(m, e, wall_emission(face, e, only(loc)))
                end
            end
        end
    end
    setup.version[] = version
    return nothing
end

function _tabulate_wall_field!(cache, w, pg, backend, status, tag, field::F, face, setup, L) where {F}
    foreach_particle(_wall_field_body!, backend, pg.meta.N,
                     (cache.params, cache.halves, status, pg.core, tag, field, face, setup.keq, setup.table, w.mtab,
                      w.inner, Val(w.host.blocks), L))
    return nothing
end

@inline function _wall_field_body!(i, params, halves, status, core, tag, field, face, eq, table, mtab, inner,
                                   ::Val{B}, ::Val{L}) where {B, L}
    @inbounds begin
        status[i] = 0
        core.is_boundary[i] && core.tags[i] == tag || return nothing
        w, ok = _wall_foot_sample(field, core, i)
        status[i] = -1
        ok || return nothing
        loc = wall_local_face(face, eq, w)
        h = zero(eltype(halves))
        mass = zero(SVector{L, eltype(w)})
        # Every split part closes pairs with the full emission, while returning only its own blocks.
        for b in 1:(B ? num_blocks(eq) : 1)
            e = B ? _blockof(eq, table, b) : eq
            me = B ? _TabMass(mtab[b]...) : eq
            E = wall_emission(face, e, loc)
            all(isfinite, E) || return nothing
            h += _halves(inner, e, me, E, Val(L))
            mass += _mass_vec(me, E, Val(L))
        end
        all(isfinite, h) && all(@inline(m -> isfinite(m) && m > zero(m)), mass) || return nothing
        params[i] = loc
        halves[i] = h
        status[i] = i
    end
    return nothing
end

# The block pipeline's table of the conserved quantity of every block: `wall_mass(BlockOf(eq, b), U)` is linear in `U`, so it
# is `m_b ⋅ U`, and the species `wall_block_species(eq, b)`. The kernels read them from the table instead of evaluating the
# physics package's functions: those take the block's velocity weights and species from the equation at a run-time index,
# and a device kernel copies its whole argument tuple to local memory for an index into it (3.6 kB per work-item of the
# flux pass next to the walls of the He–Ar lid cavity). Checked on the emission of a wall.
function _mass_table(eq, face, ::Val{M}, ::Type{T}, local_face; check_emission) where {M, T}
    tab = map(1:num_blocks(eq)) do b
        e = BlockOf(eq, b)
        m = State{M, T}(ntuple(j -> T(wall_mass(e, State{M, T}(ntuple(k -> k == j ? one(T) : zero(T), Val(M))))), Val(M)))
        check_emission && _check_tab_mass(m, e, wall_emission(face, e, local_face))
        (m, Int(wall_block_species(eq, b)))
    end
    return tab
end
function _check_tab_mass(m::State{M, T}, e, E) where {M, T}
    (!all(isfinite, E) || abs(_tab_mass(m, E) - wall_mass(e, E)) <= sqrt(eps(T)) * max(sum(abs, E) * maximum(abs, m), floatmin(T))) ||
        throw(ArgumentError("wall_faces: `wall_mass` of block $(e.b) is not linear in the state (checked on the emission of a wall)"))
    return nothing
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
    return nothing
end
@inline function _wall_pre_body!(p, w::WallFaces{F, SHARED, LOC, P, L}, pg, eq, U) where {F, SHARED, LOC, P, L}
    @inbounds Ui = U[p]
    @inbounds w.half[p] = _halves(w.inner, eq, eq, Ui, Val(L))
    _wall_local_std!(w, pg, eq, Ui, p)
    return nothing
end
@inline _wall_local_std!(w::WallFaces{F, SHARED, false}, pg, eq, Ui, p) where {F, SHARED} = nothing
@inline function _wall_local_std!(w::WallFaces{F, SHARED, true, P, L}, pg, eq, Ui, p) where {F, SHARED, P, L}
    tag, x = _local_wall_point(w, pg, p)
    tag == 0 && return nothing
    wv   = _wall_velocity(w, tag, x)
    face = @inbounds w.faces[tag]
    loc  = wall_local_face(face, eq, Ui, wv)
    fr   = ALEFrame(eq, wv)
    @inbounds w.loc[p] = loc
    @inbounds w.lhalf[p] = vcat(_halves(w.inner, fr, eq, Ui, Val(L)), _halves(w.inner, fr, eq, wall_emission(face, eq, loc), Val(L)))
    return nothing
end

# -------------------------------------------------------------------------
# The pairs with the ghosts of a closing wall
# -------------------------------------------------------------------------
@inline _wall_tag(w::WallFaces{F, SHARED, false}, i) where {F, SHARED} = 0
@inline _wall_tag(w::WallFaces{F, SHARED, true}, i) where {F, SHARED} = Int(@inbounds w.wtag[i])
# The nearest ghost of a wall with local faces in the stencil of particle `i`: its tag and the midpoint of the pair (0: none)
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

# The half fluxes a pair of particle `i` with a ghost of `tag` is closed with: the particle's and the emission's, in the
# frame of the wall where its faces are local
@inline _pair_halves(w::WallFaces{F, SHARED, false}, i, tag) where {F, SHARED} = @inbounds (w.half[i], w.ehalf[tag])
@inline function _pair_halves(w::WallFaces{F, SHARED, true, P, L, T}, i, tag) where {F, SHARED, P, L, T}
    @inbounds w.loctag[tag] || return @inbounds (w.half[i], w.ehalf[tag])
    h = @inbounds w.lhalf[i]
    H = length(eltype(w.half))
    return SVector{H, T}(ntuple(@inline(j -> (@inbounds h[j])), Val(H))), SVector{H, T}(ntuple(@inline(j -> (@inbounds h[H + j])), Val(H)))
end
@inline _field_tag(::Nothing, tag) = false
@inline _field_tag(field, tag) = @inbounds field.tags[tag]

@inline function _slot_halves(w, i, j, tag)
    _field_tag(w.static_field, tag) && return @inbounds (w.half[i], w.static_field.halves[j])
    return _pair_halves(w, i, tag)
end

# The closure of the pair of layer particle `i` with a ghost of the closing `tag` (slot weight `c`, sorting direction
# `dir`: the particle is the left state of the axes with dir_d > 0): per conserved quantity the density λ = −a / b of the
# emission (zero where the pair cannot be closed), whether it is open (1) and what the particle sends through it (zero
# where open)
@inline _pair_closure(w::WallFaces{F, SHARED, LOC, P, L}, i, tag, c, dir) where {F, SHARED, LOC, P, L} = _face_closure(_pair_halves(w, i, tag)..., c, dir, Val(L))
@inline function _face_closure(hp, he, c::Space{D, T}, dir::Space{D, T}, ::Val{L}) where {D, T, L}
    q = ntuple(@inline(s -> _face_closure_q(hp, he, c, dir, s)), Val(L))
    return SVector{L, T}(map(@inline(x -> x[1]), q)), SVector{L, T}(map(@inline(x -> x[2]), q)), SVector{L, T}(map(@inline(x -> x[3]), q))
end
@inline function _half_contribution(hp, he, c, dir, d, offset)
    @inbounds if dir[d] > zero(eltype(c))
        return c[d] * hp[offset + 2d - 1], c[d] * he[offset + 2d]
    else
        return c[d] * hp[offset + 2d], c[d] * he[offset + 2d - 1]
    end
end

@inline function _face_closure_q(hp, he, c::Space{D, T}, dir::Space{D, T}, s::Int) where {D, T}
    offset = (s - 1) * 2D
    a = zero(T); b = zero(T)
    @inbounds for d in 1:D
        ad, bd = _half_contribution(hp, he, c, dir, d, offset)
        a += ad; b += bd
    end
    return _pair_from_halves(a, b)
end
@inline function _pair_from_halves(a::T, b::T) where {T}
    if a > zero(T) && b < zero(T)
        λ = -a / b
        isfinite(λ) && return (λ, zero(T), a)
    end
    return (zero(T), one(T), zero(T))
end

@inline _project_wall_normal(c::Space{D, T}, tag) where {D, T} =
    Space{D, T}(ntuple(@inline(d -> ifelse(d == cld(tag, 2), c[d], zero(T))), Val(D)))

# Same sorted half contributions as the pair closure, unrolled over axes and species in the shared scan.
@inline function _normal_halves(hp, he, c::Space{D, T}, dir, ::Val{L}) where {D, T, L}
    q = ntuple(Val(L)) do s
        @inline
        offset = (s - 1) * 2D
        _axes_fold(@inline(d -> SVector(_half_contribution(hp, he, c, dir, d, offset))),
                   zero(SVector{2, T}), Val(D))
    end
    return SVector{L, T}(map(first, q)), SVector{L, T}(map(last, q))
end

@inline function _shared_wall_ratio(a::T, b, sa, sb) where {T}
    guard = sqrt(eps(T))
    if a > guard * sa && -b > guard * sb
        λ = -a / b
        isfinite(λ) && λ > zero(T) && return λ
    end
    return zero(T)
end

@inline function _shared_wall_ratio(how, w::WallFaces{F, SHARED, false, P, L}, muscl, pg, p, tag, nb) where {F, SHARED, P, L}
    A = B = SA = SB = zero(eltype(w.out))
    hp, he = _pair_halves(w, p, tag)
    ord = pg.core.particle_orders
    MO = scheme_order(muscl)
    dist = get_distances(pg)
    @inbounds for k in nb
        j = pg.neighbor.indices[k]
        _closing_tag(w, pg, j) == tag || continue
        c = _slot_weight(how, muscl, k, dist[k], pg)
        dir = _dissipation_direction(w.inner, c, dist[k], MO == 1 || ord[p] < MO || ord[j] < MO)
        a, b = _normal_halves(hp, he, _project_wall_normal(c, tag), dir, Val(L))
        A += a
        B += b
        SA += abs.(a)
        SB += abs.(b)
    end
    return map(_shared_wall_ratio, A, B, SA, SB)
end

@inline _wall_group(::WallFaces{F, false}) where {F} = nothing
@inline _wall_group(w::WallFaces) = (0, zero(eltype(w.out)))
@inline _shared_wall_tag(::WallFaces{F, false}, tag) where {F} = false
@inline _shared_wall_tag(::WallFaces{F, MASK}, tag) where {F, MASK} = !iszero(MASK & (UInt8(1) << (tag - 1)))

@inline function _wall_slot_closure(how, w::WallFaces{F, SHARED, LOC, P, L}, muscl, pg, p, j, tag, nb, c, dir, group, shared) where {F, SHARED, LOC, P, L}
    λ, χ, a = _face_closure(_slot_halves(w, p, j, tag)..., c, dir, Val(L))
    return (c, λ, χ, a, group)
end
@inline function _wall_slot_closure(how, w::WallFaces{F, MASK, false, P, L}, muscl, pg, p, j, tag, nb, c, dir, group::Tuple, shared) where {F, MASK, P, L}
    if !shared
        λ, χ, a = _pair_closure(w, p, tag, c, dir)
        return (c, λ, χ, a, group)
    end
    # Slots may interleave tags. Revisit the whole tag in the same slot order on a tag change.
    λ = group[1] == tag ? group[2] : _shared_wall_ratio(how, w, muscl, pg, p, tag, nb)
    cn = _project_wall_normal(c, tag)
    a, b = _normal_halves(_pair_halves(w, p, tag)..., cn, dir, Val(L))
    density, open, out = _use_shared_wall_ratio(λ, a, b)
    return (cn, density, open, out, (tag, λ))
end

@inline function _use_shared_wall_ratio(λ, a, b)
    q = map(λ, a, b) do ratio, outgoing, incoming
        @inline
        ratio > zero(ratio) && return (ratio, zero(ratio), outgoing)
        pair = _pair_from_halves(outgoing, incoming)
        density = first(pair)
        return isfinite(density) && density > zero(density) ? pair : (zero(ratio), one(ratio), zero(ratio))
    end
    return (map(first, q), map(@inline(x -> x[2]), q), map(last, q))
end
# The same for one pair on the host, from the states (tests and checks of a physics package): the ghost side of the pair
# of a particle in the state `Ui` (standard form) with a ghost of the wall `face`, the densities and what the particle
# sends; `loc` the particle's local face and `w` the wall's velocity for a wall with local faces (closed in its frame)
function _wall_pair_ghost(inner, eq, face, Ui::State, c, dir, loc = nothing, w = nothing)
    L = wall_species(eq)
    feq = w === nothing ? eq : ALEFrame(eq, w)
    E = wall_emission(face, eq, loc)
    λ, χ, a = _face_closure(_halves(inner, feq, eq, Ui, Val(L)), _halves(inner, feq, eq, E, Val(L)), c, dir, Val(L))
    return (all(iszero, λ) ? Ui : wall_scale(eq, E, λ) + wall_scale(eq, Ui, χ)), λ, a
end
# The emission of the wall of `tag` for the pairs of particle `i`
@inline _wall_emitted(w::WallFaces{F, SHARED, false}, eq, i, tag) where {F, SHARED} = wall_emission((@inbounds w.faces[tag]), eq, nothing)
@inline _wall_emitted(w::WallFaces{F, SHARED, true}, eq, i, tag) where {F, SHARED} =
    (@inbounds w.loctag[tag]) ? wall_emission((@inbounds w.faces[tag]), eq, (@inbounds w.loc[i])) : wall_emission((@inbounds w.faces[tag]), eq, nothing)
@inline function _wall_emitted(w, eq, i, j, tag)
    _field_tag(w.static_field, tag) &&
        return @inbounds wall_emission(w.faces[tag], eq, w.static_field.params[j])
    return _wall_emitted(w, eq, i, tag)
end
# `U` scaled per conserved quantity (a block: by the factor of its species), and the factor of the quantities of a state
# (a block: of its species), see `BlockStepper.jl`
# (a block: by the factor of its species, from the table of the faces; see `BlockStepper.jl`), and the conserved quantities
# of a state (a block: from the table)
@inline _scale(w, eq, U, s) = wall_scale(eq, U, s)
@inline _mask(w, eq, χ) = χ
@inline _wmass(w::WallFaces, eq, x) =
    w.handback === nothing ? wall_mass(eq, x) : SVector(_tab_mass((@inbounds w.mtab[1])[1], x))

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
    group = _wall_group(w)
    @inbounds for k in nb
        j   = idx[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        d_k   = dist[k]
        c     = _slot_weight(how, muscl, k, d_k, pg)
        below = MO == 1 || eff < MO || ord[j] < MO
        dir   = _moment_active(muscl) ? _dissipation_direction(w, c, d_k, below) : _dissipation_direction(w.inner, c, d_k, below)
        shared = _shared_wall_tag(w, tag)
        cn, λ, χ, a, group = _wall_slot_closure(how, w, muscl, pg, p, j, tag, nb, c, dir, group, shared)
        g = all(iszero, λ) ? Ui : _scale(w, eq, _wall_emitted(w, eq, p, j, tag), λ) + _scale(w, eq, Ui, χ)
        f_L, f_R, F_L, F_R = sort_flux(Ui, g, F_i, flux(eq, g), dir)
        F_num = w.inner(f_L, f_R, F_L, F_R, eq)
        acc += _contract(cn, F_num - F_i)
        # Tangential continuation has no flux difference, but still carries raw mass.
        shared && (r += V2 * _wmass(w, eq, _contract(c - cn, F_i)))
        out += a
        if !iszero(χ)                                           # (a pair that is not closed, for some quantity)
            m = _mask(w, eq, χ)
            r = _axes_fold(@inline(d -> (V2 * cn[d]) * (m .* _ghost_relative_mass(w, eq, pg, p, j, tag, d, F_num[d], f_L, f_R))), r,
                           Val(length(c)))                      # S_ig ⋅ F*_ig relative to the wall
        end
        if _moment_active(muscl)          # (the moment correction of a first-order scheme, as in `_flux_loop`)
            diss = (T(0.5) * sum(max_eigenvalues(eq, f_L, f_R) .* muscl.mweights[k])) * (g - Ui)
            acc -= diss
            r -= V2 * _wmass(w, eq, diss)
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

# The flux of an interior pair that enters the residual of a band particle: next to a moving wall the flux relative to
# the wall, F* − w n* with the mean density n* = ½ (n_L + n_R) of the two interface states (two reconstructions of the
# gas at the pair's midpoint). The pair defects next to a wall carry a part of the boundary term: for a wall at rest that
# part meets a flux that vanishes at the wall, for a moving one it carries its share of the flux of the wall's motion,
# which has to stay (a gas moving with the wall has no residual at all)
@inline _relative_mass(w::WallFaces{F, SHARED, false}, eq, pg, i, j, wt, a, F_a, f_L, f_R) where {F, SHARED} = _wmass(w, eq, F_a)
@inline function _relative_mass(w::WallFaces{F, SHARED, true}, eq, pg::ParticleGrid{D, M, T}, i, j, wt, a, F_a, f_L, f_R) where {F, SHARED, D, M, T}
    wt == 0 && return _wmass(w, eq, F_a)
    wv = _wall_velocity(w, wt, _pair_point(pg, i, j))
    return _wmass(w, eq, F_a) - (T(0.5) * wv[a]) * (_wmass(w, eq, f_L[a]) + _wmass(w, eq, f_R[a]))   # (the states are sorted per axis)
end
# The flux of a pair with a ghost of `tag` that could not be closed, relative to that wall (both of its states are U_i:
# the flux relative to the wall is c ⋅ (F(U_i) − w n_i), what the flux in the wall's frame gives)
@inline _ghost_relative_mass(w::WallFaces{F, SHARED, false}, eq, pg, i, j, tag, a, F_a, f_L, f_R) where {F, SHARED} = _wmass(w, eq, F_a)
@inline _ghost_relative_mass(w::WallFaces{F, SHARED, true}, eq, pg, i, j, tag, a, F_a, f_L, f_R) where {F, SHARED} =
    (@inbounds w.loctag[tag]) ? _relative_mass(w, eq, pg, i, j, tag, a, F_a, f_L, f_R) : _wmass(w, eq, F_a)

# -------------------------------------------------------------------------
# In the flux pass (`_flux_loop`)
# -------------------------------------------------------------------------
# The hooks of the flux loop: what a particle carries through its slot loop, the interface states of a pair, what it
# accumulates and stores, and whether it skips a slot. Nothing for an ordinary flux (and the plain flux the faces wrap).
@inline _wall_particle(::NumericalFluxFunction, eq, pg, U, i) = nothing
@inline _wall_states(::NumericalFluxFunction, eq, pg, U, i, j, wall_i, fij, fji, c, dir) = (fij, fji, nothing)
@inline _wall_zero(::NumericalFluxFunction, eq) = nothing
@inline _wall_accumulate(::NumericalFluxFunction, acc, eq, pg, i, j, k, q, wall_i, wall_k, c, dir, F_num, f_L, f_R, pair) = acc
@inline _wall_moment(::NumericalFluxFunction, r, eq, pg, i, j, q, s, diss, jump, weights) = r
@inline _wall_skips(::NumericalFluxFunction, pg, j) = false
@inline _wall_store!(::NumericalFluxFunction, eq, i, acc) = nothing

# The sorting direction of a pair in a run with wall faces: the pair's distance, an axis along which it is zero (a tied
# axis: the pairs along the other axes of a lattice) sorted by the sign of the distance's first nonzero component.
# `sort_flux` takes the second state as the left one where the direction is not positive, so on a tied axis both slots of
# a pair took the partner's state as the left one, and the two slots upwinded differently there: the pair carried
# S_ij ⋅ F*_ij + S_ji ⋅ F*_ji with F*_ji ≠ F*_ij, which no pair defect accounts for (T51: 2e-8 of a vessel's mass; on the
# 8-velocity test vessel 2e-5). The direction is antisymmetric in the pair, so the two slots agree on every axis.
@inline _untied(dist::Space{D, T}) where {D, T} =
    Space{D, T}(ntuple(@inline(d -> iszero(dist[d]) ? _first_nonzero(dist) : dist[d]), Val(D)))
@inline _first_nonzero(x::Space{D, T}) where {D, T} = foldr(@inline((a, r) -> iszero(a) ? r : a), Tuple(x); init = zero(T))

# The flux of the particles away from the walls in a run with wall faces: the wrapped flux, with the pairs sorted as the
# band sorts them (`_untied`)
struct _PlainFaces{F <: NumericalFluxFunction} <: NumericalFluxFunction
    inner::F
end
Adapt.adapt_structure(to, p::_PlainFaces) = _PlainFaces(adapt(to, p.inner))
@inline (p::_PlainFaces)(f_L, f_R, F_L, F_R, eq) = p.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(p::_PlainFaces) = _aligned_dissipation(p.inner)
@inline _dissipation_direction(p::_PlainFaces, w_k, dist_k, below::Bool) = _dissipation_direction(p.inner, w_k, _untied(dist_k), below)
@inline _per_slot_weights(p::_PlainFaces) = _per_slot_weights(p.inner)
@inline _upwind_kind(p::_PlainFaces) = _upwind_kind(p.inner)

# The faces as the flux pass of the particles next to the walls sees them (the band and the layer, `_wall_flux_pass!`):
# Pairwise closure skips closing ghost slots and handles them in `_wall_pair_body!`. Mirror hand-back uses
# the wrapped flux for those slots and adds their raw mass flux to the residual. A work-item carries the tag
# of the moving wall next to its particle and one residual.
struct _BandFaces{W <: WallFaces, A <: AbstractVector{Int}} <: NumericalFluxFunction
    w::W
    rev_start::A
    rev_stride::Int
end
_BandFaces(w::WallFaces) = _BandFaces(w, w.host.rev_start, w.host.rev_stride)
Adapt.adapt_structure(to, b::_BandFaces) = _BandFaces(adapt(to, b.w), adapt(to, b.rev_start), b.rev_stride)
@inline _slot_view(b::_BandFaces, off::Int, len::Int) = _BandFaces(_slot_view(b.w, off, len), b.rev_start, b.rev_stride)
@inline _reverse_face(b::_BandFaces, i, q) = @inbounds b.w.rev[b.rev_start[i] + (q - 1) * b.rev_stride]
@inline (b::_BandFaces)(f_L, f_R, F_L, F_R, eq) = b.w.inner(f_L, f_R, F_L, F_R, eq)
@inline _aligned_dissipation(b::_BandFaces) = _aligned_dissipation(b.w.inner)
@inline _dissipation_direction(b::_BandFaces, w_k, dist_k, below::Bool) = _dissipation_direction(b.w.inner, w_k, _untied(dist_k), below)
@inline _per_slot_weights(::_BandFaces) = true
@inline _wall_particle(b::_BandFaces, eq, pg, U, i) = _wall_tag(b.w, i)           # (the tag of the nearest moving wall)
@inline _wall_zero(b::_BandFaces, eq) = _wall_resid_zero(b.w, eq)
@inline _wall_states(::_BandFaces, eq, pg, U, i, j, wt, fij, fji, c, dir) = (fij, fji, nothing)
@inline _wall_skips(b::_BandFaces, pg, j) = b.w.handback === nothing && _closing_tag(b.w, pg, j) != 0
# The residual of an interior pair (`pair`: the cached full-order slot weights `dweights`, the slot's distance, whether
# the pair is below the full order, and the sorted interface fluxes, see `_flux_loop`). The pair's two slots carry S_ij ⋅ F*_ij and S_ji ⋅ F*_ji; the
# band particles count
#     S_ij ⋅ F*_ij + (σ S̄_ji − (1 − σ) S̄_ij) ⋅ F_ref      (S̄ the full-order face vectors).
# For two accounted slots (σ = ½), F_ref is sorted by the untied displacement in both slots. Even if AlignedRusanov
# sorts the actual flux differently after an order drop, the reference terms cancel. At the edge (σ = 1), F_ref uses
# the ordering of the plain partner at its cached weight. Wherever F_ref and F*_ij agree, combine their coefficients
# first to retain the arithmetic of the full-order pair defect.
@inline function _wall_accumulate(b::_BandFaces, r, eq, pg, i, j, k, q, wt, wall_k, c, dir, F_num, f_L, f_R, pair)
    if b.w.handback !== nothing && _closing_tag(b.w, pg, j) != 0
        return r + (2 * (@inbounds pg.core.volumes[i])) * _wmass(b.w, eq, _contract(c, F_num))
    end
    return _band_residual(b, r, eq, eq, pg, i, j, k, q, wt, c, dir, F_num, f_L, f_R, pair)
end
# (`feq` the equation of the flux pass, `eq` that of the conserved quantities)
@inline function _band_residual(b::_BandFaces, r, feq, eq, pg, i, j, k, q, wt, c::Space{D, T}, dir, F_num, f_L, f_R, pair) where {D, T}
    w = b.w
    @inbounds if !pg.core.is_boundary[j]
        rv = _reverse_face(b, i, q)                                   # (σ, 2 V_j c̄_ji): geometry, see `_wall_rev_body!`
        σ = rv[1]
        if σ > zero(T)
            dw, dist_k, below, F_L, F_R = pair
            cf = dw[k]                                              # (populated with the faces: `_prepare_wall_faces!`)
            Vi = pg.core.volumes[i]
            Sj = Space{D, T}(ntuple(@inline(d -> rv[d + 1]), Val(D)))
            same, F_ref, g_L, g_R = _reference_flux(w.inner, feq, Sj, σ, dist_k, below, dir, F_num, f_L, f_R, F_L, F_R)
            r = _axes_fold(@inline(d -> begin
                    Si = T(2) * Vi * c[d]
                    ref_i = (one(T) - σ) * (T(2) * Vi * cf[d])
                    ref_j = σ * Sj[d]
                    mi = _relative_mass(w, eq, pg, i, j, wt, d, F_num[d], f_L, f_R)
                    same[d] ? ((Si - ref_i) + ref_j) * mi :
                        Si * mi + (ref_j - ref_i) * _relative_mass(w, eq, pg, i, j, wt, d, F_ref[d], g_L, g_R)
                end), r, Val(D))
        end
    end
    return r
end
# The axes on which the actual flux can also serve as the reference flux. Ordinary fluxes already use the untied
# displacement. At an aligned plain edge `dj` is the direction as seen from the partner, so its sign is reversed.
@inline _reference_flux(inner, feq, Sj, σ, dist_k, below, dir::Space{D}, F_num, f_L, f_R, F_L, F_R) where {D} =
    (ntuple(@inline(_ -> true), Val(D)), F_num, f_L, f_R)
@inline function _reference_flux(inner::AlignedRusanovFlux, feq, Sj, σ, dist_k, below, dir::Space{D, T}, F_num, f_L, f_R, F_L, F_R) where {D, T}
    dj   = _dissipation_direction(inner, Sj, _untied(-dist_k), below && isone(σ))
    same = ntuple(@inline(d -> (dir[d] > zero(T)) != (dj[d] > zero(T))), Val(D))
    all(same) && return same, F_num, f_L, f_R
    @inline sw(a, b) = typeof(a)(ntuple(@inline(d -> same[d] ? a[d] : b[d]), Val(D)))
    g_L, g_R = sw(f_L, f_R), sw(f_R, f_L)
    return same, inner(g_L, g_R, sw(F_L, F_R), sw(F_R, F_L), feq), g_L, g_R
end
@inline _wall_store!(b::_BandFaces, eq, i, r) = (@inbounds b.w.resid[i] = r; nothing)   # (the wall pairs add theirs after the pass)
# (with moving walls the stepper takes the moving-grid path with the frame velocity zero, `ALEFrame(eq, 0)`: the pairs
# are those of the equation itself)
@inline _wall_zero(b::_BandFaces, eq::ALEFrame) = _wall_zero(b, eq.eq)
@inline _wall_accumulate(b::_BandFaces, r, eq::ALEFrame, pg, i, j, k, q, wt, wall_k, c, dir, F_num, f_L, f_R, pair) =
    _band_residual(b, r, eq, eq.eq, pg, i, j, k, q, wt, c, dir, F_num, f_L, f_R, pair)
@inline _wall_store!(b::_BandFaces, eq::ALEFrame, i, r) = _wall_store!(b, eq.eq, i, r)
# The two directed moment terms enter the budget separately. At a plain edge only the near slot is accounted for,
# so also take the partner's correction. The per-axis maximum speeds are invariant under exchanging the states.
@inline function _wall_moment(b::_BandFaces, r, eq, pg, i, j, q, s::Space{D, T}, diss, jump, weights) where {D, T}
    @inbounds begin
        isb = pg.core.is_boundary
        isb[j] && return r
        mass_eq = eq isa ALEFrame ? eq.eq : eq
        v = pg.core.volumes
        r -= (T(2) * v[i]) * _wmass(b.w, mass_eq, diss)
        if isone(_reverse_face(b, i, q)[1])
            kji = _reverse_slot(pg.neighbor.indices, pg.neighbor.ranges, j, i)
            r += v[j] * sum(s .* weights[kji]) * _wmass(b.w, mass_eq, jump)
        end
    end
    return r
end

# -------------------------------------------------------------------------
# The roles of the particles (once per geometry)
# -------------------------------------------------------------------------
_scheme_flux(::Any) = nothing

# Schemes that discard the flux must still reject an explicit request for shared closure.
_check_shared_wall_scheme(::Any, scheme) = nothing
function _check_shared_wall_scheme(walls::WallFaces, scheme)
    walls.handback === nothing || _handback_error("requires streamed MUSCL2, got $scheme")
    _has_shared_wall_tags(walls) &&
        throw(ArgumentError("wall faces selected with `shared_wall_tags` need a MUSCL scheme, got $scheme. " *
                            "Use MUSCL or omit `shared_wall_tags`"))
    return nothing
end

function _check_wall_scheme(interp)
    flux = hasproperty(interp, :flux) ? getproperty(interp, :flux) : nothing
    if flux isa WallFaces
        _check_handback_scheme(flux.handback, interp)
        if !(interp isa MUSCL)
            name = nameof(typeof(interp))
            _check_shared_wall_scheme(flux, name)
            throw(ArgumentError("wall faces (`wall_faces`, conservative walls) need a MUSCL scheme: the closure runs in its flux pass; " *
                                "got $name"))
        end
        if _has_shared_wall_tags(flux) && _moment_active(interp)
            throw(ArgumentError("shared_wall_tags requires MUSCL without active first-order moment correction. Disable moment_correction or omit the selection"))
        end
    end
    return nothing
end
@inline _has_shared_wall_tags(::WallFaces{F, MASK}) where {F, MASK} = MASK !== false

# A grid whose conditions close their wall pairs with a scheme whose flux has no wall faces: the walls are the ordinary
# ghost walls (warned once; checked when the scheme's geometry changes)
function _has_closing_walls(pg)
    geom = pg.geometry
    return hasproperty(geom, :bc_map) && any(closes_wall_pairs, values(geom.bc_map))
end

_warn_unwrapped_walls(::WallFaces, pg) = nothing
function _warn_unwrapped_walls(::Any, pg)
    _has_closing_walls(pg) &&
        @warn "The grid has boundary conditions that close their wall pairs, but the scheme's flux has no wall faces: the " *
              "walls are not conservative. Wrap the flux with `wall_faces(flux, eq, pg)`." maxlog = 1
    return nothing
end

function _warn_discarded_wall_faces(scheme, flux, pg)
    pg isa ParticleGrid && _check_unwrapped_handback(pg)
    if flux isa WallFaces || (pg isa ParticleGrid && _has_closing_walls(pg))
        @warn "The $scheme scheme uses ordinary ghost walls. Conservative wall closure requires MUSCL with a wall-face flux." maxlog = 1 _id = Symbol(:discarded_wall_faces_, scheme)
    end
    return nothing
end

_wall_row_buffers(w::WallFaces) = (w.role, w.wtag, w.host.rev_start)
_wall_pair_buffers(w::WallFaces) = w.handback === nothing ? (w.half, w.lhalf, w.loc) : ()

# Classify the particles and pack the reverse rows when their geometry version or ranges owner changes.
# In slot-major storage successive active rows are contiguous at a fixed neighbour ordinal.
function _prepare_wall_rows!(w::WallFaces, pg::ParticleGrid, backend = get_backend())
    N, host = pg.meta.N, w.host
    ranges = pg.neighbor.ranges
    if host.rows_version == pg.meta.geometry_version && host.rows_owner.value === ranges
        return nothing
    end
    host.rows_version = -1
    host.version = -1
    host.layer = nothing
    host.split = nothing
    for a in _wall_row_buffers(w)
        ensure_capacity!(a, N)
    end
    rings = (pg.core.is_boundary, pg.neighbor.indices, ranges)
    args = (w.role, w.closing, pg.core.is_boundary, pg.core.tags, pg.neighbor.indices, ranges)
    foreach_particle(_wall_layer_body!, backend, N, args)
    # Use the tag buffer as scratch before local tags are written. Each pass reads the previous roles from a separate buffer.
    foreach_particle(_wall_ring_body!, backend, N, (w.wtag, w.role, rings..., 0x02, 0x01))
    foreach_particle(_wall_ring_body!, backend, N, (w.role, w.wtag, rings..., 0x01, 0x03))
    _wall_tags!(w, pg, backend, N)
    role = Array(view(parent(w.role), 1:N))
    counts = eltype(ranges) === RowMajorSlots ? Array(view(parent(pg.neighbor.counts), 1:N)) : nothing
    starts = zeros(Int, N)
    used = 0
    for i in eachindex(role)
        iszero(role[i]) && continue
        starts[i] = used + 1
        used += counts === nothing ? 1 : counts[i]
    end
    N == 0 || copyto!(host.rev_start, 1, starts, 1, N)
    host.rev_stride = counts === nothing ? used : 1
    host.rev_slots = counts === nothing ? used * pg.meta.max_nb : used
    host.rows_owner = WeakRef(ranges)
    host.rows_version = pg.meta.geometry_version
    return nothing
end

# Check prescribed velocities and fill the compact reverse table of conservative wall faces.
_prepare_wall_faces!(::Any, pg, dw) = _check_moving_wall_fields(pg.geometry)
_prepare_projected_weights!(::Any, pg, dw, ok) = _project_plain_weights!(dw, ok, pg, nothing)
_prepare_projected_weights!(w::WallFaces, pg, dw, ok) = _prepare_wall_faces!(w, pg, dw, ok)
function _prepare_wall_faces!(w::WallFaces, pg::ParticleGrid, dw, fit = nothing)
    N = pg.meta.N
    host = w.host
    _prepare_handback_emission!(w.handback, w, pg, get_backend())
    _refresh_wall_field!(w, pg, get_backend())
    _refresh_wall_motion!(w, pg)
    _prepare_wall_rows!(w, pg)
    if fit === nothing && host.version == pg.meta.geometry_version && host.volume_version == pg.meta.volume_version &&
       host.weight_owner.value === dw
        return nothing
    end
    for a in (_wall_pair_buffers(w)..., w.resid, w.out, w.zz, w.r2, w.mu)
        ensure_capacity!(a, N)
    end
    ensure_capacity!(w.rev, host.rev_slots)
    backend = get_backend()
    fit === nothing || _project_plain_weights!(dw, fit, pg, w.role; roundoff_row_sums = w.handback !== nothing)
    _prepare_handback_weights!(w.handback, w, pg, dw)
    foreach_particle(_wall_rev_body!, backend, N, (w.rev, host.rev_start, host.rev_stride, w.role, pg.core.is_boundary,
                                                  pg.core.volumes, pg.neighbor.indices, pg.neighbor.ranges, dw))
    fill!(view(parent(w.resid), 1:N), zero(eltype(w.resid))); fill!(view(parent(w.out), 1:N), zero(eltype(w.out)))
    fill!(view(parent(w.mu), 1:N), zero(eltype(w.mu)))
    foreach(g -> fill!(parent(g), zero(eltype(g))), host.applied)     # (the factors the stages' right-hand sides hold: none on a new cloud)
    host.version = pg.meta.geometry_version
    host.volume_version = pg.meta.volume_version
    host.weight_owner = WeakRef(dw)
    host.layer = nothing
    host.split = nothing
    host.trace === nothing || (host.trace.geometry = nothing)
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
# layer particle that of the nearest ghost of such a wall in its stencil, for a band particle outside the layer that of
# the nearest layer particle that has one, for a particle of the outer ring that of the nearest band particle that has one
_wall_tags!(w::WallFaces{F, SHARED, false}, pg, backend, N) where {F, SHARED} = nothing
function _wall_tags!(w::WallFaces{F, SHARED, true}, pg, backend, N) where {F, SHARED}
    foreach_particle(_wall_tag_layer_body!, backend, N, (w, pg))
    args = (w.wtag, w.role, pg.core.positions, pg.neighbor.indices, pg.neighbor.ranges)
    foreach_particle(_wall_tag_band_body!, backend, N, (args..., 0x01, 0x02))      # the band from the layer
    foreach_particle(_wall_tag_band_body!, backend, N, (args..., 0x03, 0x01))      # the outer ring from the band
    return nothing
end
@inline function _wall_tag_layer_body!(p, w, pg)
    @inbounds w.wtag[p] = w.role[p] == 0x02 ? Int32(_local_wall_point(w, pg, p)[1]) : Int32(0)
    return nothing
end
# (the particles of role `own` take the tag of the nearest particle of role `from` that has one: reads the tags that the pass
# before wrote, and writes those of the others)
@inline function _wall_tag_band_body!(p, wtag, role, pos, indices, ranges, own, from)
    @inbounds begin
        role[p] == own || return nothing
        best = typemax(eltype(eltype(pos))); tag = Int32(0)
        for k in ranges[p]
            j = indices[k]
            (role[j] == from && wtag[j] != 0) || continue
            d2 = sum(abs2, pos[j] - pos[p])
            if d2 < best
                best = d2; tag = wtag[j]
            end
        end
        wtag[p] = tag
    end
    return nothing
end
# (σ, 2 V_j c̄_ji) of every slot of the three rings: σ = ½ where both particles contribute their own residual,
# 1 at the outer edge against a plain particle, 0 for a ghost or a one-sided pair. The table uses cached slot weights.
@inline function _wall_rev_body!(p, rev::AbstractVector{SVector{N1, T}}, starts, stride, role, is_boundary, V, indices, ranges, dw) where {N1, T}
    @inbounds begin
        start = starts[p]
        start == 0 && return nothing
        for (q, k) in enumerate(ranges[p])
            j = indices[k]
            kji = is_boundary[j] ? 0 : _reverse_slot(indices, ranges, j, p)
            σ = kji == 0 ? zero(T) : role[j] == 0x00 ? one(T) : T(0.5)
            c = kji == 0 ? zero(eltype(dw)) : (T(2) * V[j]) * dw[kji]
            rev[start + (q - 1) * stride] = SVector{N1, T}(ntuple(@inline(a -> a == 1 ? σ : c[a - 1]), Val(N1)))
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
# The outer ring (role 3): the interior particles next to the band. The pair defects do not end with the band: the MLS
# volumes vary over a stencil's depth from the wall (T51: on a circular vessel the pairs of the band's edge with the
# particles behind it carried 1.95e-3 of |S_ij + S_ji|, and the vessel lost 1e-5 of its mass by t = 0.5), so the ring
# behind the band counts its pairs too, and hands its residual to the band (`_wall_outer_handover_body!`).
@inline function _wall_ring_body!(p, dest, source, is_boundary, indices, ranges, from, to)
    @inbounds begin
        r = UInt8(source[p])
        if !is_boundary[p] && iszero(r)
            for k in ranges[p]
                source[indices[k]] == from && (r = to; break)
            end
        end
        dest[p] = r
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
# A particle of the outer ring hands its residual to the band particles of its stencil in equal parts: its sum is minus
# their number.
@inline function _wall_zz_body!(q, zz::AbstractVector{SVector{L, T}}, out, role, V, indices, ranges) where {L, T}
    @inbounds begin
        rq = role[q]
        rq == 0x00 && return nothing
        z = rq == 0x02 ? (2 * V[q]) * out[q] : zero(eltype(zz))
        n = 0
        m = 0
        for k in ranges[q]
            p = indices[k]
            role[p] == 0x02 && (z += (2 * V[p]) * out[p]; n += 1)
            role[p] == 0x01 && (m += 1)
        end
        zz[q] = rq == 0x01 ? _mark_unclosed(z, -T(n)) : rq == 0x03 ? _mark_unclosed(z, -T(m)) : z
    end
    return nothing
end
# The band particles first take the residuals of the outer ring: `r2` of a band particle is its residual and its share of
# those of the outer ring in its stencil
@inline function _wall_outer_handover_body!(p, r2, resid, zz, role, indices, ranges)
    @inbounds begin
        role[p] == 0x01 || return nothing
        r = resid[p]
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x03 || continue
            r += _hand_over.(resid[q], zz[q], zero(eltype(zz[q])))
        end
        r2[p] = r
    end
    return nothing
end
# r̃ of a layer particle: its own residual and its share of those of the band particles outside the layer in its stencil
# (theirs with the outer ring's, `r2`, from the pass before)
@inline function _wall_handover_body!(p, r2, resid, out, zz, role, V, indices, ranges)
    @inbounds begin
        role[p] == 0x02 || return nothing
        e = (2 * V[p]) * out[p]
        r = resid[p]
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x01 || continue
            r += _hand_over.(r2[q], zz[q], e)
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
# The unbounded return factor, also read by the host mass trace.
@inline function _wall_unclipped_factor(p, r2, zz, role, indices, ranges)
    @inbounds begin
        μ = _safe_ratio.(r2[p], zz[p])
        for k in ranges[p]
            q = indices[k]
            role[q] == 0x02 && (μ += _safe_ratio.(r2[q], zz[q]))
        end
        return μ
    end
end
# The factor of a layer particle; `mu` gets what the emission pass has to apply now (the factor minus what the
# right-hand side holds already: all of it after a full pass and for a particle whose fluxes were recomputed).
# A partial pass (MOOD lowered orders) changes the residuals next to the particles it recomputes, and through the factors
# the emission into layer particles up to three stencils away, beyond the dirty mask of the orders' reach: a particle whose
# factor changed joins the mask (`dirty`), so that MOOD checks its candidate again (it read only its own entry here).
# (Its right-hand side is not recomputed: the explicit block sources of the partial pass skip it, see `_parts_rhs!`.)
@inline function _wall_mu_body!(p, mu, applied, r2, zz, role, indices, ranges, cap, dirty, full)
    @inbounds begin
        role[p] == 0x02 || return nothing
        raw = _wall_unclipped_factor(p, r2, zz, role, indices, ranges)
        μ = clamp.(raw, -one(cap), cap)                 # (a wall emits no less than nothing)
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
    group = _wall_group(w)
    @inbounds for k in nb
        j   = idx[k]
        tag = _closing_tag(w, pg, j)
        tag == 0 && continue
        d_k   = dist[k]
        c     = _slot_weight(how, muscl, k, d_k, pg)
        below = MO == 1 || eff < MO || ord[j] < MO
        dir   = _moment_active(muscl) ? _dissipation_direction(w, c, d_k, below) : _dissipation_direction(w.inner, c, d_k, below)
        cn, λ, _, _, group = _wall_slot_closure(how, w, muscl, pg, p, j, tag, nb, c, dir, group, _shared_wall_tag(w, tag))
        s = λ .* μ
        all(iszero, s) && continue
        E = _scale(w, eq, _wall_emitted(w, eq, p, j, tag), s)
        f_L, f_R, F_L, F_R = sort_flux(z, E, Fz, flux(eq, E), dir)
        F_num = w.inner(f_L, f_R, F_L, F_R, eq)
        acc += _contract(cn, F_num - Fz)
        # Return the booked residual through the numerical flux alone: out normalizes this emission, and the moment
        # correction of the base wall pairs was already charged in _wall_pair_slots.
    end
    return acc
end

# The array of the factors that a stage's right-hand side holds, by the stage's key (`_wall_key`)
function _wall_applied!(w::WallFaces, key::UInt, N::Int)
    host = w.host
    i = findfirst(==(key), host.keys)
    if i === nothing
        a = Growable(similar(parent(w.mu), 0))
        a.exact = w.mu.exact                # (a run that cannot grow, `_exact_sizes!`: exact like the other buffers)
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
function _wall_factors!(w::WallFaces, pg::ParticleGrid, key::UInt, dirty, full::Bool, resid = w.resid)
    N = pg.meta.N
    backend = get_backend()
    idx = pg.neighbor.indices; ranges = pg.neighbor.ranges; V = pg.core.volumes
    foreach_particle(_wall_zz_body!, backend, N, (w.zz, w.out, w.role, V, idx, ranges))
    foreach_particle(_wall_outer_handover_body!, backend, N, (w.r2, resid, w.zz, w.role, idx, ranges))
    foreach_particle(_wall_handover_body!, backend, N, (w.r2, resid, w.out, w.zz, w.role, V, idx, ranges))
    if w.handback === nothing
        applied = _wall_applied!(w, key, N)
        foreach_particle(_wall_mu_body!, backend, N, (w.mu, applied, w.r2, w.zz, w.role, idx, ranges, w.cap, dirty, full))
    else
        _handback_stage_mu!(w, pg, backend, key)
    end
    w.host.passes += 1
    return nothing
end

_wall_closure!(::Any, ts, eq, pg, K_E, Y, full::Bool, stage = nothing) = nothing
function _wall_closure!(w::WallFaces, ts, eq, pg::ParticleGrid{D, M, T}, K_E, Y, full::Bool, stage = nothing) where {D, M, T}
    interp = ts.divergence_interpolator
    backend = get_backend()
    key = w.handback === nothing || stage === nothing ? _wall_key(ts.K_E_stages, K_E) : UInt(stage)
    keq = w.handback === nothing ? eq : w.host.handback_setup.keq
    _wall_capacity!(w.handback, w, interp, keq, nothing, pg, Y, 1, backend)
    # (the opt-in mass trace of the pairwise closure, `wall_mass_trace!`: host reductions around the emission pass)
    trace = w.host.trace
    trace === nothing || isempty(ts.explicit_sources) || throw(ArgumentError("wall mass tracing in the standard stepper requires no explicit sources"))
    before = trace === nothing ? nothing : _wall_trace_rate(w, eq, pg, K_E, 1)
    _wall_factors!(w, pg, key, ts.work.dirty, full)
    if w.handback === nothing
        _wall_listed_paths(_wall_emit_body!, backend, interp, _wall_layer_list!(w, pg), (eq, K_E, w, interp, pg, Val(:all), zero(State{M, T})), Val(6))
    else
        foreach_listed(_handback_emit_body!, backend, _wall_layer_list!(w, pg)..., (keq, K_E, _BandFaces(w), pg))
        _check_handback_emission!(w, pg, backend, key, K_E, 1)
    end
    trace === nothing || _wall_trace_finish!(trace, w, eq, pg, interp, K_E, 1, key, something(stage, key), full, before, Y, nothing)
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
# faces wrap, those next to them (the outer ring, band and layer) with `_BandFaces`. Pairwise closure skips closing
# ghost slots there and handles them in `_wall_pair_body!`. Hand-back includes the ghost slots in the band pass. The stencils of
# the particles away from the walls hold no ghost of a closing wall, so the wrapped flux gives them the same pairs; their
# divergence takes the scheme's own path (the cached fit, or the dynamic one) instead of the per-slot weights: the same
# weights, summed in another order. On a device every wall hook compiled into the flux kernel costs registers and local
# memory in each of its work-items (the flux pass of the lid cavity on a V100 took 3.6 ms per launch against 0.17 ms with
# ordinary walls while the faces ran in every work-item; then the layer's launch, with the ghost states and two
# accumulators, still spilled 6–9 kB per work-item). The work-items of the band and the layer now carry the tag of the
# moving wall next to them and the residual.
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
    w.handback === nothing && _wall_prepare_layer!(w, eq, pg, Y)
    lists = _wall_split_lists!(w, pg)
    interp = args[K]
    _listed_paths(body, backend, lists.plain..., _replace_at(args, Val(K), _with_flux(interp, _PlainFaces(w.inner))), Val(K), split)
    _listed_paths(body, backend, lists.near..., _replace_at(args, Val(K), _with_flux(interp, _BandFaces(w))), Val(K), split)
    w.handback === nothing && _wall_listed_paths(_wall_pair_body!, backend, interp, lists.layer, (eq, Y, K_E, w, interp, pg, dirty, full, Val(:all), zero_state), Val(9))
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
# blocks) and, next to a wall with local faces, their local faces and the half fluxes in the wall's frame. Three small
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
    w.handback === nothing || return nothing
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
@inline function _wall_half_body!(p, w::WallFaces{F, SHARED, LOC, P, L}, eq, table, Y, N, nb) where {F, SHARED, LOC, P, L}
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
_wall_local_blocks!(w::WallFaces{F, SHARED, false}, pg, eq, table, Y, N, nb, backend, layer) where {F, SHARED} = nothing
_wall_local_blocks!(w::WallFaces{F, SHARED, true}, pg, eq, table, Y, N, nb, backend, layer) where {F, SHARED} =
    foreach_listed(_wall_local_block_body!, backend, layer..., (w, pg, eq, table, Y, N, nb))
@inline function _wall_local_block_body!(p, w::WallFaces{F, SHARED, true, P, L}, pg, eq, table, Y, N, nb) where {F, SHARED, P, L}
    @inbounds w.wtag[p] == 0 && return nothing                 # (no wall with local faces in the stencil, `_wall_tag_layer_body!`)
    tag, x = _local_wall_point(w, pg, p)
    tag == 0 && return nothing
    wv   = _wall_velocity(w, tag, x)
    face = @inbounds w.faces[tag]
    loc  = wall_local_face(face, eq, Y, N, nb, p, wv)
    hp = zero(eltype(w.half)); he = hp
    @inbounds for b in 1:nb
        g  = b + w.first - 1
        e  = _blockof(eq, table, g)
        fr = ALEFrame(e, wv)
        me = _TabMass(w.mtab[g]...)
        hp += _halves(w.inner, fr, me, Y[(b - 1) * N + p], Val(L))
        he += _halves(w.inner, fr, me, wall_emission(face, e, loc), Val(L))
    end
    @inbounds w.loc[p] = loc
    @inbounds w.lhalf[p] = vcat(hp, he)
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
