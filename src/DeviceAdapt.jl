# =========================================================================
# KERNEL ARGUMENT CONVERSION (Adapt.jl)
#
# KernelAbstractions calls `Adapt.adapt(backend, arg)` on every kernel argument. These methods turn the
# host structures into bits types: arrays become device arrays (or device views), mutable metadata an
# immutable snapshot, `Ref`s plain values, and host-only parts (geometry closures and boundary map,
# scratch buffers, reordering state) are dropped. Nothing is copied on a shared-memory backend.
#
# The same methods make a grid *resident* on a device when called with an array type, e.g.
# `Adapt.adapt(CuArray, pg)` (then the metadata snapshot is replaced by a fresh mutable copy by
# `device_grid`, see below).
# =========================================================================
using Adapt

Adapt.adapt_structure(to, m::GridMetadata) = GridMetadataView(m)

Adapt.adapt_structure(to, c::ParticleGridCore{D, T}) where {D, T} = ParticleGridCore{D, T}(
    adapt(to, c.positions), adapt(to, c.is_boundary), adapt(to, c.volumes), adapt(to, c.tags), adapt(to, c.particle_orders),
    adapt(to, c.normals), adapt(to, c.wall_distances), adapt(to, c.wall_curvatures))

Adapt.adapt_structure(to, nd::NeighborData{D, T, WF}) where {D, T, WF} = NeighborData{D, T, WF}(
    nd.weight_func, adapt(to, nd.ranges), adapt(to, nd.indices), adapt(to, nd.weights), adapt(to, nd.distances),
    adapt(to, nd.counts), adapt(to, nd.offsets))

Adapt.adapt_structure(to, b::GlobalBins{D, T, N_OFF}) where {D, T, N_OFF} = GlobalBins{D, T, N_OFF}(
    b.mins, b.maxs, b.coarse_size, b.coarse_dims, adapt(to, b.cell_start), adapt(to, b.cell_count),
    adapt(to, b.cell_particles), adapt(to, b.bin_of), adapt(to, b.bin_neighbors))

Adapt.adapt_structure(to, sb::SharedBuffers{D, M, T}) where {D, M, T} = SharedBuffers{D, M, T}(
    adapt(to, sb.rho_buffer), adapt(to, sb.pos_buffer), adapt(to, sb.float_buffer), adapt(to, sb.float_buffer2),
    adapt(to, sb.bit_buffer), adapt(to, sb.int_buffer), _adapt_load_scratch(to))
_adapt_load_scratch(to) = nothing

# Kernel view of a grid: geometry (closures, boundary map), scratch buffers and reordering stay on the host.
Adapt.adapt_structure(to, pg::ParticleGrid) = ParticleGrid(
    adapt(to, pg.meta), nothing, pg.domain, adapt(to, pg.core), nothing, adapt(to, pg.neighbor), nothing,
    adapt(to, pg.bins), pg.mover, adapt(to, pg.rhos))

Adapt.adapt_structure(to, ib::InteractionBuffer{D, M, T}) where {D, M, T} = InteractionBuffer{D, M, T}(
    adapt(to, ib.df_flux), adapt(to, ib.df_scratch), adapt(to, ib.mask))

Adapt.adapt_structure(to, w::MLSWeights{B, IO, T, L}) where {B, IO, T, L} =
    MLSWeightsView{B, IO, T, L, typeof(adapt(to, w.inv_moment)), typeof(adapt(to, w.ok)), _has_intercept(w)}(
        adapt(to, w.inv_moment), adapt(to, w.ok), w.version[], w.invL[], w.scales[])
# A view is adapted twice on a KernelAbstractions backend: by `kernel_view` at the launch, then by the kernel itself.
Adapt.adapt_structure(to, w::MLSWeightsView{B, IO, T, L}) where {B, IO, T, L} =
    MLSWeightsView{B, IO, T, L, typeof(adapt(to, w.inv_moment)), typeof(adapt(to, w.ok)), _has_intercept(w)}(
        adapt(to, w.inv_moment), adapt(to, w.ok), w.version, w.invL, w.scales)

Adapt.adapt_structure(to, m::MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}) where {D, M, T, B_LEN, MAX_ORDER, DIV_ORDER} =
    MUSCL{D, M, T, B_LEN, MAX_ORDER, DIV_ORDER}(m.interpolators, m.limiter, adapt(to, m.flux), adapt(to, m.gradients),
                                                adapt(to, m.grad_weights), adapt(to, m.div_weights), adapt(to, m.dweights),
                                                adapt(to, m.mweights), m.streamed, m.moment)

# The time stepper holds a static tableau (bits, concrete type): passed through unchanged. A host tableau is
# converted with its runtime stage count, which inference cannot see; keep such tableaus out of hot launches.
Adapt.adapt_structure(to, bt::IMEXButcherTableau{T, <:SMatrix, <:SVector}) where {T} = bt
Adapt.adapt_structure(to, m::_BlockMover) = _BlockMover(m.mover, adapt(to, m.w))
Adapt.adapt_structure(to, bt::IMEXButcherTableau) = static_tableau(bt, Val(num_stages(bt)))

"""
    device_grid(ArrayType, pg::ParticleGrid) -> ParticleGrid

A grid with the content of `pg` whose component arrays are `ArrayType`s (e.g. `CuArray`), with its own
mutable metadata. The geometry (host closures and the boundary-condition map) and the reordering state are
kept as they are: time steps, neighbour searches and boundary conditions then run on the device; reordering
and adaptivity still need the host grid (see docs/src/gpu_roadmap.md).

Arrays that already have the requested type are **shared, not copied**: `device_grid(Array, host_grid)`
returns a grid whose arrays are those of `host_grid` (the neighbour structure, geometry and reordering
state are the same objects); only the metadata (`N`, `max_nb`, …) and the `Growable` wrappers of the particle
arrays are new. The arrays stay shared even after growth (host buffers grow in place with `resize!`), so
writes through either grid are seen by both while their metadata can diverge. Use `deepcopy` for an independent host copy. Converting a device grid to `Array`
(as the adaptivity does) or a host grid to a device array type copies.
"""
function device_grid(::Type{AT}, pg::ParticleGrid{D, M, T}) where {AT <: AbstractArray, D, M, T}
    m  = pg.meta
    to = ToStorage{AT}()
    meta = GridMetadata{D, T}(m.N, m.N_interior, m.N_ghost, m.R, m.max_dx, m.dx, m.interp_range_factor, m.max_nb, m.geometry_version,
                              m.volume_version, m.mls_volumes, m.restored_geometry, m.boundary_time, m.sweep_time, Dict())
    # Neighbour slots: row-major on the host, slot-major on a device (converted on host arrays).
    nd_host = parent(pg.rhos) isa Array ? pg.neighbor : adapt(ToStorage{Array}(), pg.neighbor)
    nd_host = with_slot_layout(nd_host, m.N, AT === Array ? RowMajorSlots : SlotMajorSlots)
    neighbor = AT === Array ? nd_host : adapt(to, nd_host)
    return ParticleGrid(meta, pg.geometry, pg.domain, adapt(to, pg.core), adapt(to, pg.shared), neighbor,
                        pg.reorder, adapt(to, pg.bins), pg.mover, adapt(to, pg.rhos))
end

"""
    ToStorage{ArrayType}

`Adapt` target of `device_grid`: moves arrays to `ArrayType` like `adapt(ArrayType, x)` does, but keeps
`Growable` buffers growable (with the moved array inside) instead of unwrapping them as a kernel view would.
"""
struct ToStorage{AT} end
_adapt_load_scratch(::ToStorage) = Ref{Any}(nothing)
Adapt.adapt_storage(::ToStorage{AT}, a::AbstractArray) where {AT} = isbits(a) ? a : adapt(AT, a)
Adapt.adapt_structure(::ToStorage{AT}, g::Growable) where {AT} = Growable(adapt(AT, parent(g)))
# (`KernelTables`, Backend.jl: only what a package gives tables changes; arrays and growable buffers stay what they are)
Adapt.adapt_storage(::KernelTables, a::AbstractArray) = a
Adapt.adapt_structure(::KernelTables, g::Growable) = g
