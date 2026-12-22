# KA CPU executes the actual device-sweep entry point, with copy-counted storage
# in place of a GPU array. Count payload bytes, including returned scalars from
# the sweep's reductions. Storage setup and inspection are outside the sample.
const _SWEEP_D2H = Ref(0)
const _SWEEP_H2D = Ref(0)
struct _SweepVector{T} <: AbstractVector{T}
    data::Vector{T}
end
_SweepVector{T}(::UndefInitializer, n::Int) where {T} = _SweepVector{T}(Vector{T}(undef, n))
Base.IndexStyle(::Type{<:_SweepVector}) = IndexLinear()
Base.size(a::_SweepVector) = size(a.data)
Base.@propagate_inbounds Base.getindex(a::_SweepVector, i::Int) = a.data[i]
Base.@propagate_inbounds Base.setindex!(a::_SweepVector, v, i::Int) = (a.data[i] = v)
Base.similar(::_SweepVector, ::Type{T}, dims::Tuple{Int}) where {T} = _SweepVector{T}(undef, only(dims))
HyperCloudCore.KA.get_backend(::_SweepVector) = HyperCloudCore.KA.CPU()
HyperCloudCore.Adapt.adapt_storage(::HyperCloudCore.KernelView, a::_SweepVector) = a.data

function HyperCloudCore.Adapt.adapt_storage(::Type{_SweepVector}, a::Vector{T}) where {T}
    _SWEEP_H2D[] += sizeof(a)
    return _SweepVector{T}(copy(a))
end
HyperCloudCore.Adapt.adapt_storage(::Type{Array}, a::_SweepVector) = Array(a)

function Base.Array(a::_SweepVector)
    _SWEEP_D2H[] += sizeof(a.data)
    return copy(a.data)
end
const _SweepView = SubArray{T, 1, <:_SweepVector} where {T}
function Base.Array(a::_SweepView)
    _SWEEP_D2H[] += length(a) * sizeof(eltype(a))
    return collect(a)
end
function Base.copyto!(dst::_SweepVector{T}, d::Integer, src::Vector{T}, s::Integer, n::Integer) where {T}
    _SWEEP_H2D[] += n * sizeof(T)
    copyto!(dst.data, d, src, s, n)
    return dst
end

function Base.any(a::_SweepVector{Bool})
    _SWEEP_D2H[] += sizeof(Bool)
    return any(a.data)
end
function Base.mapreduce(f, op, a::_SweepView, b::_SweepView, c::_SweepView; init)
    _SWEEP_D2H[] += sizeof(init)
    return mapreduce(i -> f(a[i], b[i], c[i]), op, eachindex(a, b, c); init)
end

_sweep_reset_bytes!() = (_SWEEP_D2H[] = _SWEEP_H2D[] = 0)
_sweep_bytes() = (download = _SWEEP_D2H[], upload = _SWEEP_H2D[])

function _sweep_disc(n, ::Type{T}, width) where {T}
    h = one(T) / n
    box = Cuboid((zero(T), zero(T)), (one(T), one(T)))
    body = Moving(Tagged(Ball((T(0.47), T(0.52)), T(0.13)), 5), translating((one(T), zero(T))))
    bc = Dict{Int, AbstractBoundaryCondition}(tag => OutflowBC() for tag in 1:5)
    pg = ParticleGrid(GeometricDomain(box - body; bc_map = bc),
                      (h, h), ExponentialWeightFunction(one(T), T(2.5) * h), width)
    for i in 1:pg.meta.N
        pg.rhos[i] = State{width, T}(ntuple(k -> k + pg.core.positions[i][1] / T(10), width))
    end
    return pg
end

function _sweep_place!(pg, t)
    place_ghosts!(pg, pg.core.positions, pg.meta.boundary_time, t)
    pg.neighbor(pg)
    return pg
end
