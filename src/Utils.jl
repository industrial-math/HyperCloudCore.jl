
# Conversions
export param2uvec, param2xvec, param2svec, param2fvec, param2vel

@inline function ensure_capacity!(vec::AbstractVector, req_capacity::Int)
    if length(vec) < req_capacity
        resize!(vec, ceil(Int, req_capacity * 1.25))
    end
end

# =========================================================================
# PARAMETER CASTING (Fully Parameterized)
# =========================================================================

"""
    param2svec(v::Real) -> Flux{1, 1, T}
    param2svec(v::NTuple{D, T}) -> Flux{D, 1, T}
    param2svec(v::Flux) -> v

A scalar parameter per direction (e.g. constant advection speeds) as a `Flux{D, 1, T}`, one 1-component state per
direction: `2.0` gives `[[2.0]]`, `(1.0, 2.0)` gives `[[1.0], [2.0]]`. A `Flux` is returned unchanged. The entries
of a tuple must have the same type.
"""
@inline param2svec(v::T) where {T <: Real} = SVector{1, SVector{1, T}}((SVector{1, T}(v),))
@inline param2svec(v::NTuple{D, T}) where {D, T <: Real} = SVector{D, SVector{1, T}}(ntuple(i -> SVector{1, T}(v[i]), Val(D)))

"""
    param2fvec(v::Real) -> Flux{1, 1, T}
    param2fvec(v::NTuple{D, NTuple{M, T}}) -> Flux{D, M, T}
    param2fvec(v::NTuple{D, Vector{T}}) -> Flux{D, NK, T}
    param2fvec(v::Vector{Vector{T}}) -> Flux{D, NK, T}
    param2fvec(v::Vector{T}) -> Flux{1, NK, T}

A vector parameter per direction as a `Flux`: entry `d` is the `State` of direction `d`, e.g.
`((1.0, 2.0), (3.0, 4.0))` gives `[[1.0, 2.0], [3.0, 4.0]]`. A scalar gives `D = M = 1`, a single `Vector` one
direction (`D = 1`). With `Vector`s the lengths `D` and `NK` (the length of the first inner vector, which all of
them must have) are runtime values, so these methods are not type stable: for setup code only.
"""
@inline param2fvec(v::NTuple{D, NTuple{M, T}}) where {D, M, T <: Real} = Flux{D, M, T}(ntuple(i -> State{M, T}(v[i]), Val(D)))
@inline param2fvec(v::T) where {T <: Real} = Flux{1, 1, T}(((v,),))

function param2fvec(v::NTuple{D, Vector{T}}) where {D, T <: Real}
    NK = length(v[1])
    return SVector{D}(ntuple(d -> SVector{NK, T}(v[d]), Val(D)))
end

function param2fvec(v::Vector{Vector{T}}) where {T <: Real}
    D = length(v)
    NK = length(v[1])
    return SVector{D}(ntuple(d -> SVector{NK, T}(v[d]), Val(D)))
end

function param2fvec(v::Vector{T}) where {T <: Real}
    NK = length(v)
    return SVector{1}((SVector{NK, T}(v),))
end

@inline param2svec(v::Flux{D, M, T}) where {D, M, T} = v

"""
    param2uvec(v) -> SVector

A state parameter as an `SVector` (a `State`): a scalar gives a 1-vector, a tuple is promoted to a common element
type (`(1, 2.0)` gives `SVector(1.0, 2.0)`), an `AbstractVector` keeps its element type, and an `SVector` is returned
unchanged.
"""
@inline param2uvec(v::T) where {T <: Real} = SVector{1, T}(v)
@inline param2uvec(v::Tuple) = SVector{length(v)}(promote(v...))   # (1, 2.0) → SVector{2, Float64}, not Real
@inline param2uvec(v::SVector) = v 
@inline param2uvec(v::AbstractVector) = SVector{length(v), eltype(v)}(v)

"""
    param2xvec(x) -> SVector

A position parameter as an `SVector` (a `Space`): a scalar gives a 1-vector, a tuple or an `AbstractVector` an
`SVector` with element type `eltype(x)`, and an `SVector` is returned unchanged. Unlike [`param2uvec`](@ref), the
entries of a tuple are not promoted: `(1, 2.0)` gives an `SVector{2, Real}`.
"""
@inline param2xvec(x::T) where {T <: Real} = SVector{1, T}(x)
@inline param2xvec(x::Tuple) = SVector{length(x), eltype(x)}(x)
@inline param2xvec(x::SVector) = x 
@inline param2xvec(x::AbstractVector) = SVector{length(x), eltype(x)}(x)

# --- NEW VELOCITY CASTING ---
# 1. Single scalar: D=1, M=1
@inline param2vel(v::Real, ::Type{TOut}=typeof(v)) where {TOut <: Real} = SVector{1, SMatrix{1, 1, TOut, 1}}((SMatrix{1, 1, TOut, 1}(TOut(v)),))

# 2. Tuple of scalars: D dimensions, M=1
@inline param2vel(v::NTuple{D, Real}, ::Type{TOut}=eltype(v)) where {D, TOut <: Real} = SVector{D, SMatrix{1, 1, TOut, 1}}(ntuple(d -> SMatrix{1, 1, TOut, 1}(TOut(v[d])), Val(D)))

# 3. Tuple of Tuples (Diagonals): D dimensions, M components
@inline function param2vel(v::NTuple{D, NTuple{M, Real}}, ::Type{TOut}=eltype(v[1])) where {D, M, TOut <: Real}
    # Constructs the diagonal M x M SMatrix strictly allocation-free
    SVector{D, SMatrix{M, M, TOut, M*M}}(ntuple(d -> 
        SMatrix{M, M, TOut, M*M}(ntuple(idx -> begin
            i = (idx - 1) % M + 1
            j = div(idx - 1, M) + 1
            i == j ? TOut(v[d][i]) : zero(TOut)
        end, Val(M*M))), 
    Val(D)))
end

# Fallback for already correct matrices
@inline param2vel(v::Velocity{D, M, T, L}, ::Type{TOut}=T) where {D, M, T, L, TOut} = v

# (documented on the binding: a docstring on an `@inline` method whose default argument depends on another argument
# is dropped by Julia's docsystem)
"""
    param2vel(v::Real, ::Type{TOut} = typeof(v)) -> Velocity{1, 1, TOut}
    param2vel(v::NTuple{D, Real}, ::Type{TOut} = eltype(v)) -> Velocity{D, 1, TOut}
    param2vel(v::NTuple{D, NTuple{M, Real}}, ::Type{TOut} = eltype(v[1])) -> Velocity{D, M, TOut}
    param2vel(v::Velocity, ::Type = T) -> v

Advection velocities as a `Velocity`, one `M × M` matrix per direction (the flux Jacobian of a linear advection
equation). A scalar gives `D = M = 1`, a tuple of `D` scalars one `1 × 1` matrix per direction, and a tuple of `D`
tuples of `M` speeds a diagonal `M × M` matrix per direction with the speeds of the components on the diagonal.
The entries are converted to `TOut`. A `Velocity` is returned unchanged (`TOut` is ignored).
"""
param2vel

# =========================================================================
# MATHEMATICAL BRANCHLESS SIMD HELPERS
# =========================================================================

"""
    math_max(a, b)
    math_min(a, b)

Branch-free maximum and minimum (scalars, or element-wise for vectors): `max`/`min`, which compile to
select instructions on CPUs and GPUs. Exact for every pair of floats, including `±Inf` and arguments of
very different magnitude (the former `0.5 (a + b ± |a − b|)` lost the smaller argument to cancellation,
overflowed and gave `NaN` for infinite arguments); a `NaN` argument gives `NaN`.
"""
@inline math_max(a::T, b::T) where {T <: Real} = max(a, b)
@inline math_min(a::T, b::T) where {T <: Real} = min(a, b)
@inline math_max(a::AbstractVector{T}, b::AbstractVector{T}) where {T} = max.(a, b)
@inline math_min(a::AbstractVector{T}, b::AbstractVector{T}) where {T} = min.(a, b)

"""
    sort_flux(f_i, f_j, F_i, F_j, dist_k)

Resolves the left and right state and flux interfaces required for numerical flux evaluation.
- Utilizes the spatial directionality of the distance vector `dist_k` to appropriately assign `f_i` and `f_j` to the left (`f_L`) or right (`f_R`) interface slots.
"""
@inline function sort_flux(f_i::State{M, T}, f_j::State{M, T}, F_i::Flux{D, M, T}, F_j::Flux{D, M, T}, dist_k::Space{D, T}) where {D, M, T}
    f_L = Flux{D, M, T}(ntuple(d -> dist_k[d] > zero(T) ? f_i : f_j, Val(D)))
    f_R = Flux{D, M, T}(ntuple(d -> dist_k[d] > zero(T) ? f_j : f_i, Val(D)))
    
    F_L = Flux{D, M, T}(ntuple(d -> dist_k[d] > zero(T) ? F_i[d] : F_j[d], Val(D)))
    F_R = Flux{D, M, T}(ntuple(d -> dist_k[d] > zero(T) ? F_j[d] : F_i[d], Val(D)))
    
    return f_L, f_R, F_L, F_R
end