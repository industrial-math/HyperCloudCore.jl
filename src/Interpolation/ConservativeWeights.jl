# An edge column of the linear constraints. An interior pair shares one oriented face
# vector, while a slot leaving the plain region has a free vector at its plain end.
struct _PlainEdge{P}
    i::Int
    j::Int
    ki::Int
    kj::Int
    ai::P
    aj::P
end

_no_projection(reason) = throw(ArgumentError("conservative_plain_weights: " * reason))

function _project_plain_weights!(dw, ok, pg::ParticleGrid{D, M, T}, role) where {D, M, T}
    n = pg.meta.N
    boundary = _host_copy(pg.core.is_boundary, n)
    plain = isnothing(role) ? .!boundary : .!boundary .& iszero.(_host_copy(role, n))
    any(plain) || return nothing
    fitted = _host_copy(ok, n)
    all(i -> fitted[i], findall(plain)) ||
        _no_projection("all plain particles need a cached linear divergence fit")

    ranges = _host_copy(pg.neighbor.ranges, n)
    slots = _last_live_slot(ranges)
    indices = _host_copy(pg.neighbor.indices, slots)
    distances = _host_copy(pg.neighbor.distances, slots)
    weights = _host_copy(dw, slots)
    x = _host_copy(pg.core.positions, n)
    volumes = _host_copy(pg.core.volumes, n)
    # Stable row and edge order, independent of the particle and neighbour order in
    # storage. The existing weights can still vary by rounding in their MLS sums.
    particles = sort!(findall(plain); by = i -> Tuple(x[i]))
    row = zeros(Int, n)
    row[particles] .= eachindex(particles)
    adjacency = r -> (row[indices[k]] for k in ranges[particles[r]] if plain[indices[k]])
    components = _mesh_components(adjacency, length(particles))
    # Working precision keeps the constraint residual small before rounding the
    # weights back to the cloud's storage type, including Float32 clouds.
    S = promote_type(T, Float64)
    h = S(pg.meta.max_dx)
    scales = S.(volumes) ./ h^(D - 1)
    all(i -> isfinite(scales[i]) && scales[i] > 0, particles) ||
        _no_projection("all plain particles need positive finite volumes")
    local_row = similar(row)
    for component in components
        sort!(component)
        for (r, k) in enumerate(component)
            local_row[particles[k]] = r
        end
        ids = particles[component]
        _project_plain_component!(weights, indices, ranges, distances, x, boundary, row,
                                  local_row, ids, scales, h, Val(D))
    end
    copyto!(dw, 1, weights, 1, length(weights))
    return nothing
end

function _project_plain_component!(weights, indices, ranges, distances, x, boundary, row,
                                    local_row, ids, scales, h::S, ::Val{D}) where {S, D}
    P = SVector{D + 1, S}
    edges = _PlainEdge{P}[]
    faces = SVector{D, S}[]
    # Store V c / h^(D-1) and d / h. The scaled first moment is V / h^D.
    linear_moment = vcat(zero(SMatrix{1, D, S, D}), one(SMatrix{D, D, S, D * D}))
    rhs = [(scales[i] / h) * linear_moment for i in ids]
    for (r, i) in enumerate(ids)
        slots = sort!(collect(ranges[i]); by = k -> Tuple(x[indices[k]]))
        for ki in slots
            j = indices[ki]
            kj = boundary[j] ? 0 : _reverse_slot(indices, ranges, j, i)
            (i == j || (!boundary[j] && iszero(kj))) &&
                _no_projection("plain particles need reciprocal interior neighbour lists")
            row[j] != 0 && row[j] < row[i] && continue
            d = distances[ki] / h
            ai = P(one(S), d...)
            face = scales[i] * weights[ki]
            if iszero(row[j])
                push!(edges, _PlainEdge(r, 0, ki, 0, ai, zero(P)))
            else
                dj = distances[kj] / h
                push!(edges, _PlainEdge(r, local_row[j], ki, kj, ai, -P(one(S), dj...)))
                face = (face - scales[j] * weights[kj]) / 2
            end
            push!(faces, face)
        end
    end
    _project_edge_vectors!(faces, edges, rhs, x[ids])
    # Check the moment equations and reciprocity again after rounding to the
    # stored slot type. Failed components never reach the grid's weight cache.
    stored = copy(rhs)
    pair_error = zero(S)
    for (e, f) in zip(edges, faces)
        vi = scales[ids[e.i]]
        weights[e.ki] = f / vi
        fi = vi * weights[e.ki]
        stored[e.i] -= e.ai * transpose(fi)
        if !iszero(e.j)
            vj = scales[ids[e.j]]
            weights[e.kj] = -f / vj
            fj = -vj * weights[e.kj]
            stored[e.j] -= e.aj * transpose(fj)
            pair_error = max(pair_error, norm(fi - fj))
        end
    end
    residual = max(pair_error, maximum(norm, stored))
    limit = _plain_residual_limit(eltype(eltype(weights)), rhs)
    residual <= limit ||
        _no_projection("stored weights did not satisfy the linear constraints (residual $residual, limit $limit)")
    return nothing
end

function _add_face_constraint!(y, e, f)
    y[e.i] += e.ai * transpose(f)
    iszero(e.j) || (y[e.j] += e.aj * transpose(f))
    return nothing
end

function _plain_normal_mul!(y, edges, p)
    fill!(y, zero(eltype(y)))
    for e in edges
        _add_face_constraint!(y, e, _plain_edge_correction(e, p))
    end
    return nothing
end

function _plain_edge_correction(e, p)
    z = transpose(p[e.i]) * e.ai
    return iszero(e.j) ? z : z + transpose(p[e.j]) * e.aj
end

_plain_residual_limit(::Type{T}, rhs) where {T} = 512eps(T) * max(one(T), maximum(norm, rhs))

function _plain_residual!(r, rhs, edges, faces)
    r .= rhs
    for (e, f) in zip(edges, faces)
        _add_face_constraint!(r, e, -f)
    end
    return maximum(norm, r)
end

# Partition by the widest axis and eliminate the interiors before the separator.
# The separator is built from actual graph edges, including any periodic wrap.
function _plain_elimination_order(positions, neighbours)
    order = Int[]
    right = falses(length(positions))
    function visit!(ids)
        if length(ids) <= 16
            append!(order, ids)
            return
        end
        lo = reduce((a, b) -> min.(a, b), (positions[i] for i in ids))
        hi = reduce((a, b) -> max.(a, b), (positions[i] for i in ids))
        axis = argmax(hi - lo)
        sort!(ids; by = i -> (positions[i][axis], i))
        nleft = length(ids) ÷ 2
        upper = view(ids, nleft+1:length(ids))
        right[upper] .= true
        for i in view(ids, 1:nleft), j in neighbours[i]
            right[j] = false
        end
        rest = filter(i -> right[i], upper)
        separator = filter(i -> !right[i], upper)
        right[upper] .= false
        resize!(ids, nleft)
        visit!(ids)
        visit!(rest)
        append!(order, separator)
        return
    end
    visit!(collect(eachindex(positions)))
    return order
end

# Left-looking block Cholesky of AA'. Keep only the original upper triangle and
# the filled columns of L. The elimination tree gives the blocks needed in each
# row of L, including fill absent from the original neighbour graph.
function _plain_factor(edges, diag, order)
    B = eltype(diag)
    S = eltype(B)
    n = length(order)
    perm = invperm(order)
    upper = [Tuple{Int, B}[] for _ in order]
    for e in edges
        iszero(e.j) && continue
        i, j = perm[e.i], perm[e.j]
        block = e.ai * transpose(e.aj)
        if i > j
            i, j = j, i
            block = transpose(block)
        end
        push!(upper[j], (i, block))
    end
    parent = zeros(Int, n)
    ancestor = zeros(Int, n)
    for k in 1:n, (i, _) in upper[k]
        while i != 0 && i < k
            next = ancestor[i]
            ancestor[i] = k
            iszero(next) && (parent[i] = k)
            i = next
        end
    end
    rows = [Int[] for _ in order]
    cols = [B[] for _ in order]
    invlower = Vector{B}(undef, n)
    seen = zeros(Int, n)
    reach = Int[]
    work = zeros(B, n)
    fill_count = 0
    for k in 1:n
        empty!(reach)
        seen[k] = k
        for (i, a) in upper[k]
            work[i] += a
            while seen[i] != k
                push!(reach, i)
                seen[i] = k
                i = parent[i]
            end
        end
        sort!(reach)
        fill_count += length(reach)
        # Bound host scratch for dense or wide 3-D components.
        fill_count <= 128n || return nothing
        # A tiny shift stabilises singular pivots. It acts only in the solver;
        # iterative refinement and certification use the unshifted constraints.
        a = diag[order[k]]
        pivot = a + (8eps(S) * maximum(abs, a)) * one(B)
        for j in reach
            t = invlower[j] * work[j]
            work[j] = zero(B)
            for (i, l) in zip(rows[j], cols[j])
                work[i] -= l * t
            end
            pivot -= transpose(t) * t
            push!(rows[j], k)
            push!(cols[j], transpose(t))
        end
        F = cholesky(Symmetric(pivot); check = false)
        issuccess(F) || return nothing
        invlower[k] = inv(F.L)
    end
    return (; order, rows, cols, invlower)
end

function _plain_direct_solve!(λ, r, work, factor)
    (; order, rows, cols, invlower) = factor
    work .= view(r, order)
    for j in eachindex(work)
        v = work[j] = invlower[j] * work[j]
        for (i, l) in zip(rows[j], cols[j])
            work[i] -= l * v
        end
    end
    for j in reverse(eachindex(work))
        v = work[j]
        for (i, l) in zip(rows[j], cols[j])
            v -= transpose(l) * work[i]
        end
        work[j] = transpose(invlower[j]) * v
    end
    λ[order] .= work
    return nothing
end

function _plain_cg_solve!(λ, r, work, edges, diag, tolerance)
    invdiag = map(diag) do m
        F = cholesky(Symmetric(m); check = false)
        issuccess(F) || _no_projection("rank-deficient local linear constraints")
        inv(F)
    end
    z = invdiag .* r
    p = copy(z)
    fill!(λ, zero(eltype(λ)))
    rr = dot(z, r)
    for iteration in 1:(2 * length(r) * size(first(r), 1))
        _plain_normal_mul!(work, edges, p)
        denom = dot(p, work)
        isfinite(denom) && denom > 0 || return iteration
        α = rr / denom
        λ .+= α .* p
        r .-= α .* work
        maximum(norm, r) <= tolerance && return iteration
        z .= invdiag .* r
        next = dot(z, r)
        p .= z .+ (next / rr) .* p
        rr = next
    end
    return 2 * length(r) * size(first(r), 1)
end

# Each correction is in the range of A', so a feasible result is the
# minimum-norm change to the original antisymmetric face vectors.
function _project_edge_vectors!(faces, edges, rhs, positions)
    r = similar(rhs)
    S = eltype(eltype(r))
    limit = _plain_residual_limit(S, rhs)
    tolerance = limit / 8
    residual = _plain_residual!(r, rhs, edges, faces)
    residual <= tolerance && return nothing
    isempty(edges) && _no_projection("plain particles need neighbours")
    diag = fill(zero(first(edges).ai * transpose(first(edges).ai)), length(r))
    neighbours = [Int[] for _ in r]
    for e in edges
        diag[e.i] += e.ai * transpose(e.ai)
        if !iszero(e.j)
            diag[e.j] += e.aj * transpose(e.aj)
            push!(neighbours[e.i], e.j)
            push!(neighbours[e.j], e.i)
        end
    end
    order = _plain_elimination_order(positions, neighbours)
    factor = _plain_factor(edges, diag, order)
    λ, work = similar(r), similar(r)
    iterations = 0
    for _ in 1:4
        if factor === nothing
            iterations += _plain_cg_solve!(λ, r, work, edges, diag, tolerance)
        else
            _plain_direct_solve!(λ, r, work, factor)
            iterations += 1
        end
        for (k, e) in enumerate(edges)
            faces[k] += _plain_edge_correction(e, λ)
        end
        residual = _plain_residual!(r, rhs, edges, faces)
        residual <= limit && break
    end
    @debug "Conservative plain weights projection" particles=length(r) method=(factor === nothing ? :cg : :cholesky) iterations residual
    residual <= limit ||
        _no_projection("projection did not satisfy the linear constraints (residual $residual, limit $limit)")
    return nothing
end
