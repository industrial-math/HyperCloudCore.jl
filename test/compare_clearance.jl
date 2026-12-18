# Run in each checkout with its own environment, then cmp the two output files.
# These samples exercise paths without an orthogonal wall within clearance.
using HyperCloudCore, StaticArrays, LinearAlgebra, Random

function sample_clearance(io, rng, ::Type{T}, ::Val{D}) where {T, D}
    point(a) = ntuple(_ -> T(a), Val(D))
    shape = Cuboid(point(0.4), point(0.6))
    surf = body_surface(shape, 0.033)
    box = Cuboid(point(0), point(1))
    R = one(SMatrix{D, D, T})
    for mode in (:free, :lock, :zero, :fixed)
        translate = mode == :lock ? ntuple(i -> i == 2, Val(D)) : mode != :fixed
        body = free_body(shape; mass = 1, center = point(0.5), rotate = true,
                         inertia = D == 2 ? 1 : R, translate,
                         clearance = mode == :zero ? 0 : 0.04).motion
        for i in 1:1000
            x = rand(rng, SVector{D, T})
            v = (rand(rng, SVector{D, T}) .- T(0.5)) .* SVector(body.translate)
            w = rand(rng, typeof(body.W0))
            normal = (0.5, rand(rng) + 0.08, rand(rng))
            plane = HalfSpace(Tuple(x .+ T(0.1)), ntuple(i -> T(normal[i]), Val(D)))
            rest = mode == :lock || isodd(i) ? plane : box
            for wi in (w, zero(w))
                step, kept = HyperCloudCore._keep_clearance(body, surf, rest, x, R, v, wi, T(0.01))
                println(io, join(bitstring.(vcat(step, kept))))
            end
        end
    end
end

open(only(ARGS), "w") do io
    rng = Random.seed!(39)
    for D in (2, 3), T in (Float32, Float64)
        sample_clearance(io, rng, T, Val(D))
    end
end
