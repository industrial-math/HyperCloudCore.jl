# Use the stored geometry from real particle grids. Select ghosts for which the
# distance gradient visibly differs from the face normal.
function _check_wall_faces(shape::AbstractShape{D, T}, h, at_corner) where {D, T}
    pg = ParticleGrid(GeometricDomain(shape), ntuple(_ -> h, D), ExponentialWeightFunction(one(T), T(2.5) * h), 1)
    c = pg.core
    motion = HyperCloudCore.GhostMotion(Val(D), T)
    count = 0
    max_error = zero(T)
    for i in 1:pg.meta.N
        x = c.positions[i]
        c.is_boundary[i] && at_corner(x) || continue
        _, n, tag, _, nf = boundary_probe(shape, x)
        norm(n - nf) > T(0.15) || continue
        w = HyperCloudCore._ghost_wall_point(i, c.positions, c.normals, c.wall_distances, c.wall_curvatures, motion)
        max_error = c.tags[i] == tag ? max_error : T(Inf)
        max_error = max(max_error, norm(w.normal - nf))
        count += 1
    end
    @test count > 0
    @test max_error < 64eps(T)
end
