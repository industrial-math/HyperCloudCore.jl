# Surface Meshes

A region bounded by a tagged surface mesh, typically exported from CAD (a converter writes the triangles, one tag per
CAD face, and optionally the CAD normals and curvatures at the vertices), is a shape like any other: a
[`TriangleSurface`](@ref) in 3-D, a [`PolylineShape`](@ref) in 2-D. Both are built from plain arrays; reading files is
left to the physics package. They are leaves of the CSG tree, so they combine with the analytic shapes, move and
become free bodies as those do:

```julia
# a body given as a closed triangle mesh, as an obstacle in a box: its tags 1-k become 7-(k+6)
body  = TriangleSurface(vertices, triangles; tags = face_ids)      # 3 × nv matrix, 3 × nt matrix (or vectors)
shape = Cuboid((-1.0, -1.0, -1.0), (2.0, 1.0, 1.0)) - Tagged(body, t -> t + 6)
geom  = GeometricDomain(shape; bc_map = ...)

# 2-D: a profile as a closed polygon, counter-clockwise
profile = PolylineShape(points, [(k, mod1(k + 1, n)) for k in 1:n])
```

## What the mesh must be

The closest feature's angle-weighted pseudonormal (Bærentzen and Aanæs) gives the sign of the distance.
The method assumes closed, consistently oriented boundaries without self-intersections or contact between
components. The constructors check the conditions below and report detected defects in [`MeshDefectError`](@ref)
with counts and up to five locations each.

| Check | 3-D | 2-D |
|---|---|---|
| closed and consistently oriented | two triangles per edge, one in each direction, and one connected link per used vertex | each used vertex ends one segment and starts one |
| component orientation | triangles face out of solids and into cavities, alternating with nesting depth | outer loops run counter-clockwise, cavity loops clockwise, alternating with nesting depth |
| valid elements | distinct triangles with distinct vertices and adequate area | distinct segments of nonzero length |
| valid coordinates, tags and CAD data | finite vertices, positive integer tags, finite nonzero CAD normals and finite symmetric curvature matrices | same, with scalar curvatures |

A triangle's edge cross product must have norm greater than `sqrt(32eps(T))` times the squared length of its longest
edge. Squared cross products and squared segment lengths must be finite and at least `floatmin(T)`.
These checks limit uncertainty and guard against underflow in closest-feature and curvature calculations. Repair overlapping components and
self-intersections in the converter. The constructors check nesting orientation for closed components and assume
their boundaries are disjoint. The mesh's walls must be thicker than the stencil (about five particle spacings)
because neighbours can otherwise cross the wall.

## Distance, normals, tags, curvature

- **Distance.** The bounding-volume tree computes closest-point distances to floating-point precision. Membership
  near zero is sensitive to rounding in the mesh and query coordinates.
- **Normals.** [`boundary_normal`](@ref) is the signed-distance gradient where it is defined. The normal a ghost is
  reflected in ([`boundary_face_normal`](@ref)) interpolates the corner normals on smooth patches. A connected
  fan of facets at a vertex shares one angle-weighted corner normal. A supplied CAD normal takes precedence when it
  agrees with every facet in the fan within the crease angle. In HyperCloud's Euler run past a polygonal disc
  (Mach 0.34, radius 0.15, 12 620 particles, `t = 0.6`), the largest density differences from the [`Ball`](@ref)
  run for 128 / 512 / 2048 segments were 6.58e-3 / 1.62e-3 / 3.18e-4 using segment normals and
  9.39e-4 / 1.48e-4 / 3.19e-5 using interpolated ones.
- **Feature edges** separate elements with different tags or normals differing by more than `crease_angle`
  (30° by default). At a feature, the face the point is farthest outside of supplies the tag and face normal.
  When closest candidates agree on which side of the mesh the point lies, the lowest tag wins round-off ties.
  At equal distances a CSG of two boxes can pick
  a different tag because it gives the first piece priority.
- **Curvature** ([`boundary_hessian`](@ref), `WallPoint.hessian`): the finite differences that serve analytic shapes
  return zero on facets, so a mesh brings its own. From the CAD (`curvatures`: 3-D one symmetric matrix per vertex,
  `κ₁ d₁ d₁' + κ₂ d₂ d₂'`; 2-D one number per vertex) interpolated over the element, else a shape operator per
  triangle fitted to its corner normals (Rusinkiewicz), in 2-D the turning angle per length at the vertices
  (median errors of the mean curvature 1–3 % on the test spheres and tori; exact on a regular polygon).
  With `smooth_normals = false`, ghosts use the selected facet or segment normal and retain the wall curvature
  in that face's tangent basis. A rim ghost uses the curvature of its selected face.
- **Volume, centroid, inertia** are those of the polyhedron (polygon), used by [`shape_volume`](@ref), the domain
  volume and [`free_body`](@ref).

## Cost

Every query runs on the host (see [Not yet on the device](@ref)). The table shows medians of three warmed runs
on Float64 sphere meshes with Julia 1.13.5, three Julia threads and one BLAS thread. The wall band is within
`0.1r` of the sphere, and the deep interior samples lie within `0.2r` of its centre. Sampled distance and wall
queries allocated no memory.

| Triangles | Wall band | Deep interior | Centre | Mesh build | Allocated during build |
|---:|---:|---:|---:|---:|---:|
| 20,480 | 1.30 µs | 72.9 µs | 337 µs | 0.048 s | 49 MB |
| 327,680 | 4.92 µs | 358 µs | 6.77 ms | 0.886 s | 747 MB |

The grid classifies the lattice and makes additional distance, tag and wall-geometry queries for placement and
reflection. Triangle surfaces can classify points in a conservative ball about the centroid without visiting the
tree when the centroid is inside. In the 327,680-triangle case with 24 intervals per diameter, the cache
reduced grid construction from 1.394 s to 1.006 s with identical particle and wall arrays. Domain volume can be
analytic for a single mesh. If the shape uses the fallback
integration, for example a box with a mesh subtracted, it evaluates signed distance at roughly two million
sample points by default. In one measured box-minus-sphere case with 20,480 triangles, volume integration took 9.6 s.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["SurfaceMeshes.jl"]
Private = false
```
