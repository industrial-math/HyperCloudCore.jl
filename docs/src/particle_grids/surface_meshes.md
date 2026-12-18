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

The sign of the distance is taken from the angle-weighted pseudonormal of the closest feature (face, edge or vertex;
Bærentzen and Aanæs), which is exact on a closed, consistently and outward oriented mesh and wrong somewhere
otherwise. The constructors therefore check, and refuse a mesh that fails with a [`MeshDefectError`](@ref) listing every
kind of defect with its count and up to five locations:

| Check | 3-D | 2-D |
|---|---|---|
| closed | every edge belongs to exactly two triangles | every vertex ends one segment and starts one |
| consistent orientation | every edge is used once in each direction | (the same) |
| outward | enclosed volume > 0 (triangles counter-clockwise seen from outside) | enclosed area > 0 (outer loops counter-clockwise, holes clockwise) |
| no degenerate elements | no repeated vertex, no zero area | no zero length |
| tags | ≥ 1 | ≥ 1 |

Several closed components (a body with a hole through it, several bodies) are fine. Meshes with holes, overlapping
components or self-intersections need another sign (the generalized winding number), which is not implemented: repair
them in the converter. The mesh's walls must be thicker than the stencil (about five particle spacings): the neighbour
search has no line-of-sight test, so thinner walls leak.

## Distance, normals, tags, curvature

- **Distance:** exact, through a bounding-volume tree (axis-aligned boxes, median splits, a deterministic build), so
  the cloud and the wall geometry follow the facets. A lattice point on a facet has distance 0 and is interior,
  as on a `Cuboid` face.
- **Normals:** [`boundary_normal`](@ref) is the gradient of the distance (the facet normal in front of a facet, the
  direction to the closest edge or vertex elsewhere), which keeps the wall points exact. The normal a ghost is
  reflected in ([`boundary_face_normal`](@ref)) is, on a smooth patch, the corner normals interpolated over the
  closest element: with facet normals the error of a flow past a curved wall is first order in the facet angle.
  Measured with HyperCloud's Euler runner (Mach 0.34 past a disc of radius 0.15 in a channel, 12 620 particles,
  `t = 0.6`), the largest density difference to the run past the `Ball` at 128 / 512 / 2048 segments: 5.7e-3 /
  1.6e-3 / 3.2e-4 with facet normals, 9.4e-4 / 1.5e-4 / 3.1e-5 with interpolated ones. The corner normals are the CAD's (`normals`, one per
  vertex, where they lie within the crease angle of the element) or the angle-weighted average of the facet normals
  of the patch.
- **Feature edges** separate patches: edges (2-D: vertices) between elements of different tags or turning by more
  than `crease_angle` (default 30°). Behind a feature the element the point is farthest outside of names the tag and
  the face normal, with the lowest tag winning a tie, the rule of [`Cuboid`](@ref): a box given as 12 triangles
  tags every point as the `Cuboid` does, the edges and corners of the ghost band and the bisecting planes
  included. A CSG of boxes decides those ties by the first piece instead, so an L-shaped prism as a mesh and as a
  difference of boxes give different tags to the ghosts equally far outside two faces (and the same everywhere else).
- **Curvature** ([`boundary_hessian`](@ref), `WallPoint.hessian`): the finite differences that serve analytic shapes
  return zero on facets, so a mesh brings its own. From the CAD (`curvatures`: 3-D one symmetric matrix per vertex,
  `κ₁ d₁ d₁' + κ₂ d₂ d₂'`; 2-D one number per vertex) interpolated over the element, else a shape operator per
  triangle fitted to its corner normals (Rusinkiewicz), in 2-D the turning angle per length at the vertices
  (median errors of the mean curvature 1–3 % on the test spheres and tori; exact on a regular polygon).
  `smooth_normals = false` turns the interpolated normals off (the ghosts are reflected in the facets) and keeps the
  curvature: without it a slip wall misses the curvature term, an error that does not shrink with the facets (7e-2 in
  the density of HyperCloud's Euler run past a disc at 128 to 2048 segments, against 9e-4 to 3e-5 with it).
- **Volume, centroid, inertia** are those of the polyhedron (polygon), used by [`shape_volume`](@ref), the domain
  volume and [`free_body`](@ref).

## Cost

Every query runs on the host, like every shape (see [Not yet on the device](@ref)). Measured on
one thread (closest point and sign, no allocation; Float32 the same):

| Mesh | in the wall band (‖φ‖ < 0.1 r) | far inside (‖x‖ < 0.2 r, the worst case: every facet nearly equidistant) | build |
|---|---|---|---|
| sphere, 1 280 triangles | 0.56 µs | 14 µs | |
| sphere, 20 480 triangles | 1.2 µs | 63 µs | 0.06 s |
| sphere, 327 680 triangles | 3.9 µs | 300 µs | 0.9 s |
| torus, 131 072 triangles | 1.1 µs | | |
| polygon, 128 / 2 048 / 32 768 segments | 0.13 / 0.29 / 0.92 µs | | |

The grid build makes one query per lattice point of the canvas and a few per particle near the wall; points deep
inside a large curved body are the expensive ones.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["SurfaceMeshes.jl"]
Private = false
```
