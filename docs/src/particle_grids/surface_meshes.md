# Surface Meshes

A region bounded by a tagged surface mesh, typically exported from CAD (a converter writes the triangles, one tag per
CAD face, and optionally the CAD normals and curvatures at the vertices or the curvatures at the element corners), is a shape like any other: a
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

The method assumes closed, consistently oriented boundaries without self-intersections or contact between
components. The constructors check the conditions below and report detected defects in [`MeshDefectError`](@ref)
with counts and up to five locations each.

| Check | 3-D | 2-D |
|---|---|---|
| closed and consistently oriented | two triangles per edge, one in each direction, and one connected link per used vertex | each used vertex ends one segment and starts one |
| component orientation | triangles face out of solids and into cavities, alternating with nesting depth | outer loops run counter-clockwise, cavity loops clockwise, alternating with nesting depth |
| valid elements | distinct triangles with distinct vertices and adequate area | distinct segments of nonzero length |
| valid coordinates, tags and CAD data | finite vertices, positive integer tags, finite nonzero CAD normals and finite symmetric curvature matrices (one per vertex or one per triangle corner, not both) | same, with scalar curvatures (per vertex or per segment end) |

A triangle's edge cross product must have norm greater than `sqrt(32eps(T))` times the squared length of its longest
edge. This limits the longest edge to less than 512 times its corresponding altitude in Float32, including
for elements in thin plates. Squared cross products and squared segment lengths must be finite and at least
`floatmin(T)`. These local checks limit uncertainty and guard against underflow in projection and curvature
calculations. Repair overlapping components and self-intersections in the converter. Nesting validation
checks bounding boxes for each pair of components and evaluates winding only for possible containers. The mesh's walls must be thicker than the stencil (about five particle spacings)
because neighbours can otherwise cross the wall.

## Distance, normals, tags, curvature

- **Distance.** The bounding-volume tree computes closest-point distances to floating-point precision. Membership
  usually follows the closest feature's angle-weighted pseudonormal (Bærentzen and Aanæs). When round-off
  ties disagree on the sign, the tree supports an independent ray parity test with exact predicates for
  ambiguous crossings. Membership near zero is sensitive to rounding in the mesh and query coordinates.
- **Normals.** Away from the surface, [`boundary_normal`](@ref) follows the displacement to the closest point
  used for the signed distance. At a point with multiple closest projections it uses one of those projections.
  At zero distance it uses the feature pseudonormal. The normal a ghost is reflected in
  ([`boundary_face_normal`](@ref)) interpolates the corner normals on smooth patches. A connected
  fan of facets at a vertex shares one angle-weighted corner normal. A supplied CAD normal takes precedence when it
  agrees with every facet in the fan within the crease angle. In HyperCloud's Euler run past a polygonal disc
  (Mach 0.34, radius 0.15, 12 620 particles, `t = 0.6`), the largest density differences from the [`Ball`](@ref)
  run for 128 / 512 / 2048 segments were 6.58e-3 / 1.62e-3 / 3.18e-4 using segment normals and
  9.39e-4 / 1.48e-4 / 3.19e-5 using interpolated ones.
- **Feature edges** separate elements with different tags or normals differing by more than `crease_angle`
  (30° by default). At a feature, the face the point is farthest outside of supplies the tag and face normal.
  Incident planes with round-off-equal offsets use the lowest tag. On one connected boundary, equally near
  walls with comparable plane offsets can also tie at a re-entrant corner or inside a solid. The comparison
  uses the nearest projection for a planar face and scales its tolerance with the query coordinate along
  each face normal. Internal diagonals share the face's tolerance. At equal squared distances on disconnected
  boundaries, the component whose first element appears earliest in the input wins, like the first piece in
  a CSG union. Renumbering tags leaves the component choice unchanged.

  The distance and its normal use a closest displacement. When tied mesh walls have separate projections,
  snapping and reflection can use the selected wall's projection and plane offset. Clamped projections
  on the same oriented plane within round-off share one wall. CSG shapes and mesh extrusions use the
  selected projection only on their exposed boundary to round-off, and refine the wall projection
  otherwise. A reflection that lands outside the fluid falls back to the original lattice point.
  Extruded polylines also consider separate side and cap projections at an interior rim tie.
  At such ties an analytic cuboid computes the ghost offset from its minimum signed distance,
  so matching tags can accompany different offsets.

  A cuboid uses its local axes to scale the tolerance, and a rotated cuboid evaluates the query in those axes.
  Baking a rotation into the vertices rounds the recovered planes, which can move a query across a boundary or
  a tie threshold. For a nonzero rotation center, a wrapped cuboid still uses the original coordinate origin in
  its local frame. A baked mesh projects world coordinates. Baking a translation likewise changes the coordinate
  scale used in the tie test, even when the translated vertices are exact. A `Translated` wrapper keeps that
  test in the original coordinates. Use distinct face tags before applying `Tagged` if faces need a priority
  and share the same boundary condition.
- **Curvature** ([`boundary_hessian`](@ref), `WallPoint.hessian`): the finite differences that serve analytic shapes
  return zero on facets, so a mesh brings its own. From the CAD (`curvatures`: 3-D one symmetric matrix per vertex,
  `κ₁ d₁ d₁' + κ₂ d₂ d₂'`; 2-D one number per vertex) interpolated over the element. Smooth vertices,
  including smooth tag seams, can use a CAD sample when any supplied normal agrees with the corner fan.
  At a geometric crease a vertex sample is ambiguous, so each incident patch uses its own estimate.
  Each triangle fits a shape operator
  to its corner normals (Rusinkiewicz). Each polyline segment uses the measured change of normal per unit
  length at smooth ends and borrows the other end's curvature at a feature vertex without usable CAD data,
  with zero when neither end has a sample. The test spheres and tori had median mean-curvature errors of
  1–3 %. With `smooth_normals = false` the curvature stays in the facet or segment tangent basis.
- **Curvature per element corner** (`corner_curvatures`, instead of `curvatures`): one value per triangle corner (a
  symmetric matrix, corner `c` of triangle `f` at `3(f - 1) + c`) or per segment end (a number, `2s - 1` the start and
  `2s` the end of segment `s`), each evaluated on the element's own CAD face. The element interpolates its own corners
  everywhere (the crease angle, the CAD normals and `smooth_normals` don't change that), so a vertex on a tangent seam
  carries one value per side. One value per vertex can't: where a flat face meets a fillet, it puts curvature on the
  flat face or removes it from the fillet. On CAD meshes of a cylinder with filleted rims and of a bracket with fillets
  (gmsh and OCC tessellations, 1–4 mm elements) the 95th percentile of the relative curvature error on curved faces
  went from 2.5–194 % with the vertex values to 0.5–4 %, and the false curvature on the flat faces next to the fillets
  (95th percentile up to 0.16 /mm, the fillets have 0.33 /mm) is gone where the closest triangle lies on the flat face. The CAD normals stay per vertex: they are continuous
  across a tangent seam. At a crease the vertex has one normal per fan (the triangles between two sharp edges; in 2-D
  each segment): a fan keeps the supplied vertex normal if it lies within the crease angle of every facet normal in
  that fan, and otherwise uses the angle-weighted average of its facet normals (in 2-D the segment's own normal).
  At a convex corner, a separated ghost uses the selected face when its reflection along that normal
  has positive distance beyond round-off.
- **Volume, centroid, inertia** are those of the polyhedron (polygon), used by [`shape_volume`](@ref), the domain
  volume and [`free_body`](@ref). Integration uses component-local coordinates and combines the signed
  moments of these components. Unused vertices do not contribute.

## Cost

Every query runs on the host (see [Not yet on the device](@ref)). The table reports the median of four
independent measurements, each the median of three warmed runs, on Float64 sphere meshes with Julia 1.13.5,
three Julia threads and one BLAS thread. The wall band is within `0.1r` of the sphere, and the deep interior
samples lie within `0.2r` of its centre. Sampled distance and wall queries allocated no memory. An ambiguous
ray crossing can allocate for exact arithmetic.

| Triangles | Wall band | Deep interior | Centre | Mesh build | Allocated during build |
|---:|---:|---:|---:|---:|---:|
| 1,280 | 0.52 µs | 15.4 µs | 16.8 µs | 0.0024 s | 2.84 MB |
| 20,480 | 1.16 µs | 74.0 µs | 311 µs | 0.047 s | 48.9 MB |
| 327,680 | 3.27 µs | 344 µs | 6.01 ms | 0.863 s | 747 MB |

The grid classifies the lattice and makes additional distance, tag and wall-geometry queries for placement and
reflection. Triangle surfaces can classify points in a conservative ball about the centroid without visiting the
tree. Ray parity certifies the centroid and the distance to the facet boxes bounds the radius. In the 327,680-triangle
case with 24 intervals per diameter, the cache reduced grid construction from 1.266 s to 0.986 s, medians of
three warmed runs with identical particle and wall arrays. Domain volume can be analytic for a single mesh.
If the shape uses the fallback integration, for example a box with a mesh subtracted, it evaluates signed distance
at roughly two million sample points by default. In one measured box-minus-sphere case with 20,480 triangles,
volume integration took 9.6 s.

## Reference

```@autodocs
Modules = [HyperCloudCore]
Pages   = ["SurfaceMeshes.jl"]
Private = false
```
