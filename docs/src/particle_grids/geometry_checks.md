# Geometry preflight

Call [`check_geometry`](@ref) on a [`GeometricDomain`](@ref) before constructing
the particle cloud. Use the intended particle spacing and the support radius of
the weight function, in the same units as the geometry.

```julia
report = check_geometry(geom, (0.02, 0.02), 0.05)
show(stdout, MIME"text/plain"(), report)
```

The check is a silent host query at time zero. It samples the interiors of
[`PolylineShape`](@ref), [`TriangleSurface`](@ref), and [`Cuboid`](@ref)
facets, including their centroids. Sampling targets the smallest axis spacing.
Probes on both sides of each sample reveal which surfaces are exposed in the
composed domain. CSG, tag maps, translations, rotations and moving poses
follow the domain's geometry. The report preserves both the input facet tag
and the final domain tag.

## Thresholds

Here `h = maximum(dx)` and `R` is the support radius. A warning identifies a
width that warrants checking against the eventual particle layout. Info
findings include wider potential hazards and shape or tessellation measurements.

| Code | Default limit and severity | Basis |
|:--|:--|:--|
| `thin_solid` | Thickness ≤ 2R, info | A ghost in the middle can see fluid on both sides. With R = 2.5h, aligned ribs shared ghosts through 4.5h and none at 5h. At R = 3.5h they still shared at 6h. A half-spacing shift changed the counts. |
| `thin_solid_direct` | Thickness ≤ R, warning | A direct fluid pair can straddle the solid. At R = 2.5h the aligned 2h rib admitted 315 direct pairs and the 3h rib admitted zero. |
| `fluid_gap` | Width ≤ R, warning. Through 2R, info | At widths h and 2h the measured quadratic design ranks were 6/10 and 9/10. Rank reached 10/10 at 3h in that slot. The 2R advice band is a heuristic. |
| `small_patch` | Exposed measure < h^(D−1), info | One lattice face's measure is a heuristic. At h = 4 mm eight of 21 bracket tags lacked ghosts. At 2 mm two did. Each connected sampled patch with a constant leaf and final tag is estimated separately. This includes hole boundaries and regions separated by clipping within one facet. |
| `small_radius` | Smooth radius of curvature < 3h, info | A measured curved channel had ghosts with opposite radial neighbours at ρ/h = 1.25, 2 and 2.5, and zero at 3. The threshold is empirical. Corner curvature comes from CAD corner data when available or the mesh's smooth-fan estimates. Crease angles do not contribute curvature. |
| `chord_sag` | Estimated sag > 0.1h, info | The tolerance is a heuristic. The estimator uses the edge-direction curvature times chord length squared divided by eight. A polygon of radius 10h with 16, 24 and 32 sides has exact sag of about 0.192h, 0.086h and 0.048h. |
| `longest_edge` | Reports longest edge/h, info | A long flat edge can represent a plane exactly. |
| `sampling_limit` | At most 32 subdivisions per triangle edge, info | Caps the number of quadrature samples at 1,024 per triangle, plus a centroid probe when needed. Affected facets can have sampling pitch larger than requested. |
| `unresolved_probe` | Probe step ≤ one eighth of the smaller of the finest spacing and R, warning | A two-sided probe must move a representable distance and distinguish the face from nearby walls. |
| `float32_conditioning` | Reports longest edge / altitude in Float32, info | The mesh constructor's existing limit is 1/√(32eps(T)). At Float32 the limit is 512. The tested bracket reached 526 and was rejected, while the channel reached 433 and the vessel 32. |

The ray starts from each exposed sample along the outward fluid normal and
its reverse. Starting into the solid probes thickness. Starting into the
fluid probes gaps. The first exposed hit must have an opposing normal with
dot product ≤ −0.9. Hidden faces are skipped. An intervening exposed
oblique face or a facet that shares a vertex with the source ends the query
without a width. The radius and gap limits can be adjusted with
[`GeometryOptions`](@ref).

## Check the snapped cloud

`check_geometry(pg)` runs the surface pass at the grid's boundary time and
inspects the active range of the host grid. It reports the number of ghosts
carrying each tag and how many have an interior neighbour. An exposed tag with
zero active ghosts produces `:no_active_ghosts`. Several exposed patches
sharing a final tag produce `:ambiguous_merged_tag` advice. The number of
ghosts carrying a merged tag cannot show which patch each ghost serves.
After a complete surface scan, a mapped tag absent from the exposed region
and the snapped cloud produces advisory information.

| Code | What the grid measured |
|:--|:--|
| `direct_solid_link` | An interior neighbour segment enters and leaves solid through opposing exposed faces. The check can trace the segment from either endpoint. |
| `unresolved_grid_probe` | A segment tolerance or exposure probe exceeds the local resolution. The grid pass reports `unresolved` and strict setup raises an error. |
| `shared_ghost` | A ghost-to-fluid link exits a face opposing the ghost's stored outward normal. Links within 0.01h of the support cutoff give `shared_ghost_marginal` advice. This tolerance is a heuristic. |
| `mirror_crossing` | A mirror target overshoots an opposing wall. |
| `mirror_rank` | The donor and its interior neighbours lack full polynomial rank at the requested degree. The check uses per-axis spacing and pivoted QR with relative tolerance `max(samples, terms) * eps(T)`. |
| `mirror_degree_fallback` | The `MirrorBC` fit at build time uses a lower degree at a suspect mirror. A rank-deficient stencil can sometimes return the requested degree. |

Each link is counted once per diagnostic, and representative locations include
the corresponding particle indices. The width samples narrow the search to
nearby bins for direct pairs and for the fit checks in narrow gaps. Shared ghosts
and mirror overshoots also trigger a fit check for the affected `MirrorBC`.
The fit degree defaults to the condition's degree. Override it with
`GeometryOptions(fit_degree = 2)` to diagnose a different degree without changing
the boundary condition. The degree diagnostic uses the direct boundary fit
with the wall state requested by the boundary operator. Block reconstruction
can check reproduction at the wall as well.

`ParticleGrid` defaults to `geometry_check = :warn` for mesh trees. Every CAD
grid build runs the host preflight, including existing configurations, and
logs one summary if there are warnings. Set `geometry_check = :off` to skip
the additional setup time. Use `geometry_check = :strict` to stop with a
[`GeometryCheckError`](@ref) on warnings, including unresolved probes. Pass `geometry_options = GeometryOptions(...)` to
change thresholds. [`build_particle_grid`](@ref) stores the report under
`context[:GeometryReport]` before device transfer. The check runs on host arrays.

## Coverage and limitations

The report records screened leaves, sampled and exposed counts, and the final
tags observed at exposed samples. Width
finding counts are directed sample hits. Curvature, sag, edge and conditioning
counts are facets, while patch counts are connected patches. Examples are
ordered from worst measurement and contain world-space coordinates, leaf IDs
in tree traversal order, and input facet IDs. A box uses its axis-face tag as
its facet ID. The domain window bounds box-face sampling, including for boxes
used to clip another shape.

Unsupported leaves mark the geometry as not screened and disable width
measurements because unknown surfaces can interrupt the rays. The report can
still include measurements and tag counts from exposed supported leaves.
Surface widths stop at periodic seams. Grid links use minimum images and
check the portions of the segment on each side of a seam. Corner ties and ghost snapping
use the usual grid construction rules.

Sampling can miss a small or oblique feature, an acute wedge, or a clipped
patch that falls between probes. Patch measures use sampled quadrature.
Adjacent exposed sample cells with matching tags are joined across mesh
edges when the shared boundary is exposed. Clipping that falls between
samples can still change the inferred connectivity.

Curvature and tessellation metrics describe the whole facet when any part of
it is sampled as exposed. Probe size accounts for roundoff in the facet
normal direction. When the initial probe steps across a nearby opposite
face, the check tries a shorter representable step. Coverage reports
`unresolved` when it cannot reliably place the probe. Moving the geometry
closer to the origin or using higher precision can help when coordinate
roundoff limits the probe. Coverage reports `sampling_limited` when a
triangle reaches the subdivision cap.
Geometry already lost during CAD conversion is invisible to this check.
Mesh constructors retain their topology, orientation and conditioning checks
and assume the input is free of self-intersections. They catch some
self-intersections indirectly and can accept others, such as a self-crossing
five-point star. Reports from the surface-only query mark the grid pass as
pending.

```@docs
check_geometry
GeometryOptions
GeometryReport
GeometryCheckError
```
