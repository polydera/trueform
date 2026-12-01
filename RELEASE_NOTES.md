## trueform v0.10.11

Quality refinement of tetrahedral meshes. `tf::tet_mesh_config` gains
`quality`, the bound on a kept cell's circumradius over its shortest edge:
where it is positive, `tf::make_tet_mesh` inserts points of its own inside
the regions it keeps until every cell meets the bound or is counted as
refused, and the points spend the one `site_budget_ratio` the recovery's
splits and the drains' points spend. `0`, the default, refines nothing;
with `quality` and `size_factor` both at zero the refinement is never
entered and nothing of it is constructed. `surface`, a
`tf::tet_mesh_surface`, states what the refinement may do to the recovered
surface: `preserved`, the default, places no point on it and leaves a cell
whose point would cross it as it is, so the boundary is the unrefined run's
triangle for triangle; `refinable` splits first the segment or facet a
point encroaches, and every restoration keeps the subfaces Delaunay in
their facets. Either way the volume is the unrefined run's, and the cells
and points are the same at any worker count. `tf::tet_mesh_report` carries
the rounds' census as `refinement`, whose `refused` counts the cells left
above the bound.

Sized interiors. `size_factor` asks for an interior sized from the
surface: the target edge at a point is the surface's own size there, the
mean length of each vertex's surface edges divided by the factor, plus
`gradation` times the distance to the surface. `1` asks for the surface's
own edges, a factor above one for finer cells and one below for coarser;
`gradation` at `0`, the default, sizes the interior uniformly, and a larger
value lets the cells grow coarser away from the surface. The sized points
are proposed and inserted in rounds before any quality round; a sizing runs
on its own with `quality` at zero, and `0`, the default, states no sizing.
`restore_between_rounds` restores the Delaunay property after every round
of the sizing; `false`, the default, leaves the stars the rounds wrote. The
refinement and the sizing are C++ only in this release.

Sites beside the surface. `tf::make_tet_mesh(polygons, points[, config])`
takes a `tf::points` range in the surface's coordinate type and space, a
tagged frame placing them as it places the surface, with every overload of
the call without sites. The lattice is fitted to the box of both. A site
inside the solid is a cell corner, a site on an edge of the surface splits
the edge, and one inside a face splits its cover. A site coinciding with
another site or a surface vertex welds into the smaller one, and a site in
no kept cell is no point. `tf::tet_mesh_index_map::sites` is how a site's
output point is found, `-1` for those, and the report counts them as
`sites_welded` and `sites_outside`. Python `tf.tet_mesh(mesh, points)` and
TypeScript `tf.tetMesh(mesh, { points })`, with its async twin, take the
sites as an `(S, 3)` array in the mesh's dtype, and their index maps and
reports carry the same rows.

The tet mesher's status reads the surface's openness where a constraint
refused too. An open input whose recovery also refused a face reported
`refused`; a hole on the recovered surface, after the welds and the splits,
is now `open` whether or not the recovery refused, and any other free edge
leaves a refused run `refused`. A face whose recovered rim encloses no
area, a sliver whose side the recovery split at its own opposite corner, is
a line: it holds no facet and its block of `facet_triangles` is empty.

The tet mesher meets hub vertices, large coplanar stacks and folded faces
without stalling. The face cover finds an edge by one binary search into a
table of the asked sites' stars, so a cone whose apex holds 20,000 edges
covers in 53 ms at sixteen workers where it took 1.6 s; the shared facets
of a stack merge once at the end of a pass rather than by a sorted
insertion per row; a removal's flip search refuses past a budget of rings
and the segment takes the split path; a segment lying in a protected
facet's plane refuses at once instead of splitting to the depth cap; and a
face that folds over itself is spread inside its own rim. A phase that
restores its own rows runs the restoration in regions, which restores a
different, equally Delaunay complex on surfaces the recovery rewrote
densely, the same at every worker count. The suite meshes two plates whose
tops stack 125,000 coplanar triangles, a cone whose apex holds 10,000
edges, a facet of 20,000 triangles with sites on and under it, and
forty-eight rotated boxes on grids of their own, each with the same cells
at one worker and at the machine's.

The manifold edge link costs an edge at a hub its lighter end. Building it
intersected the two ends' face memberships by a merge, so a vertex holding
many faces paid its whole membership for every edge at it; where a vertex
of a triangle mesh holds more than 64 faces, the faces at it now walk the
shorter membership and search the longer, and the link is the same. A
cone whose apex holds 40,000 edges builds its link in 14 ms where it took
1.2 s at one worker, and in 1.1 ms where it took 96 ms at sixteen; a mesh
without such a vertex runs the one loop it always ran.

Decimation reaches its target. A collapse the guards refused at its
quadric optimum is queued again at the better endpoint and checked only if
the queue reaches it, and an edge refused there returns, rescored, every
time a collapse changes its star; a collapse's worst old face is read over
its whole star, so collapsing the short edge of a sliver is judged with the
sliver; the parallel partitions grow to their quota across components and
hold at least 12,000 faces each; and when the cleanup of the partition
borders leaves the face count above the target, one serial pass over the
whole mesh meets it. On thingi97805 a decimation to a tenth stopped at 21%
of the faces and now reaches 10%; on thingi226685, whose small components
each took a partition, the run at sixteen workers falls from 408 ms to
156 ms.

The collapse quality floor is measured as twice the inradius over the
circumradius, in [0, 1], and `min_quality` defaults to 0.47, a
circumradius of 2.14 inradii, in `tf::simplify_config` and
`tf::isotropic_remesh_config`, in Python `simplified` and
`isotropic_remeshed` and in TypeScript `simplified` and
`isotropicRemeshed`; `decimate`'s default stays `-1`, off. The old
measure, area over the longest edge squared, agreed with this one at the
floor but ordered slivers differently below it and admitted faces above it
that this bound refuses; a floor passed explicitly is now read in the new
measure, where 0.3 is looser than it was. A collapse is admitted when its
worst new face reaches the smaller of the floor and the worst old face of
its star.

Every vertex quadric carries the point term `stabilizer * |x - p|^2`, so a
collapse on a flat region scores by how far its vertices move and flat
edges rank by length instead of all scoring zero. The point term orders
and places; `tf::simplify_config::error_rel` bounds the collapse's quadric
distance with the two collapsed vertices' point terms removed. A custom
score reading `tf::remesh::collapse_error_quadric` takes the placement as
its fifth argument where it took the stabilizer, and the handler calls a
score that accepts that placement with it.

CSG keeps a wall two solids share face for face. Where two adjacent solids
share a wall and one carries needle triangles whose edges pierce the
shared wall less than a lattice unit apart, the arrangement fused the
near-coincident points and fanned only the face whose records named them,
so the wall parted and `tf::make_csg_mesh`, `tf::make_boolean` and every
other read of a `tf::make_csg_graph` graph returned the whole first solid as
the intersection and an empty difference. Every face of the wall's plane
whose closure holds the fused point is now cut through it too, and the
wall stays one wall.

`tf::make_range` over a `std::vector` or a `std::array` yields a range of
pointers, the array keeping its static size, and every view factory that
takes a container goes through it, so a vector-backed view walks raw
pointers where a hardened iterator would not be optimised away. Python and
TypeScript primitive queries dispatch the primitive kind once per batch
rather than once per element, a single primitive being a batch of one; in
TypeScript an invalid primitive kind throws.

## trueform v0.10.10

The tet mesher's public surface. `tf::make_tet_mesh(polygons)` now returns
the tetrahedra and the `tf::tet_mesh_status` alone; `tf::return_report`
returns the `tf::tet_mesh_report` in its place, its diagnostics measured
only when asked, and composes with `tf::return_index_map`. The points are in
double whatever the input's type, because they are lattice positions finer than a float holds
and a float export reads some slivers inverted; `tf::make_tet_mesh<tf::none_t,
float>` asks for float. The triangles covering each facet and the facets each
input face lies in, the two members it returned between them, are
`tf::tet_mesh_index_map`'s `facet_triangles` and `face_facets`, returned
under `tf::return_index_map` and built only when asked. The call takes one
`tf::tet_mesh_config`, the 2D CDT's shape: `split_constraints` (true cuts
the crossings the recovery finds, false meshes the surface as given, where a
clean surface gives the same cells and a crossing refuses), `tolerance`
(plane pooling at the entrance, and every drain's band), and the integer
`site_budget_ratio` that bounds the recovery's sites, set by name.
A form tagged with a frame is meshed where the frame places it and comes
back in world space, and a tagged tree, face membership and manifold edge
link are read rather than rebuilt: the entrance's first pass arranges the
form as tagged on the entrance's own lattice, through
`tf::arrangement::make_arrangement_graph`, the arrangement's body, which
takes the converter as stated, and the converter carries the lattice's
quantum. That quantum is the input float's own, so seats the input cannot
tell apart are refused in every pass where the integer image the entrance
used to arrange minted them. Python gains `tf.tet_mesh` and TypeScript
`tf.tetMesh` with its async twin, both over the same call.

The tet mesher's constraint recovery runs across regions of the surface. A
phase whose due set is large enough is divided by the surface's
partition, each region's walks run beside the others' on their own rows,
a walk that reaches another region's row stops where it stands and is
finished after the barrier, and the product is one mesh at any worker
count. On a 2.1M-vertex scan the recovery is a fifth faster at sixteen
workers and on an 0.8M one two fifths; a mesh too small to divide runs
the serial kernel byte for byte. `tf::tet_execution_tuning` carries the
grain and the threshold the measurements chose.

TypeScript: a library call that minted a native handle it did not return
now disposes it itself, in every module. A getter such as `mesh.faceLink`
hands out an independent handle sharing the mesh's storage, and the
finalization registry releases it only when the event loop turns, so a
synchronous loop over many meshes accumulated them; `connectedComponents`,
the `mesh`, `pointCloud` and `curves` factories, `readObj`, the reindex and
histogram conversions, the remesh region labels, `obbFrom` / `aabbFrom`,
`NDArray.take` / `assign` and the CSG graph's cached lanes no longer leave a
handle behind, and a result whose conversion throws releases its lanes.
What a caller obtains stays the caller's to `delete()` in a loop;
`tests/test_handle_lifetime.mjs` holds the heap flat over two hundred
meshes.

`tf::make_tube_mesh` winds its tubes outward. They were wound inward, so a renderer
culling back faces showed the far inner wall of every tube.

## trueform v0.10.9

Tetrahedral meshing. `tf::make_tet_mesh(polygons)` states the solid a
closed surface winds as a constrained Delaunay tetrahedralization: the
surface's faces, with coplanar triangles wound alike merged into one facet,
become the constraints of an exact Delaunay tetrahedralization of their
vertices, every segment and facet is recovered by flips first and points
last, and the cells are carved by winding so the positively wound ones are
kept. One instantiation serves each input type: a float surface on an
int32 lattice in int64 sites, a double surface on an int64 lattice, the
input quantized once; a constraint the frame splits too coarsely places its
point below the frame site by site, so no climb and no second build. It
returns the tetrahedra, the triangles covering each facet, the facets each
input face lies in, and a report that names what was refused and why.

The isotropic remesher splits a boundary edge soundly. Splitting a boundary
edge minted its head half with the forward loop link only; a later collapse
of a boundary edge spliced through the stale backward link and the
compaction's fan walk read removed slots. The split now writes both links,
and the half-edge structure checks that every live half-edge is named back
by its loop links under verification.

A carve that grows twice in a row is refused. The arrangement's carve
re-arranges the faces a fused identity reaches; on a plane of needles
narrower than a lattice cell every cut adds near-coincident diagonals whose
re-arrangement multiplies the next round's targets, which ran until the
machine's memory was gone. A round that states more targets than it was
given, after a round that did the same, now refuses the carve as diverging
(`reseat_refusal::diverged`), leaving the arrangement as built; every carve
that converged before converges byte-identically.

Underneath the tetrahedral mesher: `tf::delaunay_tetrahedralizer`, an exact
incremental 3D Delaunay of integer lattice sites, parallel by claim bands,
its cells published in one canonical order at any worker count; and the
constraint recovery phases over it.

## trueform v0.10.8

Geodesic distances. `tf::make_geodesic_distances(polygons, seeds[, radius])`
states the distance from the nearest seed at every vertex: a
label-correcting front over the two-neighbour unfolding update, run in
double and stated in the resolved output type, zero at a seed, infinity
where the front never arrives or past the radius. A large front splits into
one front per thread, and every distance carries the seed that stated it,
so an unfolding reads one source and two seeds meeting head-on cannot lower
each other; a needle face unfolds nothing, and no distance is shorter than
the straight line. Python `geodesic_distances` and TypeScript
`geodesicDistances` call it. On 28 closed Thingi10K meshes from 10k to 3.2M
faces it runs 3x to 11x faster than MeshLib's surface distances and 30x to
100x faster than the heat method, with a mean error against the exact
reference of 0.5% to 0.7% where the alternatives read 3% and more.

Dirichlet fields over a sparse Cholesky. `tf::make_dirichlet_field(polygons,
corner_weights, fixed_ids, fixed_values, order)` holds one scalar at the
fixed vertices and lets it vanish under the Laplacian elsewhere, harmonic
(`L x = 0`) or biharmonic (`L M^-1 L x = 0`), over the cotangent weights by
default or the per-corner weights the caller states; it factors in double,
refines once against the true residual, and names its refusal
(`refused_operator`, `refused_unanchored`, `refused_index`,
`refused_indefinite`, `refused_residual`). Underneath it `tf::linalg` is
new: a symmetric matrix by its lower triangle, `analyze_cholesky` once per
pattern under approximate minimum degree, `factor_cholesky` multifrontal
over supernodes with the subtree blocks in parallel, and `solve_cholesky`
for many right-hand sides in one pass per direction, so one pattern serves
many value sets and many fields. The fill's fairing and its chart residual
solve through it. Python `dirichlet_field` and TypeScript `dirichletField`
expose the field.

The hole fill gains its chart tier. Between the exhaustive enumeration of a
tiny rim and the Delaunay table of a general one, `tf::fill_holes` now
charts a hole as a height field over its rim's plane: a trend, one sphere or
quadratic fit or the consensus of subsample fits on a large collar, plus a
biharmonic residual on graded samples the chart places through one quality
refinement; an exactly planar rim the chart refuses is lidded in its plane.
`hole_fill_config::split_rim` states whether a tier may split an original
rim edge where its patch needs one, every such split a dyadic record in the
one canonical table that `tf::make_filled_mesh` replays, and the result
reports the chart's verdict whichever tier held the rim. Python
`fill_holes` and `filled_mesh` and TypeScript `fillHoles` and `filledMesh`
carry the family.

The census is a diff on the standing arrangement. `make_csg_graph` runs to
the census's fixed point: while the census convicts the graph, the
sub-quantum identities its convictions name fuse by statements against the
built world, welds into the identity substrate and carriers carved and
re-seated in the caller's own id space, never by a rebuild. The identity
substrate is the one authority over an arrangement's points and planes:
every mint, weld and name enters through its verbs, every reader composes
the two layers through one law, and a created identity's death is derived
at exposure from what nothing references. `census()` records the rounds and
statements, `{0, 0}` being the green path, and under verification a
certified graph proves that every domain closes and every face is named.

The tolerance band pools by quantization. Every exact plane is quantized,
its direction onto a fixed chart whose pitch keeps two planes of one cell
within a quarter band over the whole lattice and its intercept onto the
band; equal keys are one pool across all forms, a key held by one plane
pools nothing, and the pool's plane is the cell's integer direction, dense
on the lattice, through the cell's centre. Every vertex of a pooled face
stands on the pool's plane exactly; a vertex that cannot stand on every
pool around it stays put and every pool at it releases its faces there, to
a fixed point. The rounding is the whole relation, so pooling is transitive
and never walks from a face to its neighbour. A rim vertex within the band
of another form's face lands on that face's nearest feature, a corner, a
point on an edge with its vertex-on-edge name, or a point of the committed
plane; interior vertices never move, and a tolerance of zero is the
identity. The house converter scales by a power of two, so a lattice
coordinate is the input's mantissa shifted and nothing is rounded twice.
Over 1000 pairs of the boolean corpus at a band of 1e-5 every check passes
where 16 failed, in half the time.

Folds and borders. A depth border between two cells fences a component
only where the net winding per form changes across it, so a wall the band
folded into layers that cancel makes no border and the domains it would
have separated stay joined; a landing the projection puts on a constraint
row is stated at the row's own parameter, never dropped, so a plane whose
cut end rounded off its line resolves instead of refusing forever.

Sheets and fragments. A sheet's free rim joins its two sides, the volumes
that hold a sheet's free rim are read off its sides and named in every
binding, a mirrored sheet's folded winding keeps its sides, and a sheet's
winding moments fold over the form's own tree so a large batch of queries
answers through the expansion. `tf::make_csg_open_fragments(graph)` returns,
per form, the live triangles of every component whose two coarse sides are
one domain, exactly what `make_csg_domains` leaves out under the same
config, so cells and fragments together name every live face; it carries
the same `return_source_ids` and `return_index_map` overloads.

Topology asks what a boundary is. `tf::has_holes` is true when a boundary
rim is a hole, a closed rim or an open one with an end that carries no edge
three or more faces share; `tf::has_flaps` is true when a rim is a flap, an
open rim each of whose ends hangs from such an edge. Every rim is one or the
other, so a mesh without boundary edges has neither. `tf::nth_element`
selects by pattern-defeating quickselect, and the orient2d and incircle
filters now decide from rounded coordinate differences before falling to
their wide rung, their bounds derived in their headers.

The compiled facade. An integer array's `mean` and `norm` answer the
binary64 they accumulate in rather than the integer they were asked about;
the facade's builders build exactly the structures `make_csg_graph` builds;
and the MSVC build is clean again: lambdas state their captures, front
tile sizes are runtime locals, and the selection's pre-C++11 path passes
its pivot. The census machinery costs nothing where it does not fire: the
exposure's descriptor pass runs in parallel over slots, a stock read pays
no seat tail, and a layer that retires nothing chases no key, so the boolean
corpus measures at parity with 0.10.7 per pair.

## trueform v0.10.7

The domain decomposition is deterministic at any thread count. A
component's label was a name claimed in arrival order, and the public
cell order of `make_csg_domains` — with the index maps over it —
inherited the schedule. Components are now ranked by their first member
once the labels close, so the stored names are canonical: the same
input returns the same cells in the same order, single-threaded or
parallel, run after run.

A radial fan certifies its order or withholds it. Around every edge
where three or more surface pieces meet, the classifier now reads each
page's emitted apex against every other page's carrier with exact
predicates; a ring whose emission does not stand where its carriers
place it publishes no side testimony — contact is kept, merging is
withheld, and the census counts the abstention. The predicates sit
behind sound float filters whose error bounds are derived in their
headers (`tf::exact::triple_product`, `projected_dot`, `offset_dot`),
and the filters decide on double images formed once per page, so the
certificate's exactness costs a few milliseconds where it used to cost
tens.

Every entrant takes the plane its name states. The entrance of the cut
world and the recovery wave now seat their faces through one law
(`seat_named_planes`): a name a standing plane holds joins that plane,
equal names found one plane together, and the numeric coplanarity
allowance is deleted. A point the wave mints within one lattice unit of
another piece lands on that piece instead of minting beside it, so the
near-collinear recovery that used to crawl forever now converges; a
landing that would sit past a constraint's end states a vertex fact,
through the one landing rule both the rim and the meeting share.

A face's cut never leaves the face, and a mint that lands on another
constraint is an identity of it. The rim law routes a crossing rounded
past its side back onto the wall through refusal and recovery; the
constrained Delaunay tier states a landing on an existing constraint as
a shared record rather than a new point; and a wall whose two stated
passes cancel still joins the loop it cancels in, so a folded tip is
wound by its loop instead of its accident.

The band pulls through committed planes. A tolerance commits a plane
only when every corner of the face stands within the band, vertices owing
a committed plane drop exactly onto it, and an identification the input
already states exactly outranks any new one the band would make — an
edge contact is a crossing, an end on the other edge is a vertex
contact, and a vertex whose move undid an exact contact is pinned back.
After placement the pipeline runs exactly at zero on the moved mesh.

A fused wall reads its sheets off its layers. The combinatorial
classifier states a sheet's two sides from the stack's own layer
algebra; a free rim's region wraps its sheet across the nesting merges;
and a cell a sheet does not separate — one that reaches both of its
sides around its rim — carries no side of it and reads false.

Inputs whose features sit below the lattice's own resolution are now a
stated contract rather than an accident. Separations smaller than one
lattice unit cannot be stated exactly by any weld the pipeline could
lawfully make; the honest routes are the f64 one-shot when the source
floats exist, a band where the door can place, and `tf::cleaned` with
one tolerance on every operand — a transitive grid quantization — for
integer or re-read inputs carrying sub-lattice residue, with the
tolerance chosen well above the lattice unit and well below the data's
own precision.

## trueform v0.10.6

A mesh fills its own holes. `tf::fill_holes` fills a mesh's boundary rims
with patches of its own kind: one rim is one group, its cycle validated
and rooted, then handed down a ladder of tiers — exhaustive enumeration
for a rim of at most five vertices, the constrained Delaunay refiner in
the rim's own plane where it has one, and otherwise a Delaunay
tetrahedralization of its sites, over which a two-stage table states the
patch of least bottleneck angle and, under that, least area. Every tier
works on the exact lattice the input converts to; a tier that needs a
dyadic split of an original edge publishes it into one canonical table,
and `tf::make_filled_mesh` replays those plans into the output.
`tf::hole_fill_config` states the request, and the result names every
rim's status — filled, or refused with its reason. Rims run in parallel
against each other, and the compiled facade carries the family sync and
async.

The lattice gains its tetrahedralization. `tf::delaunay_tetrahedralizer`
builds the exact incremental 3D Delaunay of integer lattice sites,
parallel by default and the same bytes at any worker count: the finite
cells come back in one canonical order — ascending by sorted corner
slots, each cell from its smallest corner, positively oriented.
Coincident sites weld to the lowest name, cospherical ties break
symbolically by name, and `append_sites` inserts fresh sites after a
build. `insphere` joins the exact predicate family, filtered by a sound
float stage and decided exactly where the filter abstains; `neighbors`,
`stats` and a stated `refusal` complete the surface.

A domain decomposition places every floating solid. The nesting census —
the cast answering which region surrounds a solid that touches nothing —
now sees every wall on its segment: sheets, forms whose boxes miss the
solid's own, and the welded rim, which severs its volume like any wall
(a rim is open only where it meets nothing). A box floating under a
severing sheet is the lower region's cavity, not the upper's; a sheet
laid exactly flush across a box splits it into its two true halves
under every flag combination.

The exact tier gains its construction rung. `meta<Int>::T3` — int256 at
the int32 lattice, int512 at int64 — carries the value that is itself
the product: the crossing point's barycentric interpolation, which
overflowed the quadruple width on far-reaching casts and could invert
the census's distance ordering, and the insphere determinant, whose
private rung it absorbs. Verdicts stay on the quadruple width — a sign,
a side, a comparison folds before it needs the rung — and the boolean
corpus measures flat.

The intersection tier emits fractions alone. The positional payload the
identity rewrite obsoleted is deleted, and with it the crossing point
the hot path computed and discarded; a crossing asked only for its
verdict now answers without constructing the point, and
`exact/segment_plane_intersect.hpp` is gone with its last caller.

The quadric toggle left the shared collapse base. `use_quadric` lives
only on `tf::isotropic_remesh_config` and `tf::length_collapse_config`,
the configs whose score never reads the quadric table, and
`tf::make_collapse_handler` takes it as its own argument. `tf::decimate`
and `tf::simplify` score by the quadric error, so they state quadrics to
the handler unconditionally and their configs no longer carry the flag:
turning it off used to index an empty buffer and crash, and is now a
compile error.

`exclude_outer_shell` drops the universe the volumes name: the
most-negative-volume domain's class, the same structural fact
`tf::make_outer_shell` reads, on every build rather than only one-form
graphs. A sheet anchored through the universe writes its side bit there
honestly, so inclusion bits never decide the matter again.

## trueform v0.10.5

The intersection request is two facts. `tf::intersect_mode` carries the
classifier — `primitives`, the default, each contact stated as what it is,
or `sos`, every contact perturbed into a generic crossing that is never
coplanar — and the `within` flag, spelled `primitives | within`, asking for
each form's own self-intersections. The resolve flags are gone:
`resolve_crossing_contours`, `resolve_self_crossing_contours`,
`resolve_contours` and `self_intersections` no longer exist. Crossings
between contour classes resolve unconditionally wherever a third tag can
make such a pair, and within one class wherever the run is `within` — which
was already every default's behavior, and the only behavior the arrangement
consuming the records can stand on. A call that had left the resolution at
its defaults drops the spelling and keeps its result, byte for byte; what
the flags could still express — resolution switched off where the pipeline
needs it, or requested apart from its own self records — no longer exists,
which is the point. TypeScript's curve entries now honor `within` like
every other entry taking the options; it was previously stripped there. `within`'s two halves — a form's self records and the
resolution within its own contour class — are one request and never
separable, and a one-form build implies it. The contract crosses every
tier: the C++ facade validates the four legal modes, Python keeps its
`within=` keyword and TypeScript its `within` option, each composing the
one mode integer that crosses the boundary.

The mesh states its own health. `tf::compute_face_quality` answers per-face
quality, corner-angle extremes and aspect ratio at any arity in flat
buffers; `tf::compute_dihedral_angles` states every edge two faces share,
once, with the angle between the face normals. `tf::make_non_manifold_vertices`
names the vertices whose faces are not one fan — walked on the face
membership, so no half-edge structure is built — and `tf::is_manifold` is
that scan's verdict. `tf::split_non_manifold_vertices` repairs what a split
can: one vertex per fan, the fan holding the smallest face keeping the id,
minted copies for the rest, faces keeping ids, arity and winding
(`tf::return_index_map` adds the point map). `tf::make_boundary_rims` reads
the boundary as rims — per-rim vertices, the faces that carry them, and the
closed fact, a pinch ending a rim — and `tf::has_self_intersections` asks
whether a mesh meets itself: the intersection build's own discovery tier,
stopped at the first record. The family crosses all four tiers: core, the
compiled facade sync and async, Python, and TypeScript. Python also
gains the direct winding-number query — `tf.winding_number`, single or
batched, off the moments cached beside the tree — and
`intersection_curves(within=)`.

Domain membership counts winding, and a `within` build keeps every
operand. An N-operand graph built with `within` lost every operand's
membership in domain extraction — every bounded domain read "inside
operand 0", an expression selecting any other operand returned nothing,
and the inclusion matrix repeated the same wrong column (shipped in
0.10.3 and 0.10.4). The structural universe read now answers only what
it owns — which class is the unbounded outside — and the membership
bits are the inclusion's own, which now counts winding instead of
crossing parity: a region an operand covers twice reads inside it, a
zero-thickness fold — a wall coincident with its reversed self —
encloses nothing, and a clean input is unchanged byte for byte (one
thousand corpus pairs, zero deterministic delta). Sheets, non-manifold
flaps, fences and every structural read keep their behavior exactly.

And a self record names its vertices in the flat space: in a
multi-operand `within` build, any operand past the first had its self
split points placed on another operand's edges — geometrically
impossible constraint sets that exhausted the recovery wave into
silently missing wall pieces and, downstream, collapsed domains. A
self-intersecting operand beside others now cuts exactly where it
crosses itself.

A remesh under load answers the mesh, not the schedule. Every structure a
remesh walks now mints identity in the input's order, the parallel collapse
states its whole partition before any task runs on it, and the fan walk
guarding a vertex pronounces manifold only when it closes at its own vertex
with the full degree — on a 34.5k-face soup, 1124 vertices whose walk had
drifted off them no longer pass the remesh guards.

Reading a binary STL was undefined behavior every second record: a record
is 50 bytes, so half of them stand two bytes off a four-byte boundary and
the float loads reading through them were undefined. Both walks, the file's
and the memory buffer's, copy a record's nine coordinates through one
memcpy into an aligned local. The facade's csg index map now hands through
each tag's uncut face span exactly as the core map states it.

## trueform v0.10.4

Two new tiers — the volume module and the compiled C++ facade — plus fast
winding numbers, NIfTI IO, and non-manifold edges sectored in every state.

### The volume module

**A volume is a sampled function.** `tf::volume_buffer<T, Coord = T,
Dims = 3>` stores samples of one type on a grid of another — int16 CT
counts keep their millimetre float spacing without widening a sample.
Generators (`make_sphere_sdf`, `make_mesh_sdf`), field CSG
(`make_boolean` on two volumes), one regrid (`make_resampled_volume`),
plane slicing (`make_volume_slice`), and extraction: `make_isosurface`
— Flying Edges, measured 1.8x VTK's triangle-identical, or sharp dual
contouring — and `make_isocontours` on a 2D grid or a slice plane.
Python carries the same surface over zero-copy NumPy in five dtypes,
with `Volume.transformation` mirroring `Mesh`.

**`make_mesh_sdf` signs exactly.** The magnitude is the
nearest-surface distance; the sign is exact crossing parity on the
integer lattice, winding-counted — an inverted shell inverts its
field, nested shells stay solid — at measured zero cost.
`mesh_sdf_config{banded, k}` measures a band around the surface
exactly and sweeps the far field with a seeded distance transform:
10-45x at routine grids. A mesh that does not carry a spatial tree
gets one built for the call.

**Volumes take a pose.** `vol | tf::tag(frame)`: emitting entries emit
in world space, reflection-safe, and the boolean's general path
resamples both operands through their poses onto the union grid. Out
of an operand's domain is outside its solid.

### The compiled C++ facade

**`trueform/cpp` is the library precompiled.** One archive over an
explicit type matrix; `tf::cpp::mesh` assembles views and a stamped
structure cache, build verbs state when a cost is paid, and the module
surface — spatial queries including `signed_distance`, booleans,
remesh, IO — runs with no template instantiation at the call site,
sync and async. A VTK mesh source wraps it. Off by default
(`TF_BUILD_CPP=ON`).

### Winding numbers

**`tf::make_winding_moments` + `tf::winding_number`.** Generalized
winding numbers (Barill et al.) as a tree policy: per-node moments to
Taylor order two ride the existing BVH — the precompute is ~5x
libigl's, 15x marginal beside an already-built tree — and queries
answer at parity accuracy. `tf::signed_distance` on a winding-tagged
form signs by w > 0.5: the graceful answer for soups and open meshes.
Both binding tiers route their signed distance through it, the moments
cached beside the tree.

### NIfTI

**`read_nifti` / `write_nifti`** — NIfTI-1, `.nii` and `.nii.gz`
(vendored miniz), a memory-mapped one-pass parse (~19 ms for a 256 MiB
CT), the file's affine split canonically into grid and pose. CRC
validation runs the hardware CRC32 path over parallel pieces: a 131 MB
compressed read drops 42%.

### One ring for a non-manifold edge

**Non-manifold edges are sectored in every state** — cut, uncut, or
mixed sheets around one edge get one radially ordered ring.
`make_outer_shell` is idempotent on pinched inputs, `make_csg_domains`
emits one bundle per body, and domain counts match the mesh-tier
oracle.

### Behavior changes

- Python `tf.signed_distance` signs by the generalized winding number
  instead of the pseudonormal — robust on open meshes and soups; the
  sign is a float test, not an exact predicate. It no longer builds
  `face_membership`/`manifold_edge_link` as a side effect.
- The volume boolean reads an operand's out-of-domain samples as the
  far-outside sentinel — absence is outside the solid — where
  mismatched unposed grids previously clamped to the edge; its
  empty-operand algebra is op-correct (an empty A in a difference
  yields empty, not B).
- Volume isovalues are stated in the call's deciding type (doubles at
  the boundary); Python `sphere_sdf(dtype=None)` emits float32.

## trueform v0.10.3

The vendored mimalloc is 3.5.1, built with large pages off. Upstream turned
them on by default in 3.1.6, pooling 64-512 KiB blocks — the size of most of
the engine's buffers — into shared 4 MiB pages that a partially used
per-thread heap cannot purge, so a long-lived multi-threaded process retains
them without bound: 200 repeated graph builds on 16 threads held 324 MB of
footprint where the same loop now plateaus at 156 MB, at the same wall time.
A mimalloc found through `TF_USE_SYSTEM_MIMALLOC` needs
`MI_ENABLE_LARGE_PAGES=0` for the same reason.

## trueform v0.10.2

The OBJ readers are parallel — all of them. The general reader drops from
44.5 ms to 6.5 ms on a million-triangle dragon, at parity with the
fixed-arity reader; the complete reader (normals, uvs, groups) from 76.3 ms
to 8.3 ms, and it can now state its arity — `read_obj<3>(path, tf::complete)`
— shedding the face tokenization and the offset table when the faces are
known triangles. The readers are held to each other on one file by committed
fixtures, a dropped malformed face no longer shifts the spans of the faces
after it, and the path overloads memory-map, so the file must not change
during the read.

`make_cdt` grew a config and a labels read. `tf::cdt_config{split_constraints,
regions}` is implicitly constructible from either member, so every existing
call stands; `tf::return_region_labels` returns the whole triangulation with
a label per face — `nesting` (the even-odd parity of region walls) or
`components` (the id of each wall-cut region, 0 the hull exterior) — region
zero included, because a map with the exterior erased cannot tell a hole from
an absence. Python: `tf.cdt(..., region_labels="nesting"|"components")`.

The Python layer catches up to the engine. `CsgGraph` takes one mesh (its
self arrangement) and takes dynamic meshes; the pairwise booleans are now
three expressions over the graph — byte-identical results, one compiled
pipeline, a smaller wheel that builds faster than before the feature
existed. New entries: `fit_similarity_alignment`, `euler_characteristic`,
`signed_distance` (single point or a batched `tf.Point`, negative inside),
and `graph.outer_shell()`, the shell read that no longer rebuilds a second
arrangement when you already hold the graph. `shape_index` keeps its
documented [-1, 1] contract — it previously escaped toward ±2 — and the
cdt entry normalizes non-contiguous inputs instead of misreading them.

Bundle containment is now decided by theorems instead of vertices. The
classification's parity cast seeds from a triangle's interior — stated
exactly, as the corner sum over its denominator, never materialized — so
a seed can no longer sit on another carrier and the answer no longer
depends on input face order. A cut face states its domain transition
like a whole one, so a body floating in the overlap of two solids is
contained by the overlap, not double-counted; and ray parity carries its
far term, so a region a sheet leaves unbounded contains exactly what it
should.

The three connected-component rules — manifold-edge, any-edge, vertex — now
carry hand-built fixtures pinning their exact label partitions, and their
docs state each rule's carrier.

## trueform v0.10.1

Repairs; no API breaks. `orient_faces_consistently` and
`ensure_positive_orientation` now return whether the surface is
orientable: every reversal is decided against the input winding and
applied after the walk, so one call settles every orientable
manifold-edge component, and a non-orientable component is left
untouched rather than half-repaired. An integral coordinate type votes
by face count, its lattice not holding a squared area.
`euler_characteristic` counts boundary edges correctly — a disk is 1,
an uncapped tube 0. `fit_similarity_alignment` measures the source
spread in the same space as its covariance, so a scaled frame no longer
skews the recovered scale. The VTK wrappers delegate orientation to the
core and surface its verdict.

## trueform v0.10.0 — one engine

Real-time geometric processing. Easy to use, robust on real-world data. C++,
Python, and TypeScript/WASM. **[Try it live](https://trueform.polydera.com/live-examples/boolean)**.

### The engine

**Every boolean runs on the CSG engine.** `tf::make_boolean` builds the same
N-form arrangement that powers `tf::make_csg_graph` and evaluates the
operation as a boolean expression over it. One arrangement answers any number
of boolean expressions, domain reads, and curve extractions; there is one
pipeline, one triangulator, one classification tier. On a 1000-pair
real-world corpus the engine matches 0.9 on the median pair with a
single-digit-percent p90 tail — while resolving coincidence exactly, taking
N-ary operands and sheets, and answering any number of reads from one build.
On an eleven-solid geological decomposition of 23 million triangles — the
N-ary shape at its heaviest, with thousands of faces pooling onto shared
planes — the engine is a third faster than 0.9: a pooled carrier's per-member
bookkeeping is stored as the sparse relation it is, so a plane carrying
40,000 coplanar faces costs its facts, not its dimensions.

**The arrangement is two tiers.** The local arrangement is the identity
tier: polygon intersections are classified exactly, and every crossing,
landing, and coincidence names one created identity on an exact integer
lattice — a point's identity is a canonical name, not a coordinate.
Coplanar faces, within a mesh and across meshes, pool onto one geometric
plane, so one plane is one identity and coincident walls cannot disagree.
The plane arrangement is the triangulation tier: each plane carrier
triangulates against its own constraint set, and a statement that cannot
stand as given is resolved — split at its crossings, welded at its
coincidences — in recovery waves that repeat until nothing new is stated.
A wave round's cost is proportional to what changed; an unchanged carrier
keeps its triangulation verbatim. Classification — components, fences,
radial fans, domains — reads the finished arrangement, and every product
(boolean meshes, domain cells, the outer shell, intersection curves) is a
read.

**Coincidence is resolved at the root.** When quantization collapses
geometry — duplicate vertices, sub-epsilon edges, folded slivers, vertices
landing on the intersection curve — the arrangement resolves each such
coincidence to a single created identity, and the surrounding faces re-emit
conformed to it. Raw arrangements are watertight by construction at these
sites.

**`tf::triangulated` is the same engine with the face as the carrier.** The
whole mesh is one world: every face triangulates on its own boundary, a
shared edge is one identity in both faces, and a self-crossing or folded
face is resolved — split at its own crossings, its coincident vertices
welded — never refused silently or dropped. A resolved face's positions are
unchanged; only its names are. The one entry takes an indexed mesh, a single
polygon, or a polygon soup — a soup is cleaned to shared-vertex identity
first, so the machinery below never sees one — and `Index` names the output
width: an `int64` mesh whose output fits `int32` asks for `int32` and gets
it. On quad meshes the exact engine outruns a float ear-cut kernel from
~90k faces; all-triangle meshes pass at copy speed plus an exact degeneracy
check.

**Refusals are a surface, not a silence.** `tf::return_refused` on
`triangulated`, `embedded_isocurves`, and `make_isobands` returns the input
faces a build declined, and `failed()` on a built graph names the carriers
still refusing after recovery. Nothing is dropped without a name, and the
surface costs zero when nothing refuses.

### Tolerance is a statement about the input

**A tolerance is the pitch the input's planes are quantized to; it never
widens a predicate.** One converter is built over the union of the input
forms; every face's plane — direction and offset — is rounded onto a grid
of that pitch, so two faces whose planes differ by less than it share one
plane. Every original vertex is then placed, at most the tolerance away,
onto the quantized planes its own faces stand on — the meet of three where
it is a corner, a line of two where it lies on a crease, its own tangent
plane where the surface is smooth. The result is the exact arrangement of
that moved mesh: every predicate below the placement runs exact, and a
weld is an identity, never a proximity. A tolerance of zero is the
identity — nothing moves, no placement table is built, and the result is
byte-identical to the exact arrangement of the input as given.

A wall doubled at less than the pitch becomes one wall; one doubled at
more stays two. A vertex a weld retires has no output point of its own —
the index map reports it absent. Plane identity is quantized-name
equality, so results from calls with different converter domains are not
identity-comparable; a session that needs one perturbation across calls
pins one converter.

### New: provenance selection

One arrangement, any read. `tf::csg::selection` names which forms' faces
reach the output, orthogonally to the boolean algebra:

```cpp
auto graph = tf::make_csg_graph(forms);              // A=0, B=1, C=2
auto e = (tf::csg::op(0) | tf::csg::op(1)) - tf::csg::op(2);

auto solid = tf::make_csg_mesh(graph, e);                          // as always
auto partA = tf::make_csg_mesh(graph, tf::csg::selection(0, e));   // A's walls of it
auto embed = tf::make_csg_mesh(graph, tf::csg::selection({0}));    // A cut by all, no boolean
```

The per-form parts partition the result face-for-face and re-weld into
the solid. `make_csg_domains` takes the same selection — each cell's
walls by contributor. Python: `graph.mesh(expr, selection=[0])`;
TypeScript: `graph.mesh(expr, { selection: [0] })`. Every existing
expression call is unchanged.

### The module map (breaking)

The ground the cut module held is split by mechanism:

- **`<trueform/arrangement.hpp>`** — mesh, polygon, and segment
  arrangements: the arrangement of a set of forms and its reads.
- **`<trueform/iso.hpp>`** — the scalar-field tier: `embedded_isocurves`,
  `make_isobands`, `make_isocontours`, `scalar_field_intersections`.
- **`<trueform/csg.hpp>`** — booleans, the CSG graph, expressions,
  selections, domains, and the outer shell.

Python and TypeScript follow the same map, so all three languages speak the
same module names; public function names, signatures, and defaults are
unchanged (TypeScript renames two result types:
`LabeledCutResult`/`LabeledCutResultWithCurves` are now
`LabeledBooleanResult`/`LabeledBooleanResultWithCurves`). There is no
compatibility shim. The removed entry points and their replacements:

**C++**

| Removed | Use instead |
|---------|-------------|
| `tf::embedded_intersection_curves` | `tf::make_mesh_arrangements` |
| `tf::embedded_self_intersection_curves` | `tf::make_polygon_arrangements` |
| `tf::intersections_between_polygons` | `tf::polygon_intersections` |
| `tf::intersections_within_polygons` | `tf::polygon_intersections` |
| `tf::triangulated_faces` | `tf::triangulated` |
| `tf::ear_cutter` | `tf::constrained_delaunay_triangulator`, or `tf::triangulated` for a whole mesh |
| `tf::delaunay_triangulator` | `tf::unconstrained_delaunay_triangulator`, or `tf::make_cdt(points)` |
| `tf::delaunay_flipper` | — no replacement; it existed only for the batch triangulator |

**Python**

| Removed | Use instead |
|---------|-------------|
| `tf.embedded_intersection_curves` | `tf.mesh_arrangements(..., return_curves=True)` |
| `tf.embedded_self_intersection_curves` | `tf.polygon_arrangements(..., return_curves=True)` |

**TypeScript**

| Removed | Use instead |
|---------|-------------|
| `embeddedIntersectionCurves` | `meshArrangements(meshes, { returnCurves: true })` |
| `embeddedSelfIntersectionCurves` | `polygonArrangements(mesh, { returnCurves: true })` |
| type `CutResultWithCurves` | `MeshArrangementResultWithCurves` / `PolygonArrangementResultWithCurves` |
| type `OuterShellOptions` | — `outerShell(mesh)` takes no options; the shell is a structural read of a settled arrangement |

### API changes

- `make_boolean(a, b, op[, sheets][, config])` — operands listed in `sheets`
  bound no volume and cut as oriented separators. An **open operand is a
  volume unless declared a sheet**; declare it a sheet for the previous
  open-mesh behavior.
- Booleans take `tf::arrangement_config` (an `intersect_config`, a
  `triangulation_type`, or both); `boolean_config` does not exist.
  Multi-nesting is always on.
- `make_boolean(..., tf::return_index_map)` returns `tf::stitch_index_map` —
  a producer-agnostic carrier consumed by `tf::stitch_*`.
- A swapped difference does not reverse winding.
- `intersect_config::tolerance` is the distance an input vertex may move to
  reach the lattice — a statement about the input, exact below it. A band on
  the predicates' comparisons does not exist.
- `tf::csg::inside(tags, e)` reads the named forms' surface lying INSIDE the
  region `e` bounds (both sides of a piece in it, stored winding) — how a
  sheet's surface within a solid is asked for; `tf::csg::selection` reads the
  region's boundary as before. `make_csg_domains` takes a boundary selection
  only.
- `tf::intersections_within_segments::build(segments)` takes no
  `intersect_config`: the segment tier is exact, like every tier.
- `make_intersection_curves` defaults to `primitives` in all three
  languages.
- `triangulated` resolves rather than refuses: a self-crossing face is
  split at its crossings, coincident vertices weld into one identity at the
  same coordinate — a resolved face need not name every vertex it was
  given; positions are unchanged, only names. Region fill is `labels != 0`.
- `tf::triangulated_faces` is removed. Its contract — corners indexed
  against a point table it did not return — cannot survive a resolution
  that mints a point; `tf::triangulated` returns the whole mesh, and the
  faces-level need is served by the arrangement mesh tier.
- The exact lattice is never a hardcoded default: entries and the
  triangulator classes resolve it from the coordinate type (float → int32,
  double → int64), and the planar-graph classes — which carry no coordinate
  type — take it from the caller. The iso cut resolves the same way,
  matching the arrangements.

- `fit_similarity_alignment` recovers the scale independent of the point
  count; it was `n` times too small
  ([#21](https://github.com/polydera/trueform/issues/21)).

### Validation

Full C++, Python, and TypeScript suites green; a 1000-pair real-world
corpus checked closed/manifold per pair against the recorded reference —
1000/1000 valid, including one pair the 0.9 reference itself failed; a
224-step iterated-carve chain; geological N-ary decomposition at
performance parity or better in every configuration.

The tolerance contract on the same corpus: at zero the output is
byte-identical to the exact arrangement, pair for pair; at bands of 1e-6
and 1e-5 every one of the 1000 arrangements is closed with no refusing
carrier and every boolean closed, where the retired mechanism left open
arrangements at both bands and annihilated half of the union mass at 1e-5.

**[Benchmarks](https://polydera.com/trueform/benchmarks)** — vs CGAL, VTK, libigl, Coal, FCL, nanoflann.

**[Documentation](https://trueform.polydera.com)** — tutorials, examples, and more.

### Installation

```bash
pip install trueform
python -m trueform.conan create
```
