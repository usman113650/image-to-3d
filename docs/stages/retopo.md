# Stage: retopo (raw mesh → editable quads)

**What.** Turns the dense generated triangle mesh (120k to 1.3M triangles) into a quad mesh an artist can
edit, at a polygon budget set from the object's size and kind.

**Comparison (M4 step 1, 2026-12-01).** Four free remeshers ran on the 10 regression objects (method B,
Hunyuan3D-2mv, as exported by M3). Every tool got the same cleaned input and the same budget, and up to three
tries to land within 15 % of it (`scripts/retopo/`). Means over the 10 objects:

| Remesher (licence) | quads % | irregular verts % | bad quads % | Hausdorff % | p99 dist % | budget % | s | thin parts lost / torn | rank |
|-|-|-|-|-|-|-|-|-|-|
| AutoRemesher 1.2 (MIT) | 99.7 | 2.1 | 0.5 | **1.5** | **0.48** | 97 | 3.9 | none | 2.39 |
| QuadriFlow, Blender 4.5 (MIT/GPL) | 100 | **1.8** | **0.1** | 5.2 | 0.71 | 95 | 7.5 | bucket handle, chair legs | **2.37** |
| Instant Meshes (BSD-3) | 100 | 3.5 | 0.6 | 7.5 | 2.10 | 102 | **1.3** | bucket handle; tears on vase, can, chair | 2.47 |
| QuadWild Bi-MDF via QRemeshify (GPL-3) | 100 | 2.8 | 5.9 | 1.3 | 0.50 | 113 | 8.0 (+18–88 first try) | none, but folds | 2.77 |

Distances are % of the bounding-box diagonal. "Bad quads" have a corner under 30° or over 150°. Rank is the
mean place over five criteria (shape, regularity, element quality, quad share, speed) per object. Sheets
(reference + each tool, front and back, edges drawn) are in `docs/stages/retopo/`, full rows in
`docs/stages/retopo/summary.md`.

**Picked: AutoRemesher** (the user, 2026-12-01). It is the only tool that kept every thin part on every object, it has the
best shape error, its grids are clean (few poles, almost no bad quads), it hits the budget, takes seconds, and
is MIT. Its weak spots: about 0.3 % of faces are triangles (needs a clean-up pass), thin hard-surface parts
come out slightly lumpy (hammer handle), and carved detail is softened. QuadriFlow gives the most regular
grids but drops thin parts. QuadWild keeps detail but folds quads on the chairs and the can and overshoots the
budget. Instant Meshes tears thin walls.

**In the engine (M4 step 2).** `stages/retopo.py`, between scale and export. It cleans the generated mesh
(`remesh.py`), sets the budget from the real size (`budget.py`: quads grow in proportion to the largest side;
mobile / pc / hero; organic or hard-surface), runs AutoRemesher, and measures the result (`quality.py`). The
size budget is a starting point: while the 99th-percentile distance to the high-poly is above 0.75 % of the
diagonal, the budget is raised 1.6x (up to 5 times, within the cap), because thin or detailed objects can't
keep their shape at their size budget. AutoRemesher sometimes collapses at one count and recovers at the next,
so the best-fitting round is kept, and raising stops after two rounds that don't beat it; a collapse (over 3x
the best p99) doesn't count as one (M10, version 4). Export keeps the quads in `.obj` and triangulates `.glb`.
Gates (the M4 gate): ≥ 98 % quads, ≤ 10 % irregular vertices, p99 ≤ 0.75 %. Settings: `--set retopo.kind=organic`, `retopo.platform=hero`,
`retopo.target_quads=N` (kept as given, no raise).

**Current number** (regression set, method B, 2026-12-01, `engine_table.py`): all 10 pass; mean p99 distance
**0.33 %** (worst: drill 0.75 %), quads 99.2–100 %, irregular vertices 0.6–4.4 %. Quads per object: apple
2,527 (10 cm), hammer 931 (30 cm, raised twice from 312), drill 1,276 (raised once), vase 1,394, watering can
3,789 (raised once), bucket 3,638, school chair 4,266, bust 5,857, TV 6,256, armchair 8,039. 16–40 s per
object. Sheet: `docs/stages/retopo/engine_sheet.jpg`. R5: the remesher's input (the generated mesh, 0.5–1.2 M
triangles) is cut to 200k with meshoptimizer instead of MeshLab's quadric collapse (8–21 s → 2–4 s); the
high-poly it is scored and baked against stays the full mesh. Stage 28 → 19 s mean on the R5 subset, same p99.
Asking AutoRemesher for three counts at once (it gives 0.3–1.0 of the count asked) was tried and saved nothing:
the runs share the CPU and the largest count is the slowest.

**Gate.** The plan's first M4 gate asked for Hausdorff ≤ 0.5 %, which one stray point on a crease can break; no remesher met it on most objects. With the user's OK (2026-12-04) it is now p99 ≤ 0.75 % (the worst 1 % of points left out), which all 10 objects meet. The user checked the quads in Blender and approved them for now (2026-12-04).

**Limits (unverified).** One run per tool with its default settings; tuning (sharp angles, adaptivity) may
change the order. The comparison used MeshSmith's "pc" budget (shape-relative); the engine
uses the real-size budget above. None of
the tools follows a face's natural edge loops. The judgement of "artist-editable" is still yours, in Blender.

**Reproduce.** `run.py <tool>` for each tool, then `report.py`. Outputs go to `D:\i23d_out\retopo\`; tools
live in `C:\i23d\tools\`.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: quad-dominant remesh (pymeshlab decimation, folded-over slivers collapsed, then triangles paired into quads; any quad that would face away from its normals is split back. About 59 % quads on the AI-set binoculars, with no folded faces; MeshLab's own pairing gave 95 % but folded 2.7 % of them, which failed the export re-import check). Inside the stage it also replaces AutoRemesher when AutoRemesher is missing, crashes, or fits worse than 1.5 % p99 and the quad-dominant mesh fits at least twice as well. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
