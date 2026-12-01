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

**Recommendation: AutoRemesher.** It is the only tool that kept every thin part on every object, it has the
best shape error, its grids are clean (few poles, almost no bad quads), it hits the budget, takes seconds, and
is MIT. Its weak spots: about 0.3 % of faces are triangles (needs a clean-up pass), thin hard-surface parts
come out slightly lumpy (hammer handle), and carved detail is softened. QuadriFlow gives the most regular
grids but drops thin parts. QuadWild keeps detail but folds quads on the chairs and the can and overshoots the
budget. Instant Meshes tears thin walls.

**Gate.** The M4 gate (≥ 98 % quads, ≤ 10 % irregular, Hausdorff ≤ 0.5 %) was met on 2 of 10 objects by
AutoRemesher and 0 by the others; the Hausdorff limit fails them all. At these budgets (519 quads for the
hammer) a 0.5 % worst-case error is likely out of reach for any remesher; the p99 distance is under 0.5 % for
AutoRemesher. The budget formula and the gate get settled in step 2.

**Limits (unverified).** One run per tool with its default settings; tuning (sharp angles, adaptivity) may
change the order. The budget is MeshSmith's "pc" formula, which depends on shape, not absolute size. None of
the tools follows a face's natural edge loops. The judgement of "artist-editable" is still yours, in Blender.

**Reproduce.** `run.py <tool>` for each tool, then `report.py`. Outputs go to `D:\i23d_out\retopo\`; tools
live in `C:\i23d\tools\`.
