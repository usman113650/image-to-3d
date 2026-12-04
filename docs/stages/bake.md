# Stage: bake (high-poly detail → maps on the quads)

**What.** Bakes a tangent-space normal map (OpenGL / glTF convention) and ambient occlusion from the cleaned
high-poly onto the quads' UVs, with Cycles on the GPU (`engine/i23d/blender/bake.py`). Colour, roughness and
metal come from the [materials](materials.md) stage: the generators give shape only.

**How.** The quads are split into triangles once (the diagonal that is valid in UV, else the shorter one); the
bake and the .glb export use those same triangles and the bake's own vertex normals, so any glTF viewer's
MikkTSpace tangents match the bake. Rays start 2× the retopo stage's 99th-percentile distance outside the
quads. Checked: the exported .glb, re-imported into Blender, renders the same as the bake (0.0005 % grey
difference on the hammer).

**Check.** The high-poly, the quads, and the quads with the normal map are rendered from three cameras
under one light. `shading_err` is the mean grey difference to the high-poly with the map, `shading_err_nomap`
without. Gates: the map must not make shading worse (+0.25 % allowed), and `shading_err` ≤ 3 %.

**Current number** (2026-12-04, PC, GTX 1070 via OptiX): shading error 0.32–2.35 %, mean 1.15 %; without the
map 0.91–4.0 % (mean 2.29 %). The map removes 37–68 % of the difference. 1–4 s of bake per object (11 s for the armchair at 2048 px).

**Limits.** AO is dark on inner walls the generator closes off (watering can, bucket); that is the geometry,
not the bake. The render check uses grey clay, so it says nothing about colour yet.
