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

**Current number** (2026-12-06, PC, bake v2): shading error 0.22–0.99 %, mean 0.66 % (was 1.15 % before the
same-surface mask); without the map 0.78–2.86 %. Version 2 only compares pixels where both renders see the same
surface (depths agree, outlines eroded 1 px): outlines and occlusion edges of thin parts were most of the old
error (lantern 5.07 → 2.52 %). 1–4 s of bake per object.

**Limits.** AO is dark on inner walls the generator closes off (watering can, bucket); that is the geometry,
not the bake. The render check uses grey clay, so it says nothing about colour yet.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: Cycles on the CPU, then flat maps without Blender (flat normal map, white AO, no render check). A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
