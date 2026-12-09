# Stage: bake (high-poly detail → maps on the quads)

**What.** Bakes a tangent-space normal map (OpenGL / glTF convention) and ambient occlusion from the cleaned
high-poly onto the quads' UVs by ray casting on the CPU (`engine/i23d/raybake.py`, Embree through `embreex`,
Apache-2). No Blender. Colour, roughness and metal come from the [materials](materials.md) stage.

**How.** The quads are split into triangles once (the diagonal that is valid in UV, else the shorter one); the
bake and the .glb export use those same triangles, their vertex normals (corner-angle weighted, as Blender) and
their MikkTSpace tangents (`engine/i23d/mikk.py`, a numpy port of the reference code; equal to Blender's
`calc_tangents` within 0.001° on the regression set). Normal map: 2×2 rays per texel, starting 2× the retopo
stage's 99th-percentile distance outside the quads and going inward; the first high-poly hit gives the normal,
written in the texel's tangent frame so that a viewer's `t·x + b·y + n·z` gives it back. AO: 64 cosine-weighted
rays per texel from the high-poly hit point. Chart edges are extended by the UV margin.

**Check.** The high-poly, the quads, and the quads with the normal map are rendered as grey clay from three
cameras under one light, with our own rasterizer (`raster.py`; Lambert, no shadows), the map applied as a glTF
viewer applies it. `shading_err` is the mean grey difference to the high-poly with the map, `shading_err_nomap`
without, counted only where both renders see the same surface. Gates: the map must not make shading worse
(+0.25 % allowed), and `shading_err` ≤ 3 %.

**Current number** (2026-12-09, PC, bake v4, regression set): shading error 0.13–0.44 %, mean 0.26 % (no map
1.37 %); stage 2.7–27 s, mean 9.1 s (Blender Cycles bake: 9.0–28.4 s, mean 17.7 s). One check on both bakes: the
old Cycles check gives 0.66 % (Blender's maps) and 0.63 % (ours); the two normal maps differ by 0.3° on average.

**Limits.** AO is dark on inner walls the generator closes off (watering can, bucket); that is the geometry,
not the bake. The render check uses grey clay, so it says nothing about colour.

**Fallback (R1).** If the stage fails it runs again as flat maps (flat normal map, white AO, no render check). A
missed gate becomes a quality flag in `quality.md`, with the flat rung offered as a retry.
