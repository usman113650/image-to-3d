# Stage: lods (levels of detail)

**What.** LOD1, LOD2 and LOD3 with 1/2, 1/4 and 1/8 of LOD0's triangles, for when the object is small on
screen. LOD0 is the triangles the maps were baked on; each LOD is decimated from LOD0 in Blender (Decimate,
collapse, `engine/i23d/blender/lods.py`), keeping the UVs, so every LOD uses the same texture set. A LOD
under 100 triangles is not made.

**Why this way.** Collapse decimation is in Blender already (no new dependency), keeps UV seams in place, and
decimating each LOD from LOD0 stops errors adding up. meshoptimizer would share LOD0's vertices, but its
Python package has no Windows wheel.

**Check.** Shape error of each LOD against LOD0 (99th-percentile distance both ways, % of the diagonal). A
LOD k is shown at about 1/2^k of LOD0's on-screen size, so it may have 2^k times LOD0's error: it passes
when p99 ≤ 0.75 % × 2^k. Gate: `err_ratio` (worst p99 over its allowance) ≤ 1, and each LOD ≤ 65 % of
the one before. Triangles mirrored in UV and area facing the wrong way are warnings.

**Current number** (2026-12-04, PC, 10 regression objects): all pass. `err_ratio` 0.021–0.105 (drill worst),
so every LOD is at least 10× inside its allowance. LOD3 has 232 (hammer) to 2010 (armchair) triangles. 1–3
triangles per LOD mirrored in UV on 6 of 10 objects (warning only).

**Fallbacks (R1).** If the stage fails it runs again on its next rung: no LODs. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
