# Stage: lods (levels of detail)

**What.** LOD1, LOD2 and LOD3 with 1/2, 1/4 and 1/8 of LOD0's triangles, for when the object is small on
screen. LOD0 is the triangles the maps were baked on. Each LOD is simplified from LOD0 with meshoptimizer
(`engine/i23d/simplify.py`), with the UVs as an attribute and the UV seams kept closed, so every LOD uses the
same texture set. Each LOD's vertices are then moved along their normals onto LOD0's surface (a least-squares
fit with a guard against flipped triangles). A LOD under 100 triangles is not made. No Blender (R4).

**Why this way.** meshoptimizer (MIT) keeps a subset of LOD0's vertices and UVs, so the texture does not
slide: texture shift p90 on LOD3 is 0.5–3.4 texels, against 3.7–295 with Blender's Decimate. pyfqmr was
looked at and not used: it drops the UVs. meshopt alone had 2–3× Blender's shape error; the normal fit brings
it to about 1.4×, well inside the allowance below.

**Check.** Shape error of each LOD against LOD0 (99th-percentile distance both ways, % of the diagonal). A
LOD k is shown at about 1/2^k of LOD0's on-screen size, so it may have 2^k times LOD0's error: it passes
when p99 ≤ 0.75 % × 2^k. Gate: `err_ratio` (worst p99 over its allowance) ≤ 1, and each LOD ≤ 65 % of
the one before. Triangles mirrored in UV and area facing the wrong way are warnings.

**Current number** (2026-12-09, PC, 10 regression objects): all pass. `err_ratio` 0.026–0.139 (drill worst;
Blender: 0.021–0.105). UV seam mismatch p95 on LOD3 0.7–10 texels (Blender: 9.9–49). Flipped area ≤ 0.39 %.
Up to 12 triangles per LOD mirrored in UV (Blender: up to 3), warning only. Simplify + fit 0.12–1.0 s.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: position-only simplification
(no UV attribute), then no LODs. A missed gate does not stop the job; it becomes a quality flag in
`quality.md`, with the next rung offered as a retry.
