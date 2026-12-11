# Stage: uv (quads → charts in a texture sized by real size)

**What.** Cuts the retopo quads into UV charts, flattens them and packs them into a square texture. The
texture size follows the object's real size: the smallest power of two (512 to 4096 px) that gives the
platform's texel density once the charts are packed (256 / 512 / 1024 px per metre for mobile / pc / hero).

**How.** No Blender (`engine/i23d/unwrap.py`, R4). Charts: polygons grouped by the nearest of a set of
projection directions within 66° (largest polygons pick first, like Smart UV Project); charts under 6 polygons
or 0.4 % of the surface merged into the neighbour they share most border with. Flattening: LSCM, then SLIM
(symmetric Dirichlet) from libigl, per chart; a chart LSCM leaves mostly mirrored is mirrored back, and SLIM's
result is kept only if it has no flips. Then, up to 6 rounds, charts that fold, mirror or cover themselves are
cut in two across their 3D length, charts longer than 2.5× their width are cut across, and sprawling L/V charts
(under 60 % of their convex hull) are cut in two. Polygons folded in 3D get a chart of their own. Packing
(`uvpack.py`): rasterised greedy placement, biggest first, four turns each, FFT overlap tests. Measured by
`uvq.py`; the bake and the export split quads on the same diagonal the measurement uses.

**Why not the alternatives.** Smart UV Project alone stretches curved charts (mean stretch 1.10–1.30) and
leaves many slivers. xatlas alone splits quads across charts, which a quad mesh can't carry (3–5 % of polygons
end up as charts of their own). Blender (ABF++ and its packer) is gone so the app runs without it: LSCM + SLIM
stretch slightly more than ABF++ (1.009–1.036 vs 1.006–1.024) but even out texel density far better
(spread 1.01–1.05 vs 1.04–1.21).

**Gates.** 0 flipped polygons, 0 overlapping texels, nothing outside 0–1, density at or above the target,
fill ≥ 0.55 (the plan asked 0.70; the user changed it to 0.55 on 2026-12-04, because density, not fill, is what the size budget needs).

**Current number** (regression set, method B, 2026-12-09, on the PC, no Blender): no flips or overlaps on any
object; stretch 1.006–1.036; density spread 1.01–1.05; fill 0.55–0.73, mean 0.65 (armchair at the 0.55 gate:
Blender's packer, which filled it to 0.59, is gone). 7–39 s per object (was 22–134 s with Blender), mostly
packing; the unwrap itself 0.6–3.7 s. Bake error unchanged. AI-like sets (2 × 35): no flips or overlaps; gate
misses 6 → 4, all fill (AI_multi apple 0.51 and rocking chair 0.53 are new; few large round charts, or hundreds
of small ones, pack worst). Objects with hundreds of charts spend minutes packing (rocking chair 216 s;
R5: 154 s, the four turns are tested in parallel, layouts unchanged).

**Sheets.** `docs/stages/uv/<asset>.jpg`: UV layout, high-poly vs quads + normal map, normal and AO maps (made in the cloud with a CPU bake; the PC's GPU numbers match within 0.1 %). `overview.jpg` has all ten. Rebuild: `engine_table.py --uv-sheet <dir>`.

**Fill.** 0.70 isn't met on 7 of 10. More fill needs straighter charts (more seams) or a better packer.
Small objects already get more density than the target, because 512 px is the minimum texture.

**Fallbacks (R1).** If the stage fails it runs again on its next rung. First xatlas (MIT): its charts and flattening on the triangulated polygons; a polygon xatlas splits across charts, or leaves folded, gets a chart of its own, and a chart xatlas mirrors is mirrored back. Then box projection: each polygon along the axis nearest its normal. Both use the same density pass and packer; more seams, and box stretches slanted faces. Before any rung: polygons the flattening collapsed or mirrored, or left one rounding error from folding, get a chart of their own, and every chart is brought to one texel density (this fixed "charts don't fit the square" on drill, lantern and tin can, and the flip on tv). A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
