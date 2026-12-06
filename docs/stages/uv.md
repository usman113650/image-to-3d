# Stage: uv (quads → charts in a texture sized by real size)

**What.** Cuts the retopo quads into UV charts, flattens them and packs them into a square texture. The
texture size follows the object's real size: the smallest power of two (512 to 4096 px) that gives the
platform's texel density once the charts are packed (256 / 512 / 1024 px per metre for mobile / pc / hero).

**How.** In Blender (`engine/i23d/blender/uv.py`): Smart UV Project's charts as a start; charts under 6
polygons or 0.4 % of the surface merged into the neighbour they share most border with; ABF++ flattening;
then, up to 6 rounds, charts that fold, mirror or cover themselves are cut in two across their 3D length,
charts longer than 2.5× their width are cut across, and sprawling L/V charts (under 60 % of their convex hull)
are cut in two. Polygons folded in 3D (a few the remesher leaves) get a chart of their own. Packing
(`uvpack.py`): rasterised greedy placement, biggest first, four turns each, FFT overlap tests; Blender's
packer also runs, and the fuller of the two overlap-free packings is kept. Measured by `uvq.py`; the bake
and the export split quads on the same diagonal the measurement uses.

**Why not the alternatives.** Smart UV Project alone stretches curved charts (mean stretch 1.10–1.30) and
leaves many slivers. xatlas splits quads across charts, which a quad mesh can't carry. Blender's packer alone
filled 37–60 % of the square.

**Gates.** 0 flipped polygons, 0 overlapping texels, nothing outside 0–1, density at or above the target,
fill ≥ 0.55 (the plan asked 0.70; the user changed it to 0.55 on 2026-12-04, because density, not fill, is what the size budget needs).

**Current number** (regression set, method B, 2026-12-04, on the PC): no flips or overlaps on any object;
stretch 1.006–1.024; every object at or above 512 px/m; fill 0.59–0.74, mean 0.65. Round or curved charts
pack worst (apple, armchair 0.59). 10–100 s per object, mostly packing.

**Sheets.** `docs/stages/uv/<asset>.jpg`: UV layout, high-poly vs quads + normal map, normal and AO maps (made in the cloud with a CPU bake; the PC's GPU numbers match within 0.1 %). `overview.jpg` has all ten. Rebuild: `engine_table.py --uv-sheet <dir>`.

**Fill.** 0.70 isn't met on 7 of 10. More fill needs straighter charts (more seams) or a better packer.
Small objects already get more density than the target, because 512 px is the minimum texture.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: box projection without Blender: each polygon along the axis nearest its normal, then the same density pass and packer. More seams and some stretch on slanted faces. Before any rung: polygons the flattening collapsed or mirrored get a chart of their own, and every chart is brought to one texel density (this fixed "charts don't fit the square" on drill, lantern and tin can, and the flip on tv). A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
