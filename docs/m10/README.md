# M10 bulk test results

25 new objects (CC0, Poly Haven, `datasets/bulk/`), none of them tuned on. Pass = every stage gate, shape
Chamfer ≤ 1.5 % of the diagonal, each side within 15 % of the truth (or 2 % of the longest side), ≤ 600 s.
Release bar (user, 2026-12-05): 90 % with photos, 80 % with one photo. Decision (user, 2026-12-06): release,
steer users to 2-4 photos; the Images step says one photo guesses the depth.

| run | photos | pass | note |
|-|-|-|-|
| B1 | 2-4 | 15/25 (60 %) | first run, mean 263 s |
| B2 | 2-4 | 18/25 | export v9, UV retry |
| B3 | 2-4 | 19/25 | bake v2 |
| B4 + B4_fix | 2-4 | **22/25 (88 %)** | retopo v4, export v12, collision v2; mean 233 s, max 532 s |
| A1 | 1 | 16/25 (64 %) | mean 300 s |
| A2 + A2_fix | 1 | **17/25 (68 %)** | same code as B4 |

Left with photos (shape-model limits, not pipeline failures): binoculars (strap: shape 1.57 %, size 16 %),
boombox (antenna: size 22 %), cardboard_box (flaps: shape 1.69 %).
Left with one photo: 7 objects have a side ≥ 15 % off (the depth guess, or the shape turned 90°: blowtorch),
alarm_clock shape 1.66 %, rocking_chair UV fill 0.540 (gate 0.55).

**General fixes in M10** (each names the failure it handles; see the commits):
export v9-v12 (LOD knife-edge folds split, Newell winding check, unit normals, no zero MikkTSpace tangents,
size check on used vertices only), UV v3 (retry with shorter charts when fill < 0.55), bake v2 (shading
error only where the renders see the same surface), retopo v3-v4 (keep the best round, up to 5 raises, a
collapsed round doesn't stop the raising), collision v2 (CoACD on a ~4k-triangle LOD), rough shape preview.

**Regression set** (method B, PC), start of M10 (`reg_after.json`) → end (`reg_m10d.json`). Only the bake
error and collision time changed; every object passes.

| object | scale err % | retopo p99 % | quads | UV fill | bake err % | LOD ratio | coll cover % | glTF errors | reimport | collision s |
|-|-|-|-|-|-|-|-|-|-|-|
| drill | 6.1 | 0.746 | 1276 | 0.6854 | 2.35 → 0.99 | 0.105 | 100 | 0 | 1 | 40 → 40 |
| hammer | 25.1 | 0.48 | 931 | 0.7103 | 1.65 → 0.94 | 0.051 | 100 | 0 | 1 | 2 → 2 |
| tv | 3.5 | 0.328 | 6256 | 0.6253 | 1.19 → 0.85 | 0.021 | 100 | 0 | 1 | 67 → 52 |
| vase | 5 | 0.238 | 1394 | 0.6151 | 0.57 → 0.4 | 0.085 | 100 | 0 | 1 | 11 → 11 |
| watering_can | 18 | 0.239 | 3789 | 0.7603 | 1.05 → 0.42 | 0.028 | 100 | 0 | 1 | 33 → 33 |
| bucket | 12 | 0.276 | 3638 | 0.806 | 1.56 → 0.96 | 0.034 | 100 | 0 | 1 | 20 → 20 |
| bust | 7.5 | 0.156 | 5857 | 0.6549 | 0.68 → 0.51 | 0.032 | 100 | 0 | 1 | 34 → 24 |
| school_chair | 0.6 | 0.358 | 4266 | 0.6705 | 1.08 → 0.66 | 0.036 | 100 | 0 | 1 | 24 → 19 |
| armchair | 2.9 | 0.229 | 8039 | 0.5867 | 1.03 → 0.61 | 0.028 | 100 | 0 | 1 | 57 → 37 |
| apple | 4.4 | 0.232 | 2527 | 0.56 | 0.33 → 0.22 | 0.048 | 100 | 0 | 1 | 66 → 66 |

**Preview** (`preview_timing.md`): rough shape 57 s after Generate with photos once the model is loaded
(97 s right after the app starts), 25-34 s with one photo.

**Not yet good:** alarm_clock takes 532 s, 223-319 s of it collision (CoACD on a 7.3k-triangle, open LOD1).
Retopo needed all 5 rounds on camera and alarm_clock (69-116 s).
