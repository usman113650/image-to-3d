# Stage: generate (images → raw mesh)

**What.** A pretrained shape model turns the input images into a raw, untextured mesh. One interface:
`generate(images, hints) → raw_mesh`. Everything after this stage (scale, repair, retopo, UV, bake,
materials) is deterministic and doesn't depend on which model made the shape.

**Default (chosen 2026-12-01 from the M2 bake-off): Hunyuan3D-2mv turbo with method B, 2–4 photos**
(front, right, back, left). It runs in about 75 s and peaks at 4.9 GB on the GTX 1070, in fp32 with 5 steps
and octree resolution 380.
**One-image fallback: Hunyuan3D-2mini turbo**, about 30 s and 4.8 GB. Both share one code path
(`hy3dgen`, FlashVDM decoder).

**Why.** Each model ran on the 10 regression objects with each input method it accepts, using seed 0.
Shape was scored against ground truth after pose and scale alignment (`scripts/bakeoff/`). Each row is
the mean over the 10 objects:

| Model, input | Chamfer % of diagonal ↓ | F-score @1% ↑ | F-score @2% ↑ | s | GB |
|-|-|-|-|-|-|
| Hunyuan mv, B few photos | **0.83** | **0.76** | **0.96** | 75 | 4.9 |
| TripoSG, A one photo | 0.87 | 0.73 | 0.93 | 474 | 6.2 |
| Hunyuan mv, D ideal multi-view | 0.88 | 0.74 | 0.92 | 72 | 4.9 |
| TripoSG, C hero image | 0.94 | 0.75 | 0.92 | 480 | 6.2 |
| Hunyuan mini, C | 0.96 | 0.71 | 0.92 | 30 | 4.8 |
| Hunyuan mini, A | 1.00 | 0.67 | 0.91 | 31 | 4.8 |
| Stable Fast 3D, C | 1.56 | 0.64 | 0.81 | 4 | 6.1 |
| Stable Fast 3D, A | 1.77 | 0.61 | 0.78 | 4 | 6.1 |

* Multi-view is the only setup that rebuilds the backs it can see. The single-image models invent the back.
* TripoSG is close in shape but about 6 times slower. Stable Fast 3D's surfaces are lumpy and its chairs come out bent.
* The ideal rendered multi-view (D) did not beat a few photos (B), so the AI-made multi-view (5.6 GB view
  model) isn't worth adding. Between one photo (A) and a clean hero image (C), the gap was small for every model.

**Limits (unverified).** The inputs are renders, not real photos. There was one seed per run and only 10
objects, so gaps under about 0.05 are probably noise. The scorer doesn't search tilted poses. The apple is
nearly a sphere, so it separates the models poorly. Hunyuan mv's left/right view order was checked by
swapping the two views: the difference was under 7% either way, and neither order won on every object.

**In the engine.** `engine/i23d/generators/`: `hy-mv` and `hy-mini` are ported from the bake-off with the
same settings, and `auto` picks between them by the number of views. `placeholder` is an ellipsoid with the
object's proportions, used for tests on machines without the GPU. Hunyuan's output is Y-up with its front
towards +Z, the same as the engine frame, so no rotation is needed. This was checked on 2026-11-30: rendered
next to the GT, and the best fit about up was at 0° for all 7 non-round assets in B (drill: 1.5 % of the
diagonal at 0°, 12 % at 90°). In the engine, hy-mv takes 62–67 s per asset once loaded (the load is 71–78 s,
once per worker), and hy-mini takes 28–32 s (load 55 s). Both peak at 4.9 GB.

**R5 speed** (PC, 2026-12-11, 6-object subset, `scripts/r5/gen_variants.py`): hy-mv takes 4 steps instead of 5
(−9 s), and weights cross to and from the GPU in fp16 and are cast there (−7 s, the same mesh to the face).
Model time 72.6 → 55.4 s mean. Shape against the truth, raw mesh: 5 steps 0.956 %, a second seed 0.957 %, 4 steps
0.935 %, so the change is inside seed noise. Octree 256 instead of 380 saved only 4 s for half the faces (less
detail for the normal bake), so it stays at 380. The app already loads the model while images are added.

**Reproduce.** `run.py <model>` writes the meshes, then `report.py` writes the scores, renders and sheets.
Outputs go to `D:\i23d_out\bakeoff\`.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: the single-image model (less memory), then the placeholder shape (an ellipsoid of the cut-out's proportions, no GPU), so the later stages still run and the shape can be retried. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
