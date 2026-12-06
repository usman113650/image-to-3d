# AI-like test set (R0, frozen)

AI images of one object disagree with each other: the angles are not exactly 0/90/180/270°, the lens changes, the
shape shifts a little, details come and go, and the light changes. Real AI images have no ground truth, so this set
copies those faults in renders of objects whose true mesh and true colour we know. All 35 objects: the 10 of
`datasets/regression/` and the 25 of `datasets/bulk/`, same files, same placement. **Never delete or re-render;
add objects instead.**

## Per object

```
<id>/meta.json                    size, class, size hint, source, inputs, ground truth (regression-set format)
<id>/gt/mesh.glb                  ground-truth geometry (copy of the source set's), metres, front = -Y (Blender)
<id>/gt/albedo/turn_<az>.png      true base colour, no light, true shape: 8 turns at 20° up, 512 px, RGBA
<id>/gt/albedo/view_<input>.png   true base colour from each input image's own camera (true shape)
<id>/inputs/AI_one_image/00.png   one hero image (3/4 view), the one-image case
<id>/inputs/AI_multi/0k_<v>.png   front, right, back, left: the 2-4 view case (AI_two_views = front + back)
<id>/inputs/*/masks/              the cut-outs
<id>/ai_render.json               every camera, light, shape change, detail and 2D fault, per image
```

## The faults (per image, seeded by the object id; `scripts/ai/render.py`, `scripts/ai/build.py`)

| Fault | Truth images (hero, multi front) | Other views (right, back, left) |
|-|-|-|
| angle | ±10° (hero) / ±4° (front) off, tilt 0–28°, roll ≤ 1.5° | 5–15° off nominal, tilt -3–15°, roll ≤ 3° |
| lens | 35–85 mm (hero); 50–135 mm or orthographic (front) | 35–135 mm or orthographic (40 %) |
| framing | 72–90 % fill, ≤ 2.5 % off-centre | 72–90 % fill, ≤ 5 % off-centre |
| shape | true shape | smooth non-rigid change (stretch, taper, bend, low wave), largest move 3–8 % of the diagonal |
| extra detail | none | 70 %: a knob, block or bead 3–6 % of the diagonal, on a surface facing that camera only |
| lost detail | none | 50 %: a disc 2.5–5 % of the image inpainted away inside the object |
| light | random key side, 1–3 W/m², 5–45° soft, 4800–7200 K, tinted fill, exposure 0–0.5, AgX punchy | same |
| 2D | saturation 1.0–1.2, contrast 1.0–1.08, slight blur or sharpen | saturation 0.9–1.25, contrast 0.95–1.12, blur ≤ 1.5 px or sharpen |

The truth images are the ones an AI pipeline treats as given (the hero image; the front image a multi-view model is
fed), so they keep the true shape. Strength was set by eye against real AI multi-view images
(Hunyuan3D-2's examples), `compare_sheet.jpg`; those are never scored.

## Scoring

* shape: Chamfer of the final quads to `gt/mesh.glb` after pose and scale alignment (`scripts/bakeoff/score.py`)
* texture: base colour drawn from the true-colour cameras and compared with `gt/albedo/` (colour error, SSIM, cut-out
  overlap), `scripts/ai/texture_score.py`
* `scripts/bulk/run.py` with `I23D_SET=ai` reports success and accuracy separately (2–4 views: `AI_multi`,
  `AI_two_views`; one image: `AI_one_image`)

## Baseline (R0, v1 pipeline, 2026-12-06): `baseline/`

| run | success | accurate | shape mean | tex err truth view | tex err 8 turns | same objects from clean photos |
|-|-|-|-|-|-|-|
| AI_multi (4 views) | 29 of 35 | 3 of 35 | 1.03 % | 0.136 | 0.141 | 0.102 / 0.112 (29 objects) |
| AI_one_image | 30 of 35 | 3 of 35 | 1.04 % | 0.160 | 0.186 | 0.125 / 0.138 (21 objects) |

Misses, 4 views: texture 22, size 8, stopped 6 (charts don't fit 3, UV flipped, UV coverage, retopo gates), shape 5.
One image: texture 25, size 9, stopped 5 (UV coverage 4, UV overlap 1), shape 3, time 2.
Clean photos meet the 0.10 texture bar on 19 of 29 objects, the AI-like views on 7: inconsistent views cost about
0.035 of colour error.

## Limits (say them when reporting)

* True colour is the base colour, so shiny metal (chair legs, chrome) is darker in the truth than in any image; such
  parts add error even for perfect photos. The clean-photo column is the fair reference, not 0.

* Renders, not real AI images: the faults are the ones listed, at a chosen strength. Real AI faults also include
  wrong part counts, melted text and pose changes on characters, which are not modelled.
* Extra details are simple primitives; lost details are 2D inpaints, not missing geometry.
* The objects are game assets: some fine detail lives only in the normal map.

## Rebuild

```
C:/i23d/venv/Scripts/python.exe scripts/ai/build.py --samples 48 --keep-going   # about 2-3 min per object
C:/i23d/venv/Scripts/python.exe scripts/ai/build.py --sheet-only
```
Needs Blender 4.5 and each source set's `raw/` (`scripts/regression/fetch.py`, with `I23D_SET=bulk` for the bulk set).
