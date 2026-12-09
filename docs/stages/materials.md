# Stage: materials (photos → PBR textures)

**What.** Makes the base colour and the ORM texture (occlusion R, roughness G, metal B) for the quads, on the
UVs from the uv stage. The shape models give no colour, so the colour comes from the input photos
(`engine/i23d/stages/materials.py`, `project.py`, `texture.py`, `raster.py`; numpy only, no GPU, no Blender).

**How.**
1. *Cameras.* The photos carry no camera data, only a view name. Each photo's camera (turn, tilt, distance) is
   found by matching the mesh's outline to the photo's cut-out. All photos are fitted together first (one
   tilt and distance for the set), because one outline can't tell a tilt from perspective; then each photo
   may move away from it where that clearly fits better.
2. *Projection.* Every texel asks each photo what it sees there, through a depth buffer (hidden texels get
   nothing). Weight = cos³ of the angle to the camera × distance inside the cut-out (mask edges carry
   background colour). Highlights that change between photos are turned down.
3. *Fill.* Texels no photo saw (undersides, deep cavities) take the colour of the nearest seen surface.
   Empty atlas space takes the nearest chart colour, so filtering doesn't bleed into seams.
4. *De-light (soft).* The light baked into the photos is modelled as ambient + one direction (order-1
   spherical harmonics, robust fit, so colour patches count as outliers) times half the bake's AO, and divided
   out. A texel is never brightened more than ~3×. "Fully lit" is the light's 90th percentile over the seen
   texels, not its brightest direction (R3, `light_ref`): with the peak, objects whose pictures were already
   bright came out pale (AI alarm clock 0.17 → 0.29). AI 4 views 0.135 → 0.132 at the truth view, 0.142 → 0.133
   over 8 turns; regression photos (B) albedo 0.109 → 0.108.
5. *Roughness, metal.* The base colour is split into parts by colour (`regions.py`: Lab k-means, close
   colours merged, parts under 3 % dropped, smoothed over the surface; `regions.png`). Each part takes a
   preset from `region_presets` (plastic, painted, metal, wood, ceramic, stone, fabric, rubber, organic),
   picked in the review's Parts panel; parts without one use the object's `preset` or
   `roughness`/`metallic` (default 0.5 / 0). Colour alone can't tell metal from grey plastic (on the
   regression set the hammer's steel head and the drill's grey plastic look alike), so nothing is guessed.

**Why these choices** (all on the 10 regression objects, scored against their true Poly Haven textures with
`scripts/materials/run.py`; "albedo err" = mean |ours − truth|, sRGB 0–1, after one exposure gain per object,
on seen texels where the true colour is flat within 1 % of the size, so the generator's shape error can't
swap colours):

| Setting | albedo err (mean of 10) | Note |
|-|-|-|
| no de-lighting | 0.088 | |
| **soft, AO 0.5, cap** (default) | **0.067** | every object equal or better than none |
| soft, no AO | 0.068 | |
| order-2 light, full AO, no cap | 0.065 | but the watering can blew up (texels ×1000) and the absolute error rose to 0.165 |
| exposure levelling on | 0.090 | made it worse on these same-exposure renders, so off by default |

Roughness from highlights was tested: how much a texel's brightness changes between the photos did not
track its true roughness (correlation −0.36 to +0.35, and the glossy vase showed the least change). So no
roughness is guessed from photos; presets instead.

## Which colour method (R2, `method: auto`)

| Input | Method | Why |
|-|-|-|
| 2–4 images | `project` (above), soft de-light | nothing tried beat it on AI views; de-light helps there |
| 1 image | `mirror`: project the one image; unseen texels copy their mirror image across the left-right and front-back planes where the shape is symmetric, then the nearest seen colour; **no de-light** | de-light must guess the light on sides it can't see and brightens them |
| optional | `paint`: Hunyuan3D-Paint v2.0 turbo draws 6 views from the front image; the image wins where it sees well | cleanest result; ~1 min and 5 GB of the card |

Bake-off (`scripts/r2/`, R0 AI-like set, 35 objects; colour error of the base colour against the true albedo
from the input's camera / over 8 turns, sRGB 0–1; the lit input itself is 0.127 from the truth with 4 views):

| | v1 | mirror, no de-light | warped multi-view (T2) | Paint (6 hard objects) |
|-|-|-|-|-|
| 1 image | 0.163 / 0.189 | **0.128 / 0.132** | – | drill: 0.079 / 0.082 (v1 0.204) |
| 4 views | **0.135 / 0.142** | 0.141 / 0.158 | 0.130 / 0.140 | 0.160 / 0.156 (v1 0.194 / 0.174) |

Paint mutes colours and loses colours only side views show. Its UNet is two 3.5 GB networks (one reads the
image, one paints); on the card together they peaked at 8.1 GB, over the ~7 GB Windows leaves free, and the
driver spilled into system memory (550-650 s). Now only one is on the card at a time and the image is read once,
not every step: drill 552 s → 42-62 s, peak 4.9 GB, the same six views pixel for pixel. Fallbacks: `project`,
then `flat`.

**Gate.** `colour_err` ≤ 0.05: the projected colour, re-rendered from each photo's fitted camera, against
the photo (mean absolute difference, sRGB 0–1, averaged over the photos). It checks alignment, blur and
seams, not the de-lighting (that needs the truth, which only the regression set has).

**One-image camera (R3).** With one image the turn is searched all the way round (`ONE_IMAGE_YAW`), not
±25° from the named view: hero shots sit 25–45° round, and the clamp projected the texture from the wrong
side (alarm clock 0.267 → 0.168, TV 0.193 → 0.126). Left-right symmetric shapes can still come out
mirrored (unverified how often).

**Current numbers** (2026-12-04, cloud CPU, method B photos, on the M5 quads):

| asset | camera fit IoU (worst photo) | tilt found (true 28°) | seen % | colour_err | albedo err, none → de-lit | roughness err (default 0.5) |
|-|-|-|-|-|-|-|
| apple | 0.96 | 26° | 76 | 0.023 | 0.065 → 0.064 | 0.20 |
| armchair | 0.94 | 26° | 80 | 0.014 | 0.113 → 0.074 | 0.22 |
| bucket | 0.92 | 25° | 73 | 0.008 | 0.088 → 0.065 | 0.11 |
| bust | 0.95 | 22° | 83 | 0.012 | 0.077 → 0.046 | 0.20 |
| drill | 0.88 | 27° | 82 | 0.017 | 0.083 → 0.076 | 0.05 |
| hammer | 0.84 | 0° | 90 | 0.007 | 0.068 → 0.043 | 0.27 |
| school_chair | 0.81 | 26° | 70 | 0.030 | 0.113 → 0.106 | 0.22 |
| tv | 0.97 | 25° | 81 | 0.009 | 0.071 → 0.052 | 0.12 |
| vase | 0.96 | 10° | 80 | 0.006 | 0.081 → 0.031 | 0.36 |
| watering_can | 0.82 | 38° | 50 | 0.028 | 0.122 → 0.110 | 0.27 |

All 10 pass (worst 0.030). Time: 3–38 s per object for the textures plus 15–40 s for the camera fit on the
cloud CPU. Sheets: `materials/<asset>.jpg` (photo, the exported .glb rendered in Blender 4.5 from 4 turns,
base colour texture) and `materials/overview.jpg`.

**Limits (say them).** Inputs are renders, not real photos (no noise, one exposure). The tilt is wrong where
the outline can't show it: the thin hammer (0°) and the round vase (10°), where tilt and perspective look
alike; the colour still lines up there (colour_err 0.007 and 0.006). About a quarter of each surface is
never seen by the four photos (half of the watering can) and is filled from its neighbours. Mixed objects (the hammer's metal head on a wooden handle) need the Parts panel: by default every part
keeps the object's roughness and metal.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: one flat colour: the median colour of the front cut-out. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
