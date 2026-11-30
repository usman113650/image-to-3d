# Regression set (frozen)

10 objects that every stage change is measured on. **Never delete or re-render these files.** If the set
needs to grow, add new objects. Don't replace the old ones.

| id | object | class | real size (x × y × z) |
|-|-|-|-|
| drill | Cordless drill | hard-surface, asymmetric | see `meta.json` |
| hammer | Cross-pein hammer | long thin tool | |
| tv | Old television | boxy, flat panels | |
| vase | Ceramic vase | round / lathe | |
| watering_can | Metal watering can | thin spout, handle hole, open top | |
| bucket | Wooden bucket | open container with cavity | |
| bust | Marble bust | organic, face | |
| school_chair | School chair | thin tubes | |
| armchair | Armchair | large, soft + carved wood | |
| apple | Apple | small smooth organic | |

All are CC0 models from [Poly Haven](https://polyhaven.com), so each has a true ground-truth mesh.

## Per object

```
<id>/meta.json          real size (m), class, size hint text, source + licence, GT stats and sha256
<id>/gt/mesh.glb        ground-truth geometry, metres, standing on the floor, front = -Y (Blender)
<id>/render_info.json   every camera (matrix_world, lens or ortho scale), so inputs can be aligned to GT
<id>/inputs/A_one_photo/   1 realistic 3/4 photo (room HDRI light, plain floor, 50 mm lens)
<id>/inputs/B_few_photos/  4 photos: front, right, back, left
<id>/inputs/C_hero/        1 flat-lit 3/4 view on white, like a clean AI image (+ masks/)
<id>/inputs/D_multiview/   4 flat-lit orthographic views on white: the ideal "AI multi-view" (+ masks/)
```

Method D here is the best case: perfect, consistent views. In M2, the real D method makes its views
from the C image with an AI model, and those results get compared against this ideal.

## Limits (say them when reporting)

* All inputs are renders, not real photos. Lighting is realistic, but there's no sensor noise, motion blur
  or clutter.
* These are game assets, so some fine detail lives only in the normal map. The GT mesh is slightly
  smoother than the renders.

## Rebuild

```
C:/i23d/venv/Scripts/python.exe scripts/regression/fetch.py    # downloads ~40 MB to raw/ (not committed), md5-pinned
C:/i23d/venv/Scripts/python.exe scripts/regression/build.py    # renders with Blender 4.5, about 2 min per object on the GTX 1070
```

`sources.lock.json` pins every source file by md5, so a rebuild uses exactly the same assets.
