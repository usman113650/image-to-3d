# Bulk test, B_few_photos: 1 of 2 pass (50 %)

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, size error <= 15 %, <= 600 s.

| object | pass | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| tin_can | yes | 0.696 | 0.8378 | 3.6 | 14.1 | 80.3 | 5122 | 0.6363 | 1.64 | 0.0265 | 1 | 11.1 |  |
| lantern | **no** | 0.868 | 0.7722 | 7.6 | 0.1 | 73.8 | 3668 | 0.6955 | 5.07 |  | 0 | None | stopped: gate failed: bake.shading_err = 5.07, needs <= 3.0 |

Time: mean 7 s, median 14 s, max 14 s.
Shape: mean Chamfer 0.78 % (M2 regression mean: 0.83 % B, 1.00 % A).
