# Bulk test, B_few_photos: 2 of 3 pass (67 %)

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, every side within 15 % (or 2 % of the longest side), <= 600 s.

| object | pass | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| camera | yes | 1.238 | 0.6055 | 13.9 | 313.6 | 72.8 | 6002 | 0.7357 | 0.9 | 0.0053 | 28 | 10.3 |  |
| alarm_clock | yes | 1.252 | 0.5346 | 2.4 | 532.1 | 74.8 | 8090 | 0.7518 | 0.81 | 0.0102 | 25 | 8.6 |  |
| boombox | **no** | 0.666 | 0.9171 | 22.5 | 129.1 | 71.6 | 2028 | 0.6651 | 0.8 | 0.0245 | 2 | 8.1 | size 22 % (-10.6 cm) on a 47 cm side |

Time: mean 325 s, median 314 s, max 532 s.
Shape: mean Chamfer 1.05 % (M2 regression mean: 0.83 % B, 1.00 % A).
