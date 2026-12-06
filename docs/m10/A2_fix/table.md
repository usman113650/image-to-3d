# Bulk test, A_one_photo: 1 of 3 pass (33 %)

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, every side within 15 % (or 2 % of the longest side), <= 600 s.

| object | pass | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| camera | yes | 1.159 | 0.5833 | 3.6 | 337.0 | 32.6 | 5673 | 0.6963 | 0.94 | 0.0054 | 17 | 8.7 |  |
| alarm_clock | **no** | 1.658 | 0.3926 | 12.9 | 536.2 | 34.4 | 7317 | 0.7612 | 0.92 | 0.0045 | 28 | 9.7 | shape 1.66 % > 1.5 |
| boombox | **no** | 0.924 | 0.6192 | 119.9 | 173.6 | 32.5 | 2968 | 0.707 | 0.81 | 0.0039 | 15 | 10.0 | size 120 % (+22.4 cm) on a 19 cm side |

Time: mean 349 s, median 337 s, max 536 s.
Shape: mean Chamfer 1.25 % (M2 regression mean: 0.83 % B, 1.00 % A).
