# Bulk test, B_few_photos: 15 of 25 pass (60 %)

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, size error <= 15 %, <= 600 s.

| object | pass | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| barrel | **no** | 0.802 | 0.7427 | 5.7 | 189.9 | 73.6 | 6765 | 0.5344 |  |  | 8 | 2.5 | stopped: gate failed: uv.coverage = 0.5344, needs >= 0.55 |
| camera | **no** | 1.223 | 0.6134 | 13.9 | 134.2 | 72.8 | 3814 |  |  |  | 1 | 2.9 | stopped: gate failed: retopo.dist_p99_pct = 0.935, needs <= 0.75 |
| cash_register | yes | 1.313 | 0.6102 | 13.5 | 461.9 | 79.0 | 7566 | 0.7003 | 2.13 | 0.0155 | 26 | 2.2 |  |
| nightstand | yes | 1.212 | 0.5976 | 10.1 | 354.1 | 78.3 | 9383 | 0.7653 | 0.73 | 0.009 | 24 | 3.4 |  |
| green_chair | yes | 1.059 | 0.7619 | 7.1 | 242.4 | 73.8 | 5355 | 0.6802 | 1.04 | 0.0113 | 16 | 3.3 |  |
| lantern | **no** | 0.868 | 0.7722 | 7.6 | 0.2 | 73.8 | 3668 | 0.6955 | 5.07 |  | 0 | None | stopped: gate failed: bake.shading_err = 5.07, needs <= 3.0 |
| megaphone | **no** | 1.075 | 0.7022 | 9.9 | 480.7 | 75.3 | 2927 | 0.6956 | 2.38 | 0.016 | 28 | 3.3 | stopped: gate failed: export.reimport_ok = 0, needs == 1 |
| ottoman | yes | 1.296 | 0.4832 | 14.4 | 455.3 | 77.1 | 9000 | 0.7504 | 0.32 | 0.0184 | 27 | 2.8 |  |
| rocking_chair | yes | 0.6 | 0.8701 | 5.4 | 380.3 | 73.5 | 7335 | 0.5606 | 2.4 | 0.0021 | 20 | 3.5 |  |
| school_desk | yes | 0.772 | 0.7972 | 6.8 | 318.8 | 74.8 | 7053 | 0.7107 | 0.96 | 0.0203 | 20 | 3.4 |  |
| ukulele | yes | 0.559 | 0.9163 | 10.8 | 174.9 | 72.8 | 2252 | 0.7251 | 1.62 | 0.0056 | 1 | 2.8 |  |
| wet_floor_sign | yes | 0.541 | 0.959 | 5.5 | 200.6 | 74.2 | 3360 | 0.6701 | 0.88 | 0.0074 | 22 | 3.8 |  |
| wrench | **no** | 0.845 | 0.7372 | 15.4 | 187.7 | 71.4 | 1790 | 0.6807 | 2.3 | 0.0063 | 11 | 2.6 | size 15 % > 15 |
| alarm_clock | **no** | 1.254 | 0.5332 | 80.1 | 603.8 | 74.8 | 9121 | 0.7422 | 1.21 | 0.0106 | 24 | 2.9 | size 80 % > 15; time 604 s > 600 |
| spray_bottle | yes | 0.543 | 0.9544 | 1.2 | 155.9 | 72.8 | 1356 | 0.6302 | 0.81 | 0.0111 | 1 | 2.6 |  |
| blowtorch | yes | 1.139 | 0.6495 | 9.5 | 323.2 | 72.9 | 2757 | 0.7156 | 2.34 | 0.0091 | 19 | 2.6 |  |
| binoculars | **no** | 1.57 | 0.4534 | 16.2 | 228.1 | 71.0 | 4345 | 0.6904 | 3.02 |  | 1 | 3.1 | stopped: gate failed: bake.shading_err = 3.02, needs <= 3.0; shape 1.57 % > 1.5; size 16 % > 15 |
| boombox | **no** | 0.666 | 0.9171 | 22.5 | 201.5 | 71.6 | 2028 | 0.6651 | 1.79 | 0.0245 | 4 | 2.7 | stopped: gate failed: export.validator_errors = 1, needs == 0; size 22 % > 15 |
| brass_pot | yes | 0.692 | 0.8262 | 3.2 | 203.9 | 75.1 | 3310 | 0.5868 | 0.35 | 0.0274 | 1 | 3.0 |  |
| bull_head | yes | 0.895 | 0.6663 | 5.8 | 262.3 | 72.6 | 5577 | 0.6553 | 0.9 | 0.0185 | 6 | 3.4 |  |
| tin_can | yes | 0.696 | 0.8378 | 3.6 | 0.4 | 80.3 | 5122 | 0.6363 | 1.64 | 0.0265 | 1 | None |  |
| elephant | yes | 1.086 | 0.5264 | 4.0 | 228.6 | 72.5 | 2514 | 0.5952 | 1.22 | 0.0102 | 10 | 3.2 |  |
| shark | yes | 1.054 | 0.6245 | 14.4 | 218.1 | 70.8 | 5387 | 0.6907 | 0.78 | 0.0197 | 1 | 2.8 |  |
| cardboard_box | **no** | 1.687 | 0.2653 | 13.6 | 231.1 | 76.5 | 4788 | 0.6388 | 0.36 | 0.0188 | 2 | 2.8 | shape 1.69 % > 1.5 |
| bar_stool | **no** | 1.043 | 0.6513 | 6.4 | 328.3 | 72.9 | 5143 | 0.5904 | 3.29 |  | 1 | 2.7 | stopped: gate failed: bake.shading_err = 3.29, needs <= 3.0 |

Time: mean 263 s, median 229 s, max 604 s.
Shape: mean Chamfer 0.98 % (M2 regression mean: 0.83 % B, 1.00 % A).
