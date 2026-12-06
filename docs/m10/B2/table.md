# Bulk test, B_few_photos: 18 of 25 pass (72 %)

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, every side within 15 % (or 2 % of the longest side), <= 600 s.

| object | pass | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| barrel | yes | 0.802 | 0.7427 | 5.7 | 163.1 | 73.6 | 6765 | 0.6136 | 0.59 | 0.0239 | 6 | 10.4 |  |
| camera | **no** | 1.223 | 0.6134 | 13.9 | 0.2 | 72.8 | 3814 |  |  |  | 0 | None | stopped: gate failed: retopo.dist_p99_pct = 0.935, needs <= 0.75 |
| cash_register | yes | 1.313 | 0.6102 | 13.5 | 314.4 | 79.0 | 7566 | 0.7003 | 2.13 | 0.0155 | 28 | 10.2 |  |
| nightstand | yes | 1.212 | 0.5976 | 10.1 | 209.5 | 78.3 | 9383 | 0.7653 | 0.73 | 0.009 | 7 | 10.2 |  |
| green_chair | yes | 1.059 | 0.7619 | 7.1 | 144.0 | 73.8 | 5355 | 0.6802 | 1.04 | 0.0113 | 6 | 10.5 |  |
| lantern | **no** | 0.868 | 0.7722 | 7.6 | 132.2 | 73.8 | 3668 | 0.6955 | 5.07 |  | 1 | 10.8 | stopped: gate failed: bake.shading_err = 5.07, needs <= 3.0 |
| megaphone | yes | 1.075 | 0.7022 | 9.9 | 382.8 | 75.3 | 2927 | 0.6956 | 2.38 | 0.016 | 19 | 10.5 |  |
| ottoman | yes | 1.296 | 0.4832 | 14.4 | 315.5 | 77.1 | 9000 | 0.7504 | 0.32 | 0.0184 | 24 | 10.2 |  |
| rocking_chair | yes | 0.6 | 0.8701 | 5.4 | 277.2 | 73.5 | 7335 | 0.5606 | 2.4 | 0.0021 | 28 | 10.6 |  |
| school_desk | yes | 0.772 | 0.7972 | 6.8 | 202.0 | 74.8 | 7053 | 0.7107 | 0.96 | 0.0203 | 5 | 10.3 |  |
| ukulele | yes | 0.559 | 0.9163 | 10.8 | 73.0 | 72.8 | 2252 | 0.7251 | 1.62 | 0.0056 | 1 | 10.9 |  |
| wet_floor_sign | yes | 0.541 | 0.959 | 5.5 | 100.1 | 74.2 | 3360 | 0.6701 | 0.88 | 0.0074 | 28 | 10.4 |  |
| wrench | yes | 0.845 | 0.7372 | 15.4 | 79.1 | 71.4 | 1790 | 0.6807 | 2.3 | 0.0063 | 23 | 10.8 |  |
| alarm_clock | **no** | 1.261 | 0.5227 | 2.4 | 85.4 | 74.8 | 5950 |  |  |  | 1 | 10.6 | stopped: gate failed: retopo.dist_p99_pct = 0.951, needs <= 0.75 |
| spray_bottle | yes | 0.543 | 0.9544 | 1.2 | 61.4 | 72.8 | 1356 | 0.6302 | 0.81 | 0.0111 | 1 | 9.2 |  |
| blowtorch | yes | 1.139 | 0.6495 | 9.5 | 219.4 | 72.9 | 2757 | 0.7156 | 2.34 | 0.0091 | 8 | 10.3 |  |
| binoculars | **no** | 1.57 | 0.4534 | 16.2 | 83.5 | 71.0 | 4345 | 0.6904 | 3.02 |  | 1 | 10.6 | stopped: gate failed: bake.shading_err = 3.02, needs <= 3.0; shape 1.57 % > 1.5; size 16 % (+2.7 cm) on a 17 cm side |
| boombox | **no** | 0.666 | 0.9171 | 22.5 | 102.0 | 71.6 | 2028 | 0.6651 | 1.79 | 0.0245 | 8 | 10.7 | stopped: gate failed: export.validator_errors = 1, needs == 0; size 22 % (-10.6 cm) on a 47 cm side |
| brass_pot | yes | 0.692 | 0.8262 | 3.2 | 80.2 | 75.1 | 3310 | 0.5868 | 0.35 | 0.0274 | 1 | 10.3 |  |
| bull_head | yes | 0.895 | 0.6663 | 5.8 | 156.7 | 72.6 | 5577 | 0.6553 | 0.9 | 0.0185 | 1 | 10.6 |  |
| tin_can | yes | 0.696 | 0.8378 | 3.6 | 335.5 | 80.3 | 5122 | 0.6363 | 1.64 | 0.0265 | 28 | 10.1 |  |
| elephant | yes | 1.086 | 0.5264 | 4.0 | 118.8 | 72.5 | 2514 | 0.5952 | 1.22 | 0.0102 | 1 | 10.5 |  |
| shark | yes | 1.054 | 0.6245 | 14.4 | 121.5 | 70.8 | 5387 | 0.6907 | 0.78 | 0.0197 | 1 | 10.7 |  |
| cardboard_box | **no** | 1.687 | 0.2653 | 13.6 | 108.8 | 76.5 | 4788 | 0.6388 | 0.36 | 0.0188 | 10 | 10.2 | shape 1.69 % > 1.5 |
| bar_stool | **no** | 1.043 | 0.6513 | 6.4 | 213.8 | 72.9 | 5143 | 0.5904 | 3.29 |  | 1 | 10.4 | stopped: gate failed: bake.shading_err = 3.29, needs <= 3.0 |

Time: mean 163 s, median 132 s, max 383 s.
Shape: mean Chamfer 0.98 % (M2 regression mean: 0.83 % B, 1.00 % A).
