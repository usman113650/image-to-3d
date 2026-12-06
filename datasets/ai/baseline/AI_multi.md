# Bulk test, ai / AI_multi: success 29 of 35 (83 %), accuracy 3 of 35 (9 %)

Success = an exported asset whose files all re-import. Accuracy = success and the bar below.

Pass = every stage gate, shape Chamfer <= 1.5 % of the diagonal, every side within 15 % (or 2 % of the longest side), <= 600 s, texture error at the truth view <= 0.1 (provisional).

| object | success | accurate | shape % | F@1% | size err % | total s | generate s | quads | UV fill | bake err % | colour err | tex err truth | tex err turns | tex SSIM | worst timer lag ms | min free GB | why |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| drill | **no** | **no** | 0.789 | 0.7811 | 6.5 | 188.1 | 75.8 | 2138 |  |  |  |  |  |  | 8 | 2.0 | stopped: RuntimeError: the charts don't fit the square at any scale |
| hammer | yes | **no** | 0.373 | 0.9819 | 28.4 | 155.9 | 69.5 | 709 | 0.6557 | 0.92 | 0.0046 | 0.0579 | 0.0771 | 0.2369 | 6 | 1.9 | size 28 % (+0.7 cm) on a 2 cm side |
| tv | **no** | **no** | 1.121 | 0.4878 | 4.6 | 229.7 | 76.9 | 8051 | 0.7652 |  |  |  |  |  | 18 | 2.1 | stopped: gate failed: uv.flipped = 1, needs == 0 |
| vase | yes | yes | 0.589 | 0.8828 | 1.9 | 175.0 | 70.0 | 1504 | 0.6134 | 0.33 | 0.0171 | 0.0398 | 0.0515 | 0.8398 | 5 | 2.2 |  |
| watering_can | yes | **no** | 1.402 | 0.4743 | 27.4 | 221.4 | 69.3 | 2231 | 0.7302 | 0.66 | 0.026 | 0.1468 | 0.1046 | 0.3987 | 18 | 2.0 | size 27 % (+5.2 cm) on a 19 cm side; texture 0.147 > 0.1 |
| bucket | yes | yes | 0.804 | 0.7196 | 6.9 | 260.1 | 72.4 | 3752 | 0.6912 | 1.11 | 0.0199 | 0.0734 | 0.09 | 0.3422 | 24 | 2.5 |  |
| bust | yes | **no** | 0.586 | 0.8946 | 4.8 | 249.1 | 71.1 | 6053 | 0.6404 | 0.47 | 0.0192 | 0.1249 | 0.1031 | 0.4606 | 4 | 2.2 | texture 0.125 > 0.1 |
| school_chair | yes | **no** | 0.589 | 0.8936 | 7.3 | 405.4 | 72.0 | 4052 | 0.5705 | 1.04 | 0.004 | 0.1376 | 0.1847 | 0.2653 | 29 | 2.0 | texture 0.138 > 0.1 |
| armchair | yes | **no** | 1.663 | 0.508 | 5.2 | 359.3 | 75.7 | 8231 | 0.7 | 0.57 | 0.0163 | 0.1022 | 0.1317 | 0.3645 | 19 | 2.5 | shape 1.66 % > 1.5; texture 0.102 > 0.1 |
| apple | yes | **no** | 1.032 | 0.6284 | 4.4 | 246.6 | 75.9 | 2546 | 0.6001 | 0.18 | 0.0293 | 0.1011 | 0.119 | 0.4568 | 2 | 2.7 | texture 0.101 > 0.1 |
| barrel | **no** | **no** | 1.048 | 0.4685 | 9.7 | 230.7 | 74.6 | 6778 | 0.5406 |  |  |  |  |  | 1 | 3.3 | stopped: gate failed: uv.coverage = 0.5406, needs >= 0.55 |
| camera | yes | **no** | 1.35 | 0.581 | 13.6 | 422.5 | 69.7 | 6332 | 0.7008 | 0.99 | 0.0171 | 0.1462 | 0.1915 | 0.1655 | 23 | 2.8 | texture 0.146 > 0.1 |
| cash_register | yes | **no** | 1.332 | 0.5877 | 5.9 | 672.7 | 75.6 | 8667 | 0.6553 | 0.85 | 0.0088 | 0.1873 | 0.1152 | 0.5197 | 18 | 3.4 | time 673 s > 600; texture 0.187 > 0.1 |
| nightstand | yes | **no** | 0.721 | 0.8298 | 3.7 | 340.0 | 74.9 | 8769 | 0.6753 | 0.81 | 0.0159 | 0.1946 | 0.1488 | 0.5156 | 19 | 3.4 | texture 0.195 > 0.1 |
| green_chair | yes | **no** | 1.171 | 0.6061 | 4.2 | 284.5 | 70.8 | 5656 | 0.6302 | 0.61 | 0.0018 | 0.1109 | 0.1278 | 0.4628 | 28 | 2.2 | texture 0.111 > 0.1 |
| lantern | **no** | **no** | 0.689 | 0.8287 | 10.3 | 185.8 | 69.5 | 5643 |  |  |  |  |  |  | 1 | 3.2 | stopped: RuntimeError: the charts don't fit the square at any scale |
| megaphone | yes | **no** | 2.729 | 0.261 | 12.1 | 569.6 | 72.7 | 7949 | 0.7113 | 1.73 | 0.0038 | 0.2638 | 0.2082 | 0.3874 | 10 | 2.5 | shape 2.73 % > 1.5; texture 0.264 > 0.1 |
| ottoman | yes | **no** | 1.695 | 0.3582 | 21.2 | 437.4 | 77.9 | 9138 | 0.7351 | 0.22 | 0.0025 | 0.147 | 0.1851 | 0.5387 | 14 | 2.5 | shape 1.70 % > 1.5; size 21 % (+13.2 cm) on a 62 cm side; texture 0.147 > 0.1 |
| rocking_chair | yes | **no** | 0.673 | 0.8091 | 6.4 | 356.6 | 73.3 | 7053 | 0.5508 | 1.15 | 0.0031 | 0.1257 | 0.162 | 0.2481 | 16 | 3.2 | texture 0.126 > 0.1 |
| school_desk | yes | **no** | 0.498 | 0.9461 | 1.9 | 359.1 | 72.3 | 6912 | 0.656 | 1.05 | 0.0022 | 0.2669 | 0.2383 | 0.4294 | 28 | 2.9 | texture 0.267 > 0.1 |
| ukulele | yes | **no** | 0.597 | 0.9262 | 18.5 | 199.9 | 67.0 | 2088 | 0.7353 | 0.9 | 0.0182 | 0.1792 | 0.1339 | 0.3089 | 1 | 3.4 | texture 0.179 > 0.1 |
| wet_floor_sign | yes | yes | 0.695 | 0.82 | 6.8 | 253.4 | 68.8 | 3458 | 0.7803 | 0.73 | 0.0388 | 0.0948 | 0.158 | 0.4806 | 15 | 2.8 |  |
| wrench | yes | **no** | 0.663 | 0.7928 | 15.7 | 185.6 | 66.8 | 1424 | 0.6703 | 1.45 | 0.0124 | 0.109 | 0.1146 | 0.2676 | 8 | 3.2 | texture 0.109 > 0.1 |
| alarm_clock | yes | **no** | 1.184 | 0.5416 | 5.3 | 539.8 | 71.1 | 5803 | 0.7711 | 1.29 | 0.0091 | 0.2891 | 0.3111 | 0.3829 | 28 | 3.5 | texture 0.289 > 0.1 |
| spray_bottle | yes | **no** | 0.724 | 0.7957 | 2.9 | 156.2 | 68.5 | 1400 | 0.6603 | 0.52 | 0.039 | 0.106 | 0.1044 | 0.5802 | 1 | 3.2 | texture 0.106 > 0.1 |
| blowtorch | yes | **no** | 1.135 | 0.6838 | 23.5 | 402.7 | 70.9 | 3508 | 0.7358 | 1.29 | 0.0043 | 0.0785 | 0.0993 | 0.5351 | 26 | 3.4 | size 23 % (+4.9 cm) on a 21 cm side |
| binoculars | **no** | **no** | 1.491 | 0.4713 | 15.9 | 206.0 | 67.9 | 2568 |  |  |  |  |  |  | 1 | 3.3 | stopped: gate failed: retopo.quad_pct = 97.47, needs >= 98.0; retopo.irregular_pct = 12.32, needs <= 10.0; retopo.dist_p99_pct = 4.226, needs <= 0.75; size 16 % (+2.7 cm) on a 17 cm side |
| boombox | yes | **no** | 1.166 | 0.5605 | 86.8 | 268.9 | 68.4 | 2593 | 0.7571 | 0.79 | 0.0426 | 0.1393 | 0.2347 | 0.2788 | 21 | 3.4 | size 87 % (+16.2 cm) on a 19 cm side; texture 0.139 > 0.1 |
| brass_pot | yes | **no** | 0.691 | 0.7966 | 2.1 | 215.7 | 74.3 | 3073 | 0.6321 | 0.36 | 0.0154 | 0.123 | 0.1417 | 0.4273 | 2 | 3.2 | texture 0.123 > 0.1 |
| bull_head | yes | **no** | 0.841 | 0.6887 | 7.2 | 256.8 | 71.1 | 5193 | 0.6955 | 0.67 | 0.022 | 0.1517 | 0.1482 | 0.3065 | 18 | 3.3 | texture 0.152 > 0.1 |
| tin_can | **no** | **no** | 0.707 | 0.8195 | 5.9 | 151.4 | 75.3 | 2779 |  |  |  |  |  |  | 2 | 3.6 | stopped: RuntimeError: the charts don't fit the square at any scale |
| elephant | yes | **no** | 1.206 | 0.4983 | 18.8 | 293.0 | 72.9 | 4293 | 0.6353 | 0.46 | 0.0136 | 0.075 | 0.0771 | 0.5311 | 21 | 2.7 | size 19 % (+1.1 cm) on a 6 cm side |
| shark | yes | **no** | 1.552 | 0.3803 | 24.8 | 208.2 | 67.2 | 5095 | 0.6503 | 0.53 | 0.0031 | 0.1687 | 0.1372 | 0.3314 | 20 | 3.0 | shape 1.55 % > 1.5; size 25 % (+8.7 cm) on a 35 cm side; texture 0.169 > 0.1 |
| cardboard_box | yes | **no** | 1.68 | 0.2646 | 10.9 | 349.7 | 74.6 | 5167 | 0.6951 | 0.35 | 0.0047 | 0.0914 | 0.0752 | 0.6622 | 18 | 3.6 | shape 1.68 % > 1.5 |
| bar_stool | yes | **no** | 0.74 | 0.774 | 11.9 | 457.4 | 71.7 | 7185 | 0.5504 | 1.76 | 0.0032 | 0.1032 | 0.119 | 0.2552 | 29 | 3.3 | texture 0.103 > 0.1 |

Time: mean 300 s, median 257 s, max 673 s.
Shape: mean Chamfer 1.03 % (M2 regression mean: 0.83 % B, 1.00 % A).
Texture: mean texture error at the truth view 0.136.
Texture: mean texture error, 8 turns 0.141.
Texture: mean texture SSIM, 8 turns 0.413.
