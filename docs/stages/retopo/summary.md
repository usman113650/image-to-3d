| Remesher | ok | overall rank | shape | regularity | elements | purity | speed | quads % | irregular % | bad quads % | Hausdorff % | p99 % | mean dist % | budget % | s | all 3 gates | topology changed |
|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|
| QuadriFlow | 10/10 | 2.37 | 2.8 | 1.6 | 1.4 | 2.15 | 3.9 | 100.0 | 1.756 | 0.13 | 5.235 | 0.712 | 0.08 | 94.5 | 7.524 | 0 | 4 |
| AutoRemesher | 10/10 | 2.39 | 2.2 | 1.8 | 2.2 | 3.55 | 2.2 | 99.736 | 2.122 | 0.475 | 1.509 | 0.482 | 0.108 | 96.56 | 3.886 | 2 | 4 |
| Instant Meshes | 10/10 | 2.47 | 3.0 | 3.5 | 2.7 | 2.15 | 1.0 | 100.0 | 3.534 | 0.636 | 7.529 | 2.096 | 0.122 | 101.55 | 1.302 | 0 | 7 |
| QuadWild Bi-MDF | 10/10 | 2.77 | 2.0 | 3.1 | 3.7 | 2.15 | 2.9 | 100.0 | 2.82 | 5.894 | 1.266 | 0.501 | 0.087 | 112.52 | 7.958 | 0 | 1 |

| asset | remesher | faces | quads % | irregular % | bad quads % | Hausdorff % | p99 % | s | note |
|-|-|-|-|-|-|-|-|-|-|
| drill | QuadWild Bi-MDF | 2918 | 100.0 | 6.45 | 9.39 | 1.241 | 0.528 | 3.93 |  |
| drill | AutoRemesher | 2142 | 99.44 | 3.17 | 0.85 | 1.698 | 0.566 | 2.82 | holes 0 edges, euler +2 |
| drill | Instant Meshes | 2368 | 100.0 | 3.88 | 0.38 | 2.548 | 0.508 | 1.31 | holes 0 edges, euler +4 |
| drill | QuadriFlow | 2311 | 100.0 | 3.03 | 0.26 | 2.146 | 0.453 | 7.21 | holes 0 edges, euler +4 |
| hammer | QuadWild Bi-MDF | 546 | 100.0 | 3.28 | 0.0 | 1.038 | 0.626 | 2.24 |  |
| hammer | AutoRemesher | 516 | 99.61 | 5.41 | 0.0 | 2.48 | 1.377 | 0.88 | holes 0 edges, euler +1 |
| hammer | Instant Meshes | 548 | 100.0 | 4.36 | 0.18 | 0.937 | 0.595 | 0.69 |  |
| hammer | QuadriFlow | 554 | 100.0 | 2.88 | 0.0 | 0.922 | 0.402 | 3.46 |  |
| tv | QuadWild Bi-MDF | 6282 | 100.0 | 1.96 | 9.15 | 1.167 | 0.524 | 4.92 |  |
| tv | AutoRemesher | 5858 | 99.9 | 1.02 | 0.15 | 2.028 | 0.343 | 4.33 |  |
| tv | Instant Meshes | 5334 | 100.0 | 2.12 | 0.39 | 6.05 | 1.494 | 1.53 | holes 0 edges, euler +6 |
| tv | QuadriFlow | 5291 | 100.0 | 1.78 | 0.02 | 6.052 | 0.395 | 9.13 | holes 0 edges, euler -2 |
| vase | QuadWild Bi-MDF | 2044 | 100.0 | 0.88 | 0.44 | 1.265 | 0.433 | 2.88 |  |
| vase | AutoRemesher | 2040 | 100.0 | 0.39 | 0.0 | 0.271 | 0.165 | 2.93 |  |
| vase | Instant Meshes | 1938 | 100.0 | 5.17 | 1.91 | 3.059 | 1.51 | 1.24 | holes 72 edges, euler -9 |
| vase | QuadriFlow | 1676 | 100.0 | 0.83 | 0.0 | 2.715 | 0.596 | 6.2 |  |
| watering_can | QuadWild Bi-MDF | 2888 | 100.0 | 4.3 | 19.18 | 1.617 | 0.808 | 5.79 | holes 4 edges, euler -1 |
| watering_can | AutoRemesher | 2197 | 99.18 | 4.91 | 2.71 | 1.973 | 0.633 | 2.41 | holes 0 edges, euler +1 |
| watering_can | Instant Meshes | 2791 | 100.0 | 3.64 | 1.86 | 10.157 | 4.029 | 1.31 | holes 230 edges, euler -14 |
| watering_can | QuadriFlow | 2158 | 100.0 | 2.22 | 0.28 | 1.686 | 0.381 | 6.61 |  |
| bucket | QuadWild Bi-MDF | 4043 | 100.0 | 1.41 | 2.6 | 0.8 | 0.379 | 4.8 |  |
| bucket | AutoRemesher | 3313 | 99.82 | 0.97 | 0.24 | 1.676 | 0.339 | 2.47 |  |
| bucket | Instant Meshes | 3748 | 100.0 | 1.71 | 0.13 | 31.956 | 2.731 | 1.37 | holes 0 edges, euler +2 |
| bucket | QuadriFlow | 3624 | 100.0 | 0.61 | 0.06 | 32.281 | 3.077 | 7.71 | holes 0 edges, euler +2 |
| bust | QuadWild Bi-MDF | 6135 | 100.0 | 0.95 | 0.52 | 0.784 | 0.32 | 39.29 |  |
| bust | AutoRemesher | 5774 | 99.97 | 0.64 | 0.16 | 1.043 | 0.159 | 5.7 |  |
| bust | Instant Meshes | 6508 | 100.0 | 4.09 | 0.08 | 0.642 | 0.191 | 1.37 |  |
| bust | QuadriFlow | 6372 | 100.0 | 0.78 | 0.02 | 1.322 | 0.208 | 8.02 |  |
| school_chair | QuadWild Bi-MDF | 2848 | 100.0 | 4.15 | 6.11 | 1.641 | 0.681 | 4.56 |  |
| school_chair | AutoRemesher | 2160 | 99.44 | 2.86 | 0.37 | 1.514 | 0.774 | 1.96 | holes 0 edges, euler +3 |
| school_chair | Instant Meshes | 1978 | 100.0 | 4.66 | 1.06 | 16.992 | 9.268 | 1.29 | holes 56 edges, euler +2 |
| school_chair | QuadriFlow | 1895 | 100.0 | 3.13 | 0.37 | 2.08 | 0.826 | 7.03 | holes 12 edges, euler +0 |
| armchair | QuadWild Bi-MDF | 5263 | 100.0 | 3.89 | 10.37 | 2.378 | 0.585 | 5.09 |  |
| armchair | AutoRemesher | 4347 | 100.0 | 1.59 | 0.25 | 2.215 | 0.387 | 4.0 |  |
| armchair | Instant Meshes | 4118 | 100.0 | 3.69 | 0.32 | 1.861 | 0.561 | 1.52 |  |
| armchair | QuadriFlow | 3700 | 100.0 | 2.0 | 0.05 | 1.882 | 0.707 | 8.23 |  |
| apple | QuadWild Bi-MDF | 9180 | 100.0 | 0.93 | 1.18 | 0.726 | 0.131 | 6.08 |  |
| apple | AutoRemesher | 8715 | 100.0 | 0.26 | 0.02 | 0.193 | 0.072 | 11.36 |  |
| apple | Instant Meshes | 10126 | 100.0 | 2.02 | 0.05 | 1.085 | 0.072 | 1.39 | holes 0 edges, euler -1 |
| apple | QuadriFlow | 9328 | 100.0 | 0.3 | 0.24 | 1.26 | 0.073 | 11.64 |  |