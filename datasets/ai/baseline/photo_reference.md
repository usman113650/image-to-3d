# Texture reference: v1 from clean photos, scored against the AI set's true colour

| object | method | err truth view | err 8 turns | err back | SSIM 8 turns | cut-out IoU | pose |
|-|-|-|-|-|-|-|-|
| drill | B_few_photos | 0.0849 | 0.0911 | 0.0797 | 0.5637 | 0.905 | shape |
| drill | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| hammer | B_few_photos | 0.0717 | 0.0707 | 0.0725 | 0.2844 | 0.8767 | shape |
| hammer | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| tv | B_few_photos | 0.1228 | 0.0938 | 0.0831 | 0.62 | 0.9606 | shape |
| tv | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| vase | B_few_photos | 0.0931 | 0.1007 | 0.1057 | 0.8407 | 0.9413 | frame |
| vase | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| watering_can | B_few_photos | 0.0722 | 0.0982 | 0.1022 | 0.4146 | 0.8532 | frame |
| watering_can | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| bucket | B_few_photos | 0.0829 | 0.1087 | 0.1133 | 0.4993 | 0.8734 | frame |
| bucket | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| bust | B_few_photos | 0.0543 | 0.0613 | 0.0676 | 0.4869 | 0.9456 | frame |
| bust | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| school_chair | B_few_photos | 0.1097 | 0.143 | 0.1271 | 0.4108 | 0.7568 | frame |
| school_chair | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| armchair | B_few_photos | 0.0718 | 0.0943 | 0.0976 | 0.481 | 0.9452 | shape |
| armchair | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| apple | B_few_photos | 0.0964 | 0.1309 | 0.1622 | 0.581 | 0.9652 | frame |
| apple | A_one_photo |  |  |  |  |  | AttributeError("'ColorVisuals' object has no attribute 'material'") |
| barrel | B_few_photos | 0.0872 | 0.0885 | 0.0927 | 0.4176 | 0.9586 | frame |
| barrel | A_one_photo | 0.1046 | 0.1075 | 0.1126 | 0.4183 | 0.9747 | frame |
| camera | B_few_photos | 0.132 | 0.1701 | 0.1835 | 0.2367 | 0.7712 | shape |
| camera | A_one_photo | 0.1383 | 0.1559 | 0.1983 | 0.2168 | 0.7952 | shape |
| cash_register | B_few_photos | 0.2046 | 0.2201 | 0.245 | 0.5223 | 0.8838 | shape |
| cash_register | A_one_photo | 0.1708 | 0.1718 | 0.1935 | 0.5272 | 0.8847 | shape |
| nightstand | B_few_photos | 0.1402 | 0.1284 | 0.1112 | 0.6379 | 0.9356 | shape |
| nightstand | A_one_photo | 0.144 | 0.1358 | 0.1365 | 0.5452 | 0.9611 | shape |
| green_chair | B_few_photos | 0.0463 | 0.0638 | 0.0544 | 0.6093 | 0.8546 | shape |
| green_chair | A_one_photo | 0.0628 | 0.1025 | 0.1599 | 0.5324 | 0.8473 | frame |
| lantern | B_few_photos | 0.1702 | 0.1733 | 0.1698 | 0.1933 | 0.8736 | shape |
| lantern | A_one_photo | 0.1765 | 0.1746 | 0.1779 | 0.1887 | 0.8115 | shape |
| megaphone | B_few_photos | 0.1683 | 0.1435 | 0.126 | 0.5305 | 0.8274 | shape |
| megaphone | A_one_photo | 0.1585 | 0.2289 | 0.2851 | 0.5361 | 0.8271 | shape |
| ottoman | B_few_photos | 0.072 | 0.1031 | 0.096 | 0.6705 | 0.9358 | frame |
| ottoman | A_one_photo | 0.069 | 0.0787 | 0.0748 | 0.7255 | 0.9614 | shape |
| rocking_chair | B_few_photos | 0.0949 | 0.1141 | 0.1263 | 0.3528 | 0.7176 | shape |
| rocking_chair | A_one_photo |  |  |  |  |  | missing |
| school_desk | B_few_photos | 0.0878 | 0.0988 | 0.1546 | 0.5577 | 0.7843 | shape |
| school_desk | A_one_photo | 0.1263 | 0.1431 | 0.1445 | 0.5159 | 0.8266 | shape |
| ukulele | B_few_photos | 0.0775 | 0.0814 | 0.0769 | 0.4332 | 0.876 | shape |
| ukulele | A_one_photo | 0.0864 | 0.0778 | 0.0782 | 0.3838 | 0.8659 | shape |
| wet_floor_sign | B_few_photos | 0.0746 | 0.1158 | 0.138 | 0.5163 | 0.9195 | shape |
| wet_floor_sign | A_one_photo | 0.1157 | 0.1174 | 0.1062 | 0.5054 | 0.9229 | frame |
| wrench | B_few_photos | 0.1106 | 0.1111 | 0.1145 | 0.3481 | 0.8985 | frame |
| wrench | A_one_photo | 0.1117 | 0.1042 | 0.1076 | 0.3393 | 0.8494 | frame |
| alarm_clock | B_few_photos | 0.2649 | 0.1988 | 0.1305 | 0.3992 | 0.9162 | shape |
| alarm_clock | A_one_photo | 0.3094 | 0.2756 | 0.3271 | 0.3699 | 0.8711 | shape |
| spray_bottle | B_few_photos | 0.1212 | 0.1008 | 0.0903 | 0.6395 | 0.9748 | shape |
| spray_bottle | A_one_photo | 0.1035 | 0.1317 | 0.1432 | 0.605 | 0.9516 | shape |
| blowtorch | B_few_photos | 0.0932 | 0.0933 | 0.0772 | 0.587 | 0.8342 | shape |
| blowtorch | A_one_photo | 0.0868 | 0.1089 | 0.1264 | 0.5902 | 0.8198 | frame |
| binoculars | B_few_photos | 0.1502 | 0.166 | 0.1328 | 0.2104 | 0.6501 | shape |
| binoculars | A_one_photo | 0.1392 | 0.1886 | 0.2528 | 0.2066 | 0.6182 | shape |
| boombox | B_few_photos | 0.0836 | 0.1265 | 0.1233 | 0.4172 | 0.9306 | shape |
| boombox | A_one_photo | 0.1372 | 0.1488 | 0.1559 | 0.3749 | 0.9387 | frame |
| brass_pot | B_few_photos | 0.0813 | 0.0837 | 0.0882 | 0.4834 | 0.9644 | frame |
| brass_pot | A_one_photo | 0.1209 | 0.1593 | 0.2052 | 0.5061 | 0.9363 | frame |
| bull_head | B_few_photos | 0.1246 | 0.1172 | 0.1214 | 0.4244 | 0.8965 | shape |
| bull_head | A_one_photo | 0.0975 | 0.1056 | 0.103 | 0.4457 | 0.8366 | shape |
| tin_can | B_few_photos | 0.1006 | 0.1183 | 0.1315 | 0.2719 | 0.941 | shape |
| tin_can | A_one_photo | 0.0925 | 0.1316 | 0.1613 | 0.3253 | 0.9567 | frame |
| elephant | B_few_photos | 0.0508 | 0.068 | 0.0722 | 0.619 | 0.8532 | shape |
| elephant | A_one_photo | 0.0439 | 0.052 | 0.0513 | 0.6607 | 0.8026 | shape |
| shark | B_few_photos | 0.1369 | 0.1211 | 0.135 | 0.3797 | 0.8102 | shape |
| shark | A_one_photo | 0.1437 | 0.1496 | 0.1988 | 0.3507 | 0.671 | shape |
| cardboard_box | B_few_photos | 0.0488 | 0.0717 | 0.079 | 0.66 | 0.9279 | shape |
| cardboard_box | A_one_photo | 0.0622 | 0.0625 | 0.0694 | 0.7068 | 0.9503 | shape |
| bar_stool | B_few_photos | 0.0832 | 0.0958 | 0.0942 | 0.307 | 0.8499 | frame |
| bar_stool | A_one_photo | 0.0997 | 0.1028 | 0.1045 | 0.3306 | 0.8401 | shape |

B_few_photos: 35 scored, mean error truth view 0.105, 8 turns 0.113, SSIM 0.474.

A_one_photo: 24 scored, mean error truth view 0.121, 8 turns 0.134, SSIM 0.454.
