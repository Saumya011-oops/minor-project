# Task 4 — Disease severity with SAM 2 leaf masks

Severity = diseased area / leaf area x 100. Lesions: Task 3 ResNet34 U-Net (resnet34, thr 0.35). Leaves: SAM 2.1 hiera-small prompted with a point inside each lesion (largest good-quality mask < 90% of the frame); leaf = SAM leaves + lesions.

## Severity on PlantSeg tomato TEST (133 photos)

Reference = same SAM leaf method, but with the HUMAN lesion mask.

| MAE (pts) | Median abs. error | Pearson r | Class exact | Class within 1 | Mean pred | Mean ref |
|---|---|---|---|---|---|---|
| 14.5 | 7.8 | 0.61 | 59% | 94% | 39.1% | 43.6% |

Severity classes: 0 (<1%), 1 (1-10%), 2 (10-25%), 3 (25-50%), 4 (>50%). Rows = reference, cols = predicted:

| ref \ pred | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 8 | 3 | 0 | 1 |
| 2 | 0 | 3 | 20 | 7 | 1 |
| 3 | 0 | 1 | 8 | 20 | 10 |
| 4 | 1 | 1 | 3 | 16 | 30 |

## SAM 2 leaf masks vs PlantVillage segmented set (60 lab photos)

Mean leaf IoU 83.1%, Dice 89.4%, median IoU 90.5%, IoU >= 80% on 73% of photos. Mean predicted severity on the 5 healthy lab leaves 76.1% (should be ~0), on diseased ones 55.8%.

## Field photos (PlantDoc / CCMT test): disease + severity

| Domain | Predicted disease | Conf. | Correct | Severity |
|---|---|---|---|---|
| PlantDoc | Bacterial_spot | 47% | yes | 15.1% |
| PlantDoc | Septoria_leaf_spot | 89% | yes | 31.3% |
| PlantDoc | Tomato_Yellow_Leaf_Curl_Virus | 61% | no | 16.8% |
| PlantDoc | Tomato_mosaic_virus | 46% | no | 27.4% |
| CCMT | Septoria_leaf_spot | 88% | yes | 48.8% |
| CCMT | Septoria_leaf_spot | 78% | yes | 65.4% |
| CCMT | Septoria_leaf_spot | 57% | no | 64.5% |
| CCMT | Septoria_leaf_spot | 88% | yes | 44.6% |

## Healthy photos (should be ~0% severity; never used for training/selection)

| Set | n | Mean severity | Median | Class 0 (<1%) | Below 10% |
|---|---|---|---|---|---|
| field TEST healthy (PlantDoc+CCMT) | 159 | 6.7% | 0.0% | 82% | 86% |
| PlantVillage healthy (held out) | 60 | 52.7% | 50.8% | 8% | 15% |

Figures: task4_examples_plantseg.png, task4_scatter.png, task4_examples_lab.png, task4_examples_field.png. Per-image values: task4_severity.csv.
