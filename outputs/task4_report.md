# Task 4 — Disease severity with SAM 2 leaf masks

Severity = diseased area / leaf area x 100. Lesions: Task 3 ResNet34 U-Net (resnet34_hneg, thr 0.45). Leaves: SAM 2.1 hiera-small prompted with a point inside each lesion (largest good-quality mask < 90% of the frame); leaf = SAM leaves + lesions.

## Severity on PlantSeg tomato TEST (133 photos)

Reference = same SAM leaf method, but with the HUMAN lesion mask.

| MAE (pts) | Median abs. error | Pearson r | Class exact | Class within 1 | Mean pred | Mean ref |
|---|---|---|---|---|---|---|
| 16.2 | 8.2 | 0.55 | 59% | 90% | 40.6% | 43.6% |

Severity classes: 0 (<1%), 1 (1-10%), 2 (10-25%), 3 (25-50%), 4 (>50%). Rows = reference, cols = predicted:

| ref \ pred | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 9 | 2 | 0 | 1 |
| 2 | 0 | 0 | 23 | 6 | 2 |
| 3 | 0 | 3 | 5 | 17 | 14 |
| 4 | 1 | 0 | 6 | 15 | 29 |

## SAM 2 leaf masks vs PlantVillage segmented set (60 lab photos)

Mean leaf IoU 85.2%, Dice 89.0%, median IoU 94.3%, IoU >= 80% on 88% of photos. Mean predicted severity on the 5 healthy lab leaves 0.0% (should be ~0), on diseased ones 16.0%.

## Field photos (PlantDoc / CCMT test): disease + severity

| Domain | Predicted disease | Conf. | Correct | Severity |
|---|---|---|---|---|
| PlantDoc | Bacterial_spot | 47% | yes | 41.6% |
| PlantDoc | Septoria_leaf_spot | 89% | yes | 31.9% |
| PlantDoc | Tomato_Yellow_Leaf_Curl_Virus | 61% | no | 68.2% |
| PlantDoc | Tomato_mosaic_virus | 46% | no | 36.3% |
| CCMT | Septoria_leaf_spot | 88% | yes | 45.7% |
| CCMT | Septoria_leaf_spot | 78% | yes | 69.0% |
| CCMT | Septoria_leaf_spot | 57% | no | 71.6% |
| CCMT | Septoria_leaf_spot | 88% | yes | 26.4% |

## Healthy photos (should be ~0% severity; never used for training/selection)

| Set | n | Mean severity | Median | Class 0 (<1%) | Below 10% |
|---|---|---|---|---|---|
| field TEST healthy (PlantDoc+CCMT) | 159 | 3.4% | 0.0% | 91% | 93% |
| PlantVillage healthy (held out) | 60 | 0.0% | 0.0% | 100% | 100% |

Figures: task4_examples_plantseg.png, task4_scatter.png, task4_examples_lab.png, task4_examples_field.png. Per-image values: task4_severity.csv.
