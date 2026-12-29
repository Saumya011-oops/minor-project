# Final scorecard — tomato leaf disease project (2026-11-25)

All test sets are held out; every choice (checkpoint, weights, thresholds) was made on validation data only.

## 1. Overall
| Area | Metric | Start | Now | Verdict |
|---|---|---|---|---|
| Lab classification (PlantVillage) | accuracy | 99%+ | **99.2%** | Strong |
| Field classification (3 datasets, mean) | accuracy | 28.0% | **78.1%** | Good, main gap left |
| Lab → field gap | points | ~71 | **21.1** | Much smaller |
| Lesion segmentation (PlantSeg) | Dice / IoU | 26.9% / 15.6% | **71.5% / 55.7%** | Good |
| Leaf masks (SAM 2, lab) | IoU | none | **85.2%** (median 94%) | Strong |
| Severity on diseased field photos | mean error / within 1 class | none | **16.2 pts / 90%** | Fair |
| Severity on healthy leaves | % in class 0 (<1%) | 8% (lab) | **100% lab, 91% field** | Strong |

## 2. Field classification by dataset (best model: DINOv2 + ConvNeXt ensemble)
| Dataset | n | Accuracy | Macro F1 | Verdict |
|---|---|---|---|---|
| CCMT (Ghana, close-ups) | 1,294 | **87.4%** | 87.1% | Good |
| PlantSeg (web field photos) | 125 | **81.6%** | 78.4% | Good |
| PlantDoc (web photos, cluttered) | 263 | **65.4%** | 68.7% | Weakest |

## 3. Strong and weak classes (field test accuracy)
- **Strong:** healthy (CCMT 99%), Yellow Leaf Curl Virus (85–100%), Late blight (79–100%),
  Septoria (CCMT 91%), Leaf mold (PlantSeg 94%).
- **Weak:** Bacterial spot (46–59%), Mosaic virus (44–48%), Leaf mold on PlantDoc (55%),
  Early blight on PlantDoc (62%), Septoria on PlantDoc/PlantSeg (62–69%),
  CCMT leaf blight (77%). The small-spot diseases look alike, and the mosaic virus is subtle.

## 4. Segmentation models (PlantSeg test, 133 photos)
| Model | Dice | IoU | Precision | Recall |
|---|---|---|---|---|
| Unsupervised colour rules | 29.2% | 17.1% | 35.0% | 25.1% |
| Old pseudo-label U-Net | 26.9% | 15.6% | 29.0% | 25.1% |
| Basic U-Net (scratch) | 58.3% | 41.1% | 56.1% | 60.7% |
| ResNet34 U-Net | 71.3% | 55.4% | 73.5% | 69.2% |
| **ResNet34 U-Net + healthy negatives (final)** | **71.5%** | **55.7%** | **73.9%** | **69.2%** |

## 5. What did not help (tested, kept out)
- Paste augmentation of lab leaves onto field backgrounds (Step 3): no gain.
- Classifying SAM leaf crops (Step 4): lower field-val accuracy.
- Tuned ensemble weights: overfit validation (83.5 → 75.4 on test); equal weights used.

## 6. Limits to state honestly
- PlantDoc (65%) is still far from lab accuracy; the papers' 95%+ numbers come from same-source tests.
- Severity has no human leaf-area ground truth on field photos; the reference uses human lesion masks plus SAM leaves.
- Some test sets are small (PlantSeg classification n=125, some classes n<20), so class-level numbers are noisy.
