# Task 3 — Lesion segmentation on PlantSeg tomato (human masks)

TEST = 133 held-out PlantSeg tomato images, scored at original mask resolution (<=1024 px). Threshold per model chosen on VAL (73 images). Micro = pixels pooled over the test set; per-image = mean over photos.

| Model | Trained on | Params | Thr | IoU | Dice | Precision | Recall | IoU (per-img) | Dice (per-img) |
|---|---|---|---|---|---|---|---|---|---|
| Unsupervised colour pipeline (M2 pseudo-mask generator) | none (Lab colour thresholds) | 0.0M | — | 17.1% | **29.2%** | 35.0% | 25.1% | 17.5% | 25.8% |
| Pseudo-label U-Net (M2, PlantVillage pseudo-masks) | PlantVillage 800 leaves, pseudo-masks (no human labels) | 0.5M | 0.20 | 15.6% | **26.9%** | 29.0% | 25.1% | 16.5% | 25.1% |
| Basic U-Net (scratch) | PlantSeg tomato train (451, human masks) | 1.9M | 0.50 | 41.1% | **58.3%** | 56.1% | 60.7% | 41.0% | 54.8% |
| U-Net ResNet34 (ImageNet) | PlantSeg tomato train (451, human masks) | 24.4M | 0.35 | 55.4% | **71.3%** | 73.5% | 69.2% | 55.4% | 69.0% |
| U-Net ResNet34 + healthy negatives | PlantSeg train (451) + 698 healthy photos (empty masks) | 24.4M | 0.45 | 55.7% | **71.5%** | 73.9% | 69.2% | 55.4% | 69.0% |

At the fixed threshold 0.5 (micro Dice): Unsupervised 29.2%, Pseudo U-Net 25.1%, Basic U-Net 58.3%, ResNet34 U-Net 70.2%, ResNet34 + healthy 71.1%.
