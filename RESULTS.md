# Milestone 1 — Results

**Project:** AI-Based Plant Disease Severity Prediction · PDEU Minor Project
**Student:** Saumya Thacker (23BCP340) · **Date:** 2026-09-03
**Milestone 1 scope:** Tomato **disease classification** only (severity, segmentation, and
the web UI are later milestones — see `ROADMAP.md`).

---

## Headline numbers (honest)

| Test set | What it is | Accuracy |
|---|---|---|
| **PlantVillage validation** | lab photos (clean, single leaf) | **91.8%** |
| **PlantDoc cross-test** | real field photos | **25.9%** |
| **Domain gap** | lab → field drop | **−65.9 pts** |

> The lab→field collapse is the expected, well-documented weakness of every PlantVillage
> model, and it is exactly why the faculty specified *PlantVillage-train / PlantDoc-eval*.
> We report it openly rather than quoting the 91.8% and stopping. This gap is the problem
> Milestones 2–3 exist to attack.

---

## 1. Environment (Apple M2 GPU)

- **Machine:** MacBook Air M2 (Apple Silicon, 8 GB), macOS (Darwin 25.6).
- **GPU training confirmed active** via `tensorflow-metal` before training — Metal device
  reported as *Apple M2*, and a forced-GPU matmul executed successfully
  (`src/check_gpu.py`). `tf.config.list_physical_devices('GPU')` returned a non-empty list.
- Isolated virtual environment `venv/` (never system Python).
- **Python 3.10.20** — the system default here is Python 3.14, which `tensorflow-macos`
  does not yet support, so the venv was built on Homebrew's Python 3.10.

### Exact versions (key packages; full list in `requirements.txt`)
```
python            3.10.20
tensorflow-macos  2.16.2
tensorflow-metal  1.2.0
keras             3.12.4
numpy             1.26.4
scikit-learn      1.7.2
matplotlib        3.10.9
pandas            2.3.3
pillow            12.3.0
kagglehub         1.0.2
```
The suggested `tensorflow-macos==2.16.*` / `tensorflow-metal==1.2.*` pair imported cleanly
on the first try — **no fallback to PyTorch/MPS was needed.**

---

## 2. Data

**Training/validation — PlantVillage (color images), Tomato only.**
No Kaggle credentials were present, so the loader fell back to the public GitHub mirror
`spMohanty/PlantVillage-Dataset` (color). All **10** tomato classes were kept (the 7 in the
faculty scope **plus** Bacterial_spot, Target_Spot, Spider_mites) for a richer model.

| Class | Images |
|---|---|
| Tomato___Bacterial_spot | 2127 |
| Tomato___Early_blight | 1000 |
| Tomato___Late_blight | 1909 |
| Tomato___Leaf_Mold | 952 |
| Tomato___Septoria_leaf_spot | 1771 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1676 |
| Tomato___Target_Spot | 1404 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5357 |
| Tomato___Tomato_mosaic_virus | 373 |
| Tomato___healthy | 1591 |
| **Total** | **18,160** |

Classes are **imbalanced** (373 → 5357). Handled with **class weights** during training.

**Cross-test — PlantDoc (real field images).** Cloned from public GitHub
`pratikkayal/PlantDoc-Dataset`. PlantDoc's tomato folders were auto-aligned to the training
labels by keyword (e.g. *"Tomato leaf late blight"* → `Tomato___Late_blight`, and the
disease-less *"Tomato leaf"* → `Tomato___healthy`). **744 images across 9 overlapping
classes** were evaluated (PlantVillage's `Target_Spot` has no PlantDoc counterpart; the tiny
2-image spider-mites folder aligned but is statistically meaningless).

---

## 3. Model & training

- **MobileNetV2** (ImageNet weights, `include_top=False`), 224×224 RGB input, MobileNetV2
  preprocessing baked into the model.
- Head: `GlobalAveragePooling2D → Dropout(0.2) → Dense(10, softmax)`.
- **Stage A** (base frozen): train head, Adam 1e-3, 10 epochs.
- **Stage B** (fine-tune): unfreeze top ~30 base layers, Adam **1e-5**, 6 more epochs.
- Light augmentation on train (flip, rotation, zoom, brightness, contrast).
- Callbacks: `ModelCheckpoint` (best `val_accuracy`) + `EarlyStopping` (`val_loss`, restore best).
- **80/20 stratified split** via `image_dataset_from_directory(validation_split, seed=42)`.
- Loss `sparse_categorical_crossentropy`. Seeds fixed (42) for reproducibility.
- Best validation accuracy: **0.9182** (16 epochs total, see `outputs/training_curves.png`).

---

## 4. Evaluation

### PlantVillage validation (3632 images) — **accuracy 91.8%**
Per-class F1 (full report in `outputs/metrics.json`):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Bacterial_spot | 0.90 | 0.95 | 0.92 | 428 |
| Early_blight | 0.89 | 0.69 | 0.77 | 181 |
| Late_blight | 0.95 | 0.87 | 0.91 | 366 |
| Leaf_Mold | 0.87 | 0.92 | 0.89 | 191 |
| Septoria_leaf_spot | 0.93 | 0.85 | 0.89 | 374 |
| Spider_mites | 0.89 | 0.91 | 0.90 | 335 |
| Target_Spot | 0.73 | 0.93 | 0.82 | 285 |
| Yellow_Leaf_Curl_Virus | 1.00 | 0.96 | 0.98 | 1047 |
| mosaic_virus | 0.92 | 0.93 | 0.93 | 87 |
| healthy | 0.95 | 0.99 | 0.97 | 338 |
| **macro avg** | **0.90** | **0.90** | **0.90** | 3632 |

Confusion matrix: `outputs/confusion_matrix_plantvillage.png`. Weakest class is Early_blight
(recall 0.69 — most often confused with the other blights/spots).

### PlantDoc cross-test (744 field images, 9 classes) — **accuracy 25.9%**
Confusion matrix: `outputs/confusion_matrix_plantdoc.png`. Accuracy collapses on real field
images. The model leans toward Late_blight (recall 0.77) and Early_blight (recall 0.51) while
almost entirely missing Bacterial_spot, Leaf_Mold, mosaic_virus, and healthy — clean-lab
features (uniform background, centered leaf, even lighting) do not transfer to messy field
photos.

---

## 5. Issue hit and fixed (worth recording)

**First training run reported a misleading 97.4% "val accuracy."** The bug: `shuffle=False`
was passed to `image_dataset_from_directory`, which makes Keras split the class-ordered file
list into a **contiguous** slice instead of a stratified one. The result was a validation set
containing **only 3 of the 10 classes** (the two smallest were entirely absent from
training). Fixed by using the default `shuffle=True` (pre-split shuffle) with a fixed seed, so
train/val are stratified across all 10 classes and reproducible between the training and
evaluation scripts. The **91.8%** above is from the corrected, all-classes split — lower than
the bogus 97.4%, and real.

---

## 6. Reproduce

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install -r requirements.txt         # or the pip lines in MILESTONE_1_TASK.md §1
python src/check_gpu.py                  # must list a GPU
python src/01_download_data.py           # PlantVillage + PlantDoc (Tomato)
python src/02_train.py                   # trains on the M2 GPU, saves model + curves
python src/03_evaluate.py                # metrics.json + both confusion matrices
```
Interactive companion: `notebooks/milestone1.ipynb` (keeps the model in memory; `TRAIN=False`
loads the saved model so only evaluation/plots re-run — no retraining).

### Artifacts in `outputs/`
- `tomato_mobilenetv2.keras` — trained model
- `training_curves.png` — accuracy & loss vs epochs
- `confusion_matrix_plantvillage.png`, `confusion_matrix_plantdoc.png`
- `metrics.json` — all numbers above, machine-readable

---

## 7. What to tell the faculty this week
- Environment + **M2 GPU pipeline working**; PlantVillage integrated (Tomato scope, all 10 classes).
- MobileNetV2 classifier trained: **91.8%** PlantVillage validation accuracy, per-class F1 and
  confusion matrix attached.
- Cross-tested on PlantDoc field images: **25.9%** — a **~66-point lab→field gap**, documented
  openly. This domain gap is the target of the next milestones.
- **Next:** severity via segmentation (the U-Net direction), then robustness work on the gap.
