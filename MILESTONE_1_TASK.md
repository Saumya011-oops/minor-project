# Milestone 1 — Task Brief for Claude Code

**READ THIS WHOLE FILE FIRST, THEN START.** You are building the first working
piece of a PDEU minor project: *AI-Based Plant Disease Severity Prediction*.
This milestone is **disease classification for Tomato only** with honest accuracy
numbers. Do NOT attempt severity, segmentation, or the web UI yet — those are
later milestones (see `ROADMAP.md`).

Machine: **MacBook Air M2 (Apple Silicon)**. Train on the **Apple GPU via
TensorFlow-Metal**. Work entirely inside a dedicated virtual environment.

---

## 0. Ground rules
- Create and use a **separate Python virtual environment** named `venv` in this
  folder. Never install into system Python.
- Everything (code, data, outputs) lives under this project folder.
- Keep the code clean, commented, and runnable end-to-end.
- After each stage, print a clear status line so progress is visible.
- If a dataset download needs Kaggle credentials the user doesn't have, STOP and
  tell the user exactly what to do (create `~/.kaggle/kaggle.json`), then continue.

## 1. Environment setup (M2 GPU)
```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install tensorflow-macos tensorflow-metal
pip install numpy pandas matplotlib scikit-learn pillow kagglehub
```
- Pin compatible versions if `tensorflow-metal` conflicts (a known pain point):
  try `tensorflow-macos==2.16.*` with `tensorflow-metal==1.2.*` first; if the
  Metal plugin errors, fall back to the latest pair that imports cleanly.
- **Verify the GPU is seen before training:**
```python
import tensorflow as tf
print("TF:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices('GPU'))   # must be non-empty
```
- If TensorFlow-Metal cannot be made to work after reasonable effort, fall back
  to **PyTorch with the `mps` device** (`pip install torch torchvision`) and note
  the switch in `RESULTS.md`.

## 2. Data — PlantVillage (training), Tomato only
- Download PlantVillage. Preferred: `kagglehub` dataset
  `abdallahalidev/plantvillage-dataset` (has color/segmented/grayscale — use the
  **color** images). Alternatives if that fails: Kaggle `emmarex/plantdisease`,
  or the GitHub mirror `spMohanty/PlantVillage-Dataset` (color).
- Keep **only the Tomato classes**. Faculty scope lists 7 tomato classes; map to
  the PlantVillage folder names (these 7 as the primary target):
  - `Tomato___healthy`
  - `Tomato___Early_blight`
  - `Tomato___Late_blight`
  - `Tomato___Leaf_Mold`
  - `Tomato___Septoria_leaf_spot`
  - `Tomato___Tomato_Yellow_Leaf_Curl_Virus`
  - `Tomato___Tomato_mosaic_virus`
  - (PlantVillage also has Bacterial_spot, Target_Spot, Spider_mites — you MAY
    include all 10 for a richer model, but note which set you used in RESULTS.md.)
- Report the per-class image counts (classes are imbalanced — handle with class
  weights or note it).

## 3. Preprocessing
- Image size **224×224**, RGB, rescale/normalize per MobileNetV2's preprocessing.
- Split **80/20 train/val** (stratified) using `image_dataset_from_directory`
  (`validation_split`, `seed`) or an explicit split.
- Light augmentation on train: random flip, rotation, zoom, brightness/contrast.

## 4. Model — MobileNetV2 transfer learning
- Base: `MobileNetV2(weights='imagenet', include_top=False)`, **frozen** first.
- Head: GlobalAveragePooling2D → Dropout(0.2) → Dense(num_classes, softmax).
- Compile: Adam, `sparse_categorical_crossentropy` (or categorical), accuracy.
- **Stage A:** train head ~10 epochs. **Stage B (fine-tune):** unfreeze the top
  ~30 base layers, lower LR (1e-5), train a few more epochs.
- Callbacks: EarlyStopping (val_loss), ModelCheckpoint (save best).

## 5. Evaluation (this is the point — be honest)
- On the PlantVillage val set: **accuracy, per-class precision/recall/F1**
  (`classification_report`), and a **confusion matrix** saved as a PNG.
- **Then cross-evaluate on PlantDoc** (real field images) for the Tomato classes:
  - Get PlantDoc classification version — GitHub `pratikkayal/PlantDoc-Dataset`
    (use the classification/cropped folders) or its Roboflow classification export.
  - Match/align PlantDoc tomato class names to your training labels as best
    possible; report accuracy on the overlapping classes.
  - **Expect a large drop (30–60%). Report it plainly — do not hide it.**

## 6. Outputs to produce
Save all of these in an `outputs/` folder:
- `tomato_mobilenetv2.keras` (or .h5) — the trained model
- `training_curves.png` — accuracy & loss vs epochs
- `confusion_matrix_plantvillage.png`
- `confusion_matrix_plantdoc.png` (if PlantDoc aligns)
- `metrics.json` — {plantvillage_val_accuracy, plantdoc_accuracy,
  per_class_f1, num_classes, class_names, epochs, dataset_counts}
- `RESULTS.md` — a short human-readable summary: what was trained, final
  numbers, the PlantVillage-vs-PlantDoc gap, and any issues hit.

## 7. Suggested project structure
```
minor-project/
  venv/
  data/                # downloaded datasets (gitignore this)
  src/
    01_download_data.py
    02_train.py
    03_evaluate.py
  outputs/
  RESULTS.md
```

## 8. Definition of done
- GPU confirmed active, model trained, `metrics.json` + both confusion matrices
  + `training_curves.png` exist, and `RESULTS.md` reports PlantVillage val
  accuracy AND the PlantDoc cross-test result with the honest gap noted.

Reproducibility: set random seeds and record exact package versions in RESULTS.md.
