"""
Milestone 1 — Honest evaluation.

1. PlantVillage val set: accuracy + per-class precision/recall/F1 + confusion matrix.
2. PlantDoc cross-eval (real field images): accuracy on the tomato classes that
   overlap with the training labels. A LARGE drop is expected and reported plainly.

Outputs:
  outputs/confusion_matrix_plantvillage.png
  outputs/confusion_matrix_plantdoc.png   (only if PlantDoc aligns)
  outputs/metrics.json
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PV_DIR = ROOT / "data" / "plantvillage_tomato"
PD_DIR = ROOT / "data" / "plantdoc_tomato"

SEED = 42
IMG_SIZE = (224, 224)
BATCH = 32

class_names = json.loads((OUT / "class_names.json").read_text())
num_classes = len(class_names)
model = tf.keras.models.load_model(OUT / "tomato_mobilenetv2.keras")
print(f"[eval] loaded model | {num_classes} classes", flush=True)

metrics = {"num_classes": num_classes, "class_names": class_names}


def predict_ds(ds):
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(y.numpy())
    return np.array(y_true), np.array(y_pred)


def save_cm(y_true, y_pred, labels, display_labels, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(display_labels)), max(7, len(display_labels) * 0.9)))
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
        ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=120)
    plt.close(fig)
    print(f"[eval] saved {OUT / fname}", flush=True)


# --------------------------------------------------------------------------- #
# 1. PlantVillage validation set (same split/seed as training)
# --------------------------------------------------------------------------- #
# Same seed + default shuffle=True as the training script => reproduces the
# identical (stratified) validation split. Labels stay aligned with predictions
# because predict_ds() reads x and y from the same batch.
val_ds = tf.keras.utils.image_dataset_from_directory(
    PV_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)
assert val_ds.class_names == class_names, "class order mismatch!"

yt, yp = predict_ds(val_ds)
pv_acc = float((yt == yp).mean())
report = classification_report(
    yt, yp, labels=list(range(num_classes)), target_names=class_names,
    output_dict=True, zero_division=0,
)
print(f"[eval] PlantVillage val accuracy = {pv_acc:.4f}", flush=True)
print(classification_report(yt, yp, labels=list(range(num_classes)),
                            target_names=class_names, zero_division=0), flush=True)

metrics["plantvillage_val_accuracy"] = pv_acc
metrics["per_class_f1"] = {c: report[c]["f1-score"] for c in class_names}
metrics["plantvillage_classification_report"] = report

save_cm(yt, yp, list(range(num_classes)), class_names,
        f"PlantVillage val (acc={pv_acc:.3f})", "confusion_matrix_plantvillage.png")


# --------------------------------------------------------------------------- #
# 2. PlantDoc cross-eval — align field-image folders to training labels
# --------------------------------------------------------------------------- #
def normalize(s):
    return re.sub(r"[^a-z]", "", s.lower())


# Map PlantVillage training class -> keyword(s) that should appear in a
# PlantDoc folder name. PlantDoc uses names like "Tomato Early blight leaf".
PD_KEYWORDS = {
    "Tomato___Bacterial_spot": ["bacterialspot"],
    "Tomato___Early_blight": ["earlyblight"],
    "Tomato___Late_blight": ["lateblight"],
    "Tomato___Leaf_Mold": ["moldleaf", "leafmold", "mold"],
    "Tomato___Septoria_leaf_spot": ["septoria"],
    "Tomato___Spider_mites Two-spotted_spider_mite": ["spidermites", "mite"],
    "Tomato___Target_Spot": ["targetspot"],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ["yellowleafcurl", "yellowvirus"],
    "Tomato___Tomato_mosaic_virus": ["mosaic"],
    "Tomato___healthy": ["healthy"],
}


def map_plantdoc():
    """Return {plantdoc_folder_name: training_class_index} for aligned folders."""
    if not PD_DIR.exists() or not any(PD_DIR.iterdir()):
        return {}
    mapping = {}
    for d in sorted(PD_DIR.iterdir()):
        if not d.is_dir():
            continue
        norm = normalize(d.name)
        # PlantDoc's healthy tomato folder is simply "Tomato leaf" (no disease
        # word). Match it exactly so it doesn't collide with disease folders that
        # also start with "tomatoleaf..." (e.g. "Tomato leaf bacterial spot").
        if norm == "tomatoleaf":
            mapping[d.name] = class_names.index("Tomato___healthy")
            continue
        for cls, kws in PD_KEYWORDS.items():
            if any(kw in norm for kw in kws):
                mapping[d.name] = class_names.index(cls)
                break
    return mapping


pd_map = map_plantdoc()
if not pd_map:
    print("[eval] PlantDoc not available or no tomato classes aligned — skipping cross-eval.", flush=True)
    metrics["plantdoc_accuracy"] = None
    metrics["plantdoc_note"] = "PlantDoc unavailable or no overlapping tomato classes."
else:
    print(f"[eval] PlantDoc class alignment: "
          f"{ {k: class_names[v] for k, v in pd_map.items()} }", flush=True)
    # Build (image, true_label_index) list from aligned folders only.
    img_exts = {".jpg", ".jpeg", ".png"}
    files, labels = [], []
    for folder, idx in pd_map.items():
        for f in (PD_DIR / folder).iterdir():
            if f.suffix.lower() in img_exts:
                files.append(str(f))
                labels.append(idx)
    print(f"[eval] PlantDoc aligned images: {len(files)}", flush=True)

    def load_img(path):
        raw = tf.io.read_file(path)
        img = tf.image.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        return img

    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    ds = ds.map(lambda p, y: (load_img(p), y)).batch(BATCH)
    yt_pd, yp_pd = predict_ds(ds)
    pd_acc = float((yt_pd == yp_pd).mean())
    present = sorted(set(pd_map.values()))
    print(f"[eval] PlantDoc accuracy = {pd_acc:.4f} (on {len(present)} overlapping classes)", flush=True)
    print(classification_report(yt_pd, yp_pd, labels=present,
                                target_names=[class_names[i] for i in present],
                                zero_division=0), flush=True)
    metrics["plantdoc_accuracy"] = pd_acc
    metrics["plantdoc_num_images"] = len(files)
    metrics["plantdoc_aligned_classes"] = [class_names[i] for i in present]
    metrics["plantdoc_gap"] = pv_acc - pd_acc

    save_cm(yt_pd, yp_pd, present, [class_names[i] for i in present],
            f"PlantDoc field images (acc={pd_acc:.3f})", "confusion_matrix_plantdoc.png")

# --------------------------------------------------------------------------- #
# Merge epoch/counts info recorded at train time into metrics.json
# --------------------------------------------------------------------------- #
for extra in ["epochs_run.json", "dataset_counts.json"]:
    p = OUT / extra
    if p.exists():
        metrics[extra.replace(".json", "")] = json.loads(p.read_text())

(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(f"[eval] wrote {OUT / 'metrics.json'}", flush=True)
print("STATUS: evaluation complete.", flush=True)
