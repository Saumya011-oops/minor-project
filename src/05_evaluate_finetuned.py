"""
Milestone 2 — Part A evaluation: fine-tuned model, BEFORE vs AFTER.

Evaluates the fine-tuned model on the SAME PlantVillage val split and the SAME
PlantDoc cross-eval protocol as Milestone 1 (src/03_evaluate.py), then writes a
combined metrics.json with `before_finetune` (M1) and `after_finetune` (M2)
blocks so the fine-tuning benefit is directly visible.

Outputs:
  outputs/confusion_matrix_plantvillage_ft.png
  outputs/confusion_matrix_plantdoc_ft.png
  outputs/metrics.json            (before/after; M1 copy kept in metrics_m1.json)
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
model = tf.keras.models.load_model(OUT / "tomato_mobilenetv2_finetuned.keras")
print(f"[eval-ft] loaded fine-tuned model | {num_classes} classes", flush=True)


def predict_ds(ds):
    y_true, y_pred = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        y_pred.extend(np.argmax(p, axis=1))
        y_true.extend(y.numpy())
    return np.array(y_true), np.array(y_pred)


def save_cm(y_true, y_pred, labels, display_labels, title, fname):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(display_labels)),
                                    max(7, len(display_labels) * 0.9)))
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(
        ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=120)
    plt.close(fig)
    print(f"[eval-ft] saved {OUT / fname}", flush=True)


# --------------------------------------------------------------------------- #
# 1. PlantVillage validation set (same split/seed as training)
# --------------------------------------------------------------------------- #
val_ds = tf.keras.utils.image_dataset_from_directory(
    PV_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)
assert val_ds.class_names == class_names, "class order mismatch!"

yt, yp = predict_ds(val_ds)
pv_acc = float((yt == yp).mean())
report = classification_report(
    yt, yp, labels=list(range(num_classes)), target_names=class_names,
    output_dict=True, zero_division=0)
print(f"[eval-ft] PlantVillage val accuracy = {pv_acc:.4f}", flush=True)

after = {
    "plantvillage_val_accuracy": pv_acc,
    "per_class_f1": {c: report[c]["f1-score"] for c in class_names},
    "plantvillage_classification_report": report,
}
save_cm(yt, yp, list(range(num_classes)), class_names,
        f"PlantVillage val — fine-tuned (acc={pv_acc:.3f})",
        "confusion_matrix_plantvillage_ft.png")


# --------------------------------------------------------------------------- #
# 2. PlantDoc cross-eval (identical alignment to M1)
# --------------------------------------------------------------------------- #
def normalize(s):
    return re.sub(r"[^a-z]", "", s.lower())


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
    if not PD_DIR.exists() or not any(PD_DIR.iterdir()):
        return {}
    mapping = {}
    for d in sorted(PD_DIR.iterdir()):
        if not d.is_dir():
            continue
        norm = normalize(d.name)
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
    print("[eval-ft] PlantDoc unavailable — skipping cross-eval.", flush=True)
    after["plantdoc_accuracy"] = None
else:
    img_exts = {".jpg", ".jpeg", ".png"}
    files, labels = [], []
    for folder, idx in pd_map.items():
        for f in (PD_DIR / folder).iterdir():
            if f.suffix.lower() in img_exts:
                files.append(str(f))
                labels.append(idx)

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
    print(f"[eval-ft] PlantDoc accuracy = {pd_acc:.4f} "
          f"(on {len(present)} overlapping classes)", flush=True)
    after["plantdoc_accuracy"] = pd_acc
    after["plantdoc_num_images"] = len(files)
    after["plantdoc_aligned_classes"] = [class_names[i] for i in present]
    after["plantdoc_gap"] = pv_acc - pd_acc
    save_cm(yt_pd, yp_pd, present, [class_names[i] for i in present],
            f"PlantDoc field — fine-tuned (acc={pd_acc:.3f})",
            "confusion_matrix_plantdoc_ft.png")


# --------------------------------------------------------------------------- #
# 3. Combine BEFORE (M1) + AFTER (M2) into metrics.json
# --------------------------------------------------------------------------- #
m1 = json.loads((OUT / "metrics_m1.json").read_text())
before = {
    "plantvillage_val_accuracy": m1["plantvillage_val_accuracy"],
    "per_class_f1": m1["per_class_f1"],
    "plantvillage_classification_report": m1["plantvillage_classification_report"],
    "plantdoc_accuracy": m1.get("plantdoc_accuracy"),
    "plantdoc_num_images": m1.get("plantdoc_num_images"),
    "plantdoc_aligned_classes": m1.get("plantdoc_aligned_classes"),
    "plantdoc_gap": m1.get("plantdoc_gap"),
}

ft_hist = json.loads((OUT / "finetune_history.json").read_text()) \
    if (OUT / "finetune_history.json").exists() else {}

combined = {
    "num_classes": num_classes,
    "class_names": class_names,
    "before_finetune": before,
    "after_finetune": after,
    "deltas": {
        "plantvillage_val_accuracy":
            after["plantvillage_val_accuracy"] - before["plantvillage_val_accuracy"],
        "plantdoc_accuracy":
            (after["plantdoc_accuracy"] - before["plantdoc_accuracy"])
            if (after.get("plantdoc_accuracy") is not None
                and before.get("plantdoc_accuracy") is not None) else None,
    },
    "finetune_config": {
        "lr": ft_hist.get("lr", 1e-5),
        "unfreeze_last": ft_hist.get("unfreeze_last"),
        "ft_epochs_run": ft_hist.get("ft_epochs_run"),
        "augmentation": "colour jitter (hue/sat/brightness/contrast) + random "
                        "resized crop, on top of the base model's light aug",
        "class_weights": "inverse-frequency (same as M1)",
    },
    "m1_epochs_run": m1.get("epochs_run"),
    "dataset_counts": m1.get("dataset_counts"),
}
(OUT / "metrics.json").write_text(json.dumps(combined, indent=2))
print(f"[eval-ft] wrote {OUT / 'metrics.json'}", flush=True)
print(f"[eval-ft] PV  {before['plantvillage_val_accuracy']:.4f} -> "
      f"{after['plantvillage_val_accuracy']:.4f} "
      f"(Δ {combined['deltas']['plantvillage_val_accuracy']:+.4f})", flush=True)
if combined["deltas"]["plantdoc_accuracy"] is not None:
    print(f"[eval-ft] PD  {before['plantdoc_accuracy']:.4f} -> "
          f"{after['plantdoc_accuracy']:.4f} "
          f"(Δ {combined['deltas']['plantdoc_accuracy']:+.4f})", flush=True)
print("STATUS: fine-tuned evaluation complete.", flush=True)
