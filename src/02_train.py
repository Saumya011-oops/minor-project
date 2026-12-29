"""
Milestone 1 — Train a MobileNetV2 tomato-disease classifier on PlantVillage.

Two-stage transfer learning:
  Stage A: freeze the MobileNetV2 base, train the classification head.
  Stage B: unfreeze the top ~30 base layers, fine-tune with a low LR.

Outputs:
  outputs/tomato_mobilenetv2.keras   — best model (val_accuracy checkpoint)
  outputs/training_curves.png        — accuracy & loss vs epochs
  outputs/class_names.json           — label order for evaluation
  outputs/dataset_counts.json        — per-class image counts

Runs on the Apple M2 GPU via tensorflow-metal.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "plantvillage_tomato"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SEED = 42
IMG_SIZE = (224, 224)
BATCH = 32
STAGE_A_EPOCHS = 10
STAGE_B_EPOCHS = 6
AUTOTUNE = tf.data.AUTOTUNE

tf.random.set_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print(f"[train] TF {tf.__version__} | GPUs: {gpus}", flush=True)
if not gpus:
    raise SystemExit("[train] No GPU visible — aborting (see check_gpu.py).")


# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)
# NOTE: shuffle must stay True (default) here. image_dataset_from_directory's
# `shuffle` flag controls the PRE-SPLIT shuffle too — with shuffle=False the
# train/val split becomes a contiguous slice of the class-ordered file list
# (non-stratified: some classes get 0 val images). True + a fixed seed gives a
# reproducible, stratified-ish split shared with the evaluation script.
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"[train] {num_classes} classes: {class_names}", flush=True)
(OUT / "class_names.json").write_text(json.dumps(class_names, indent=2))

# Per-class counts (from the on-disk folders) + class weights for imbalance.
counts = {c: len(list((DATA_DIR / c).glob("*"))) for c in class_names}
(OUT / "dataset_counts.json").write_text(json.dumps(counts, indent=2))
print(f"[train] per-class counts: {counts}", flush=True)

total = sum(counts.values())
class_weight = {
    i: total / (num_classes * counts[c]) for i, c in enumerate(class_names)
}
print(f"[train] class weights: {class_weight}", flush=True)

train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# Light augmentation (train only).
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.15),
], name="augment")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_model():
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    x = preprocess_input(x)  # MobileNetV2 expects inputs scaled to [-1, 1]
    base = MobileNetV2(weights="imagenet", include_top=False, input_tensor=x)
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    return model, base


model, base = build_model()
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

ckpt_path = OUT / "tomato_mobilenetv2.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_accuracy", save_best_only=True, mode="max"),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True),
]

# --------------------------------------------------------------------------- #
# Stage A — train the head
# --------------------------------------------------------------------------- #
print("[train] === Stage A: training classifier head (base frozen) ===", flush=True)
hist_a = model.fit(
    train_ds, validation_data=val_ds, epochs=STAGE_A_EPOCHS,
    class_weight=class_weight, callbacks=callbacks,
)

# --------------------------------------------------------------------------- #
# Stage B — fine-tune the top of the base
# --------------------------------------------------------------------------- #
print("[train] === Stage B: fine-tuning top ~30 base layers (LR 1e-5) ===", flush=True)
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
hist_b = model.fit(
    train_ds, validation_data=val_ds,
    epochs=STAGE_A_EPOCHS + STAGE_B_EPOCHS, initial_epoch=len(hist_a.epoch),
    class_weight=class_weight, callbacks=callbacks,
)

# --------------------------------------------------------------------------- #
# Training curves
# --------------------------------------------------------------------------- #
def merge(key):
    return hist_a.history[key] + hist_b.history[key]

acc, val_acc = merge("accuracy"), merge("val_accuracy")
loss, val_loss = merge("loss"), merge("val_loss")
epochs_range = range(len(acc))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="train")
plt.plot(epochs_range, val_acc, label="val")
plt.axvline(len(hist_a.epoch) - 0.5, color="gray", ls="--", alpha=0.6, label="fine-tune start")
plt.title("Accuracy"); plt.xlabel("epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="train")
plt.plot(epochs_range, val_loss, label="val")
plt.axvline(len(hist_a.epoch) - 0.5, color="gray", ls="--", alpha=0.6)
plt.title("Loss"); plt.xlabel("epoch"); plt.legend()
plt.tight_layout()
plt.savefig(OUT / "training_curves.png", dpi=120)
print(f"[train] saved {OUT / 'training_curves.png'}", flush=True)

# Ensure a model file exists even if the checkpoint never triggered.
if not ckpt_path.exists():
    model.save(ckpt_path)

# Record the epoch counts actually run for RESULTS/metrics.
(OUT / "epochs_run.json").write_text(json.dumps({
    "stage_a_epochs": len(hist_a.epoch),
    "stage_b_epochs": len(hist_b.epoch),
    "total_epochs": len(acc),
    "best_val_accuracy": float(max(val_acc)),
}, indent=2))

print(f"[train] best val_accuracy = {max(val_acc):.4f}", flush=True)
print("STATUS: training complete. Model + curves saved to outputs/.", flush=True)
