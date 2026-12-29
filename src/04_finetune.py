"""
Milestone 2 — Part A: Fine-tune the Milestone 1 tomato classifier.

Goal: improve generalization (shrink the PlantVillage -> PlantDoc gap) via
  - progressive unfreezing (unfreeze MORE of the MobileNetV2 base than M1's
    top-30, keep BatchNorm frozen for stable stats), low LR (1e-5),
  - STRONGER augmentation applied at the tf.data level (colour jitter, random
    crop/zoom, brightness) on top of the model's built-in light augmentation,
  - class weights for imbalance (same formula as M1).

Reuses the exact M1 train/val split (seed=42, validation_split=0.2) so the
PlantVillage validation numbers stay directly comparable before vs after.

Outputs:
  outputs/tomato_mobilenetv2_finetuned.keras  — best fine-tuned model
  outputs/finetune_curves.png                 — acc & loss vs epochs
  outputs/finetune_history.json               — epoch counts + best val acc

Runs on the Apple M2 GPU via tensorflow-metal.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "plantvillage_tomato"
OUT = ROOT / "outputs"

SEED = 42
IMG_SIZE = (224, 224)
BATCH = 32
FT_EPOCHS = 8            # fine-tuning epochs (EarlyStopping may stop sooner)
UNFREEZE_LAST = 80       # unfreeze the last N base layers (M1 used 30)
AUTOTUNE = tf.data.AUTOTUNE

tf.random.set_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices("GPU")
print(f"[ft] TF {tf.__version__} | GPUs: {gpus}", flush=True)
if not gpus:
    raise SystemExit("[ft] No GPU visible — aborting (see check_gpu.py).")

# --------------------------------------------------------------------------- #
# Datasets — identical split/seed to M1
# --------------------------------------------------------------------------- #
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int",
)
class_names = train_ds.class_names
num_classes = len(class_names)
assert class_names == json.loads((OUT / "class_names.json").read_text()), \
    "class order mismatch vs M1!"

counts = {c: len(list((DATA_DIR / c).glob("*"))) for c in class_names}
total = sum(counts.values())
class_weight = {i: total / (num_classes * counts[c]) for i, c in enumerate(class_names)}
print(f"[ft] class weights: {class_weight}", flush=True)


# --------------------------------------------------------------------------- #
# STRONGER augmentation at the data level (train only).
# The loaded model already contains a light augment block (flip/rotate/zoom/
# brightness/contrast); this adds colour jitter + a random crop on top to push
# the model off PlantVillage's clean studio look toward field-image variability.
# --------------------------------------------------------------------------- #
def strong_augment(images, labels):
    # `images` is a BATCH: [B, 224, 224, 3]. Vectorise everything.
    images = tf.cast(images, tf.float32)
    b = tf.shape(images)[0]
    # random resized crop (zoom-in): per-image 80-100% window -> resize to 224.
    scale = tf.random.uniform([b], 0.80, 1.0)
    y1 = tf.random.uniform([b], 0.0, 1.0) * (1.0 - scale)
    x1 = tf.random.uniform([b], 0.0, 1.0) * (1.0 - scale)
    boxes = tf.stack([y1, x1, y1 + scale, x1 + scale], axis=1)
    images = tf.image.crop_and_resize(
        images, boxes, tf.range(b), crop_size=IMG_SIZE)
    # colour jitter
    images = tf.image.random_hue(images, 0.08)
    images = tf.image.random_saturation(images, 0.7, 1.3)
    images = tf.image.random_brightness(images, 0.15 * 255.0)
    images = tf.image.random_contrast(images, 0.7, 1.3)
    images = tf.clip_by_value(images, 0.0, 255.0)
    return images, labels


train_ds = (train_ds
            .map(strong_augment, num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# --------------------------------------------------------------------------- #
# Load M1 model and progressively unfreeze
# --------------------------------------------------------------------------- #
model = tf.keras.models.load_model(OUT / "tomato_mobilenetv2.keras")
print(f"[ft] loaded M1 model | {len(model.layers)} layers", flush=True)

# Unfreeze the last UNFREEZE_LAST layers, but keep every BatchNorm frozen so its
# running stats (learned on the large PlantVillage set) are not destabilised by
# the small fine-tuning batches.
model.trainable = True
for layer in model.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

trainable = sum(1 for l in model.layers if l.trainable)
print(f"[ft] trainable layers: {trainable} / {len(model.layers)} "
      f"(BatchNorm kept frozen)", flush=True)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

ckpt_path = OUT / "tomato_mobilenetv2_finetuned.keras"
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_accuracy", save_best_only=True, mode="max"),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True),
]

print("[ft] === fine-tuning (LR 1e-5, stronger aug, class weights) ===", flush=True)
hist = model.fit(
    train_ds, validation_data=val_ds, epochs=FT_EPOCHS,
    class_weight=class_weight, callbacks=callbacks,
)

# Always ensure a file exists (checkpoint may not trigger if val never improves).
if not ckpt_path.exists():
    model.save(ckpt_path)

# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #
acc, val_acc = hist.history["accuracy"], hist.history["val_accuracy"]
loss, val_loss = hist.history["loss"], hist.history["val_loss"]
epochs_range = range(len(acc))

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="train")
plt.plot(epochs_range, val_acc, label="val")
plt.title("Fine-tune Accuracy"); plt.xlabel("epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="train")
plt.plot(epochs_range, val_loss, label="val")
plt.title("Fine-tune Loss"); plt.xlabel("epoch"); plt.legend()
plt.tight_layout()
plt.savefig(OUT / "finetune_curves.png", dpi=120)
print(f"[ft] saved {OUT / 'finetune_curves.png'}", flush=True)

(OUT / "finetune_history.json").write_text(json.dumps({
    "ft_epochs_run": len(acc),
    "unfreeze_last": UNFREEZE_LAST,
    "lr": 1e-5,
    "best_val_accuracy": float(max(val_acc)),
    "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
}, indent=2))

print(f"[ft] best val_accuracy = {max(val_acc):.4f}", flush=True)
print("STATUS: fine-tuning complete. Model + curves saved to outputs/.", flush=True)
