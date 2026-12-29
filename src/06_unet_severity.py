"""
Milestone 2 — Part C (stretch): a small U-Net trained on the Part B pseudo-masks.

PlantVillage has no lesion ground truth, so the unsupervised Part B pipeline is
used as a PSEUDO-mask generator: for a sample of leaves we compute (leaf, lesion)
masks and train a compact U-Net to predict the lesion mask from the raw image.

IMPORTANT / honesty: IoU and Dice here are measured against a held-out split of
the SAME pseudo-masks, so they quantify how well the U-Net *reproduces the
unsupervised pipeline*, NOT agreement with human labels. Hand-labelling ~20
leaves for a true held-out IoU/Dice is the planned next step (documented in
RESULTS_M2.md); it is not done here because it requires manual annotation.

Outputs:
  outputs/unet_lesion.keras        — trained U-Net
  outputs/unet_predictions.png     — image | pseudo-mask | U-Net pred (val split)
  outputs/unet_metrics.json        — IoU / Dice vs pseudo-masks (+ caveat)

Run:  ./venv/bin/python src/06_unet_severity.py
"""
import importlib.util
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PV_DIR = ROOT / "data" / "plantvillage_tomato"

SEED = 42
IMG = 128                 # U-Net works at 128x128 (fast, fits 8 GB)
PER_CLASS = 80            # sampled leaves per class for pseudo-masks
EPOCHS = 12
BATCH = 16
rng = np.random.default_rng(SEED)
tf.random.set_seed(SEED)

# import the Part B pipeline (leaf_mask / lesion_mask)
spec = importlib.util.spec_from_file_location("sev", OUT / "severity_pipeline.py")
sev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sev)


# --------------------------------------------------------------------------- #
# Build the pseudo-labelled dataset
# --------------------------------------------------------------------------- #
def build_dataset():
    class_names = json.loads((OUT / "class_names.json").read_text())
    X, Y = [], []
    for c in class_names:
        files = [f for f in sorted((PV_DIR / c).glob("*"))
                 if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not files:
            continue
        idx = rng.choice(len(files), size=min(PER_CLASS, len(files)), replace=False)
        for i in idx:
            rgb = np.asarray(Image.open(files[i]).convert("RGB").resize((IMG, IMG)),
                             dtype=np.uint8)
            leaf = sev.leaf_mask(rgb)
            lesion = sev.lesion_mask(rgb, leaf)     # pseudo-mask
            X.append(rgb.astype("float32") / 255.0)
            Y.append(lesion.astype("float32")[..., None])
    X = np.stack(X)
    Y = np.stack(Y)
    print(f"[unet] dataset: {X.shape} images, "
          f"mean lesion frac = {Y.mean():.3f}", flush=True)
    return X, Y


# --------------------------------------------------------------------------- #
# Compact U-Net
# --------------------------------------------------------------------------- #
def conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    return x


def build_unet():
    inp = layers.Input((IMG, IMG, 3))
    c1 = conv_block(inp, 16); p1 = layers.MaxPool2D()(c1)
    c2 = conv_block(p1, 32);  p2 = layers.MaxPool2D()(c2)
    c3 = conv_block(p2, 64);  p3 = layers.MaxPool2D()(c3)
    bn = conv_block(p3, 128)
    u3 = layers.UpSampling2D()(bn); u3 = layers.Concatenate()([u3, c3]); c4 = conv_block(u3, 64)
    u2 = layers.UpSampling2D()(c4); u2 = layers.Concatenate()([u2, c2]); c5 = conv_block(u2, 32)
    u1 = layers.UpSampling2D()(c5); u1 = layers.Concatenate()([u1, c1]); c6 = conv_block(u1, 16)
    out = layers.Conv2D(1, 1, activation="sigmoid")(c6)
    return tf.keras.Model(inp, out)


def dice_loss(y_true, y_pred, eps=1e-6):
    y_true = tf.reshape(y_true, [tf.shape(y_true)[0], -1])
    y_pred = tf.reshape(y_pred, [tf.shape(y_pred)[0], -1])
    inter = tf.reduce_sum(y_true * y_pred, axis=1)
    denom = tf.reduce_sum(y_true, axis=1) + tf.reduce_sum(y_pred, axis=1)
    return 1.0 - tf.reduce_mean((2 * inter + eps) / (denom + eps))


def bce_dice(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


def iou_dice(y_true, y_pred, thr=0.5):
    p = (y_pred > thr).astype(np.float32)
    t = (y_true > 0.5).astype(np.float32)
    inter = (p * t).sum(axis=(1, 2, 3))
    union = ((p + t) > 0).astype(np.float32).sum(axis=(1, 2, 3))
    tot = p.sum(axis=(1, 2, 3)) + t.sum(axis=(1, 2, 3))
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    dice = np.where(tot > 0, 2 * inter / np.maximum(tot, 1), 1.0)
    return float(iou.mean()), float(dice.mean())


def main():
    gpus = tf.config.list_physical_devices("GPU")
    print(f"[unet] TF {tf.__version__} | GPUs: {gpus}", flush=True)

    X, Y = build_dataset()
    n = len(X)
    perm = rng.permutation(n)
    X, Y = X[perm], Y[perm]
    n_val = int(0.2 * n)
    Xtr, Ytr, Xval, Yval = X[n_val:], Y[n_val:], X[:n_val], Y[:n_val]
    print(f"[unet] train {len(Xtr)} | val {len(Xval)}", flush=True)

    model = build_unet()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=bce_dice)
    model.fit(Xtr, Ytr, validation_data=(Xval, Yval),
              epochs=EPOCHS, batch_size=BATCH,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=4, restore_best_weights=True)],
              verbose=2)

    pred = model.predict(Xval, batch_size=BATCH, verbose=0)
    iou, dice = iou_dice(Yval, pred)
    print(f"[unet] val IoU={iou:.3f}  Dice={dice:.3f} (vs pseudo-masks)", flush=True)

    model.save(OUT / "unet_lesion.keras")
    (OUT / "unet_metrics.json").write_text(json.dumps({
        "val_iou_vs_pseudomasks": iou,
        "val_dice_vs_pseudomasks": dice,
        "n_train": int(len(Xtr)), "n_val": int(len(Xval)),
        "img_size": IMG, "epochs": EPOCHS,
        "caveat": "IoU/Dice are vs held-out Part-B pseudo-masks, NOT human "
                  "labels. Hand-labelled evaluation is the planned next step.",
    }, indent=2))

    # qualitative panel
    k = min(6, len(Xval))
    fig, ax = plt.subplots(k, 3, figsize=(8, 2.5 * k))
    for i in range(k):
        ax[i, 0].imshow(Xval[i]); ax[i, 0].set_title("image", fontsize=9)
        ax[i, 1].imshow(Yval[i, ..., 0], cmap="Reds"); ax[i, 1].set_title("pseudo-mask", fontsize=9)
        ax[i, 2].imshow(pred[i, ..., 0] > 0.5, cmap="Reds"); ax[i, 2].set_title("U-Net pred", fontsize=9)
        for j in range(3):
            ax[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "unet_predictions.png", dpi=110)
    print(f"[unet] saved {OUT / 'unet_predictions.png'}", flush=True)
    print("STATUS: U-Net (pseudo-mask) training complete.", flush=True)


if __name__ == "__main__":
    main()
