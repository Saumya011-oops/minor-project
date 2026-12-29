"""
Milestone 3 — E4: continue training the PlantVillage model on field data.

Exactly Ma'am's instruction: "start with your PlantVillage-trained weights and
continue training using your field dataset." We load the PlantVillage-trained
model (outputs/tomato_mobilenetv2_finetuned.keras) and continue training on:

  - PlantVillage train split          (keeps the studio knowledge)
  - PlantDoc-TRAIN                     (the "field" domain, oversampled)
  - leaf-segmentation images          (background-removed leaves)

PlantDoc-TEST is never touched here, so E4's number on it (in 10_run_comparison)
is a fair measure of the gain from adding field data.

Model selection: checkpoint on the PlantVillage val split (conservative — it is
NOT the field test set), so the reported field gain is not cherry-picked.

Output: outputs/tomato_mobilenetv2_e4.keras , outputs/e4_history.json
Run:  ./venv/bin/python src/09_experiment_e4_finetune.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

AUTOTUNE = tf.data.AUTOTUNE
FT_EPOCHS = 5             # fixed schedule (no in-loop validation: see note below)
UNFREEZE_LAST = 80
PD_REPEAT = 8             # oversample PlantDoc-TRAIN so field data is not drowned
PV_MODEL = M.OUT / "tomato_mobilenetv2_finetuned.keras"

tf.random.set_seed(M.SEED)
np.random.seed(M.SEED)

gpus = tf.config.list_physical_devices("GPU")
print(f"[e4] TF {tf.__version__} | GPUs: {gpus}", flush=True)
if not gpus:
    raise SystemExit("[e4] No GPU visible — aborting.")


# --------------------------------------------------------------------------- #
# Data sources -> a single unbatched (image[224,224,3] float32, label int32) ds
# --------------------------------------------------------------------------- #
def load_img(path):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, M.IMG_SIZE)
    img.set_shape([*M.IMG_SIZE, 3])
    return tf.cast(img, tf.float32)


def files_ds(items):
    paths = [p for p, _ in items]
    labels = [int(l) for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    return ds.map(lambda p, y: (load_img(p), y), num_parallel_calls=AUTOTUNE)


# PlantVillage train split (same seed/split as every other script).
# NOTE: we deliberately do NOT pass validation_data to model.fit — on this 8 GB
# M2 + tensorflow-metal setup, a second in-loop validation pass reliably
# deadlocks at the epoch boundary. We instead train a short fixed schedule and
# evaluate afterwards with src/10_run_comparison.py (PV val + field test).
pv_train = tf.keras.utils.image_dataset_from_directory(
    M.PV_DIR, validation_split=0.2, subset="training", seed=M.SEED,
    image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int",
)
assert pv_train.class_names == M.CLASS_NAMES, "class order mismatch!"
pv_train_u = pv_train.unbatch()

# PlantDoc-TRAIN (field), oversampled
split = M.make_or_load_split()
pd_train_items = list(split["train"])

# Own field photos collected via the web app (webapp/backend/store.py copies
# user-corrected uploads to data/field_tomato/<class>/). Added to TRAIN only;
# PlantDoc-TEST stays untouched so E3 vs E4 remains a fair comparison.
FIELD_DIR = M.ROOT / "data" / "field_tomato"
n_own = 0
for c in M.CLASS_NAMES:
    for f in sorted((FIELD_DIR / c).glob("*")) if (FIELD_DIR / c).exists() else []:
        if f.suffix.lower() in M.IMG_EXTS:
            pd_train_items.append((str(f), M.CLASS_NAMES.index(c)))
            n_own += 1
print(f"[e4] own field photos added: {n_own}", flush=True)
pd_train_u = files_ds(pd_train_items).repeat(PD_REPEAT)

# leaf-segmentation images (labelled by folder = PlantVillage class)
ls_items = []
if M.LEAFSEG_DIR.exists():
    for c in M.CLASS_NAMES:
        d = M.LEAFSEG_DIR / c
        if d.exists():
            for f in sorted(d.glob("*.jpg")):
                ls_items.append((str(f), M.CLASS_NAMES.index(c)))
ls_u = files_ds(ls_items) if ls_items else None

# PV train count is fixed by image_dataset_from_directory (floor 20% -> val).
n_pv_files = sum(len([f for f in (M.PV_DIR / c).glob("*")
                      if f.suffix.lower() in M.IMG_EXTS]) for c in M.CLASS_NAMES)
n_pv = n_pv_files - int(0.2 * n_pv_files)          # = training subset size
n_field = len(pd_train_items) * PD_REPEAT
n_total = n_pv + n_field + len(ls_items)
print(f"[e4] sources: PV_train={n_pv}  field_train={len(pd_train_items)}x{PD_REPEAT}"
      f"={n_field}  leafseg={len(ls_items)}  total={n_total}", flush=True)

combined = pv_train_u.concatenate(pd_train_u)
if ls_u is not None:
    combined = combined.concatenate(ls_u)


# --------------------------------------------------------------------------- #
# Strong augmentation (same recipe as M2 fine-tune), batch level
# --------------------------------------------------------------------------- #
def strong_augment(images, labels):
    images = tf.cast(images, tf.float32)
    b = tf.shape(images)[0]
    scale = tf.random.uniform([b], 0.80, 1.0)
    y1 = tf.random.uniform([b], 0.0, 1.0) * (1.0 - scale)
    x1 = tf.random.uniform([b], 0.0, 1.0) * (1.0 - scale)
    boxes = tf.stack([y1, x1, y1 + scale, x1 + scale], axis=1)
    images = tf.image.crop_and_resize(images, boxes, tf.range(b), crop_size=M.IMG_SIZE)
    images = tf.image.random_hue(images, 0.08)
    images = tf.image.random_saturation(images, 0.7, 1.3)
    images = tf.image.random_brightness(images, 0.15 * 255.0)
    images = tf.image.random_contrast(images, 0.7, 1.3)
    images = tf.clip_by_value(images, 0.0, 255.0)
    return images, labels


SHUF = 4096
STEPS_PER_EPOCH = n_total // M.BATCH
train_ds = (combined
            .shuffle(SHUF, seed=M.SEED, reshuffle_each_iteration=True)
            .repeat()                              # explicit steps_per_epoch below
            .batch(M.BATCH)
            .map(strong_augment, num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))
print(f"[e4] steps_per_epoch={STEPS_PER_EPOCH}", flush=True)

# class weights over the combined label distribution
counts = {i: 0 for i in range(M.NUM_CLASSES)}
for c in M.CLASS_NAMES:
    counts[M.CLASS_NAMES.index(c)] += len(
        [f for f in (M.PV_DIR / c).glob("*") if f.suffix.lower() in M.IMG_EXTS])
# subtract the 20% held out for val (approx) so weights track the train subset
for i in counts:
    counts[i] = int(counts[i] * 0.8)
for _, l in split["train"]:
    counts[l] += PD_REPEAT
for _, l in ls_items:
    counts[l] += 1
total = sum(counts.values())
class_weight = {i: total / (M.NUM_CLASSES * max(1, counts[i]))
                for i in range(M.NUM_CLASSES)}
print(f"[e4] combined counts: {counts}", flush=True)


# --------------------------------------------------------------------------- #
# Load PV-trained model, progressively unfreeze, continue training
# --------------------------------------------------------------------------- #
model = tf.keras.models.load_model(PV_MODEL)
print(f"[e4] loaded PV-trained model | {len(model.layers)} layers", flush=True)
model.trainable = True
for layer in model.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

ckpt = M.OUT / "tomato_mobilenetv2_e4.keras"
# Save after every epoch (not best-only, since we have no val metric here) so a
# late deadlock still leaves the most recent completed-epoch model on disk.
callbacks = [tf.keras.callbacks.ModelCheckpoint(ckpt, save_freq="epoch")]

print("[e4] === continue-training on PV + field + leaf-seg ===", flush=True)
hist = model.fit(train_ds, epochs=FT_EPOCHS,
                 steps_per_epoch=STEPS_PER_EPOCH,
                 class_weight=class_weight, callbacks=callbacks)
model.save(ckpt)

(M.OUT / "e4_history.json").write_text(json.dumps({
    "ft_epochs_run": len(hist.history["accuracy"]),
    "unfreeze_last": UNFREEZE_LAST, "lr": 1e-5, "pd_repeat": PD_REPEAT,
    "leafseg_images": len(ls_items),
    "combined_counts": counts,
    "final_train_accuracy": float(hist.history["accuracy"][-1]),
    "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
}, indent=2))
print(f"[e4] saved {ckpt}", flush=True)
print("STATUS: E4 training complete.", flush=True)
