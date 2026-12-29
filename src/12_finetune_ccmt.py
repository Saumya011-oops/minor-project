"""
Faculty Task 2 — E5: fine-tune the PlantVillage baseline on ALL available field
training data (PlantDoc-TRAIN + CCMT-TRAIN + PlantSeg train/val), keeping every
field TEST set unseen (and leak-cleaned, see m3_common.clean_test).

Start point: outputs/tomato_mobilenetv2_finetuned.keras (the 93.5% PV baseline —
the same start point as E4, so E4 vs E5 isolates the effect of adding CCMT).

Training mix (unbatched -> shuffled -> batched):
  - PlantVillage train split            (keeps studio knowledge; same seed/split)
  - PlantDoc-TRAIN  x PD_REPEAT         (outputs/plantdoc_split.json "train")
  - CCMT-TRAIN      x CCMT_REPEAT       (outputs/ccmt_split.json "train",
                                          verticillium wilt excluded: no PV class)
  - PlantSeg train+val x PS_REPEAT      (7 tomato diseases, exact PV classes)

Set-valued labels: every sample carries a 10-dim multi-hot mask of the PV
classes that count as correct. For exact mappings it is one-hot; for CCMT
"leaf blight" it is {Early_blight, Late_blight}. Loss = -log(sum(p * mask)),
which equals sparse categorical cross-entropy for one-hot masks and does not
force an arbitrary early/late choice for the coarse CCMT label.

No in-loop validation (tensorflow-metal deadlock on this 8 GB M2); evaluate
afterwards with src/13_evaluate_all.py.

Output: outputs/tomato_mobilenetv2_e5.keras, outputs/e5_history.json
Run:  ./venv/bin/python src/12_finetune_ccmt.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

AUTOTUNE = tf.data.AUTOTUNE
FT_EPOCHS = 5
UNFREEZE_LAST = 80
LR = 1e-5
PD_REPEAT = 8
CCMT_REPEAT = 2
PS_REPEAT = 6             # PlantSeg train+val (~520 field imgs, exact labels)
PV_MODEL = M.OUT / "tomato_mobilenetv2_finetuned.keras"
OUT_MODEL = M.OUT / "tomato_mobilenetv2_e5.keras"
K = M.NUM_CLASSES

tf.random.set_seed(M.SEED)
np.random.seed(M.SEED)
gpus = tf.config.list_physical_devices("GPU")
print(f"[e5] TF {tf.__version__} | GPUs: {gpus}", flush=True)
if not gpus:
    raise SystemExit("[e5] No GPU visible — aborting.")


def onehot(idxs):
    m = np.zeros(K, np.float32)
    m[list(idxs)] = 1.0
    return m


def load_img(path):
    img = tf.image.decode_image(tf.io.read_file(path), channels=3,
                                expand_animations=False)
    img = tf.image.resize(img, M.IMG_SIZE)
    img.set_shape([*M.IMG_SIZE, 3])
    return tf.cast(img, tf.float32)


def tf_decodable(paths):
    """Keep only files TensorFlow's own decoder accepts (PIL is more lenient:
    a few CCMT/PlantDoc JPEGs open in PIL but crash tf.image.decode_image)."""
    ok, bad = [], []
    for p in paths:
        try:
            tf.image.decode_image(tf.io.read_file(p), channels=3,
                                  expand_animations=False)
            ok.append(True)
        except Exception:
            ok.append(False); bad.append(p)
    if bad:
        print(f"[e5] dropped {len(bad)} undecodable files: {bad[:5]}", flush=True)
    return ok


def files_ds(paths, masks):
    ds = tf.data.Dataset.from_tensor_slices((paths, np.stack(masks)))
    return ds.map(lambda p, m: (load_img(p), m), num_parallel_calls=AUTOTUNE)


# --- PlantVillage train split -------------------------------------------------
pv_train = tf.keras.utils.image_dataset_from_directory(
    M.PV_DIR, validation_split=0.2, subset="training", seed=M.SEED,
    image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int")
assert pv_train.class_names == M.CLASS_NAMES
n_pv = sum(1 for _ in pv_train.file_paths)
pv_u = pv_train.unbatch().map(lambda x, y: (x, tf.one_hot(y, K)))
pv_label_counts = Counter()
for p in pv_train.file_paths:
    pv_label_counts[(M.CLASS_NAMES.index(Path(p).parent.name),)] += 1

# --- PlantDoc-TRAIN -----------------------------------------------------------
pd_items = M.make_or_load_split()["train"]
pd_items = [x for x, k in zip(pd_items, tf_decodable([p for p, _ in pd_items])) if k]
pd_paths = [p for p, _ in pd_items]
pd_masks = [onehot([l]) for _, l in pd_items]
pd_u = files_ds(pd_paths, pd_masks).repeat(PD_REPEAT)

# --- CCMT-TRAIN ---------------------------------------------------------------
cs = json.loads((M.OUT / "ccmt_split.json").read_text())
c_items = [x for x in cs["train"] if cs["ccmt_to_pv_index"][x["ccmt_class"]]]
c_items = [x for x, k in zip(c_items, tf_decodable([x["path"] for x in c_items])) if k]
c_paths = [x["path"] for x in c_items]
c_masks = [onehot(cs["ccmt_to_pv_index"][x["ccmt_class"]]) for x in c_items]
c_u = files_ds(c_paths, c_masks).repeat(CCMT_REPEAT)
# --- PlantSeg train + val (official splits; its test split stays unseen) ------
ps_items = M.plantseg_items("train") + M.plantseg_items("val")
ps_items = [x for x, k in zip(ps_items, tf_decodable([p for p, _ in ps_items])) if k]
ps_paths = [p for p, _ in ps_items]
ps_masks = [onehot([l]) for _, l in ps_items]
ps_u = files_ds(ps_paths, ps_masks).repeat(PS_REPEAT)
print(f"[e5] PV-train {n_pv} | PlantDoc-TRAIN {len(pd_paths)} x{PD_REPEAT} | "
      f"CCMT-TRAIN {len(c_paths)} x{CCMT_REPEAT} | PlantSeg-train+val "
      f"{len(ps_paths)} x{PS_REPEAT}", flush=True)

# --- per-label-set sample weights (inverse frequency, capped) -----------------
label_counts = Counter(pv_label_counts)
for _, l in pd_items:
    label_counts[(l,)] += PD_REPEAT
for _, l in ps_items:
    label_counts[(l,)] += PS_REPEAT
for x in c_items:
    label_counts[tuple(cs["ccmt_to_pv_index"][x["ccmt_class"]])] += CCMT_REPEAT
total = sum(label_counts.values())
weights = {k: min(5.0, total / (len(label_counts) * v)) for k, v in label_counts.items()}
print(f"[e5] label-set counts: { {str(k): v for k, v in label_counts.items()} }", flush=True)

# lookup: mask (as bit pattern) -> weight
_keys = tf.constant([sum(1 << i for i in k) for k in weights], tf.int64)
_vals = tf.constant(list(weights.values()), tf.float32)
table = tf.lookup.StaticHashTable(tf.lookup.KeyValueTensorInitializer(_keys, _vals), 1.0)
bitvals = tf.constant([1 << i for i in range(K)], tf.int64)


def add_weight(x, m):
    key = tf.reduce_sum(tf.cast(m, tf.int64) * bitvals)
    return x, m, table.lookup(key)


n_total = (n_pv + len(pd_paths) * PD_REPEAT + len(c_paths) * CCMT_REPEAT
           + len(ps_paths) * PS_REPEAT)
combined = (pv_u.concatenate(pd_u).concatenate(c_u).concatenate(ps_u)
            .map(add_weight))


def strong_augment(images, masks, w):
    b = tf.shape(images)[0]
    scale = tf.random.uniform([b], 0.80, 1.0)
    y1 = tf.random.uniform([b]) * (1.0 - scale)
    x1 = tf.random.uniform([b]) * (1.0 - scale)
    boxes = tf.stack([y1, x1, y1 + scale, x1 + scale], axis=1)
    images = tf.image.crop_and_resize(images, boxes, tf.range(b), crop_size=M.IMG_SIZE)
    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_hue(images, 0.08)
    images = tf.image.random_saturation(images, 0.7, 1.3)
    images = tf.image.random_brightness(images, 0.15 * 255.0)
    images = tf.image.random_contrast(images, 0.7, 1.3)
    return tf.clip_by_value(images, 0.0, 255.0), masks, w


STEPS = n_total // M.BATCH
train_ds = (combined.shuffle(8192, seed=M.SEED, reshuffle_each_iteration=True)
            .repeat().batch(M.BATCH)
            .map(strong_augment, num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE))


def set_nll(mask, probs):
    return -tf.math.log(tf.reduce_sum(probs * mask, axis=-1) + 1e-7)


def set_acc(mask, probs):
    return tf.gather(mask, tf.argmax(probs, -1), batch_dims=1)


model = tf.keras.models.load_model(PV_MODEL)
model.trainable = True
for layer in model.layers[:-UNFREEZE_LAST]:
    layer.trainable = False
for layer in model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=set_nll,
              metrics=[set_acc])

cb = [tf.keras.callbacks.ModelCheckpoint(OUT_MODEL, save_freq="epoch")]
print(f"[e5] steps/epoch={STEPS} — training {FT_EPOCHS} epochs", flush=True)
hist = model.fit(train_ds, epochs=FT_EPOCHS, steps_per_epoch=STEPS, callbacks=cb)
model.save(OUT_MODEL)

(M.OUT / "e5_history.json").write_text(json.dumps({
    "start_model": PV_MODEL.name, "epochs": FT_EPOCHS,
    "unfreeze_last": UNFREEZE_LAST, "lr": LR, "batch": M.BATCH,
    "pd_repeat": PD_REPEAT, "ccmt_repeat": CCMT_REPEAT,
    "n_pv_train": n_pv, "n_plantdoc_train": len(pd_paths),
    "n_ccmt_train": len(c_paths), "ps_repeat": PS_REPEAT,
    "n_plantseg_train_val": len(ps_paths),
    "loss": "set-valued NLL: -log(sum p over allowed PV classes)",
    "sample_weights": {str(k): v for k, v in weights.items()},
    "augmentation": "random resized crop (0.8-1.0), h-flip, hue 0.08, "
                    "saturation 0.7-1.3, brightness 0.15, contrast 0.7-1.3",
    "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
}, indent=2))
print(f"[e5] saved {OUT_MODEL}\nSTATUS: E5 training complete.", flush=True)
