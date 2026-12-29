"""
Field-accuracy Step 1 — better training recipe for MobileNetV2 (TensorFlow).

Changes vs E5 (src/12_finetune_ccmt.py):
  * DOMAIN-BALANCED sampling: every batch draws PV / PlantDoc / CCMT / PlantSeg
    with fixed probabilities (DOMAIN_W) instead of concatenating, so the small
    field sets are not drowned by 14.5k PlantVillage images.
  * Within each domain: inverse-class-frequency sample weights (capped).
  * FULL fine-tuning (all conv layers trainable; BatchNorm kept frozen/in
    inference mode — safer with mixed-domain batches of 32).
  * AdamW + warmup + cosine decay; label smoothing on the set-valued loss.
  * Stronger augmentation (random resized crop 0.45-1.0, h+v flips, 90° rots,
    colour jitter, blur) to mimic field framing/lighting.
  * Checkpoint EVERY epoch; the best epoch is chosen afterwards on field-VAL by
    src/17_select_and_eval.py (no in-loop validation: tf-metal deadlock).

Train data: PV train split + field-TRAIN (outputs/field_split.json).
Run:  ./venv/bin/python src/16_train_field_mnv2.py
Out:  outputs/ckpt_s1/epoch_XX.keras, outputs/s1_history.json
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
import field_common as F

AUTOTUNE = tf.data.AUTOTUNE
RUN = "s1"
EPOCHS = 12
STEPS_PER_EPOCH = 500
PEAK_LR = 6e-5
WARMUP = 300
WD = 0.05
SMOOTH = 0.1
DOMAIN_W = {"PV": 0.34, "PlantDoc": 0.22, "CCMT": 0.22, "PlantSeg": 0.22}
WEIGHT_CAP = 3.0
START_MODEL = M.OUT / "tomato_mobilenetv2_finetuned.keras"   # PV baseline
CKPT_DIR = M.OUT / f"ckpt_{RUN}"
CKPT_DIR.mkdir(exist_ok=True)
K = M.NUM_CLASSES

tf.random.set_seed(M.SEED)
np.random.seed(M.SEED)
if not tf.config.list_physical_devices("GPU"):
    raise SystemExit("no GPU")


def tf_ok(p):
    try:
        tf.image.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        return True
    except Exception:
        return False


def mask_of(allowed):
    m = np.zeros(K, np.float32); m[list(allowed)] = 1; return m


def weights_for(keys):
    c = Counter(keys)
    n, k = len(keys), len(c)
    return [min(WEIGHT_CAP, n / (k * c[key])) for key in keys]


def load_img(path):
    img = tf.image.decode_image(tf.io.read_file(path), channels=3,
                                expand_animations=False)
    img = tf.image.resize(img, M.IMG_SIZE)
    img.set_shape([*M.IMG_SIZE, 3])
    return tf.cast(img, tf.float32)


def stream(paths, masks, ws):
    ds = tf.data.Dataset.from_tensor_slices(
        (paths, np.stack(masks), np.array(ws, np.float32)))
    ds = ds.shuffle(len(paths), seed=M.SEED, reshuffle_each_iteration=True).repeat()
    return ds.map(lambda p, m, w: (load_img(p), m, w), num_parallel_calls=2)


# ---- PV stream -------------------------------------------------------------
pv = tf.keras.utils.image_dataset_from_directory(
    M.PV_DIR, validation_split=0.2, subset="training", seed=M.SEED,
    image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int")
pv_paths = list(pv.file_paths)
pv_lab = [M.CLASS_NAMES.index(Path(p).parent.name) for p in pv_paths]
streams = {"PV": stream(pv_paths, [mask_of([l]) for l in pv_lab],
                        weights_for(pv_lab))}

# ---- field streams ---------------------------------------------------------
train, _ = F.load_field_split()
counts = {"PV": len(pv_paths)}
dropped = []
for d in F.DOMAINS:
    items = [t for t in train if t["domain"] == d]
    good = [t for t in items if tf_ok(t["path"])]
    dropped += [t["path"] for t in items if t not in good]
    keys = [tuple(t["allowed"]) for t in good]
    streams[d] = stream([t["path"] for t in good],
                        [mask_of(t["allowed"]) for t in good], weights_for(keys))
    counts[d] = len(good)
print(f"[{RUN}] train counts {counts} | undecodable dropped {dropped}", flush=True)

mixed = tf.data.Dataset.sample_from_datasets(
    [streams[k] for k in DOMAIN_W], weights=list(DOMAIN_W.values()), seed=M.SEED)


def augment(x, m, w):
    b = tf.shape(x)[0]
    scale = tf.random.uniform([b], 0.45, 1.0)
    ar = tf.exp(tf.random.uniform([b], -0.25, 0.25))
    hh = tf.clip_by_value(scale * tf.sqrt(ar), 0.2, 1.0)
    ww = tf.clip_by_value(scale / tf.sqrt(ar), 0.2, 1.0)
    y1 = tf.random.uniform([b]) * (1 - hh); x1 = tf.random.uniform([b]) * (1 - ww)
    x = tf.image.crop_and_resize(x, tf.stack([y1, x1, y1 + hh, x1 + ww], 1),
                                 tf.range(b), M.IMG_SIZE)
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_flip_up_down(x)
    x = tf.image.rot90(x, tf.random.uniform([], 0, 4, tf.int32))
    x = tf.image.random_hue(x, 0.06)
    x = tf.image.random_saturation(x, 0.6, 1.4)
    x = tf.image.random_brightness(x, 0.25 * 255)
    x = tf.image.random_contrast(x, 0.6, 1.4)
    # mild blur on ~30% of batches (focus / motion in phone photos)
    k = tf.constant([[1, 2, 1], [2, 4, 2], [1, 2, 1]], tf.float32) / 16.0
    k = tf.tile(k[:, :, None, None], [1, 1, 3, 1])
    blurred = tf.nn.depthwise_conv2d(x, k, [1, 1, 1, 1], "SAME")
    x = tf.cond(tf.random.uniform([]) < 0.3, lambda: blurred, lambda: x)
    return tf.clip_by_value(x, 0, 255), m, w


train_ds = (mixed.batch(M.BATCH).map(augment, num_parallel_calls=2)
            .prefetch(2))


def loss_fn(mask, probs):
    probs = tf.clip_by_value(probs, 1e-7, 1.0)
    set_nll = -tf.math.log(tf.reduce_sum(probs * mask, -1))
    uniform = -tf.reduce_mean(tf.math.log(probs), -1)
    return (1 - SMOOTH) * set_nll + SMOOTH * uniform


def set_acc(mask, probs):
    return tf.gather(mask, tf.argmax(probs, -1), batch_dims=1)


import os
RESUME_EPOCH = int(os.environ.get("RESUME_EPOCH", "0"))
if RESUME_EPOCH:
    # full checkpoint incl. AdamW state + schedule step -> identical continuation
    model = tf.keras.models.load_model(
        CKPT_DIR / f"epoch_{RESUME_EPOCH:02d}.keras",
        custom_objects={"loss_fn": None, "set_acc": None}, compile=False)
    _resume_opt_from = CKPT_DIR / f"epoch_{RESUME_EPOCH:02d}.keras"
else:
    model = tf.keras.models.load_model(START_MODEL)
# NOTE: model.trainable=True does NOT reset per-layer flags saved as False, so
# set every layer explicitly. BatchNorm stays frozen (inference statistics).
model.trainable = True
for l in model.layers:
    l.trainable = not isinstance(l, layers.BatchNormalization)
n_bn = sum(l.count_params() for l in model.layers if isinstance(l, layers.BatchNormalization))
assert sum(np.prod(v.shape) for v in model.trainable_variables) == model.count_params() - n_bn

total = EPOCHS * STEPS_PER_EPOCH
sched = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=1e-7, decay_steps=total - WARMUP, alpha=0.02,
    warmup_target=PEAK_LR, warmup_steps=WARMUP)
model.compile(optimizer=tf.keras.optimizers.AdamW(sched, weight_decay=WD),
              loss=loss_fn, metrics=[set_acc])
if RESUME_EPOCH:
    # restore optimizer variables (moments + iteration counter) from the checkpoint
    _full = tf.keras.models.load_model(
        _resume_opt_from, custom_objects={"loss_fn": loss_fn, "set_acc": set_acc})
    model.optimizer.build(model.trainable_variables)
    for dst, src in zip(model.optimizer.variables, _full.optimizer.variables):
        dst.assign(src)
    del _full
    print(f"[{RUN}] resumed from epoch {RESUME_EPOCH}, optimizer step "
          f"{int(model.optimizer.iterations.numpy())}", flush=True)
print(f"[{RUN}] trainable params: "
      f"{sum(np.prod(v.shape) for v in model.trainable_variables):,}", flush=True)

cb = [tf.keras.callbacks.ModelCheckpoint(str(CKPT_DIR / "epoch_{epoch:02d}.keras"),
                                         save_freq="epoch")]
hist = model.fit(train_ds, epochs=EPOCHS, initial_epoch=RESUME_EPOCH,
                 steps_per_epoch=STEPS_PER_EPOCH, callbacks=cb)

_hist_file = M.OUT / f"{RUN}_history{'_resume' + str(RESUME_EPOCH) if RESUME_EPOCH else ''}.json"
_hist_file.write_text(json.dumps({
    "start_model": START_MODEL.name, "epochs": EPOCHS,
    "steps_per_epoch": STEPS_PER_EPOCH, "batch": M.BATCH, "peak_lr": PEAK_LR,
    "warmup": WARMUP, "weight_decay": WD, "label_smoothing": SMOOTH,
    "domain_weights": DOMAIN_W, "train_counts": counts,
    "undecodable_dropped": dropped,
    "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()},
}, indent=2))
print(f"STATUS: {RUN} training complete.", flush=True)
