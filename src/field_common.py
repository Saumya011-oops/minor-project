"""
Field-accuracy programme — shared data splits and evaluation.

GOAL: maximise accuracy on REAL FIELD images (not on any single dataset).

Splits (built once, cached in outputs/field_split.json):
  field-TRAIN : PlantDoc-TRAIN minus val, CCMT-TRAIN minus val, PlantSeg train
  field-VAL   : 15% of PlantDoc-TRAIN + 15% of CCMT-TRAIN (stratified) +
                PlantSeg official val.  Used ONLY for checkpoint/model selection.
  FIELD-TEST  : PlantDoc-TEST + CCMT-TEST + PlantSeg-TEST, each cleaned of
                near-duplicates of any field training/val image
                (m3_common.clean_test). Never used for any decision.
  PV-val      : PlantVillage 20% split (lab reference).

Every field item carries the SET of PlantVillage classes that count as correct
(one class for exact mappings; {Early, Late}_blight for CCMT "leaf blight").

Headline field numbers:
  field_acc_mean : mean of the 3 per-dataset accuracies (domain-balanced; CCMT
                   is 77% of FIELD-TEST images and would otherwise dominate)
  field_f1_mean  : mean of the 3 per-dataset macro-F1s
  field_acc_pooled: plain accuracy over all FIELD-TEST images
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

FIELD_SPLIT_JSON = M.OUT / "field_split.json"
VAL_FRAC = 0.15
DOMAINS = ["PlantDoc", "CCMT", "PlantSeg"]


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def _ccmt():
    return json.loads(M.CCMT_SPLIT_JSON.read_text())


def _carve(items, key_label, rng):
    by = defaultdict(list)
    for it in items:
        by[key_label(it)].append(it)
    tr, va = [], []
    for k in sorted(by, key=str):
        xs = sorted(by[k], key=lambda it: it["path"])
        rng.shuffle(xs)
        n = max(1, round(len(xs) * VAL_FRAC)) if len(xs) >= 4 else 0
        va += xs[:n]; tr += xs[n:]
    return tr, va


def build_field_split():
    rng = random.Random(M.SEED)
    pd = [{"path": p, "allowed": [l], "domain": "PlantDoc"}
          for p, l in M.make_or_load_split()["train"]]
    cs = _ccmt()
    cc = [{"path": x["path"], "allowed": cs["ccmt_to_pv_index"][x["ccmt_class"]],
           "domain": "CCMT", "ccmt_class": x["ccmt_class"]}
          for x in cs["train"] if cs["ccmt_to_pv_index"][x["ccmt_class"]]]
    ps_tr = [{"path": p, "allowed": [l], "domain": "PlantSeg"}
             for p, l in M.plantseg_items("train")]
    ps_va = [{"path": p, "allowed": [l], "domain": "PlantSeg"}
             for p, l in M.plantseg_items("val")]

    pd_tr, pd_va = _carve(pd, lambda it: tuple(it["allowed"]), rng)
    cc_tr, cc_va = _carve(cc, lambda it: tuple(it["allowed"]), rng)
    train = pd_tr + cc_tr + ps_tr
    val = pd_va + cc_va + ps_va
    # a val image that near-duplicates a train image goes back to train
    leak = M.near_dup_mask([v["path"] for v in val], [t["path"] for t in train])
    moved = [v for v, l in zip(val, leak) if l]
    val = [v for v, l in zip(val, leak) if not l]
    train += moved
    FIELD_SPLIT_JSON.write_text(json.dumps({
        "seed": M.SEED, "val_frac": VAL_FRAC,
        "moved_val_to_train_near_dups": len(moved),
        "n_train": {d: sum(t["domain"] == d for t in train) for d in DOMAINS},
        "n_val": {d: sum(v["domain"] == d for v in val) for d in DOMAINS},
        "train": train, "val": val}, indent=1))
    return train, val


def load_field_split():
    if not FIELD_SPLIT_JSON.exists():
        return build_field_split()
    d = json.loads(FIELD_SPLIT_JSON.read_text())
    return d["train"], d["val"]


def field_test():
    """Cleaned FIELD-TEST items (same images as src/13_evaluate_all.py)."""
    pd, _ = M.clean_test(M.make_or_load_split()["test"])
    cs = _ccmt()
    cc = [x for x in cs["test"] if cs["ccmt_to_pv_index"][x["ccmt_class"]]]
    cc, _ = M.clean_test(cc, path_of=lambda x: x["path"])
    ps, _ = M.clean_test(M.plantseg_items("test"))
    return ([{"path": p, "allowed": [l], "domain": "PlantDoc"} for p, l in pd]
            + [{"path": x["path"], "allowed": cs["ccmt_to_pv_index"][x["ccmt_class"]],
                "domain": "CCMT", "ccmt_class": x["ccmt_class"]} for x in cc]
            + [{"path": p, "allowed": [l], "domain": "PlantSeg"} for p, l in ps])


def pv_val_items():
    import tensorflow as tf
    ds = tf.keras.utils.image_dataset_from_directory(
        M.PV_DIR, validation_split=0.2, subset="validation", seed=M.SEED,
        image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int")
    return [{"path": p, "allowed": [M.CLASS_NAMES.index(Path(p).parent.name)],
             "domain": "PV"} for p in ds.file_paths]


# --------------------------------------------------------------------------- #
# Prediction (TensorFlow / Keras models with preprocessing baked in, 0-255 input)
# --------------------------------------------------------------------------- #
def predict_probs(model, paths, tta=False, batch=32):
    import tensorflow as tf

    def load(p):
        img = tf.image.decode_image(tf.io.read_file(p), channels=3,
                                    expand_animations=False)
        return tf.cast(img, tf.float32)

    def views(img):
        full = tf.image.resize(img, M.IMG_SIZE)
        if not tta:
            return full[None]
        h, w = tf.shape(img)[0], tf.shape(img)[1]
        ch = tf.cast(tf.cast(h, tf.float32) * 0.85, tf.int32)
        cw = tf.cast(tf.cast(w, tf.float32) * 0.85, tf.int32)
        crop = tf.image.resize(tf.image.crop_to_bounding_box(
            img, (h - ch) // 2, (w - cw) // 2, ch, cw), M.IMG_SIZE)
        return tf.stack([full, tf.image.flip_left_right(full),
                         crop, tf.image.flip_left_right(crop)])

    nv = 4 if tta else 1
    ds = (tf.data.Dataset.from_tensor_slices(list(paths))
          .map(lambda p: views(load(p)), num_parallel_calls=tf.data.AUTOTUNE)
          .unbatch().batch(batch * nv).prefetch(2))
    probs = model.predict(ds, verbose=0)
    return probs.reshape(-1, nv, probs.shape[-1]).mean(1)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
SHORT = [c.replace("Tomato___", "").replace("Spider_mites Two-spotted_spider_mite",
                                             "Spider_mites") for c in M.CLASS_NAMES]


def _macro(yt, yp, labels):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=labels,
                                                 average="macro", zero_division=0)
    return float(p), float(r), float(f)


def score_domain(items, pred):
    """Score one domain. CCMT is scored in its own label space."""
    pred = np.asarray(pred)
    if items and items[0]["domain"] == "CCMT":
        cls = sorted({it["ccmt_class"] for it in items})
        cs = _ccmt()
        pv2c = np.full(M.NUM_CLASSES, len(cls))
        for i, c in enumerate(cls):
            for pv in cs["ccmt_to_pv_index"][c]:
                pv2c[pv] = i
        yt = np.array([cls.index(it["ccmt_class"]) for it in items])
        yp = pv2c[pred]
        labels, names = list(range(len(cls))), cls
    else:
        yt = np.array([it["allowed"][0] for it in items])
        yp = pred
        labels = sorted(set(yt.tolist()))
        names = [SHORT[i] for i in labels]
    p, r, f = _macro(yt, yp, labels)
    return {"n": len(items), "accuracy": float((yt == yp).mean()),
            "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "_yt": yt, "_yp": yp, "_labels": labels, "_names": names}


def score_field(items, pred):
    """Per-domain + combined field scores (set-valued correctness)."""
    pred = np.asarray(pred)
    out = {}
    for d in DOMAINS:
        idx = [i for i, it in enumerate(items) if it["domain"] == d]
        if idx:
            out[d] = score_domain([items[i] for i in idx], pred[idx])
    correct = np.array([pred[i] in it["allowed"] for i, it in enumerate(items)])
    ds = [d for d in DOMAINS if d in out]
    out["FIELD"] = {
        "n": len(items),
        "field_acc_mean": float(np.mean([out[d]["accuracy"] for d in ds])),
        "field_f1_mean": float(np.mean([out[d]["macro_f1"] for d in ds])),
        "field_acc_pooled": float(correct.mean()),
    }
    return out


def strip_private(d):
    if isinstance(d, dict):
        return {k: strip_private(v) for k, v in d.items() if not k.startswith("_")}
    return d


RESULTS_JSON = M.OUT / "field_results.json"


def write_leaderboard(R):
    lines = ["# Field-accuracy leaderboard (tomato)\n",
             "Selection on field-VAL only; FIELD-TEST scored once per model.",
             "Field acc = mean of PlantDoc / CCMT / PlantSeg test accuracies "
             "(domain-balanced). Pooled = accuracy over all 1,682 field test images.\n",
             "| Model | TTA | PV-val (lab) | FIELD acc (mean) | FIELD macro-F1 (mean) "
             "| FIELD pooled | PlantDoc | CCMT | PlantSeg | lab−field gap |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    rows = sorted(R.items(), key=lambda kv: kv[1]["test"]["FIELD"]["field_acc_mean"])
    for name, r in rows:
        T = r["test"]
        lines.append(
            f"| {name} | {'yes' if r['tta'] else 'no'} | {r['pv_val_acc']*100:.1f}% "
            f"| **{T['FIELD']['field_acc_mean']*100:.1f}%** "
            f"| {T['FIELD']['field_f1_mean']*100:.1f}% "
            f"| {T['FIELD']['field_acc_pooled']*100:.1f}% "
            f"| {T['PlantDoc']['accuracy']*100:.1f}% | {T['CCMT']['accuracy']*100:.1f}% "
            f"| {T['PlantSeg']['accuracy']*100:.1f}% "
            f"| {(r['pv_val_acc'] - T['FIELD']['field_acc_mean'])*100:.1f} pts |")
    (M.OUT / "field_leaderboard.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def merge_result(key, result):
    R = json.loads(RESULTS_JSON.read_text()) if RESULTS_JSON.exists() else {}
    R[key] = result
    RESULTS_JSON.write_text(json.dumps(R, indent=1))
    write_leaderboard(R)
