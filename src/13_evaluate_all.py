"""
Faculty Task 2 — baseline vs fine-tuned comparison with full metrics.

Models (all MobileNetV2, 10-class PlantVillage head):
  Baseline  outputs/tomato_mobilenetv2_finetuned.keras  (PlantVillage only, 93.5%)
  E4        outputs/tomato_mobilenetv2_e4.keras         (+ PlantDoc-TRAIN + leaf-seg)
  E5        outputs/tomato_mobilenetv2_e5.keras         (+ PlantDoc/CCMT/PlantSeg train)

Independent test sets (never used in training/fine-tuning):
  PV-val        PlantVillage 20% validation split (seed 42)        — 10 classes
  PlantDoc-TEST outputs/plantdoc_split.json "test"                 — PV label space
  CCMT-TEST     outputs/ccmt_split.json "test", verticillium excl. — CCMT label space
  PlantSeg-TEST PlantSeg official test split, tomato                — PV label space
All field test sets are cleaned: any test image that is a near-duplicate
(dHash) of a field training image used by ANY model is removed, so every model
is scored on identical, leak-free images.

CCMT is scored in ITS OWN label space: a PV prediction is mapped back
(Early/Late_blight -> leaf blight, Yellow_Leaf_Curl -> leaf curl, Septoria ->
septoria leaf spot, healthy -> healthy, anything else -> "other").

Metrics per (model, test set): accuracy, macro precision, macro recall, macro F1
(macro over classes present in that test set), per-class report, confusion matrix.

Outputs: outputs/metrics_task2.json, outputs/cm_task2_<model>_<test>.png,
         outputs/comparison_task2.png
Run:  ./venv/bin/python src/13_evaluate_all.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

MODELS = {
    "Baseline": M.OUT / "tomato_mobilenetv2_finetuned.keras",
    "E4": M.OUT / "tomato_mobilenetv2_e4.keras",
    "E5": M.OUT / "tomato_mobilenetv2_e5.keras",
}
SHORT = [c.replace("Tomato___", "").replace("Spider_mites Two-spotted_spider_mite",
                                             "Spider_mites")
         for c in M.CLASS_NAMES]


def load_img(path):
    img = tf.image.decode_image(tf.io.read_file(path), channels=3,
                                expand_animations=False)
    return tf.image.resize(img, M.IMG_SIZE)


def predict_paths(model, paths):
    ds = (tf.data.Dataset.from_tensor_slices(paths).map(load_img)
          .batch(M.BATCH).prefetch(2))
    return np.argmax(model.predict(ds, verbose=0), axis=1)


def score(yt, yp, labels, names):
    p, r, f, _ = precision_recall_fscore_support(
        yt, yp, labels=labels, average="macro", zero_division=0)
    rep = classification_report(yt, yp, labels=labels, target_names=names,
                                zero_division=0, output_dict=True)
    return {"n": int(len(yt)), "accuracy": float(np.mean(yt == yp)),
            "macro_precision": float(p), "macro_recall": float(r),
            "macro_f1": float(f),
            "per_class": {k: v for k, v in rep.items() if k in names}}


def save_cm(yt, yp, row_labels, col_labels, row_names, col_names, title, fname):
    cm = confusion_matrix(yt, yp, labels=col_labels)
    # keep only rows of true classes present in this test set
    keep = [col_labels.index(l) for l in row_labels]
    cm = cm[keep]
    fig, ax = plt.subplots(figsize=(max(6, .8 * len(col_names) + 2),
                                    max(4.5, .7 * len(row_names) + 2)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(col_names))); ax.set_xticklabels(col_names, rotation=40, ha="right")
    ax.set_yticks(range(len(row_names))); ax.set_yticklabels(row_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(M.OUT / fname, dpi=120); plt.close(fig)


def main():
    # ---- test sets ---------------------------------------------------------
    pv_val = tf.keras.utils.image_dataset_from_directory(
        M.PV_DIR, validation_split=0.2, subset="validation", seed=M.SEED,
        image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int")
    pv_paths = list(pv_val.file_paths)
    pv_y = np.array([M.CLASS_NAMES.index(Path(p).parent.name) for p in pv_paths])

    removed = {}
    pd_test, removed["PlantDoc-TEST"] = M.clean_test(M.make_or_load_split()["test"])
    pd_paths = [p for p, _ in pd_test]
    pd_y = np.array([l for _, l in pd_test])

    cs = json.loads((M.OUT / "ccmt_split.json").read_text())
    c_classes = [c for c, v in cs["ccmt_to_pv"].items() if v]
    c_items = [x for x in cs["test"] if x["ccmt_class"] in c_classes]
    c_items, removed["CCMT-TEST"] = M.clean_test(c_items, path_of=lambda x: x["path"])
    c_paths = [x["path"] for x in c_items]
    c_y = np.array([c_classes.index(x["ccmt_class"]) for x in c_items])
    pv2c = np.full(M.NUM_CLASSES, len(c_classes))      # default -> "other"
    for ci, c in enumerate(c_classes):
        for pv in cs["ccmt_to_pv_index"][c]:
            pv2c[pv] = ci
    c_names = c_classes + ["other"]

    ps_test, removed["PlantSeg-TEST"] = M.clean_test(M.plantseg_items("test"))

    tests = {
        "PV-val": (pv_paths, pv_y),
        "PlantDoc-TEST": (pd_paths, pd_y),
        "CCMT-TEST": (c_paths, c_y),
        "PlantSeg-TEST": ([p for p, _ in ps_test], np.array([l for _, l in ps_test])),
    }
    print({k: len(v[0]) for k, v in tests.items()}, "removed as near-dups of "
          "field training images:", removed, flush=True)

    R = {}
    for mname, mpath in MODELS.items():
        if not mpath.exists():
            print(f"[eval] {mname} missing ({mpath.name}) — skipped", flush=True)
            continue
        model = tf.keras.models.load_model(mpath, compile=False)
        R[mname] = {}
        for tname, (paths, yt) in tests.items():
            yp = predict_paths(model, paths)
            if tname == "CCMT-TEST":
                yp = pv2c[yp]
                labels = list(range(len(c_classes)))
                R[mname][tname] = score(yt, yp, labels, c_classes)
                save_cm(yt, yp, labels, labels + [len(c_classes)],
                        c_classes, c_names,
                        f"{mname} on {tname} (acc={R[mname][tname]['accuracy']:.3f})",
                        f"cm_task2_{mname}_{tname}.png")
            else:
                labels = sorted(set(yt.tolist()))
                R[mname][tname] = score(yt, yp, labels, [SHORT[i] for i in labels])
                save_cm(yt, yp, labels, list(range(M.NUM_CLASSES)),
                        [SHORT[i] for i in labels], SHORT,
                        f"{mname} on {tname} (acc={R[mname][tname]['accuracy']:.3f})",
                        f"cm_task2_{mname}_{tname}.png")
            s = R[mname][tname]
            print(f"[eval] {mname:8s} {tname:14s} n={s['n']:5d} acc={s['accuracy']:.4f} "
                  f"P={s['macro_precision']:.4f} R={s['macro_recall']:.4f} "
                  f"F1={s['macro_f1']:.4f}", flush=True)
        del model
        tf.keras.backend.clear_session()

    (M.OUT / "metrics_task2.json").write_text(json.dumps({
        "models": {k: v.name for k, v in MODELS.items()},
        "test_sets": {k: len(v[0]) for k, v in tests.items()},
        "test_images_removed_as_near_duplicates_of_training": removed,
        "leak_rule": f"dHash Hamming <= {M.NEAR_DUP_BITS} bits vs any field training "
                     "image (PlantDoc-TRAIN, CCMT-TRAIN, PlantSeg train+val)",
        "ccmt_scoring": "CCMT label space; PV predictions mapped back, "
                        "unmapped PV classes -> 'other' (always wrong)",
        "results": R}, indent=2))

    # ---- comparison chart: macro-F1 and accuracy per test set --------------
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    tnames = list(tests)
    colors = {"Baseline": "#9e9e9e", "E4": "#1565c0", "E5": "#2e7d32"}
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        w = 0.8 / max(1, len(R))
        for k, m in enumerate(R):
            vals = [R[m][t][metric] for t in tnames]
            xs = np.arange(len(tnames)) + (k - (len(R) - 1) / 2) * w
            bars = ax.bar(xs, vals, w, label=m, color=colors.get(m))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + .01, f"{v*100:.1f}",
                        ha="center", fontsize=8)
        ax.set_xticks(range(len(tnames))); ax.set_xticklabels(tnames)
        ax.set_ylim(0, 1.05); ax.set_title(metric.replace("_", " "))
    axes[0].set_ylabel("score"); axes[0].legend()
    fig.suptitle("Tomato classifier — baseline vs fine-tuned on independent test sets")
    plt.tight_layout(); plt.savefig(M.OUT / "comparison_task2.png", dpi=120)
    print("STATUS: evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
