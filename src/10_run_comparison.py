"""
Milestone 3 — run the 4-experiment domain-generalization comparison.

  E1  PV-model      -> PlantVillage val split
  E2  PV-model      -> PlantDoc (ALL)
  E3  PV-model      -> PlantDoc-TEST     (held-out "field" set)
  E4  E4-model      -> PlantDoc-TEST     (same held-out set; PV+field+leafseg)

PV-model = outputs/tomato_mobilenetv2_finetuned.keras (PlantVillage-trained).
E4-model = outputs/tomato_mobilenetv2_e4.keras (continued on field data).

Writes: outputs/metrics_m3.json, outputs/comparison_m3.png,
        outputs/confusion_matrix_e3.png, outputs/confusion_matrix_e4.png,
        outputs/RESULTS_M3.md
Run:  ./venv/bin/python src/10_run_comparison.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, confusion_matrix,
                             f1_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

PV_MODEL = M.OUT / "tomato_mobilenetv2_finetuned.keras"
E4_MODEL = M.OUT / "tomato_mobilenetv2_e4.keras"


def load_img(path):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, M.IMG_SIZE)
    return img


def files_to_ds(items):
    paths = [p for p, _ in items]
    labels = [int(l) for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    return ds.map(lambda p, y: (load_img(p), y)).batch(M.BATCH)


def predict(model, ds):
    yt, yp = [], []
    for x, y in ds:
        p = model.predict(x, verbose=0)
        yp.extend(np.argmax(p, axis=1))
        yt.extend(y.numpy())
    return np.array(yt), np.array(yp)


def acc_f1(yt, yp):
    present = sorted(set(yt.tolist()))
    return (float((yt == yp).mean()),
            float(f1_score(yt, yp, labels=present, average="macro",
                           zero_division=0)),
            present)


def save_cm(yt, yp, present, title, fname):
    cm = confusion_matrix(yt, yp, labels=present)
    labels = [M.CLASS_NAMES[i].replace("Tomato___", "")[:14] for i in present]
    fig, ax = plt.subplots(figsize=(max(7, len(labels)), max(6, len(labels) * .85)))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title(title); plt.tight_layout()
    plt.savefig(M.OUT / fname, dpi=120); plt.close(fig)
    print(f"[cmp] saved {M.OUT / fname}", flush=True)


def main():
    split = M.make_or_load_split()
    pv_model = tf.keras.models.load_model(PV_MODEL)
    print("[cmp] loaded PV-trained model", flush=True)

    R = {}

    # E1 — PV val split
    pv_val = tf.keras.utils.image_dataset_from_directory(
        M.PV_DIR, validation_split=0.2, subset="validation", seed=M.SEED,
        image_size=M.IMG_SIZE, batch_size=M.BATCH, label_mode="int")
    yt, yp = predict(pv_model, pv_val)
    a, f, _ = acc_f1(yt, yp)
    R["E1"] = {"train": "PlantVillage", "test": "PlantVillage (val)",
               "model": "PV-trained", "n": int(len(yt)),
               "accuracy": a, "macro_f1": f}
    print(f"[cmp] E1 acc={a:.4f}", flush=True)

    # E2 — all PlantDoc
    all_pd = split["train"] + split["test"]
    yt, yp = predict(pv_model, files_to_ds(all_pd))
    a, f, _ = acc_f1(yt, yp)
    R["E2"] = {"train": "PlantVillage", "test": "PlantDoc (all)",
               "model": "PV-trained", "n": int(len(yt)),
               "accuracy": a, "macro_f1": f}
    print(f"[cmp] E2 acc={a:.4f}", flush=True)

    # E3 — PlantDoc-TEST (field proxy), PV model
    yt3, yp3 = predict(pv_model, files_to_ds(split["test"]))
    a3, f3, present3 = acc_f1(yt3, yp3)
    R["E3"] = {"train": "PlantVillage", "test": "PlantDoc-TEST (field proxy)",
               "model": "PV-trained", "n": int(len(yt3)),
               "accuracy": a3, "macro_f1": f3}
    save_cm(yt3, yp3, present3, f"E3: PV-model -> field-test (acc={a3:.3f})",
            "confusion_matrix_e3.png")
    print(f"[cmp] E3 acc={a3:.4f}", flush=True)

    # E4 — PlantDoc-TEST, E4 model
    if E4_MODEL.exists():
        e4_model = tf.keras.models.load_model(E4_MODEL)
        yt4, yp4 = predict(e4_model, files_to_ds(split["test"]))
        a4, f4, present4 = acc_f1(yt4, yp4)
        R["E4"] = {"train": "PV + PlantDoc-TRAIN + leaf-seg",
                   "test": "PlantDoc-TEST (field proxy)",
                   "model": "E4 (continued on field)", "n": int(len(yt4)),
                   "accuracy": a4, "macro_f1": f4}
        save_cm(yt4, yp4, present4, f"E4: +field -> field-test (acc={a4:.3f})",
                "confusion_matrix_e4.png")
        print(f"[cmp] E4 acc={a4:.4f}", flush=True)
    else:
        R["E4"] = {"train": "PV + PlantDoc-TRAIN + leaf-seg",
                   "test": "PlantDoc-TEST (field proxy)",
                   "model": "E4 (NOT TRAINED YET)", "n": int(len(split['test'])),
                   "accuracy": None, "macro_f1": None}
        print("[cmp] E4 model missing — run 09 first.", flush=True)

    (M.OUT / "metrics_m3.json").write_text(json.dumps({
        "note": "PlantDoc used as the field-domain stand-in; PlantDoc-TEST is "
                "disjoint from PlantDoc-TRAIN (see plantdoc_split.json).",
        "experiments": R,
        "e3_to_e4_delta": (R["E4"]["accuracy"] - R["E3"]["accuracy"])
        if R["E4"]["accuracy"] is not None else None,
    }, indent=2))

    # --- comparison bar chart ---
    order = ["E1", "E2", "E3", "E4"]
    accs = [R[e]["accuracy"] for e in order]
    labels = [f"{e}\n{R[e]['test'].split('(')[0].strip()}" for e in order]
    colors = ["#2e7d32", "#c62828", "#c62828", "#1565c0"]
    fig, ax = plt.subplots(figsize=(9, 5))
    xs = range(len(order))
    bars = ax.bar(xs, [(a or 0) for a in accs], color=colors)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, (a or 0) + .01,
                "n/a" if a is None else f"{a*100:.1f}%", ha="center", fontsize=11)
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("accuracy")
    ax.set_title("Tomato classifier — domain-generalization comparison")
    plt.tight_layout(); plt.savefig(M.OUT / "comparison_m3.png", dpi=120)
    print(f"[cmp] saved {M.OUT / 'comparison_m3.png'}", flush=True)

    write_report(R)
    print("STATUS: comparison complete.", flush=True)


def write_report(R):
    def pct(x):
        return "n/a" if x is None else f"{x*100:.1f}%"
    e3, e4 = R["E3"]["accuracy"], R["E4"]["accuracy"]
    delta = None if e4 is None else (e4 - e3) * 100
    md = f"""# Milestone 3 — Domain-Generalization Comparison (Tomato)

Requested by Ma'am (post-M2): compare the classifier across domains, and
fine-tune the PlantVillage-trained model by continuing training on field data.

## Important honesty note — what "field images" means here
No separately-collected field/smartphone photos exist yet, so **PlantDoc**
(real-world, web-scraped tomato leaves) is used as the **field-domain stand-in**.
PlantDoc is split once, deterministically and stratified, into disjoint halves
(`outputs/plantdoc_split.json`): **PlantDoc-TRAIN** ({R['E4']['n']} test imgs held out)
feeds E4 training only; **PlantDoc-TEST** is the untouched held-out test set for
E3 and E4. Because the two halves never overlap, E4's gain over E3 is a genuine
measure of adding field data — not leakage. When real field photos are collected,
drop them in `data/field_tomato/<class>/` and re-run; the pipeline is unchanged.

## Results

| Exp | Train on | Test on | Model | Acc | Macro-F1 |
|-----|----------|---------|-------|-----|----------|
| E1 | PlantVillage | PlantVillage (val) | PV-trained | {pct(R['E1']['accuracy'])} | {pct(R['E1']['macro_f1'])} |
| E2 | PlantVillage | PlantDoc (all) | PV-trained | {pct(R['E2']['accuracy'])} | {pct(R['E2']['macro_f1'])} |
| E3 | PlantVillage | PlantDoc-TEST (field) | PV-trained | {pct(R['E3']['accuracy'])} | {pct(R['E3']['macro_f1'])} |
| E4 | PV + field + leaf-seg | PlantDoc-TEST (field) | continued | {pct(R['E4']['accuracy'])} | {pct(R['E4']['macro_f1'])} |

**E3 -> E4 on the same held-out field test set: {pct(e3)} -> {pct(e4)}"""
    if delta is not None:
        md += f" ({delta:+.1f} pts).**\n"
    else:
        md += ".**\n"
    md += f"""
![comparison](comparison_m3.png)

## Reading the table
- **E1 (in-domain)** is the easy case: train and test are both clean studio
  PlantVillage images -> high accuracy.
- **E2 / E3 (cross-domain, PV-trained)** expose the domain gap: a model that
  only ever saw studio images collapses on real-world leaves. E3 is E2 measured
  on just the held-out test half, so it is directly comparable to E4.
- **E4 (field-adapted)** continues training the PV model on field data
  (PlantDoc-TRAIN) + background-removed leaf-segmentation images. Tested on the
  *same* unseen field images as E3, it shows how much adding real data recovers.

## How to reproduce
```
./venv/bin/python src/07_make_splits.py          # (implicit via m3_common)
./venv/bin/python src/08_make_leafseg_images.py   # leaf-segmentation images
./venv/bin/python src/09_experiment_e4_finetune.py # E4 training
./venv/bin/python src/10_run_comparison.py         # this table + figures
```

## Limitations / next step (for the after-exams meeting)
- PlantDoc is a proxy for field images; true smartphone field photos remain the
  planned next data-collection step and will slot in without code changes.
- PlantDoc lacks Target_Spot and has only ~2 Spider-mite images, so those
  classes are under-represented in the field test.
"""
    (M.OUT / "RESULTS_M3.md").write_text(md)
    print(f"[cmp] wrote {M.OUT / 'RESULTS_M3.md'}", flush=True)


if __name__ == "__main__":
    main()
