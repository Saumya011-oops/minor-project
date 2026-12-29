"""
Field-accuracy programme — pick the best checkpoint on field-VAL, then score it
(and reference models) ONCE on FIELD-TEST and PV-val, with and without TTA.

Usage:
  ./venv/bin/python src/17_select_and_eval.py s1            # select + evaluate run s1
  ./venv/bin/python src/17_select_and_eval.py --refs        # Baseline / E4 / E5 only

Selection metric: field-VAL field_acc_mean (mean of PlantDoc/CCMT/PlantSeg
accuracies), TTA or not — whichever variant is better on VAL is the one used
on TEST. FIELD-TEST is never used to choose anything.

Outputs:
  outputs/field_results.json        (all runs, merged)
  outputs/field_leaderboard.md      (regenerated table)
  outputs/tomato_mobilenetv2_<run>.keras  (copy of the selected checkpoint)
  outputs/cm_field_<run>_<domain>.png
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M
import field_common as F

RESULTS = M.OUT / "field_results.json"
REFS = {"Baseline": M.OUT / "tomato_mobilenetv2_finetuned.keras",
        "E4": M.OUT / "tomato_mobilenetv2_e4.keras",
        "E5": M.OUT / "tomato_mobilenetv2_e5.keras"}


def evaluate(model, items, tta):
    probs = F.predict_probs(model, [it["path"] for it in items], tta=tta)
    return np.argmax(probs, 1)


def save_cms(run, scores):
    for d in F.DOMAINS:
        s = scores[d]
        n_cls = len(s["_labels"])
        cols = s["_labels"] + ([n_cls] if d == "CCMT" else
                               [i for i in range(M.NUM_CLASSES) if i not in s["_labels"]])
        col_names = s["_names"] + (["other"] if d == "CCMT" else
                                   [F.SHORT[i] for i in cols[n_cls:]])
        cm = confusion_matrix(s["_yt"], s["_yp"], labels=cols)[:n_cls]
        fig, ax = plt.subplots(figsize=(max(6, .8 * len(cols) + 2), max(4.5, .7 * n_cls + 2)))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(col_names, rotation=40, ha="right")
        ax.set_yticks(range(n_cls)); ax.set_yticklabels(s["_names"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{run} on {d}-TEST (acc={s['accuracy']:.3f})")
        plt.tight_layout(); plt.savefig(M.OUT / f"cm_field_{run}_{d}.png", dpi=110)
        plt.close(fig)


def full_eval(name, model, tta, val, test, pv):
    r = {"tta": tta}
    r["val"] = F.strip_private(F.score_field(val, evaluate(model, val, tta)))
    t = F.score_field(test, evaluate(model, test, tta))
    r["test"] = F.strip_private(t)
    r["pv_val_acc"] = float(np.mean(
        evaluate(model, pv, tta) == np.array([it["allowed"][0] for it in pv])))
    return r, t


write_leaderboard = F.write_leaderboard


def main():
    args = sys.argv[1:]
    _, val = F.load_field_split()
    test = F.field_test()
    pv = F.pv_val_items()
    R = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}

    if "--refs" in args:
        for name, path in REFS.items():
            if not path.exists():
                continue
            model = tf.keras.models.load_model(path, compile=False)
            for tta in (False, True):
                key = name + (" +TTA" if tta else "")
                R[key], _ = full_eval(key, model, tta, val, test, pv)
                print(f"[sel] {key}: VAL {R[key]['val']['FIELD']['field_acc_mean']:.4f} "
                      f"TEST {R[key]['test']['FIELD']['field_acc_mean']:.4f}", flush=True)
            del model; tf.keras.backend.clear_session()
    else:
        run = args[0]
        ckpts = sorted((M.OUT / f"ckpt_{run}").glob("epoch_*.keras"))
        sel = []
        for c in ckpts:
            model = tf.keras.models.load_model(c, compile=False)
            for tta in (False, True):
                v = F.score_field(val, evaluate(model, val, tta))["FIELD"]
                sel.append({"ckpt": c.name, "tta": tta, **v})
                print(f"[sel] {run} {c.name} tta={tta} VAL acc_mean="
                      f"{v['field_acc_mean']:.4f} f1_mean={v['field_f1_mean']:.4f}",
                      flush=True)
            del model; tf.keras.backend.clear_session()
        best = max(sel, key=lambda s: s["field_acc_mean"])
        print(f"[sel] BEST {best}", flush=True)
        (M.OUT / f"{run}_selection.json").write_text(json.dumps(sel, indent=1))
        dst = M.OUT / f"tomato_mobilenetv2_{run}.keras"
        shutil.copy2(M.OUT / f"ckpt_{run}" / best["ckpt"], dst)
        model = tf.keras.models.load_model(dst, compile=False)
        key = f"{run} ({best['ckpt'].replace('.keras', '')})" + (" +TTA" if best["tta"] else "")
        R[key], t = full_eval(key, model, best["tta"], val, test, pv)
        save_cms(run, t)

    RESULTS.write_text(json.dumps(R, indent=1))
    write_leaderboard(R)


if __name__ == "__main__":
    main()
