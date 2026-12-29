"""
Task 3 — comparison table + figures for the PlantSeg tomato lesion segmentation.

Reads outputs/task3_results.json (written by src/22 and src/23) and the saved
prediction previews in outputs/task3_preds/<model>/.

Out: outputs/task3_comparison.md, outputs/task3_comparison.png (bar chart),
     outputs/task3_examples.png (image | ground truth | each model)
Run: ./venv/bin/python src/24_task3_report.py
"""
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_common as SC

ORDER = ["Unsupervised colour pipeline (M2 pseudo-mask generator)",
         "Pseudo-label U-Net (M2, PlantVillage pseudo-masks)",
         "Basic U-Net (scratch)", "U-Net ResNet34 (ImageNet)",
         "U-Net ResNet34 + healthy negatives"]
SHORT = {ORDER[0]: "Unsupervised", ORDER[1]: "Pseudo U-Net", ORDER[2]: "Basic U-Net",
         ORDER[3]: "ResNet34 U-Net", ORDER[4]: "ResNet34 + healthy"}
PRED = {ORDER[0]: "unsupervised", ORDER[1]: "pseudo_unet", ORDER[2]: "basic",
        ORDER[3]: "resnet34", ORDER[4]: "resnet34_hneg"}


def main():
    R = json.loads(SC.RESULTS.read_text())
    names = [n for n in ORDER if n in R]
    L = ["# Task 3 — Lesion segmentation on PlantSeg tomato (human masks)\n",
         f"TEST = {R[names[0]]['test']['n']} held-out PlantSeg tomato images, scored at "
         "original mask resolution (<=1024 px). Threshold per model chosen on VAL (73 images). "
         "Micro = pixels pooled over the test set; per-image = mean over photos.\n",
         "| Model | Trained on | Params | Thr | IoU | Dice | Precision | Recall "
         "| IoU (per-img) | Dice (per-img) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = R[n]; t = r["test"]; m = t["micro"]; pi = t["mean_per_image"]
        thr = "—" if r["model"] == "unsupervised" else f"{t['threshold']:.2f}"
        L.append(f"| {n} | {r['train_data']} | {r['params_M']:.1f}M | {thr} "
                 f"| {m['iou']*100:.1f}% | **{m['dice']*100:.1f}%** | {m['precision']*100:.1f}% "
                 f"| {m['recall']*100:.1f}% | {pi['iou']*100:.1f}% | {pi['dice']*100:.1f}% |")
    L += ["", "At the fixed threshold 0.5 (micro Dice): " + ", ".join(
        f"{SHORT[n]} {R[n]['test_thr0.5']['micro']['dice']*100:.1f}%" for n in names) + "."]
    (SC.OUT / "task3_comparison.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # bar chart
    mets = ["iou", "dice", "precision", "recall"]
    x = np.arange(len(mets)); w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cols = ["#9aa5b1", "#c99a3b", "#4f86c6", "#2a9d6f", "#7b4fc6"]
    for i, n in enumerate(names):
        v = [R[n]["test"]["micro"][k] * 100 for k in mets]
        b = ax.bar(x + (i - (len(names) - 1) / 2) * w, v, w, label=SHORT[n], color=cols[i % 5])
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
    ax.set_xticks(x); ax.set_xticklabels(["IoU", "Dice", "Precision", "Recall"])
    ax.set_ylabel("% (micro, PlantSeg tomato TEST)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(SC.OUT / "task3_comparison.png", dpi=130); plt.close(fig)

    # examples: image | GT | each model (binarised at its threshold)
    test = SC.pairs("test")
    rng = random.Random(0)
    ex = rng.sample(test, 6)
    cols_n = 2 + len(names)
    fig, axs = plt.subplots(len(ex), cols_n, figsize=(2.2 * cols_n, 2.1 * len(ex)))
    for r_, (ip, mp) in enumerate(ex):
        im = Image.open(ip).convert("RGB"); im.thumbnail((512, 512))
        gt = Image.open(mp).convert("L").resize(im.size, Image.NEAREST)
        panels = [(np.asarray(im), "image"), (np.asarray(gt) > 127, "ground truth")]
        for n in names:
            f = SC.PRED_DIR / PRED[n] / Path(ip).name
            thr = R[n]["test"]["threshold"]
            pm = (np.asarray(Image.open(f).resize(im.size)) / 255.0 >= thr) if f.exists() \
                else np.zeros(im.size[::-1], bool)
            panels.append((pm, SHORT[n]))
        for c, (arr, title) in enumerate(panels):
            ax = axs[r_, c]
            ax.imshow(arr, cmap=None if arr.ndim == 3 else "gray")
            ax.set_xticks([]); ax.set_yticks([])
            if r_ == 0:
                ax.set_title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(SC.OUT / "task3_examples.png", dpi=110); plt.close(fig)
    print("STATUS: task3 report written.", flush=True)


if __name__ == "__main__":
    main()
