"""Charts for the report, slides and poster, drawn from the result files in outputs/.

Run:  <python with matplotlib> figs.py  (writes final_submission/assets/figs/*.png)
Two colour sets: 'leaf' (report + slides) and 'poster' (poster template palette).
"""
import json, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
DST = ROOT / "final_submission/assets/figs"
DST.mkdir(parents=True, exist_ok=True)

PAL = {
    "leaf":   dict(main="#2F5D3A", accent="#C8442F", gold="#C9922B", soft="#9DB89A", grey="#9A9C94",
                   ink="#1D221E", grid="#E4DFD2", blue="#3B6E8F"),
    "poster": dict(main="#6A3FA0", accent="#E07B1F", gold="#E8B21E", soft="#B9A2D8", grey="#9A9AA6",
                   ink="#1E1A2A", grid="#E7E2F0", blue="#3F72C4"),
}


def style(c):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": c["ink"],
        "axes.labelcolor": c["ink"], "xtick.color": c["ink"], "ytick.color": c["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": c["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


fr = json.load(open(OUT / "field_results.json"))
t3 = json.load(open(OUT / "task3_results.json"))
t4 = json.load(open(OUT / "task4_summary.json"))


def field_progress(c, tag):
    rows = [("Baseline\nMobileNetV2\n(lab only)", "Baseline"), ("E4\n+PlantDoc", "E4"),
            ("E5\n+all field", "E5"), ("S1\nfull unfreeze\n+balanced", "s1 (epoch_12) +TTA"),
            ("DINOv2-S", "s4_dinov2_vits (epoch_13)"), ("ConvNeXt-T", "s4_convnext_tiny (epoch_12)"),
            ("Ensemble\n(final)", "ens_dino16+cnx16 (equal)")]
    field = [fr[k]["test"]["FIELD"]["field_acc_mean"] * 100 for _, k in rows]
    lab = [fr[k]["pv_val_acc"] * 100 for _, k in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    cols = [c["grey"]] * 3 + [c["soft"]] + [c["main"]] * 2 + [c["accent"]]
    b = ax.bar(x, field, 0.62, color=cols, zorder=3, label="Field test (mean of 3 datasets)")
    ax.plot(x, lab, "o-", color=c["gold"], lw=2, ms=6, zorder=4, label="Lab test (PlantVillage)")
    for xi, v in zip(x, field):
        ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=c["ink"])
    ax.set_xticks(x, [r for r, _ in rows], fontsize=9.2)
    ax.set_ylim(0, 112); ax.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, fontsize=9.5)
    ax.text(0.0, 104, "lab–field gap  65.5 → 21.1 points", ha="left", fontsize=10.5, color=c["accent"], fontweight="bold")
    fig.savefig(DST / f"field_progress_{tag}.png"); plt.close(fig)


def per_dataset(c, tag):
    ds = ["PlantDoc", "CCMT", "PlantSeg"]
    base = [fr["Baseline"]["test"][d]["accuracy"] * 100 for d in ds]
    fin = [fr["ens_dino16+cnx16 (equal)"]["test"][d]["accuracy"] * 100 for d in ds]
    n = [fr["Baseline"]["test"][d]["n"] for d in ds]
    x = np.arange(3); w = 0.36
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x - w / 2, base, w, color=c["grey"], label="Baseline (lab-trained)", zorder=3)
    ax.bar(x + w / 2, fin, w, color=c["main"], label="Final ensemble", zorder=3)
    for xi, a, b_ in zip(x, base, fin):
        ax.text(xi - w / 2, a + 1.2, f"{a:.1f}", ha="center", fontsize=10)
        ax.text(xi + w / 2, b_ + 1.2, f"{b_:.1f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x, [f"{d}\n(n = {k:,})" for d, k in zip(ds, n)])
    ax.set_ylim(0, 100); ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.savefig(DST / f"per_dataset_{tag}.png"); plt.close(fig)


def seg_bars(c, tag):
    names = [("Colour rules\n(unsupervised)", "Unsupervised colour pipeline (M2 pseudo-mask generator)"),
             ("Pseudo-label\nU-Net", "Pseudo-label U-Net (M2, PlantVillage pseudo-masks)"),
             ("Basic U-Net\n(scratch)", "Basic U-Net (scratch)"),
             ("ResNet34\nU-Net", "U-Net ResNet34 (ImageNet)"),
             ("ResNet34 U-Net\n+ healthy (final)", "U-Net ResNet34 + healthy negatives")]
    dice = [t3[k]["test"]["micro"]["dice"] * 100 for _, k in names]
    iou = [t3[k]["test"]["micro"]["iou"] * 100 for _, k in names]
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.bar(x - w / 2, dice, w, color=[c["grey"]] * 2 + [c["soft"]] + [c["main"]] + [c["accent"]], zorder=3, label="Dice")
    ax.bar(x + w / 2, iou, w, color=c["gold"], alpha=0.85, zorder=3, label="IoU")
    for xi, d, i in zip(x, dice, iou):
        ax.text(xi - w / 2, d + 1, f"{d:.1f}", ha="center", fontsize=10, fontweight="bold")
        ax.text(xi + w / 2, i + 1, f"{i:.1f}", ha="center", fontsize=9.5)
    ax.set_xticks(x, [a for a, _ in names], fontsize=9.3)
    ax.set_ylim(0, 85); ax.set_ylabel("PlantSeg test score (%)")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(DST / f"seg_bars_{tag}.png"); plt.close(fig)


def severity_cm(c, tag):
    m = np.array(t4["plantseg_test"]["class_confusion_ref_rows_pred_cols"])[1:, 1:]
    labs = ["1–10%", "10–25%", "25–50%", ">50%"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("x", ["#FFFFFF", c["main"]])
    fig, ax = plt.subplots(figsize=(4.8, 4.2)); ax.grid(False)
    ax.imshow(m, cmap=cmap)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=12,
                    color="white" if m[i, j] > m.max() * 0.55 else c["ink"], fontweight="bold" if i == j else None)
    ax.set_xticks(range(4), labs); ax.set_yticks(range(4), labs)
    ax.set_xlabel("Predicted severity class"); ax.set_ylabel("Reference (human lesion mask)")
    for s in ax.spines.values(): s.set_visible(False)
    fig.savefig(DST / f"severity_cm_{tag}.png"); plt.close(fig)


def severity_scatter(c, tag):
    rows = list(csv.DictReader(open(OUT / "task4_severity.csv")))
    p = np.array([float(r["pred_severity"]) for r in rows]); r_ = np.array([float(r["ref_severity"]) for r in rows])
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.fill_between([0, 100], [-15, 85], [15, 115], color=c["soft"], alpha=0.25, lw=0, label="±15 points")
    ax.plot([0, 100], [0, 100], "--", color=c["grey"], lw=1)
    ax.scatter(r_, p, s=22, color=c["main"], alpha=0.75, edgecolor="white", lw=0.4, zorder=3)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Reference severity (%)"); ax.set_ylabel("Predicted severity (%)")
    ax.text(3, 93, f"n = {len(p)}   MAE = {t4['plantseg_test']['mae']:.1f} pts\nr = {t4['plantseg_test']['pearson_r']:.2f}",
            fontsize=9.5, va="top")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.savefig(DST / f"severity_scatter_{tag}.png"); plt.close(fig)


def curves(c, tag):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, lab, col in [("s4_dinov2_vits", "DINOv2-S", c["main"]), ("s4_convnext_tiny", "ConvNeXt-T", c["accent"])]:
        h = json.load(open(OUT / f"{name}_history.json"))["history"]
        e = [r["epoch"] for r in h]
        axs[0].plot(e, [r["train_loss"] for r in h], "-o", ms=3.5, color=col, label=lab)
        axs[1].plot(e, [r["val_acc_mean"] * 100 for r in h], "-o", ms=3.5, color=col, label=lab)
    h = json.load(open(OUT / "task3_resnet34_hneg_history.json"))
    axs[0].set_title("Classifier training loss", fontsize=11); axs[0].set_xlabel("Epoch")
    axs[1].set_title("Field validation accuracy (%)", fontsize=11); axs[1].set_xlabel("Epoch")
    for a in axs: a.legend(frameon=False)
    fig.tight_layout(); fig.savefig(DST / f"curves_cls_{tag}.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for name, lab, col in [("task3_resnet34", "ResNet34 U-Net", c["main"]), ("task3_basic", "Basic U-Net", c["grey"])]:
        hh = json.load(open(OUT / f"{name}_history.json"))["history"]
        ax.plot([r["epoch"] for r in hh], [r["val_dice@0.5"] * 100 for r in hh], color=col, lw=1.8, label=lab)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation Dice (%)"); ax.legend(frameon=False)
    ax.set_title("Lesion U-Net training (PlantSeg val)", fontsize=11)
    fig.tight_layout(); fig.savefig(DST / f"curves_seg_{tag}.png"); plt.close(fig)


def data_mix(c, tag):
    pv = json.load(open(OUT / "dataset_counts.json"))
    names = [k.replace("Tomato___", "").replace("_", " ").replace("Spider mites Two-spotted spider mite", "Spider mites")
             .replace("Tomato ", "") for k in pv]
    vals = list(pv.values()); o = np.argsort(vals)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[1.45, 1]))
    axs[0].barh(np.array(names)[o], np.array(vals)[o], color=c["main"], zorder=3)
    for i, v in enumerate(np.array(vals)[o]): axs[0].text(v + 60, i, f"{v:,}", va="center", fontsize=9)
    axs[0].set_title(f"PlantVillage tomato (lab) — {sum(vals):,} images, 10 classes", fontsize=10.5)
    axs[0].set_xlim(0, 6300); axs[0].grid(axis="y", visible=False)
    ds = ["PlantDoc", "CCMT", "PlantSeg"]
    tr = [383, 2588, 454]; va = [64, 457, 70]; te = [263, 1294, 125]
    x = np.arange(3)
    axs[1].bar(x, tr, color=c["main"], label="train", zorder=3)
    axs[1].bar(x, va, bottom=tr, color=c["gold"], label="val", zorder=3)
    axs[1].bar(x, te, bottom=np.add(tr, va), color=c["accent"], label="test", zorder=3)
    for xi, a, b_, t in zip(x, tr, va, te): axs[1].text(xi, a + b_ + t + 60, f"{a + b_ + t:,}", ha="center", fontsize=9.5)
    axs[1].set_xticks(x, ds); axs[1].set_title("Field datasets — leak-free splits", fontsize=10.5)
    axs[1].legend(frameon=False, fontsize=9); axs[1].set_ylim(0, 4800)
    fig.tight_layout(); fig.savefig(DST / f"data_mix_{tag}.png"); plt.close(fig)


for tag, c in PAL.items():
    style(c)
    field_progress(c, tag); per_dataset(c, tag); seg_bars(c, tag)
    severity_cm(c, tag); severity_scatter(c, tag); curves(c, tag); data_mix(c, tag)
print(sorted(p.name for p in DST.glob("*.png")))
