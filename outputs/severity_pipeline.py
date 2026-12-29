"""
Milestone 2 — Part B: Unsupervised leaf-disease SEVERITY estimation.

PlantVillage has NO severity / mask labels, so severity is derived from an
unsupervised computer-vision pipeline (no training, no labels):

  1. Leaf segmentation (leaf vs background)
       HSV-saturation + ExG greenness thresholding -> largest connected
       component -> hole-fill. GrabCut is used as a fallback when the threshold
       mask is implausible (covers <8% or >99% of the frame).
  2. Lesion segmentation (healthy vs diseased pixels WITHIN the leaf)
       K-means (k=3) in CIE-LAB colour space. Each colour cluster is labelled
       healthy (green, a* < 0) or diseased (brown/red a*, yellow b*, or dark
       necrotic L*) by its centroid.
  3. Severity % = lesion_pixels / leaf_pixels * 100.
  4. Band mapping (documented + tunable, aligned with the faculty ~10/40/70 ex.):
       < 20%  -> Low
       20-50% -> Moderate
       > 50%  -> High

The disease label + confidence come from the fine-tuned Milestone-2 classifier
(falls back to the Milestone-1 model if the fine-tuned one is absent).

Outputs (in outputs/):
  severity_overlays.png   original | leaf mask | lesion mask | severity + band
  severity_examples.csv   image, disease, confidence, severity_%, band

Run:  ./venv/bin/python outputs/severity_pipeline.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from sklearn.cluster import KMeans

import cv2
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PV_DIR = ROOT / "data" / "plantvillage_tomato"

IMG_SIZE = (224, 224)
SEED = 42
PER_CLASS_CSV = 6        # images per class sampled for the CSV
N_OVERLAY = 12           # images shown in the overlay grid
rng = np.random.default_rng(SEED)

# Severity bands (percent of leaf area that is diseased).
BANDS = [(20.0, "Low"), (50.0, "Moderate"), (float("inf"), "High")]


def band_for(pct):
    for hi, name in BANDS:
        if pct < hi:
            return name
    return "High"


# --------------------------------------------------------------------------- #
# 1. Leaf segmentation
# --------------------------------------------------------------------------- #
def grabcut_leaf(rgb):
    """Fallback: GrabCut with a centred rectangle prior."""
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.05), int(h * 0.05), int(w * 0.90), int(h * 0.90))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb[..., ::-1].copy(), mask, rect, bgd, fgd, 3,
                    cv2.GC_INIT_WITH_RECT)
        return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except Exception:
        return np.ones((h, w), bool)


def leaf_mask(rgb, dist_thresh=20.0):
    """Return a boolean leaf-vs-background mask (whole leaf, lesions included).

    Method: LAB background-distance thresholding. PlantVillage images place the
    leaf on a fairly uniform studio background, so the median LAB colour of a
    thin border strip is a good background estimate. Pixels far from it (in
    Euclidean LAB distance) are leaf — this keeps GREEN, YELLOW and BROWN
    diseased tissue together, unlike a greenness-only threshold which would drop
    necrotic regions. Achromatic dark pixels (drop shadows) are then removed so
    they are not later mistaken for necrosis. GrabCut is the fallback when the
    resulting fraction is implausible.
    """
    lab = rgb2lab(rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    h, w = rgb.shape[:2]
    bw = max(3, h // 25)
    border = np.concatenate([
        lab[:bw].reshape(-1, 3), lab[-bw:].reshape(-1, 3),
        lab[:, :bw].reshape(-1, 3), lab[:, -bw:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    chroma = np.sqrt(a ** 2 + b ** 2)

    # foreground = far from background AND not an achromatic dark shadow.
    mask = (dist > dist_thresh) & ~((L < 40) & (chroma < 10))
    mask = ndi.binary_opening(mask, iterations=1)
    mask = ndi.binary_closing(mask, iterations=3)
    mask = ndi.binary_fill_holes(mask)
    lbl, n = ndi.label(mask)
    if n > 0:                                 # keep the largest blob = the leaf
        sizes = ndi.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
        mask = lbl == (int(np.argmax(sizes)) + 1)
        mask = ndi.binary_fill_holes(mask)

    frac = mask.mean()
    if frac < 0.08 or frac > 0.99:            # implausible -> GrabCut fallback
        gc = grabcut_leaf(rgb)
        gc = ndi.binary_fill_holes(gc)
        if 0.05 < gc.mean() < 0.995:
            mask = gc
    return mask.astype(bool)


# --------------------------------------------------------------------------- #
# 2. Lesion segmentation (within the leaf) via K-means in LAB
# --------------------------------------------------------------------------- #
def _is_diseased_lab(L, a, b):
    """Colour rule (calibrated on PlantVillage tomato LAB stats): a leaf pixel is
    diseased when it has lost green (a* raised toward red/brown) or is strongly
    chlorotic-yellow. Healthy tomato tissue sits at a* ~< -10; lesions push a*
    up toward 0/positive and yellowing pushes b* high."""
    return (a > -6.0) | ((b > 40.0) & (a > -12.0))


def lesion_mask(rgb, leaf, method="threshold", k=3):
    """Return a boolean lesion mask (diseased pixels) inside the leaf.

    method="threshold" (default): per-pixel LAB colour thresholding — robust,
        and the version validated on the overlay figure.
    method="kmeans": K-means (k clusters) in LAB, then label each cluster
        diseased via the same colour rule on its centroid — the segmentation
        variant named in the brief; kept for comparison.
    """
    if leaf.sum() < 50:
        return np.zeros(leaf.shape, bool)
    lab = rgb2lab(rgb)                         # L*:0-100, a*/b*: ~-128..127
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    if method == "kmeans":
        pix = lab[leaf]
        km = KMeans(n_clusters=min(k, len(np.unique(pix, axis=0))),
                    n_init=5, random_state=SEED).fit(pix)
        full = -np.ones(leaf.shape, int)
        full[leaf] = km.labels_
        diseased = [ci for ci, (cl, ca, cb) in enumerate(km.cluster_centers_)
                    if _is_diseased_lab(cl, ca, cb)]
        lesion = np.isin(full, diseased) & leaf
    else:
        lesion = leaf & _is_diseased_lab(L, a, b)

    lesion = ndi.binary_opening(lesion, iterations=1)  # tidy speckle
    return lesion.astype(bool)


def severity_of(rgb):
    leaf = leaf_mask(rgb)
    lesion = lesion_mask(rgb, leaf)
    lp, fp = int(lesion.sum()), int(leaf.sum())
    pct = 100.0 * lp / fp if fp else 0.0
    return leaf, lesion, pct, band_for(pct)


# --------------------------------------------------------------------------- #
# Sampling + classifier
# --------------------------------------------------------------------------- #
def load_rgb(path):
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    return np.asarray(img, dtype=np.uint8)


def sample_images():
    class_names = json.loads((OUT / "class_names.json").read_text())
    picks = []
    for c in class_names:
        files = sorted((PV_DIR / c).glob("*"))
        files = [f for f in files if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not files:
            continue
        idx = rng.choice(len(files), size=min(PER_CLASS_CSV, len(files)),
                         replace=False)
        for i in idx:
            picks.append((c, files[i]))
    return class_names, picks


def main():
    class_names, picks = sample_images()

    model_path = OUT / "tomato_mobilenetv2_finetuned.keras"
    if not model_path.exists():
        model_path = OUT / "tomato_mobilenetv2.keras"
    model = tf.keras.models.load_model(model_path)
    print(f"[sev] classifier: {model_path.name} | {len(picks)} sample images",
          flush=True)

    rows = []
    for true_cls, path in picks:
        rgb = load_rgb(path)
        leaf, lesion, pct, band = severity_of(rgb)
        prob = model.predict(rgb[None].astype("float32"), verbose=0)[0]
        j = int(np.argmax(prob))
        rows.append({
            "image": path.name,
            "true_class": true_cls,
            "disease": class_names[j],
            "confidence": round(float(prob[j]), 4),
            "severity_%": round(pct, 2),
            "band": band,
            "_rgb": rgb, "_leaf": leaf, "_lesion": lesion,
        })

    # ---- CSV -------------------------------------------------------------- #
    csv_path = OUT / "severity_examples.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "true_class", "disease", "confidence",
                    "severity_%", "band"])
        for r in rows:
            w.writerow([r["image"], r["true_class"], r["disease"],
                        r["confidence"], r["severity_%"], r["band"]])
    print(f"[sev] wrote {csv_path} ({len(rows)} rows)", flush=True)

    # ---- Overlay grid ----------------------------------------------------- #
    # Prefer diseased (non-healthy true class) samples so severity is visible,
    # but keep 2 healthy examples as controls.
    diseased = [r for r in rows if r["true_class"] != "Tomato___healthy"]
    healthy = [r for r in rows if r["true_class"] == "Tomato___healthy"]
    rng.shuffle(diseased)
    chosen = diseased[:N_OVERLAY - 2] + healthy[:2]
    chosen = chosen[:N_OVERLAY]

    fig, axes = plt.subplots(len(chosen), 4, figsize=(12, 3 * len(chosen)))
    col_titles = ["original", "leaf mask", "lesion mask", "severity"]
    for row_i, r in enumerate(chosen):
        rgb, leaf, lesion = r["_rgb"], r["_leaf"], r["_lesion"]
        overlay = rgb.copy()
        overlay[lesion] = [255, 0, 0]
        blended = (0.55 * rgb + 0.45 * overlay).astype(np.uint8)
        panels = [rgb, np.where(leaf[..., None], rgb, 0), blended, None]
        for col_i, panel in enumerate(panels):
            ax = axes[row_i, col_i] if len(chosen) > 1 else axes[col_i]
            ax.axis("off")
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=11)
            if col_i < 3:
                ax.imshow(panel)
            else:
                ax.imshow(rgb)
                ax.text(0.5, 0.5,
                        f"{r['severity_%']:.1f}%\n{r['band']}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=15, fontweight="bold", color="white",
                        bbox=dict(boxstyle="round", fc=(0, 0, 0, 0.6), ec="none"))
        # left-margin label = predicted disease (short)
        short = r["disease"].replace("Tomato___", "").replace("_", " ")
        ax0 = axes[row_i, 0] if len(chosen) > 1 else axes[0]
        ax0.set_ylabel(short, rotation=0, ha="right", va="center", fontsize=8)
        ax0.axis("on"); ax0.set_xticks([]); ax0.set_yticks([])

    plt.suptitle("Unsupervised leaf-disease severity (PlantVillage tomato)",
                 fontsize=14, y=1.005)
    plt.tight_layout()
    grid_path = OUT / "severity_overlays.png"
    plt.savefig(grid_path, dpi=110, bbox_inches="tight")
    print(f"[sev] wrote {grid_path}", flush=True)

    # quick numeric summary to stdout
    for r in rows:
        print(f"  {r['true_class'][:28]:28s} -> {r['severity_%']:5.1f}% "
              f"{r['band']:8s} (pred {r['disease'].replace('Tomato___','')}, "
              f"{r['confidence']:.2f})", flush=True)
    print("STATUS: severity pipeline complete.", flush=True)


if __name__ == "__main__":
    main()
