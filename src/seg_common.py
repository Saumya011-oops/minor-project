"""
Task 3 — shared helpers for PlantSeg tomato lesion segmentation (framework-free).

Data: data/plantseg_tomato/{train,val,test}/{images,masks}  (src/14_plantseg_prepare.py)
      masks are 0/255 PNGs, same size as the image (EXIF already fixed).
      657 usable pairs: 451 train / 73 val / 133 test.

Metrics are computed at the ORIGINAL mask resolution (predicted probabilities are
upsampled), for the positive class "lesion":
  * micro  — pixels pooled over the whole test set (dataset-level IoU/Dice/P/R)
  * mean   — average of per-image scores (each photo counts equally; an image
             with an empty GT and empty prediction scores 1)
The binarisation threshold of every model is chosen on VAL (grid 0.2..0.8),
never on TEST; the default 0.5 result is reported as well.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data" / "plantseg_tomato"
PRED_DIR = OUT / "task3_preds"
RESULTS = OUT / "task3_results.json"
THRS = [round(t, 2) for t in np.arange(0.2, 0.81, 0.05)]
EVAL_MAX_SIDE = 1024      # very large photos are evaluated at <=1024 px (mask resized NN)


def pairs(split):
    d = DATA / split
    out = []
    for im in sorted((d / "images").glob("*.png")):
        m = d / "masks" / im.name
        if m.exists():
            out.append((str(im), str(m)))
    return out


def load_gt(mask_path):
    m = Image.open(mask_path).convert("L")
    if max(m.size) > EVAL_MAX_SIDE:
        r = EVAL_MAX_SIDE / max(m.size)
        m = m.resize((max(1, round(m.width * r)), max(1, round(m.height * r))), Image.NEAREST)
    return np.asarray(m) > 127


def resize_prob(prob, shape):
    """float prob map (h, w) in [0,1] -> (H, W) bilinear."""
    im = Image.fromarray((np.clip(prob, 0, 1) * 65535).astype(np.uint16))
    im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    return np.asarray(im).astype(np.float32) / 65535


def counts(prob, gt, thr):
    p = prob >= thr
    tp = int((p & gt).sum()); fp = int((p & ~gt).sum()); fn = int((~p & gt).sum())
    return tp, fp, fn


def scores(tp, fp, fn):
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    prec = tp / (tp + fp) if tp + fp else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if tp + fn else 1.0
    return {"iou": iou, "dice": dice, "precision": prec, "recall": rec}


def evaluate(probs, gts, thr):
    """probs/gts: lists of same-shape arrays. Returns micro + mean-per-image scores."""
    C = [counts(p, g, thr) for p, g in zip(probs, gts)]
    micro = scores(*np.sum(C, 0))
    per = [scores(*c) for c in C]
    mean = {k: float(np.mean([s[k] for s in per])) for k in per[0]}
    return {"threshold": thr, "micro": {k: float(v) for k, v in micro.items()},
            "mean_per_image": mean, "n": len(C)}


def pick_threshold(val_probs, val_gts):
    best = max(THRS, key=lambda t: evaluate(val_probs, val_gts, t)["micro"]["dice"])
    return best


def save_pred(model_name, img_path, prob):
    """Store a prediction preview (max side 512, 8-bit prob) for the report figure."""
    d = PRED_DIR / model_name; d.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8))
    im.thumbnail((512, 512), Image.BILINEAR)
    im.save(d / Path(img_path).name)


def merge_result(name, result):
    R = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    R[name] = result
    RESULTS.write_text(json.dumps(R, indent=1))
