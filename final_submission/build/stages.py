"""Saves each pipeline stage (photo, lesion mask, leaf mask, overlay) for a few demo photos,
using the same severity code the web app serves. Run with the project venv from the project root."""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from webapp.backend.inference import Classifier
DST = ROOT / "final_submission/assets/stages"
clf = Classifier()
info = {}
for name in ["septoria_leaf_spot.jpg", "early_blight.jpg", "late_blight.jpg", "bacterial_spot.png", "leaf_mold.png"]:
    img = Image.open(ROOT / "webapp/demo_photos" / name).convert("RGB")
    top, _ = clf.predict(img)
    r = clf._severity(img)
    stem = name.split(".")[0]
    rgb = r["rgb"]; leaf = r["leaf"]; les = r["lesion"] & leaf if r["lesion"].shape == leaf.shape else r["lesion"]
    Image.fromarray(rgb).save(DST / f"{stem}_0photo.png")
    # lesion mask (white on black) and leaf mask
    Image.fromarray((r["lesion"] * 255).astype(np.uint8)).save(DST / f"{stem}_1lesion.png")
    Image.fromarray((leaf * 255).astype(np.uint8)).save(DST / f"{stem}_2leaf.png")
    f = rgb.astype(np.float32) / 255
    out = f * 0.3; out[leaf] = f[leaf]
    out[r["lesion"]] = f[r["lesion"]] * 0.35 + np.array([0.84, 0.23, 0.14]) * 0.65
    edge = leaf ^ ndimage.binary_erosion(leaf, iterations=3); out[edge] = [0.98, 0.85, 0.25]
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)).save(DST / f"{stem}_3overlay.png")
    pct = float((r["lesion"] & leaf).sum() / max(leaf.sum(), 1) * 100) if leaf.any() else 0
    info[stem] = {"top": top, "severity_reported": r.get("severity"), "severity_calc": pct, "keys": list(r.keys())}
    print(stem, top[0], r.get("severity"), round(pct, 1), flush=True)
json.dump(info, open(DST / "info.json", "w"), indent=1, default=str)
