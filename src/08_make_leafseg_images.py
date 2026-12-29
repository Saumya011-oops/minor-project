"""
Milestone 3 — generate "leaf segmentation images" for E4 training.

Ma'am's E4 trains on "PlantVillage + field + leaf segmentation images". The
leaf-segmentation images are background-removed leaves: we run the existing
unsupervised leaf_mask() (from outputs/severity_pipeline.py) and composite the
leaf onto a neutral grey background. Removing the background pushes the model to
key on leaf/lesion appearance rather than the studio vs field backdrop — a cheap
domain-bridging augmentation that needs no labels.

Sources (labels are known):
  - a per-class sample of PlantVillage (clean, leaf_mask works well)
  - all of PlantDoc-TRAIN  (real field leaves; the split's train half only)

Output: data/leafseg_tomato/<PlantVillage_class>/<name>.jpg
Run:  ./venv/bin/python src/08_make_leafseg_images.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

# import leaf_mask from outputs/severity_pipeline.py without running its __main__
spec = importlib.util.spec_from_file_location(
    "severity_pipeline", M.OUT / "severity_pipeline.py")
sev = importlib.util.module_from_spec(spec)
# guard: severity_pipeline runs analysis only under __main__, safe to exec.
spec.loader.exec_module(sev)
leaf_mask = sev.leaf_mask

PV_PER_CLASS = 120        # PlantVillage images per class to leaf-segment
GREY = np.array([128, 128, 128], np.uint8)
rng = np.random.default_rng(M.SEED)


def segment_and_save(src_path, dst_path):
    try:
        img = Image.open(src_path).convert("RGB").resize(M.IMG_SIZE)
    except Exception:
        return False
    rgb = np.asarray(img)
    try:
        mask = leaf_mask(rgb)
    except Exception:
        return False
    if mask.mean() < 0.03:                 # segmentation basically failed
        return False
    out = np.where(mask[..., None], rgb, GREY).astype(np.uint8)
    Image.fromarray(out).save(dst_path, quality=90)
    return True


def main():
    if M.LEAFSEG_DIR.exists() and any(M.LEAFSEG_DIR.rglob("*.jpg")):
        print(f"[leafseg] {M.LEAFSEG_DIR} already populated — skipping. "
              f"Delete it to regenerate.", flush=True)
        return
    for c in M.CLASS_NAMES:
        (M.LEAFSEG_DIR / c).mkdir(parents=True, exist_ok=True)

    made = 0
    # --- PlantVillage sample ---
    for c in M.CLASS_NAMES:
        files = sorted((M.PV_DIR / c).glob("*"))
        files = [f for f in files if f.suffix.lower() in M.IMG_EXTS]
        idx = rng.permutation(len(files))[:PV_PER_CLASS]
        for j in idx:
            f = files[int(j)]
            if segment_and_save(f, M.LEAFSEG_DIR / c / f"pv_{f.stem}.jpg"):
                made += 1
        print(f"[leafseg] PV {c[:30]:30s} done (running total {made})", flush=True)

    # --- PlantDoc-TRAIN (field) ---
    split = M.make_or_load_split()
    for path, label in split["train"]:
        c = M.CLASS_NAMES[label]
        stem = Path(path).stem[:40]
        if segment_and_save(path, M.LEAFSEG_DIR / c / f"pd_{stem}.jpg"):
            made += 1
    print(f"[leafseg] DONE — {made} leaf-segmentation images in "
          f"{M.LEAFSEG_DIR}", flush=True)


if __name__ == "__main__":
    main()
