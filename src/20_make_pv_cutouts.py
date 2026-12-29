"""
Field-accuracy Step 3 (prep) — PlantVillage leaf cut-outs for background pasting.

PlantVillage ships an official "segmented" copy of every photo (leaf on black,
same file name + "_final_masked"). We turn each PV TRAINING image into an RGBA
cut-out: colour from the original photo, alpha from the segmented copy
(non-black, holes filled, largest component, slightly feathered), cropped to
the leaf box and stored as lossy WebP-with-alpha (small, fast to decode).

PV-val images are NOT processed (they stay the untouched lab reference).

Out: data/pv_cutouts/<class>/<stem>.webp   +   outputs/pv_cutouts_report.json
     outputs/pv_cutouts_samples.png
Run: ./venv/bin/python src/20_make_pv_cutouts.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

SEG = M.ROOT / "data" / "_pv_github" / "raw" / "segmented"
OUTD = M.ROOT / "data" / "pv_cutouts"
THR = 18          # max-channel threshold on the segmented (black-bg) image
MIN_FRAC = 0.08   # reject masks covering < 8% of the frame (failed segmentation)
MAX_SIDE = 256


def cutout_path(pv_path):
    p = Path(pv_path)
    return OUTD / p.parent.name / (p.stem + ".webp")


def make_one(pv_path):
    p = Path(pv_path)
    seg = SEG / p.parent.name / (p.stem + "_final_masked.jpg")
    dst = cutout_path(pv_path)
    if dst.exists():
        return pv_path, "exists", None
    if not seg.exists():
        return pv_path, "no_seg", None
    rgb = Image.open(p).convert("RGB")
    s = np.asarray(Image.open(seg).convert("RGB").resize(rgb.size))
    m = s.max(-1) > THR
    m = ndimage.binary_opening(m, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return pv_path, "empty", None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    frac = float(m.mean())
    if frac < MIN_FRAC:
        return pv_path, "small", frac
    alpha = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    ys, xs = np.where(m)
    box = (max(0, xs.min() - 2), max(0, ys.min() - 2),
           min(rgb.width, xs.max() + 3), min(rgb.height, ys.max() + 3))
    rgba = rgb.copy(); rgba.putalpha(alpha)
    rgba = rgba.crop(box)
    rgba.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rgba.save(dst, "WEBP", quality=90, method=4)
    return pv_path, "ok", frac


def main():
    pv = json.loads((M.OUT / "pv_split.json").read_text())["training"]
    paths = [p for p, _ in pv]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(make_one, paths, chunksize=64))
    stat = {}
    for _, s, _ in res:
        stat[s] = stat.get(s, 0) + 1
    fracs = [f for _, s, f in res if s == "ok" and f]
    ok = sum(1 for p in paths if cutout_path(p).exists())
    rep = {"pv_train_images": len(paths), "cutouts_available": ok, "status": stat,
           "leaf_frac_median": float(np.median(fracs)) if fracs else None,
           "rejected_examples": [p for p, s, _ in res if s in ("small", "empty", "no_seg")][:20]}
    (M.OUT / "pv_cutouts_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rejected_examples"}), flush=True)

    # sample sheet: cut-outs over a checkerboard
    import random
    rng = random.Random(0)
    ex = [cutout_path(p) for p in rng.sample(paths, 60) if cutout_path(p).exists()][:24]
    sheet = Image.new("RGB", (6 * 160, 4 * 160), (255, 255, 255))
    for i, f in enumerate(ex):
        im = Image.open(f); im.thumbnail((150, 150))
        bg = Image.new("RGB", im.size, (255, 0, 255))
        bg.paste(im, mask=im.split()[-1])
        sheet.paste(bg, ((i % 6) * 160 + 5, (i // 6) * 160 + 5))
    sheet.save(M.OUT / "pv_cutouts_samples.png")


if __name__ == "__main__":
    main()
