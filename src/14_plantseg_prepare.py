"""
Faculty Task 1/3 — extract and verify the TOMATO image/mask pairs of PlantSeg.

Source: PlantSeg (Zenodo record 17719108, file plantseg.zip, 1.06 GB, 7,774
images / 34 crops / 115 diseases, expert lesion masks, official train/val/test).
Only the tomato subset was unzipped:
    unzip plantseg.zip 'plantseg/images/*/tomato_*' 'plantseg/annotations/*/tomato_*' \
          'plantseg/Metadata.csv' -d data/plantseg_tomato/_raw

Mask format (verified): 8-bit 'L' PNG, 0 = background, (disease Index + 1) =
lesion. We binarise lesion = mask > 0.

Checks per Metadata row with Plant == "Tomato":
  image exists & decodes | mask exists & decodes | same H x W | mask values
  subset of {0, Index+1} | mask non-empty | lesion ratio ~ metadata "Mask ratio"
  | split folder matches Metadata split.
Plus a cross-split near-duplicate check (dHash) so test images do not leak
into training.

Usable pairs are written to data/plantseg_tomato/<split>/{images,masks}/
(images as EXIF-free RGB PNG, masks as binary 0/255 PNG, same filename stem).

Outputs: outputs/plantseg_tomato_report.json, outputs/plantseg_tomato_pairs.csv,
         outputs/plantseg_tomato_distribution.png, outputs/plantseg_tomato_samples.png
Run:  ./venv/bin/python src/14_plantseg_prepare.py
"""
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RAW = ROOT / "data" / "plantseg_tomato" / "_raw" / "plantseg"
DST = ROOT / "data" / "plantseg_tomato"
SPLIT_DIR = {"Training": "train", "Validation": "val", "Test": "test"}
RATIO_TOL = 0.02          # |our lesion ratio - metadata ratio| tolerance
NEAR_DUP_BITS = 4


def dhash(img, size=8):
    a = np.asarray(img.convert("L").resize((size + 1, size)), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def main():
    rows = [r for r in csv.DictReader(open(RAW / "Metadata.csv", encoding="utf-8-sig"))
            if r["Plant"] == "Tomato"]
    print(f"[plantseg] tomato metadata rows: {len(rows)}")

    ok, problems, hashes = [], defaultdict(list), {}
    for r in rows:
        split = SPLIT_DIR[r["Split"]]
        ip = RAW / "images" / split / r["Name"]
        mp = RAW / "annotations" / split / r["Label file"]
        if not ip.exists():
            problems["missing_image"].append(r["Name"]); continue
        if not mp.exists():
            problems["missing_mask"].append(r["Name"]); continue
        try:
            img = Image.open(ip); img.load()
            m = np.array(Image.open(mp))
            # Most masks match the stored pixel grid; a few were drawn on the
            # EXIF-rotated photo. Use whichever orientation matches the mask.
            exif_fix = False
            if m.ndim == 2 and (img.height, img.width) != m.shape:
                t = ImageOps.exif_transpose(img)
                if (t.height, t.width) == m.shape:
                    img, exif_fix = t, True
            img = img.convert("RGB")
        except Exception as e:
            problems["unreadable"].append(f"{r['Name']}: {e}"); continue
        if m.ndim != 2:
            problems["mask_not_single_channel"].append(r["Name"]); continue
        if (m.shape[0], m.shape[1]) != (img.height, img.width):
            problems["size_mismatch"].append(
                f"{r['Name']}: img {img.size} mask {m.shape[::-1]}"); continue
        vals = set(np.unique(m).tolist())
        expected = {0, int(r["Index"]) + 1}
        if not vals <= expected:
            problems["unexpected_mask_values"].append(f"{r['Name']}: {sorted(vals)}"); continue
        lesion = m > 0
        ratio = float(lesion.mean())
        if ratio == 0:
            problems["empty_mask"].append(r["Name"]); continue
        if abs(ratio - float(r["Mask ratio"])) > RATIO_TOL:
            problems["ratio_mismatch"].append(f"{r['Name']}: {ratio:.4f} vs {r['Mask ratio']}")
        ok.append({"name": r["Name"], "mask": r["Label file"], "split": split,
                   "disease": r["Disease"], "w": img.width, "h": img.height,
                   "lesion_ratio": ratio, "exif_fixed": exif_fix,
                   "src_url": r["URL"], "license": r["License"]})
        hashes[r["Name"]] = dhash(img)

    # ---- cross-split near-duplicate check -----------------------------------
    names = [o["name"] for o in ok]
    split_of = {o["name"]: o["split"] for o in ok}
    hv = np.array([hashes[n] for n in names], dtype=np.uint64)
    cross = []
    for i in range(len(names)):
        x = np.bitwise_xor(hv[i + 1:], hv[i])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for k in np.nonzero(d <= NEAR_DUP_BITS)[0]:
            j = i + 1 + int(k)
            if split_of[names[i]] != split_of[names[j]]:
                cross.append((names[i], split_of[names[i]], names[j], split_of[names[j]]))
    # Leak fix: drop the TRAIN/VAL member of any pair that touches TEST, and the
    # TRAIN member of any train<->val pair. Test is never shrunk.
    drop = set()
    for a, sa, b, sb in cross:
        pair = sorted([(a, sa), (b, sb)], key=lambda t: {"test": 0, "val": 1, "train": 2}[t[1]])
        drop.add(pair[1][0])
    usable = [o for o in ok if o["name"] not in drop]
    print(f"[plantseg] verified {len(ok)} | cross-split near-dups {len(cross)} "
          f"-> dropped {len(drop)} | usable {len(usable)}")

    # ---- write organised, binarised pairs -----------------------------------
    for s in SPLIT_DIR.values():
        for sub in ("images", "masks"):
            d = DST / s / sub
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    for o in usable:
        im = Image.open(RAW / "images" / o["split"] / o["name"])
        if o["exif_fixed"]:
            im = ImageOps.exif_transpose(im)
        # re-saved losslessly WITHOUT EXIF so every loader (PIL, OpenCV) sees
        # exactly the pixel grid the mask was drawn on
        im.convert("RGB").save(DST / o["split"] / "images" / (Path(o["name"]).stem + ".png"))
        m = (np.array(Image.open(RAW / "annotations" / o["split"] / o["mask"])) > 0)
        Image.fromarray((m * 255).astype(np.uint8)).save(
            DST / o["split"] / "masks" / (Path(o["name"]).stem + ".png"))

    with open(OUT / "plantseg_tomato_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(usable[0].keys()))
        w.writeheader(); w.writerows(usable)

    by = Counter((o["disease"], o["split"]) for o in usable)
    diseases = sorted({o["disease"] for o in usable})
    report = {
        "source": "PlantSeg, Zenodo record 17719108 (plantseg.zip)",
        "full_dataset_images": 7774,
        "tomato_metadata_rows": len(rows),
        "verified_pairs": len(ok),
        "problems": {k: {"count": len(v), "examples": v[:10]} for k, v in problems.items()},
        "cross_split_near_duplicates": cross,
        "dropped_for_leakage": sorted(drop),
        "usable_pairs": len(usable),
        "usable_by_split": dict(Counter(o["split"] for o in usable)),
        "usable_by_disease_split": {d: {s: by[(d, s)] for s in SPLIT_DIR.values()}
                                    for d in diseases},
        "lesion_ratio": {"mean": float(np.mean([o["lesion_ratio"] for o in usable])),
                         "median": float(np.median([o["lesion_ratio"] for o in usable])),
                         "min": float(min(o["lesion_ratio"] for o in usable)),
                         "max": float(max(o["lesion_ratio"] for o in usable))},
        "exif_fixed_images": sum(o["exif_fixed"] for o in usable),
        "image_sizes_top": Counter(f"{o['w']}x{o['h']}" for o in usable).most_common(8),
        "mask_encoding": "raw: 0=background, Index+1=lesion; written as binary 0/255",
    }
    (OUT / "plantseg_tomato_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ["usable_pairs", "usable_by_split",
                                             "usable_by_disease_split", "lesion_ratio",
                                             "problems"]}, indent=1))

    # ---- figures -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    xs = np.arange(len(diseases)); bottom = np.zeros(len(diseases))
    for s, c in zip(["train", "val", "test"], ["#1565c0", "#7cb342", "#ef6c00"]):
        v = np.array([by[(d, s)] for d in diseases])
        ax.bar(xs, v, bottom=bottom, label=s, color=c); bottom += v
    ax.set_xticks(xs)
    ax.set_xticklabels([d.replace("tomato ", "") for d in diseases], rotation=20)
    ax.set_ylabel("image-mask pairs"); ax.legend()
    ax.set_title(f"PlantSeg — usable tomato pairs: {len(usable)}")
    plt.tight_layout(); plt.savefig(OUT / "plantseg_tomato_distribution.png", dpi=120)
    plt.close(fig)

    pick = []
    for d in diseases:
        pick += [o for o in usable if o["disease"] == d][:1]
    fig, axes = plt.subplots(len(pick), 3, figsize=(10, 3 * len(pick)))
    for i, o in enumerate(pick):
        im = np.array(Image.open(DST / o["split"] / "images" / (Path(o["name"]).stem + ".png")).convert("RGB"))
        m = np.array(Image.open(DST / o["split"] / "masks" / (Path(o["name"]).stem + ".png"))) > 0
        ov = im.copy(); ov[m] = (0.5 * ov[m] + [127, 0, 0]).astype(np.uint8)
        for j, (a, t) in enumerate([(im, o["disease"]), (m, "expert lesion mask"),
                                    (ov, f"overlay ({o['lesion_ratio']*100:.1f}% lesion)")]):
            axes[i, j].imshow(a, cmap="gray" if a.ndim == 2 else None)
            axes[i, j].set_title(t, fontsize=9); axes[i, j].axis("off")
    plt.tight_layout(); plt.savefig(OUT / "plantseg_tomato_samples.png", dpi=90)
    plt.close(fig)
    print("[plantseg] wrote report, pairs csv, figures")


if __name__ == "__main__":
    main()
