"""
Faculty Task 1/2 — explore the CCMT tomato dataset and build a leak-free split.

Source: CCMT "Dataset for Crop Pest and Disease Detection" (Mendeley Data,
doi:10.17632/bwh3zbpkpv.1), folder  Raw Data/CCMT Dataset/Tomato/<class>/.
Downloaded with per-file SHA-256 verification into data/ccmt_tomato/<class>/.

We use the RAW images, not the authors' "Augmented" train/test folders: those
contain augmented copies of the same photo, which could land on both sides of
the split (test leakage). Instead we:
  1. count images / sizes per class,
  2. find exact duplicates (MD5) and near-duplicates (64-bit perceptual dHash,
     Hamming distance <= NEAR_DUP_BITS) and group them,
  3. split by GROUP (stratified, seeded) into TRAIN / TEST so no photo or its
     near-copy appears in both,
  4. map CCMT classes onto the PlantVillage label space where reliable.

Outputs:
  outputs/ccmt_split.json         — train/test lists + class mapping
  outputs/ccmt_dataset_report.json— counts, sizes, duplicate stats
  outputs/ccmt_samples.png        — 5 samples per class
  outputs/ccmt_class_distribution.png

Run:  ./venv/bin/python src/11_ccmt_explore.py
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M

CCMT_DIR = M.ROOT / "data" / "ccmt_tomato"
SPLIT_JSON = M.OUT / "ccmt_split.json"
REPORT_JSON = M.OUT / "ccmt_dataset_report.json"
TEST_FRAC = 0.30
NEAR_DUP_BITS = 4          # dHash Hamming distance treated as "same photo"

# CCMT class -> allowed PlantVillage class(es).
#  * one entry  = exact, reliable 1:1 mapping
#  * two entries = CCMT label is coarser than PlantVillage. "leaf blight" does not
#    say early vs late blight, so a prediction of EITHER counts as correct and
#    the fine-tuning loss uses the summed probability of the allowed set.
#  * None = no PlantVillage counterpart -> excluded from classification.
CCMT_TO_PV = {
    "healthy": ["Tomato___healthy"],
    "septoria leaf spot": ["Tomato___Septoria_leaf_spot"],
    "leaf curl": ["Tomato___Tomato_Yellow_Leaf_Curl_Virus"],
    "leaf blight": ["Tomato___Early_blight", "Tomato___Late_blight"],
    "verticulium wilt": None,
}
MAPPING_NOTES = {
    "healthy": "exact",
    "septoria leaf spot": "exact",
    "leaf curl": "reliable: tomato leaf curl in West Africa is the begomovirus "
                 "(TYLCV) complex = PlantVillage Yellow_Leaf_Curl_Virus",
    "leaf blight": "partial: CCMT does not distinguish early vs late blight -> "
                   "grouped label {Early_blight, Late_blight}",
    "verticulium wilt": "no PlantVillage counterpart -> excluded "
                        "(kept on disk, reported in counts)",
}


def dhash(img, size=8):
    g = ImageOps.exif_transpose(img).convert("L").resize((size + 1, size))
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main():
    classes = sorted(d.name for d in CCMT_DIR.iterdir() if d.is_dir())
    assert set(classes) == set(CCMT_TO_PV), f"unexpected classes {classes}"

    recs, bad = [], []
    for c in classes:
        for f in sorted((CCMT_DIR / c).iterdir()):
            if f.suffix.lower() not in M.IMG_EXTS:
                continue
            try:
                with Image.open(f) as im:
                    im.load()
                    w, h = ImageOps.exif_transpose(im).size
                    dh = dhash(im)
            except Exception as e:
                bad.append(f"{c}/{f.name}: {e}")
                continue
            recs.append({"path": str(f), "cls": c, "w": w, "h": h,
                         "md5": hashlib.md5(f.read_bytes()).hexdigest(),
                         "dhash": dh})
    print(f"[ccmt] readable images: {len(recs)} | unreadable: {len(bad)}")

    # ---- duplicate grouping (union-find over exact + near duplicates) -------
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_md5 = defaultdict(list)
    for i, r in enumerate(recs):
        by_md5[r["md5"]].append(i)
    exact_dup_imgs = sum(len(v) - 1 for v in by_md5.values())
    for v in by_md5.values():
        for j in v[1:]:
            union(v[0], j)

    hashes = np.array([r["dhash"] for r in recs], dtype=np.uint64)
    near_pairs = 0
    cross_class_pairs = []
    for i in range(len(recs)):
        x = np.bitwise_xor(hashes[i + 1:], hashes[i])
        if not len(x):
            continue
        d = np.unpackbits(x.view(np.uint8)).reshape(len(x), 64).sum(1)
        for k in np.nonzero(d <= NEAR_DUP_BITS)[0]:
            j = i + 1 + int(k)
            near_pairs += 1
            union(i, j)
            if recs[i]["cls"] != recs[j]["cls"]:
                cross_class_pairs.append((recs[i]["path"], recs[j]["path"]))
    groups = defaultdict(list)
    for i in range(len(recs)):
        groups[find(i)].append(i)
    print(f"[ccmt] exact-dup extra copies: {exact_dup_imgs} | near-dup pairs: "
          f"{near_pairs} | groups: {len(groups)} | cross-class dup pairs: "
          f"{len(cross_class_pairs)}")

    # Drop groups whose members disagree on class (ambiguous label).
    clean_groups = []
    dropped_ambiguous = 0
    for g in groups.values():
        if len({recs[i]["cls"] for i in g}) > 1:
            dropped_ambiguous += len(g)
        else:
            clean_groups.append(g)

    # ---- stratified group split --------------------------------------------
    rng = random.Random(M.SEED)
    by_cls = defaultdict(list)
    for g in clean_groups:
        by_cls[recs[g[0]]["cls"]].append(sorted(g, key=lambda i: recs[i]["path"]))
    train, test = [], []
    for c in classes:
        gs = sorted(by_cls[c], key=lambda g: recs[g[0]]["path"])
        rng.shuffle(gs)
        n_imgs = sum(len(g) for g in gs)
        taken = 0
        for g in gs:
            # one representative per group: duplicates add no information and
            # would silently re-weight training
            item = {"path": recs[g[0]]["path"], "ccmt_class": c}
            if taken < TEST_FRAC * n_imgs:
                test.append(item)
            else:
                train.append(item)
            taken += len(g)

    pv_idx = {c: (None if v is None else [M.CLASS_NAMES.index(x) for x in v])
              for c, v in CCMT_TO_PV.items()}
    SPLIT_JSON.write_text(json.dumps({
        "source": "Mendeley Data doi:10.17632/bwh3zbpkpv.1 — Raw Data/CCMT Dataset/Tomato",
        "seed": M.SEED, "test_frac": TEST_FRAC,
        "dedup": f"MD5 exact + dHash<= {NEAR_DUP_BITS} bits, one image per group",
        "ccmt_to_pv": CCMT_TO_PV, "ccmt_to_pv_index": pv_idx,
        "mapping_notes": MAPPING_NOTES,
        "n_train": len(train), "n_test": len(test),
        "train": train, "test": test,
    }, indent=2))

    raw_counts = Counter(r["cls"] for r in recs)
    sizes = Counter(f"{r['w']}x{r['h']}" for r in recs)
    report = {
        "source_url": "https://data.mendeley.com/datasets/bwh3zbpkpv/1",
        "local_dir": str(CCMT_DIR.relative_to(M.ROOT)),
        "raw_counts": dict(raw_counts), "raw_total": len(recs),
        "unreadable": bad,
        "exact_duplicate_extra_copies": exact_dup_imgs,
        "near_duplicate_pairs": near_pairs,
        "cross_class_duplicate_pairs": len(cross_class_pairs),
        "cross_class_examples": cross_class_pairs[:10],
        "images_dropped_ambiguous": dropped_ambiguous,
        "unique_groups": len(groups),
        "train_counts": dict(Counter(x["ccmt_class"] for x in train)),
        "test_counts": dict(Counter(x["ccmt_class"] for x in test)),
        "top_image_sizes": sizes.most_common(8),
        "mapping": CCMT_TO_PV, "mapping_notes": MAPPING_NOTES,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in
                      ["raw_counts", "train_counts", "test_counts",
                       "top_image_sizes"]}, indent=1))

    # ---- figures -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = np.arange(len(classes))
    tr = [report["train_counts"].get(c, 0) for c in classes]
    te = [report["test_counts"].get(c, 0) for c in classes]
    ax.bar(xs, tr, label="train (deduplicated)", color="#1565c0")
    ax.bar(xs, te, bottom=tr, label="test (deduplicated)", color="#ef6c00")
    for x, c in zip(xs, classes):
        ax.text(x, tr[x] + te[x] + 15, f"raw {raw_counts[c]}", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels(classes, rotation=15)
    ax.set_ylabel("images"); ax.legend()
    ax.set_title("CCMT tomato — class distribution and train/test split")
    plt.tight_layout(); plt.savefig(M.OUT / "ccmt_class_distribution.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(len(classes), 5, figsize=(12, 2.6 * len(classes)))
    for r_i, c in enumerate(classes):
        paths = [x["path"] for x in train + test if x["ccmt_class"] == c]
        for c_i, p in enumerate(random.Random(1).sample(paths, 5)):
            ax = axes[r_i, c_i]
            ax.imshow(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
            ax.axis("off")
            if c_i == 0:
                ax.set_title(c, loc="left", fontsize=11)
    plt.tight_layout(); plt.savefig(M.OUT / "ccmt_samples.png", dpi=90)
    plt.close(fig)
    print("[ccmt] wrote ccmt_split.json, ccmt_dataset_report.json, figures")


if __name__ == "__main__":
    main()
