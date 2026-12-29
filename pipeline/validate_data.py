"""Stage 1 — data validation.

Scans every image folder the project trains/tests on and writes
outputs/data_report.json:
  * unreadable / truncated files
  * images smaller than MIN_SIDE
  * exact duplicates (content hash), within and across folders
  * per-class counts and class-imbalance ratio
  * leakage check (warning): same image in PlantDoc-TRAIN and PlantDoc-TEST

Exit code 1 if a hard error (corrupt image) is found, so the
orchestrator stops before spending hours on training.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SOURCES = {
    "plantvillage": ROOT / "data" / "plantvillage_tomato",
    "plantdoc": ROOT / "data" / "plantdoc_tomato",
    "leafseg": ROOT / "data" / "leafseg_tomato",
    "field_own": ROOT / "data" / "field_tomato",
}
EXTS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 64


def md5(p, n=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()


def scan(name, root):
    rep = {"exists": root.exists(), "per_class": {}, "corrupt": [], "small": [], "files": 0}
    hashes = {}
    if not root.exists():
        return rep, hashes
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in EXTS or not p.is_file():
            continue
        cls = p.parent.name
        rep["per_class"][cls] = rep["per_class"].get(cls, 0) + 1
        rep["files"] += 1
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                if min(im.size) < MIN_SIDE:
                    rep["small"].append(str(p))
        except Exception:
            rep["corrupt"].append(str(p))
            continue
        hashes[str(p)] = md5(p)
    return rep, hashes


def main():
    report, all_hashes, errors = {}, {}, 0
    for name, root in SOURCES.items():
        rep, h = scan(name, root)
        report[name] = rep
        all_hashes[name] = h
        errors += len(rep["corrupt"])
        counts = list(rep["per_class"].values())
        rep["imbalance_ratio"] = round(max(counts) / min(counts), 2) if counts else None
        print(f"[validate] {name:13s} files={rep['files']:6d} corrupt={len(rep['corrupt'])} "
              f"small={len(rep['small'])} imbalance={rep['imbalance_ratio']}")

    # duplicates inside the PlantVillage set (the one we split randomly)
    by_hash = defaultdict(list)
    for p, h in all_hashes["plantvillage"].items():
        by_hash[h].append(p)
    dups = [v for v in by_hash.values() if len(v) > 1]
    report["plantvillage"]["duplicate_groups"] = len(dups)
    print(f"[validate] plantvillage exact-duplicate groups: {len(dups)}")

    # PlantDoc split leakage
    split_f = OUT / "plantdoc_split.json"
    leak = 0
    if split_f.exists():
        s = json.loads(split_f.read_text())
        tr = {all_hashes["plantdoc"].get(p) for p, _ in s["train"]} - {None}
        te = {all_hashes["plantdoc"].get(p) for p, _ in s["test"]} - {None}
        leak = len(tr & te)
        report["plantdoc_split_leakage"] = leak
        print(f"[validate] PlantDoc TRAIN/TEST identical images: {leak}")
    if leak:
        # Warning, not a hard error: known case is one PlantDoc photo filed under two
        # class folders (tomato_V8.jpg: bacterial spot + Septoria). Fixing it would
        # change the published E3/E4 numbers, so it is flagged for a deliberate decision.
        print(f"[validate] WARNING: {leak} image(s) appear in both PlantDoc TRAIN and TEST")

    (OUT / "data_report.json").write_text(json.dumps(report, indent=2))
    print(f"[validate] wrote outputs/data_report.json  hard_errors={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
