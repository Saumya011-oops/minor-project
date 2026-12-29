"""
Milestone 1 — Data acquisition.

Downloads:
  1. PlantVillage (training/val) — Tomato classes only, COLOR images.
  2. PlantDoc  (real-field cross-eval) — Tomato classes only.

Strategy (most-reliable first, each with a fallback so the pipeline is robust):
  PlantVillage:
    a) kagglehub  abdallahalidev/plantvillage-dataset  (needs ~/.kaggle/kaggle.json)
    b) git clone  spMohanty/PlantVillage-Dataset        (public, no credentials)
  PlantDoc:
    a) git clone  pratikkayal/PlantDoc-Dataset           (public, no credentials)

The 7 primary Tomato classes are the faculty scope. PlantVillage also has
Bacterial_spot / Target_Spot / Spider_mites; we KEEP ALL 10 tomato classes for a
richer model and record the set used in RESULTS.md.

Everything is copied into a clean layout under data/:
  data/plantvillage_tomato/<class>/*.jpg
  data/plantdoc_tomato/<class>/*.jpg
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PV_OUT = DATA / "plantvillage_tomato"
PD_OUT = DATA / "plantdoc_tomato"

# The 10 tomato classes present in PlantVillage (folder names).
PV_TOMATO_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

IMG_EXT = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def log(msg):
    print(f"[download] {msg}", flush=True)


def copy_class_dir(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src_dir.iterdir():
        if f.suffix in IMG_EXT and f.is_file():
            shutil.copy2(f, dst_dir / f.name)
            n += 1
    return n


# --------------------------------------------------------------------------- #
# PlantVillage
# --------------------------------------------------------------------------- #
def find_color_root(base: Path) -> Path | None:
    """Locate the 'color' image root inside an extracted PlantVillage tree."""
    candidates = []
    for p in base.rglob("*"):
        if p.is_dir() and p.name.lower() == "color":
            candidates.append(p)
    if candidates:
        # Deepest 'color' dir that actually contains Tomato___ subfolders.
        for c in sorted(candidates, key=lambda x: len(x.parts), reverse=True):
            if any((c / cls).exists() for cls in PV_TOMATO_CLASSES):
                return c
        return candidates[0]
    # Some mirrors put class folders directly at the root (no 'color' wrapper).
    if any((base / cls).exists() for cls in PV_TOMATO_CLASSES):
        return base
    for p in base.rglob("Tomato___healthy"):
        return p.parent
    return None


def download_plantvillage_kagglehub() -> Path | None:
    try:
        import kagglehub
    except ImportError:
        log("kagglehub not installed; skipping.")
        return None
    if not (Path.home() / ".kaggle" / "kaggle.json").exists() and not os.environ.get("KAGGLE_USERNAME"):
        log("No Kaggle credentials (~/.kaggle/kaggle.json) — skipping kagglehub, will use GitHub mirror.")
        return None
    try:
        log("Downloading PlantVillage via kagglehub abdallahalidev/plantvillage-dataset ...")
        path = kagglehub.dataset_download("abdallahalidev/plantvillage-dataset")
        return find_color_root(Path(path))
    except Exception as e:
        log(f"kagglehub download failed: {e}")
        return None


def download_plantvillage_github() -> Path | None:
    dest = DATA / "_pv_github"
    if not dest.exists():
        log("Cloning public GitHub mirror spMohanty/PlantVillage-Dataset (color) ...")
        r = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/spMohanty/PlantVillage-Dataset.git", str(dest)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            log(f"git clone failed: {r.stderr[-500:]}")
            return None
    return find_color_root(dest / "raw" if (dest / "raw").exists() else dest)


def build_plantvillage():
    if PV_OUT.exists() and any(PV_OUT.iterdir()):
        log(f"PlantVillage already prepared at {PV_OUT}")
        return
    color_root = download_plantvillage_kagglehub() or download_plantvillage_github()
    if color_root is None:
        sys.exit(
            "\nERROR: Could not obtain PlantVillage.\n"
            "  Option A: create ~/.kaggle/kaggle.json (Kaggle > Account > Create New Token)\n"
            "            then re-run this script.\n"
            "  Option B: ensure `git` works and GitHub is reachable.\n"
        )
    log(f"PlantVillage color root: {color_root}")
    total = 0
    for cls in PV_TOMATO_CLASSES:
        src = color_root / cls
        if not src.exists():
            log(f"  WARNING: class folder missing: {cls}")
            continue
        n = copy_class_dir(src, PV_OUT / cls)
        total += n
        log(f"  {cls}: {n} images")
    log(f"PlantVillage prepared: {total} tomato images across {len(list(PV_OUT.iterdir()))} classes.")


# --------------------------------------------------------------------------- #
# PlantDoc
# --------------------------------------------------------------------------- #
def build_plantdoc():
    if PD_OUT.exists() and any(PD_OUT.iterdir()):
        log(f"PlantDoc already prepared at {PD_OUT}")
        return
    dest = DATA / "_plantdoc_github"
    if not dest.exists():
        log("Cloning public GitHub pratikkayal/PlantDoc-Dataset ...")
        r = subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/pratikkayal/PlantDoc-Dataset.git", str(dest)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            log(f"PlantDoc clone failed: {r.stderr[-500:]} — cross-eval will be skipped.")
            return
    # PlantDoc classification layout: train/ and test/ with per-class folders.
    tomato_dirs = {}
    for split in ["train", "test"]:
        sp = dest / split
        if not sp.exists():
            continue
        for d in sp.iterdir():
            if d.is_dir() and d.name.lower().startswith("tomato"):
                tomato_dirs.setdefault(d.name, []).append(d)
    if not tomato_dirs:
        log("No Tomato folders found in PlantDoc — cross-eval will be skipped.")
        return
    total = 0
    for name, dirs in sorted(tomato_dirs.items()):
        out = PD_OUT / name
        n = 0
        for d in dirs:
            n += copy_class_dir(d, out)
        total += n
        log(f"  {name}: {n} images")
    log(f"PlantDoc prepared: {total} tomato images across {len(list(PD_OUT.iterdir()))} raw classes.")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    build_plantvillage()
    build_plantdoc()
    print("STATUS: data download stage complete.", flush=True)
