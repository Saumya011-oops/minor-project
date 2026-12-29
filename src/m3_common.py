"""
Milestone 3 — shared helpers for the domain-generalization comparison.

Faculty ask (Meera Khanna, post-M2): produce a 4-experiment comparison of the
tomato classifier across domains, and fine-tune the PlantVillage-trained model
by continuing training on a *field* dataset.

We have no separately-collected field photos, so PlantDoc (real-world,
web-scraped tomato leaves) is used as the "field" domain. To keep the E3 vs E4
comparison honest and leak-free, PlantDoc is split ONCE, deterministically, into
disjoint TRAIN and TEST halves here; every script imports this split:

  E1  train PlantVillage            -> test PlantVillage (val split)
  E2  train PlantVillage            -> test PlantDoc (ALL of it)
  E3  train PlantVillage            -> test PlantDoc-TEST      \  same held-out
  E4  train PV + PlantDoc-TRAIN     -> test PlantDoc-TEST      /  test set

PlantDoc-TRAIN never appears in the E3/E4 test set, so E4's gain over E3 is real.
When true field images are collected later, drop them in data/field_tomato/<class>
and point FIELD_DIR at it — the rest of the pipeline is unchanged.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PV_DIR = ROOT / "data" / "plantvillage_tomato"
PD_DIR = ROOT / "data" / "plantdoc_tomato"
LEAFSEG_DIR = ROOT / "data" / "leafseg_tomato"
SPLIT_JSON = OUT / "plantdoc_split.json"

SEED = 42
IMG_SIZE = (224, 224)
BATCH = 32
TEST_FRAC = 0.40          # fraction of each PlantDoc class held out as "field" test

CLASS_NAMES = json.loads((OUT / "class_names.json").read_text())
NUM_CLASSES = len(CLASS_NAMES)

# PlantDoc folder-name -> PlantVillage class keyword(s) (identical to M1/M2 eval).
PD_KEYWORDS = {
    "Tomato___Bacterial_spot": ["bacterialspot"],
    "Tomato___Early_blight": ["earlyblight"],
    "Tomato___Late_blight": ["lateblight"],
    "Tomato___Leaf_Mold": ["moldleaf", "leafmold", "mold"],
    "Tomato___Septoria_leaf_spot": ["septoria"],
    "Tomato___Spider_mites Two-spotted_spider_mite": ["spidermites", "mite"],
    "Tomato___Target_Spot": ["targetspot"],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ["yellowleafcurl", "yellowvirus"],
    "Tomato___Tomato_mosaic_virus": ["mosaic"],
    "Tomato___healthy": ["healthy"],
}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def normalize(s):
    return re.sub(r"[^a-z]", "", s.lower())


def map_plantdoc(pd_dir=PD_DIR):
    """PlantDoc subfolder name -> PlantVillage class index (or {} if absent)."""
    if not pd_dir.exists() or not any(pd_dir.iterdir()):
        return {}
    mapping = {}
    for d in sorted(pd_dir.iterdir()):
        if not d.is_dir():
            continue
        norm = normalize(d.name)
        if norm == "tomatoleaf":                       # generic healthy leaf
            mapping[d.name] = CLASS_NAMES.index("Tomato___healthy")
            continue
        for cls, kws in PD_KEYWORDS.items():
            if any(kw in norm for kw in kws):
                mapping[d.name] = CLASS_NAMES.index(cls)
                break
    return mapping


def _all_plantdoc_files():
    """[(filepath, label_index), ...] for every mapped PlantDoc image."""
    mapping = map_plantdoc()
    items = []
    for folder, idx in mapping.items():
        for f in sorted((PD_DIR / folder).iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                items.append((str(f), idx))
    return items


# --------------------------------------------------------------------------- #
# Leak control across datasets (PlantDoc and PlantSeg are both web-scraped and
# share photos; PlantDoc's own file-level split also has near-copies).
# --------------------------------------------------------------------------- #
PLANTSEG_DIR = ROOT / "data" / "plantseg_tomato"
CCMT_SPLIT_JSON = OUT / "ccmt_split.json"
DHASH_CACHE = OUT / "_dhash_cache.json"
NEAR_DUP_BITS = 4
# PlantSeg disease name -> PlantVillage class (all 7 are exact matches)
PLANTSEG_TO_PV = {
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}
_dh_cache = None


def dhash_file(path, size=8):
    """64-bit difference hash (cached) — robust to resize / re-encode."""
    global _dh_cache
    if _dh_cache is None:
        _dh_cache = json.loads(DHASH_CACHE.read_text()) if DHASH_CACHE.exists() else {}
    key = str(path)
    if key not in _dh_cache:
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(path).convert("L").resize((size + 1, size)),
                       dtype=np.int16)
        _dh_cache[key] = int("".join("1" if b else "0"
                                     for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)
    return _dh_cache[key]


def save_dhash_cache():
    if _dh_cache is not None:
        DHASH_CACHE.write_text(json.dumps(_dh_cache))


def near_dup_mask(query_paths, ref_paths, bits=NEAR_DUP_BITS):
    """bool list: query[i] is within `bits` Hamming distance of any ref image."""
    import numpy as np
    if not ref_paths:
        return [False] * len(query_paths)
    ref = np.array([dhash_file(p) for p in ref_paths], dtype=np.uint64)
    out = []
    for q in query_paths:
        x = np.bitwise_xor(ref, np.uint64(dhash_file(q)))
        # popcount via byte view
        cnt = np.unpackbits(x.view(np.uint8)).reshape(len(ref), 64).sum(1)
        out.append(bool((cnt <= bits).any()))
    save_dhash_cache()
    return out


def plantseg_items(split):
    """[(png_path, pv_label_index)] for data/plantseg_tomato/<split>/images."""
    import csv
    rows = csv.DictReader(open(OUT / "plantseg_tomato_pairs.csv"))
    items = []
    for r in rows:
        if r["split"] == split:
            p = PLANTSEG_DIR / split / "images" / (Path(r["name"]).stem + ".png")
            items.append((str(p), CLASS_NAMES.index(PLANTSEG_TO_PV[r["disease"]])))
    return items


def field_training_paths():
    """Every FIELD image any model in this project trains on (E4, E5, ...)."""
    paths = [p for p, _ in make_or_load_split()["train"]]
    if CCMT_SPLIT_JSON.exists():
        paths += [x["path"] for x in json.loads(CCMT_SPLIT_JSON.read_text())["train"]]
    if (OUT / "plantseg_tomato_pairs.csv").exists():
        paths += [p for p, _ in plantseg_items("train") + plantseg_items("val")]
    return paths


def clean_test(items, path_of=lambda x: x[0]):
    """Drop test items that near-duplicate ANY field training image."""
    leak = near_dup_mask([path_of(x) for x in items], field_training_paths())
    kept = [x for x, l in zip(items, leak) if not l]
    return kept, len(items) - len(kept)


def make_or_load_split():
    """Return {"train": [(path,label)...], "test": [...]} — stratified, cached.

    Deterministic per class: files sorted by name, seeded shuffle, first
    TEST_FRAC -> test, remainder -> train. Cached to SPLIT_JSON so every script
    (and every re-run) uses the identical partition.
    """
    if SPLIT_JSON.exists():
        d = json.loads(SPLIT_JSON.read_text())
        return {k: [(p, i) for p, i in v] for k, v in
                {"train": d["train"], "test": d["test"]}.items()}

    import random
    rng = random.Random(SEED)
    by_class = {}
    for path, idx in _all_plantdoc_files():
        by_class.setdefault(idx, []).append(path)

    train, test = [], []
    for idx, paths in by_class.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        n_test = max(1, round(len(paths) * TEST_FRAC))
        for p in paths[:n_test]:
            test.append((p, idx))
        for p in paths[n_test:]:
            train.append((p, idx))

    split = {"train": train, "test": test}
    SPLIT_JSON.write_text(json.dumps({
        "seed": SEED, "test_frac": TEST_FRAC,
        "n_train": len(train), "n_test": len(test),
        "train": train, "test": test,
    }, indent=2))
    return split
