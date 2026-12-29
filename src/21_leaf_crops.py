"""
Field-accuracy Step 4 — classify LEAF CROPS found by SAM 2, not only the whole photo.

Field photos (esp. PlantDoc) show several leaves, stems, soil, sky and hands;
the diseased leaf can be small. Pipeline per image:

  1. SAM 2.1 (hiera-small) automatic masks on the photo (longer side 512 px,
     8x8 prompt grid, CPU).
  2. Leaf candidates: area 2-85% of the frame, good SAM quality, not mostly
     inside a larger kept candidate (so we get leaves, not lesions); largest
     MAX_CROPS kept.  Boxes cached in outputs/leafcrops_boxes.json.
  3. Each candidate box (+12% margin, squared) is classified by the current
     best model: equal-weight ensemble of s4_dinov2_vits + s4_convnext_tiny.
  4. Final probs = alpha * p_full + (1 - alpha) * agg(p_crops)
     alpha in {0.25, 0.5, 0.75}, agg in {mean, confidence-weighted, area-weighted},
     plus the "full image only" baseline -> 10 rules, chosen on field-VAL only;
     FIELD-TEST scored ONCE with the chosen rule.

PV-val (lab reference): the same pipeline on a fixed random 600-image subset
(SAM on all 3,632 lab photos would add >1 h for a number that is ~99% anyway);
the full-image-only PV accuracy on all 3,632 is reported alongside.

Run:  ./venv/bin/python src/21_leaf_crops.py            (resumable: boxes cached)
Out:  outputs/leafcrops_boxes.json, outputs/leafcrops_selection.json,
      field_results.json / field_leaderboard.md row "leafcrops (...)",
      outputs/leafcrops_examples.png, outputs/cm_field_leafcrops_<domain>.png
"""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M
import field_common as F

_spec = importlib.util.spec_from_file_location(
    "s2", Path(__file__).resolve().parent / "18_train_torch.py")
S2 = importlib.util.module_from_spec(_spec)
sys.modules["s2"] = S2
_spec.loader.exec_module(S2)

SAM_ID = "facebook/sam2.1-hiera-small"
SAM_SIDE = 512
SAM_POINTS = 8        # 8x8 prompt grid: leaves are large objects
MIN_A, MAX_A = 0.02, 0.85
MAX_CROPS = 4
INSIDE = 0.8          # drop a candidate if >80% of it lies inside a kept larger one
MARGIN = 0.12
PV_SUBSET = 600
BOXES = M.OUT / "leafcrops_boxes.json"
MODELS = {"s4_dinov2_vits": ("dinov2_vits", M.OUT / "tomato_s4_dinov2_vits.pt"),
          "s4_convnext_tiny": ("convnext_tiny", M.OUT / "tomato_s4_convnext_tiny.pt")}
CACHE = M.OUT / "_ens_probs.npz"     # full-image probs from src/19 (no TTA = key |0)


# --------------------------------------------------------------------------- #
# 1-2. SAM 2 leaf candidates
# --------------------------------------------------------------------------- #
def leaf_boxes(masks, H, W):
    """masks: SAM2 generator output. Returns [(x0,y0,x1,y1) normalised, area_frac]."""
    cands = []
    for m in masks:
        a = m["area"] / (H * W)
        if MIN_A <= a <= MAX_A:
            cands.append((a, m["segmentation"], m["bbox"]))
    cands.sort(key=lambda c: -c[0])
    kept = []
    for a, seg, (x, y, w, h) in cands:
        if any((seg & k[1]).sum() > INSIDE * seg.sum() for k in kept):
            continue
        kept.append((a, seg, (x / W, y / H, (x + w) / W, (y + h) / H)))
        if len(kept) == MAX_CROPS:
            break
    return [{"box": [round(v, 4) for v in b], "area": round(float(a), 4)}
            for a, _, b in kept]


def run_sam(paths, boxes):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    todo = [p for p in paths if p not in boxes]
    if not todo:
        return boxes
    # CPU on purpose: on an 8 GB M2 the automatic generator on MPS swings between
    # 4 s and 60 s per image (unified-memory pressure / op fallbacks); CPU is a
    # steady ~2.5 s at 512 px with an 8x8 grid.
    dev = "cpu"
    gen = SAM2AutomaticMaskGenerator.from_pretrained(
        SAM_ID, device=dev, points_per_side=SAM_POINTS, points_per_batch=64,
        pred_iou_thresh=0.8, stability_score_thresh=0.9)
    t0 = time.time()
    for i, p in enumerate(todo):
        im = Image.open(p).convert("RGB")
        im.thumbnail((SAM_SIDE, SAM_SIDE))
        a = np.asarray(im)
        try:
            with torch.inference_mode():
                ms = gen.generate(a)
            boxes[p] = leaf_boxes(ms, *a.shape[:2])
        except Exception as e:           # never let one image stop the run
            print(f"[sam] FAIL {p}: {e}", flush=True)
            boxes[p] = []
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            BOXES.write_text(json.dumps(boxes))
            el = time.time() - t0
            print(f"[sam] {i+1}/{len(todo)} {el/(i+1):.2f}s/img "
                  f"eta {el/(i+1)*(len(todo)-i-1)/60:.0f} min", flush=True)
    del gen
    if dev == "mps":
        torch.mps.empty_cache()
    return boxes


# --------------------------------------------------------------------------- #
# 3. classify crops
# --------------------------------------------------------------------------- #
class CropDS(Dataset):
    def __init__(self, crops):
        self.crops = crops                       # [(path, box)]

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        p, (x0, y0, x1, y1) = self.crops[i]
        im = Image.open(p).convert("RGB")
        W, H = im.size
        cx, cy = (x0 + x1) / 2 * W, (y0 + y1) / 2 * H
        s = max((x1 - x0) * W, (y1 - y0) * H) * (1 + 2 * MARGIN)
        s = max(s, 32)
        box = (int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2))
        return S2.eval_tf(im.crop(box)), 0      # PIL pads outside with black


@torch.no_grad()
def crop_probs(crops):
    out = 0
    for name, (arch, path) in MODELS.items():
        model = S2.make_model(arch, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(S2.DEV).to(memory_format=torch.channels_last).eval()
        ps = []
        for x, _ in DataLoader(CropDS(crops), batch_size=64, num_workers=4):
            with torch.autocast("mps", dtype=torch.float16, enabled=S2.DEV.type == "mps"):
                ps.append(torch.softmax(model(x.to(S2.DEV)).float(), -1).cpu())
        out = out + torch.cat(ps).numpy() / len(MODELS)
        del model
        if S2.DEV.type == "mps":
            torch.mps.empty_cache()
    return out


@torch.no_grad()
def full_probs(items):
    out = 0
    for name, (arch, path) in MODELS.items():
        model = S2.make_model(arch, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(S2.DEV).to(memory_format=torch.channels_last)
        out = out + S2.predict(model, items, tta=False) / len(MODELS)
        del model
    return out


# --------------------------------------------------------------------------- #
# 4. combination rules
# --------------------------------------------------------------------------- #
RULES = [("full", None, 1.0)] + [(agg, agg, a) for a in (0.25, 0.5, 0.75)
                                 for agg in ("mean", "conf", "area")]


def combine(p_full, per_img, rule):
    _, agg, alpha = rule
    out = p_full.copy()
    if agg is None:
        return out
    for i, (pc, areas) in enumerate(per_img):
        if len(pc) == 0:
            continue
        if agg == "mean":
            w = np.ones(len(pc))
        elif agg == "conf":
            w = pc.max(1)
        else:
            w = np.asarray(areas)
        pa = (w[:, None] * pc).sum(0) / w.sum()
        out[i] = alpha * p_full[i] + (1 - alpha) * pa
    return out


def rule_name(r):
    return "full image only" if r[1] is None else f"{r[1]}, alpha={r[2]}"


def main():
    _, val = F.load_field_split()
    test = F.field_test()
    pv_all = [{"path": p, "allowed": [l], "domain": "PV"}
              for p, l in json.loads((M.OUT / "pv_split.json").read_text())["validation"]]
    pv = random.Random(M.SEED).sample(pv_all, PV_SUBSET)

    boxes = json.loads(BOXES.read_text()) if BOXES.exists() else {}
    # order: VAL first (needed for the decision), then TEST, then PV subset
    for items in (val, test, pv):
        boxes = run_sam([it["path"] for it in items], boxes)
    BOXES.write_text(json.dumps(boxes))
    n_c = [len(boxes[it["path"]]) for it in val + test]
    print(f"[crops] candidates/img mean {np.mean(n_c):.2f}, "
          f"no-candidate imgs {sum(c == 0 for c in n_c)}/{len(n_c)}", flush=True)

    P = dict(np.load(CACHE))
    pf = {"val": (P["s4_dinov2_vits|val|0"] + P["s4_convnext_tiny|val|0"]) / 2,
          "test": (P["s4_dinov2_vits|test|0"] + P["s4_convnext_tiny|test|0"]) / 2}
    pv_full_all = (P["s4_dinov2_vits|pv|0"] + P["s4_convnext_tiny|pv|0"]) / 2
    idx = {it["path"]: i for i, it in enumerate(pv_all)}
    pf["pv"] = pv_full_all[[idx[it["path"]] for it in pv]]

    sets = {"val": val, "test": test, "pv": pv}
    flat = [(p, b["box"]) for items in sets.values() for it in items
            for p in [it["path"]] for b in boxes[p]]
    pc_all = crop_probs(flat)
    lookup, k = {}, 0
    for p, _ in flat:
        lookup.setdefault(p, []).append(pc_all[k]); k += 1
    per = {s: [(np.array(lookup.get(it["path"], [])).reshape(-1, M.NUM_CLASSES),
                [b["area"] for b in boxes[it["path"]]]) for it in items]
           for s, items in sets.items()}

    sel = []
    for r in RULES:
        v = F.score_field(val, np.argmax(combine(pf["val"], per["val"], r), 1))["FIELD"]
        sel.append({"rule": rule_name(r), **v})
        print(f"[crops] VAL {rule_name(r):22s} acc_mean={v['field_acc_mean']:.4f} "
              f"f1={v['field_f1_mean']:.4f}", flush=True)
    bi = max(range(len(sel)), key=lambda i: (sel[i]["field_acc_mean"], sel[i]["field_f1_mean"]))
    best = RULES[bi]
    (M.OUT / "leafcrops_selection.json").write_text(json.dumps(
        {"chosen": sel[bi], "all": sel}, indent=1))

    tsc = F.score_field(test, np.argmax(combine(pf["test"], per["test"], best), 1))
    ytrue = np.array([it["allowed"][0] for it in pv])
    pv_acc = float(np.mean(np.argmax(combine(pf["pv"], per["pv"], best), 1) == ytrue))
    pv_full = float(np.mean(np.argmax(pv_full_all, 1) ==
                            np.array([it["allowed"][0] for it in pv_all])))
    key = f"leafcrops on ens16 ({rule_name(best)})"
    F.merge_result(key, {"tta": False, "rule": rule_name(best),
                         "val": {"FIELD": {k: sel[bi][k] for k in
                                           ("field_acc_mean", "field_f1_mean",
                                            "field_acc_pooled")}},
                         "test": F.strip_private(tsc),
                         "pv_val_acc": pv_acc,
                         "pv_val_note": f"pipeline on {PV_SUBSET}-image PV subset; "
                                        f"full-image PV acc on all 3,632 = {pv_full:.4f}"})
    print(f"[crops] TEST {key}: field_acc_mean={tsc['FIELD']['field_acc_mean']:.4f} "
          f"pv_subset={pv_acc:.4f} (full-image pv all={pv_full:.4f})", flush=True)
    examples(test, boxes)
    return tsc


def examples(test, boxes):
    """Sheet: PlantDoc-TEST photos with SAM leaf boxes drawn."""
    from PIL import ImageDraw
    rng = random.Random(1)
    pd = [it for it in test if it["domain"] == "PlantDoc"]
    sheet = Image.new("RGB", (4 * 300, 3 * 300), "white")
    for i, it in enumerate(rng.sample(pd, 12)):
        im = Image.open(it["path"]).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for j, b in enumerate(boxes[it["path"]]):
            x0, y0, x1, y1 = b["box"]
            d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H],
                        outline=[(255, 0, 0), (0, 160, 255), (255, 200, 0), (255, 0, 255)][j],
                        width=max(3, W // 150))
        im.thumbnail((292, 292))
        sheet.paste(im, ((i % 4) * 300 + 4, (i // 4) * 300 + 4))
    sheet.save(M.OUT / "leafcrops_examples.png")


if __name__ == "__main__":
    tsc = main()
    spec = importlib.util.spec_from_file_location(
        "sel", Path(__file__).resolve().parent / "17_select_and_eval.py")
    SEL = importlib.util.module_from_spec(spec); spec.loader.exec_module(SEL)
    SEL.save_cms("leafcrops", tsc)
    print("STATUS: leafcrops complete.", flush=True)
