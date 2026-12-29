"""
Task 4 — disease SEVERITY = diseased area / leaf area x 100, with SAM 2 leaf masks.

Per image (longer side <= 1024 px):
  1. Lesion mask  — Task 3 ResNet34 U-Net (outputs/task3_unet_resnet34.pt),
                    threshold 0.35 (chosen on PlantSeg VAL in Task 3).
  2. Leaf mask    — SAM 2.1 (hiera-small) image predictor, PROMPTED WITH POINTS:
                    one positive point inside each lesion blob (the most interior
                    pixel), so SAM returns the leaf that carries that lesion.  Of
                    SAM's 3 candidate masks (part / sub-object / object) the largest
                    one with good predicted quality and < 90% of the frame is kept.
                    Images with no lesion get a point on the largest green region
                    (or the centre), so healthy leaves get a leaf mask too.
                    Leaf = union of these masks  OR  the lesion mask (lesions are leaf).
  3. Severity     — |lesion| / |leaf| x 100 for the image, and per leaf.
     Severity class: 0 (<1%), 1 (1-10%), 2 (10-25%), 3 (25-50%), 4 (>50%).

Evaluation (no data used for any choice here; all settings fixed in advance):
  A. Leaf-mask quality on PlantVillage lab photos, against the official PV
     "segmented" set (background removed) -> leaf IoU / Dice.
  B. Severity on the 133 PlantSeg tomato TEST photos: predicted severity vs a
     REFERENCE severity computed with the human lesion masks (SAM leaf mask
     prompted from the human lesions) -> MAE, Pearson r, class agreement.
  C. Visuals: PlantSeg test, PlantVillage lab, and real field photos from
     PlantDoc / CCMT test with the disease predicted by the best classifier
     (equal s4 DINOv2 + ConvNeXt ensemble, cached probabilities).

Run:  ./venv/bin/python src/25_severity.py [--quick]
Out:  outputs/task4_severity.csv, outputs/task4_summary.json, outputs/task4_report.md,
      outputs/task4_examples_plantseg.png, outputs/task4_examples_field.png,
      outputs/task4_examples_lab.png, outputs/task4_scatter.png
"""
import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_common as SC

_spec = importlib.util.spec_from_file_location(
    "unet22", Path(__file__).resolve().parent / "22_unet_plantseg.py")
U = importlib.util.module_from_spec(_spec); sys.modules["unet22"] = U
_spec.loader.exec_module(U)
_spec = importlib.util.spec_from_file_location(
    "hneg26", Path(__file__).resolve().parent / "26_unet_healthy_ft.py")
H = importlib.util.module_from_spec(_spec); sys.modules["hneg26"] = H
_spec.loader.exec_module(H)

SAM_ID = "facebook/sam2.1-hiera-small"
MAX_SIDE = 1024
LES_THR = 0.35
MIN_BLOB = 0.0005          # lesion blobs smaller than 0.05% of the frame get no prompt
MAX_PROMPTS = 12
MAX_LEAF = 0.90
BINS = [1, 10, 25, 50]
CLS_NAMES = ["0 (<1%)", "1 (1-10%)", "2 (10-25%)", "3 (25-50%)", "4 (>50%)"]
PV_SEG = SC.ROOT / "data" / "_pv_github" / "raw" / "segmented"
PV_DIR = SC.ROOT / "data" / "plantvillage_tomato"
OUT = SC.OUT


def clean(m, min_frac=0.003, hole_frac=0.01):
    """Remove SAM speckle: drop fragments < 0.3% of the frame, fill holes < 1%."""
    n_px = m.size
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        keep = np.zeros(n + 1, bool); keep[1:] = sizes >= min_frac * n_px
        if not keep.any():
            keep[1 + int(np.argmax(sizes))] = True
        m = keep[lab]
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(holes, lab, range(1, n + 1))
        small = np.zeros(n + 1, bool); small[1:] = sizes < hole_frac * n_px
        m = m | small[lab]
    return m


MIN_PLANT = 0.25    # >=25% of a leaf mask must be green/yellow-green


def plant_pixels(rgb):
    """Green-to-yellow-green, reasonably saturated pixels (HSV hue 40-160 deg)."""
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(np.int16)
    h, s_, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (h >= 28) & (h <= 113) & (s_ >= 51) & (v >= 40)


def sev_class(s):
    return int(np.searchsorted(BINS, s, side="right"))


def load_rgb(path):
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_SIDE:
        r = MAX_SIDE / max(im.size)
        im = im.resize((round(im.width * r), round(im.height * r)), Image.BILINEAR)
    return im


class Severity:
    def __init__(self, sam_dev, unet="resnet34_hneg"):
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.unet = U.make_model("resnet34")
        self.unet.load_state_dict(torch.load(OUT / f"task3_unet_{unet}.pt", map_location="cpu"))
        self.unet.to(U.DEV).eval()
        R = json.loads(SC.RESULTS.read_text())
        self.thr = next(r["test"]["threshold"] for r in R.values() if r["model"] == unet)
        self.sam = SAM2ImagePredictor.from_pretrained(SAM_ID, device=sam_dev)

    # ---- 1. lesions ------------------------------------------------------ #
    def lesion(self, path, shape):
        return U.predict_full(self.unet, path, shape) >= self.thr

    # ---- 2. leaves ------------------------------------------------------- #
    def prompts(self, les, rgb):
        H, W = les.shape
        pts = []
        lab, n = ndimage.label(les)
        if n:
            sizes = ndimage.sum(les, lab, range(1, n + 1))
            for i in np.argsort(-sizes):
                if sizes[i] < MIN_BLOB * H * W or len(pts) >= MAX_PROMPTS:
                    break
                comp = lab == i + 1
                dt = ndimage.distance_transform_edt(comp)
                y, x = np.unravel_index(np.argmax(dt), dt.shape)
                pts.append((x, y))
        if not pts:                         # healthy / no lesion: largest green region
            f = rgb.astype(np.float32)
            exg = 2 * f[..., 1] - f[..., 0] - f[..., 2]
            g = ndimage.binary_opening(exg > 20, iterations=2)
            lab, n = ndimage.label(g)
            if n:
                sizes = ndimage.sum(g, lab, range(1, n + 1))
                comp = lab == 1 + int(np.argmax(sizes))
                dt = ndimage.distance_transform_edt(comp)
                y, x = np.unravel_index(np.argmax(dt), dt.shape)
                pts.append((x, y))
            else:
                pts.append((W // 2, H // 2))
        return pts

    @torch.inference_mode()
    def leaves(self, rgb, pts, les):
        """Returns list of per-prompt leaf masks (bool HxW), skipping prompts that
        fall inside an already-found leaf."""
        H, W = rgb.shape[:2]
        self.sam.set_image(rgb)
        plant = plant_pixels(rgb)
        out, rejected = [], []
        for x, y in pts:
            if any(m[y, x] for m in out) or any(m[y, x] for m in rejected):
                continue
            ms, sc, _ = self.sam.predict(point_coords=np.array([[x, y]], np.float32),
                                         point_labels=np.array([1]), multimask_output=True)
            ms = ms.astype(bool)
            areas = ms.reshape(3, -1).mean(1)
            ok = [i for i in range(3) if areas[i] < MAX_LEAF and sc[i] >= 0.6]
            if not ok:
                ok = [int(np.argmax(sc))]
            i = max(ok, key=lambda k: areas[k])
            m = ms[i]
            if les is not None and m.sum() and (m & les).sum() > 0.95 * m.sum():
                # SAM returned only the lesion; take the next larger candidate if any
                bigger = [k for k in range(3) if areas[k] > areas[i] and areas[k] < MAX_LEAF]
                if bigger:
                    m = ms[min(bigger, key=lambda k: areas[k])]
            m = clean(m)
            # a leaf must be plant-coloured (rejects board / soil / cloth / hands that
            # SAM returns when a false-positive lesion sits on the background)
            (out if plant[m].mean() >= MIN_PLANT else rejected).append(m)
        return out

    def run(self, path, lesion_override=None):
        im = load_rgb(path)
        rgb = np.asarray(im)
        les = self.lesion(path, rgb.shape[:2]) if lesion_override is None else lesion_override
        pts = self.prompts(les, rgb)
        lv = self.leaves(rgb, pts, les)
        if not lv:                                    # every prompt hit background
            lv = self.leaves(rgb, self.prompts(np.zeros_like(les), rgb), None)
        leaf_u = np.zeros(les.shape, bool)
        for m in lv:
            leaf_u |= m
        if lesion_override is None:
            # keep only lesion blobs that touch an accepted leaf
            lab, n = ndimage.label(les)
            if n:
                near = ndimage.binary_dilation(leaf_u, iterations=3)
                hit = np.zeros(n + 1, bool)
                hit[np.unique(lab[near & les])] = True; hit[0] = False
                les = hit[lab]
        leaf = leaf_u | les
        sev = 100.0 * les.sum() / max(leaf.sum(), 1)
        per_leaf = []
        for m in lv:
            mm = m | (les & m)
            per_leaf.append(100.0 * (les & m).sum() / max(mm.sum(), 1))
        return {"rgb": rgb, "lesion": les, "leaf": leaf, "leaves": lv, "pts": pts,
                "severity": float(sev), "per_leaf": per_leaf,
                "leaf_frac": float(leaf.mean()), "lesion_frac": float(les.mean())}


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def overlay(r):
    rgb = r["rgb"].astype(np.float32) / 255
    out = rgb * 0.55
    leaf, les = r["leaf"], r["lesion"]
    out[leaf] = rgb[leaf] * 0.75 + np.array([0.1, 0.55, 0.1]) * 0.25
    out[les] = rgb[les] * 0.35 + np.array([1.0, 0.1, 0.1]) * 0.65
    edge = leaf ^ ndimage.binary_erosion(leaf, iterations=2)
    out[edge] = [1.0, 1.0, 0.2]
    return np.clip(out, 0, 1)


def grid(rows, path, cols_titles=("photo", "leaf (SAM 2) + lesion (U-Net)")):
    n = len(rows)
    fig, axs = plt.subplots(n, len(cols_titles), figsize=(3.3 * len(cols_titles), 2.9 * n))
    axs = np.atleast_2d(axs)
    for i, (panels, label) in enumerate(rows):
        for j, arr in enumerate(panels):
            ax = axs[i, j]; ax.imshow(arr); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(cols_titles[j], fontsize=9)
        axs[i, -1].set_xlabel(label, fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=105); plt.close(fig)


# --------------------------------------------------------------------------- #
# A. leaf masks vs PlantVillage segmented set
# --------------------------------------------------------------------------- #
def pv_leaf_gt(pv_path):
    p = Path(pv_path)
    seg = PV_SEG / p.parent.name / (p.stem + "_final_masked.jpg")
    if not seg.exists():
        return None
    s = np.asarray(Image.open(seg).convert("RGB").resize(Image.open(p).size))
    m = ndimage.binary_opening(s.max(-1) > 18, iterations=2)
    lab, n = ndimage.label(m)
    if not n:
        return None
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = ndimage.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
    return m if m.mean() >= 0.08 else None


def eval_pv(S, n):
    rng = random.Random(0)
    files = [f for f in sorted(PV_DIR.rglob("*.[jJ][pP]*[gG]")) if H.pv_bucket(f) == 0]
    rng.shuffle(files)
    res, vis = [], []
    for f in files:
        if len(res) >= n:
            break
        gt = pv_leaf_gt(f)
        if gt is None:
            continue
        r = S.run(str(f))
        if r["leaf"].shape != gt.shape:
            gt = np.asarray(Image.fromarray(gt).resize(r["leaf"].shape[::-1], Image.NEAREST))
        tp = (r["leaf"] & gt).sum(); fp = (r["leaf"] & ~gt).sum(); fn = (~r["leaf"] & gt).sum()
        res.append(SC.scores(tp, fp, fn) | {"path": str(f), "severity": r["severity"]})
        if len(vis) < 6:
            vis.append(([r["rgb"], gt, overlay(r)],
                        f"{f.parent.name.replace('Tomato___', '')[:22]} | leaf IoU "
                        f"{res[-1]['iou']*100:.0f}% | severity {r['severity']:.1f}%"))
    vis = [([p[0], np.stack([p[1]] * 3, -1).astype(float), p[2]], l) for p, l in vis]
    grid(vis, OUT / f"task4_examples_lab{SUFFIX}.png",
         ("PlantVillage photo", "leaf ground truth (PV segmented set)", "SAM 2 leaf + U-Net lesion"))
    return {"n": len(res), "leaf_iou_mean": float(np.mean([r["iou"] for r in res])),
            "leaf_dice_mean": float(np.mean([r["dice"] for r in res])),
            "leaf_iou_median": float(np.median([r["iou"] for r in res])),
            "frac_iou_ge_0.8": float(np.mean([r["iou"] >= 0.8 for r in res])),
            "n_healthy": sum("healthy" in r["path"] for r in res),
            "severity_healthy_mean": float(np.mean([r["severity"] for r in res
                                                    if "healthy" in r["path"]] or [np.nan])),
            "severity_diseased_mean": float(np.mean([r["severity"] for r in res
                                                     if "healthy" not in r["path"]]))}


# --------------------------------------------------------------------------- #
# B. PlantSeg test: predicted vs reference severity
# --------------------------------------------------------------------------- #
def eval_plantseg(S, limit=None):
    pairs = SC.pairs("test")[:limit]
    rows, vis_pool = [], []
    t0 = time.time()
    for k, (ip, mp) in enumerate(pairs):
        im = load_rgb(ip)
        gt = np.asarray(Image.open(mp).convert("L").resize(im.size, Image.NEAREST)) > 127
        pr = S.run(ip)
        rf = S.run(ip, lesion_override=gt)
        rows.append({"image": Path(ip).name, "disease": Path(ip).stem.rsplit("_", 1)[0],
                     "pred_severity": round(pr["severity"], 2),
                     "ref_severity": round(rf["severity"], 2),
                     "pred_class": sev_class(pr["severity"]), "ref_class": sev_class(rf["severity"]),
                     "n_leaves": len(pr["leaves"]), "leaf_frac": round(pr["leaf_frac"], 3)})
        vis_pool.append((ip, gt, pr, rf))
        if (k + 1) % 10 == 0 or k + 1 == len(pairs):
            el = time.time() - t0
            print(f"[plantseg] {k+1}/{len(pairs)} {el/(k+1):.2f}s/img "
                  f"eta {el/(k+1)*(len(pairs)-k-1)/60:.1f} min", flush=True)
        if len(vis_pool) > 40:            # keep memory bounded on 8 GB
            vis_pool = vis_pool[::2]
    p = np.array([r["pred_severity"] for r in rows]); q = np.array([r["ref_severity"] for r in rows])
    pc = np.array([r["pred_class"] for r in rows]); qc = np.array([r["ref_class"] for r in rows])
    summ = {"n": len(rows), "mae": float(np.abs(p - q).mean()),
            "median_ae": float(np.median(np.abs(p - q))),
            "pearson_r": float(np.corrcoef(p, q)[0, 1]) if len(rows) > 2 else None,
            "class_exact": float((pc == qc).mean()), "class_within1": float((np.abs(pc - qc) <= 1).mean()),
            "mean_pred": float(p.mean()), "mean_ref": float(q.mean())}
    cm = np.zeros((5, 5), int)
    for a, b in zip(qc, pc):
        cm[a, b] += 1
    summ["class_confusion_ref_rows_pred_cols"] = cm.tolist()

    # figures
    rng = random.Random(1)
    ex = rng.sample(vis_pool, min(6, len(vis_pool)))
    vrows = []
    for ip, gt, pr, rf in ex:
        vrows.append(([pr["rgb"], overlay(rf), overlay(pr)],
                      f"{Path(ip).stem[:28]} | ref {rf['severity']:.1f}% | pred {pr['severity']:.1f}%"))
    grid(vrows, OUT / f"task4_examples_plantseg{SUFFIX}.png",
         ("PlantSeg photo", "reference (human lesion mask)", "predicted (U-Net lesion)"))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.scatter(q, p, s=14, alpha=0.7, color="#2a7fb8")
    lim = max(5, float(max(p.max(), q.max())) * 1.05)
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("reference severity % (human lesion mask)")
    ax.set_ylabel("predicted severity % (U-Net)")
    ax.set_title(f"PlantSeg test (n={len(rows)}): MAE {summ['mae']:.1f} pts, r={summ['pearson_r']:.2f}",
                 fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(OUT / f"task4_scatter{SUFFIX}.png", dpi=130); plt.close(fig)
    return summ, rows


# --------------------------------------------------------------------------- #
# C. real field photos (PlantDoc / CCMT test) + classifier label
# --------------------------------------------------------------------------- #
def field_demo(S, n_per=4):
    import field_common as F
    import m3_common as M
    items = F.field_test()
    z = np.load(OUT / "_ens_probs.npz")
    P = (z["s4_dinov2_vits|test|0"] + z["s4_convnext_tiny|test|0"]) / 2
    assert len(P) == len(items), (len(P), len(items))
    rng = random.Random(3)
    rows, out = [], []
    for dom in ["PlantDoc", "CCMT"]:
        idx = [i for i, it in enumerate(items) if it["domain"] == dom]
        for i in rng.sample(idx, n_per):
            it = items[i]
            r = S.run(it["path"])
            pred = int(P[i].argmax())
            name = F.SHORT[pred]
            ok = pred in it["allowed"]
            sev = 0.0 if "healthy" in name.lower() else r["severity"]
            out.append({"domain": dom, "path": it["path"], "predicted_disease": name,
                        "confidence": round(float(P[i].max()), 3), "correct": ok,
                        "severity": round(sev, 2), "raw_lesion_severity": round(r["severity"], 2)})
            rows.append(([r["rgb"], overlay(r)],
                         f"{dom} | {name} ({P[i].max()*100:.0f}%{'' if ok else ', WRONG'}) | "
                         f"severity {sev:.1f}%"))
    grid(rows, OUT / f"task4_examples_field{SUFFIX}.png",
         ("field photo", "leaf (SAM 2) + lesion (U-Net)"))
    return out


# --------------------------------------------------------------------------- #
# D. false severity on HEALTHY photos never used for training or selection
# --------------------------------------------------------------------------- #
def eval_healthy(S, limit=None):
    _, pv_test = H.pv_healthy_heldout_split()
    groups = {"field TEST healthy (PlantDoc+CCMT)": H.field_healthy("test"),
              "PlantVillage healthy (held out)": pv_test[:60]}
    out, vis = {}, []
    for g, paths in groups.items():
        sev = []
        for p in paths[:limit]:
            r = S.run(p)
            sev.append(r["severity"])
            if len(vis) < 3 or (g.startswith("Plant") and len(vis) < 6):
                vis.append(([r["rgb"], overlay(r)], f"{g.split(' (')[0]} | severity {r['severity']:.1f}%"))
        sev = np.array(sev)
        out[g] = {"n": len(sev), "mean_severity": float(sev.mean()),
                  "median_severity": float(np.median(sev)),
                  "frac_class0": float((sev < 1).mean()), "frac_below10": float((sev < 10).mean())}
        print(f"[healthy] {g}: {json.dumps(out[g])}", flush=True)
    grid(vis, OUT / f"task4_examples_healthy{SUFFIX}.png",
         ("healthy photo", "leaf (SAM 2) + lesion (U-Net)"))
    return out


SUFFIX = ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="5 images per part (smoke test)")
    ap.add_argument("--sam-device", default="cpu")
    ap.add_argument("--unet", default="resnet34_hneg", choices=["resnet34", "resnet34_hneg"])
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = "" if a.unet == "resnet34_hneg" else "_base"
    t0 = time.time()
    S = Severity(a.sam_device, a.unet)
    print(f"[task4] models loaded ({time.time()-t0:.0f}s) unet={U.DEV} sam={a.sam_device}", flush=True)
    ps, rows = eval_plantseg(S, 5 if a.quick else None)
    print("[task4] PlantSeg severity:", json.dumps({k: v for k, v in ps.items()
                                                   if not k.startswith("class_conf")}), flush=True)
    pv = eval_pv(S, 5 if a.quick else 60)
    print("[task4] PV leaf masks:", json.dumps(pv), flush=True)
    fd = field_demo(S, 2 if a.quick else 4)
    hl = eval_healthy(S, 3 if a.quick else None)
    with open(OUT / f"task4_severity{SUFFIX}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"unet": a.unet, "plantseg_test": ps, "pv_leaf_masks": pv, "field_demo": fd,
               "healthy": hl,
               "settings": {"sam": SAM_ID, "lesion_thr": S.thr, "max_side": MAX_SIDE,
                            "classes": CLS_NAMES}}
    (OUT / f"task4_summary{SUFFIX}.json").write_text(json.dumps(summary, indent=1))
    cm = ps["class_confusion_ref_rows_pred_cols"]
    L = ["# Task 4 — Disease severity with SAM 2 leaf masks\n",
         "Severity = diseased area / leaf area x 100. Lesions: Task 3 ResNet34 U-Net "
         f"({a.unet}, thr {S.thr}). Leaves: SAM 2.1 hiera-small prompted with a point inside each lesion "
         "(largest good-quality mask < 90% of the frame); leaf = SAM leaves + lesions.\n",
         f"## Severity on PlantSeg tomato TEST ({ps['n']} photos)\n",
         "Reference = same SAM leaf method, but with the HUMAN lesion mask.\n",
         "| MAE (pts) | Median abs. error | Pearson r | Class exact | Class within 1 | Mean pred | Mean ref |",
         "|---|---|---|---|---|---|---|",
         f"| {ps['mae']:.1f} | {ps['median_ae']:.1f} | {ps['pearson_r']:.2f} | "
         f"{ps['class_exact']*100:.0f}% | {ps['class_within1']*100:.0f}% | "
         f"{ps['mean_pred']:.1f}% | {ps['mean_ref']:.1f}% |", "",
         "Severity classes: " + ", ".join(CLS_NAMES) + ". Rows = reference, cols = predicted:\n",
         "| ref \\ pred | " + " | ".join(str(i) for i in range(5)) + " |",
         "|---|" + "---|" * 5]
    L += [f"| {i} | " + " | ".join(str(v) for v in cm[i]) + " |" for i in range(5)]
    L += ["", f"## SAM 2 leaf masks vs PlantVillage segmented set ({pv['n']} lab photos)\n",
          f"Mean leaf IoU {pv['leaf_iou_mean']*100:.1f}%, Dice {pv['leaf_dice_mean']*100:.1f}%, "
          f"median IoU {pv['leaf_iou_median']*100:.1f}%, IoU >= 80% on "
          f"{pv['frac_iou_ge_0.8']*100:.0f}% of photos. Mean predicted severity on the "
          f"{pv['n_healthy']} healthy lab leaves {pv['severity_healthy_mean']:.1f}% "
          f"(should be ~0), on diseased ones {pv['severity_diseased_mean']:.1f}%.", "",
          "## Field photos (PlantDoc / CCMT test): disease + severity\n",
          "| Domain | Predicted disease | Conf. | Correct | Severity |", "|---|---|---|---|---|"]
    L += [f"| {d['domain']} | {d['predicted_disease']} | {d['confidence']*100:.0f}% | "
          f"{'yes' if d['correct'] else 'no'} | {d['severity']:.1f}% |" for d in fd]
    L += ["", "## Healthy photos (should be ~0% severity; never used for training/selection)\n",
          "| Set | n | Mean severity | Median | Class 0 (<1%) | Below 10% |", "|---|---|---|---|---|---|"]
    L += [f"| {g} | {v['n']} | {v['mean_severity']:.1f}% | {v['median_severity']:.1f}% | "
          f"{v['frac_class0']*100:.0f}% | {v['frac_below10']*100:.0f}% |" for g, v in hl.items()]
    L += ["", "Figures: task4_examples_plantseg.png, task4_scatter.png, task4_examples_lab.png, "
          "task4_examples_field.png. Per-image values: task4_severity.csv."]
    (OUT / f"task4_report{SUFFIX}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"STATUS: task4 complete ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
