"""
Field-accuracy Step 2 — stronger pretrained backbones in PyTorch (Apple MPS).

Same data, splits, label sets and selection rule as Step 1 (src/16 + src/17):
  train  : PV train split (outputs/pv_split.json) + field-TRAIN (outputs/field_split.json)
  select : field-VAL, evaluated after EVERY epoch (PyTorch has no tf-metal deadlock)
  test   : FIELD-TEST + PV-val, scored ONCE with the selected epoch (+/- TTA)

Recipe:
  * domain-balanced + class-balanced SAMPLING (WeightedRandomSampler):
      P(domain) = DOMAIN_W, within a domain P(item) ∝ count(class)^-CLASS_POW
  * set-valued NLL with label smoothing (CCMT "leaf blight" = {Early, Late})
  * AdamW, separate head LR, linear warmup + cosine decay, drop-path
  * fp16 autocast on MPS, gradient accumulation if BATCH > MICRO
  * augmentation: RandomResizedCrop(0.35-1), h/v flips, 90° rotations,
    colour jitter, blur, light grayscale, random erasing
  * full checkpoint every epoch -> resumable (python ... --arch X --resume)

Usage:
  ./venv/bin/python src/18_train_torch.py --arch convnext_tiny
  ./venv/bin/python src/18_train_torch.py --arch dinov2_vits --resume
  ./venv/bin/python src/18_train_torch.py --arch convnext_tiny --bench 30
  ./venv/bin/python src/18_train_torch.py --arch convnext_tiny --tag s3 --paste 0.5   # Step 3
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M
import field_common as F

ImageFile.LOAD_TRUNCATED_IMAGES = False

ARCHS = {
    # name: (timm id, backbone lr, head lr, drop_path)
    "convnext_tiny": ("convnext_tiny.fb_in22k_ft_in1k", 1e-4, 1e-3, 0.1),
    "dinov2_vits": ("vit_small_patch14_dinov2.lvd142m", 3e-5, 1e-3, 0.1),
    "efficientnetv2_s": ("tf_efficientnetv2_s.in21k_ft_in1k", 1e-4, 1e-3, 0.1),
}
DOMAIN_W = {"PV": 0.34, "PlantDoc": 0.22, "CCMT": 0.22, "PlantSeg": 0.22}
CLASS_POW = 0.7
SMOOTH = 0.1
WD = 0.05
IMG = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
K = M.NUM_CLASSES
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def mask_of(allowed):
    m = torch.zeros(K); m[list(allowed)] = 1; return m


class ImgDS(Dataset):
    def __init__(self, items, tf, paste=None):
        self.items, self.tf, self.paste = items, tf, paste

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        if self.paste is not None and it["domain"] == "PV" and it.get("cutout") \
                and random.random() < self.paste.p:
            img = self.paste(it["cutout"])
        else:
            img = Image.open(it["path"]).convert("RGB")
        return self.tf(img), mask_of(it["allowed"])


# --------------------------------------------------------------------------- #
# Step 3: paste PlantVillage leaf cut-outs onto real FIELD-TRAIN backgrounds
# --------------------------------------------------------------------------- #
CUT_DIR = M.ROOT / "data" / "pv_cutouts"
_REJ_FILE = M.OUT / "pv_cutouts_rejected.json"   # box-shaped masks (alpha fill > 0.88)
_REJ = ({str((M.ROOT / f).resolve()) for f in json.loads(_REJ_FILE.read_text())}
        if _REJ_FILE.exists() else set())


def cutout_of(pv_path):
    c = CUT_DIR / Path(pv_path).parent.name / (Path(pv_path).stem + ".webp")
    return str(c) if c.exists() and str(c.resolve()) not in _REJ else None


class Paster:
    """Composite one RGBA leaf onto a random field-TRAIN background crop.

    The leaf is large (its longer side 55-95% of the canvas) so it stays the
    labelled object; the background is a random crop of a real field photo
    (PlantDoc / CCMT / PlantSeg TRAIN only), blurred on 70% of samples like a
    phone's shallow depth of field. Leaf colour is pulled slightly towards the
    background's mean (lighting match); random rotation; soft drop shadow.
    """

    def __init__(self, bg_paths, p, canvas=288):
        self.bg, self.p, self.S = list(bg_paths), p, canvas

    def _background(self):
        S = self.S
        bg = Image.open(random.choice(self.bg)).convert("RGB")
        w, h = bg.size
        s = random.uniform(0.3, 1.0) * min(w, h)
        x0, y0 = random.uniform(0, w - s), random.uniform(0, h - s)
        bg = bg.crop((int(x0), int(y0), int(x0 + s), int(y0 + s))).resize((S, S), Image.BILINEAR)
        if random.random() < 0.7:
            bg = bg.filter(ImageFilter.GaussianBlur(random.uniform(1.0, 5.0)))
        return bg

    def __call__(self, cut_path):
        S = self.S
        bg = self._background()
        leaf = Image.open(cut_path).convert("RGBA")
        leaf = leaf.rotate(random.uniform(0, 360), resample=Image.BILINEAR, expand=True)
        bb = leaf.getbbox()
        if bb:
            leaf = leaf.crop(bb)
        side = random.uniform(0.55, 0.95) * S
        r = side / max(leaf.size)
        leaf = leaf.resize((max(8, int(leaf.width * r)), max(8, int(leaf.height * r))),
                           Image.BILINEAR)
        # lighting match: move leaf channel means part-way to the background's
        a = random.uniform(0.0, 0.35)
        rgb = np.asarray(leaf.convert("RGB"), np.float32)
        al = np.asarray(leaf.split()[-1], np.float32) / 255
        lm = (rgb * al[..., None]).sum((0, 1)) / max(al.sum(), 1)
        bm = np.asarray(bg, np.float32).mean((0, 1))
        rgb = np.clip(rgb * (1 + a * (bm / np.maximum(lm, 1) - 1)), 0, 255).astype(np.uint8)
        leaf = Image.fromarray(rgb); alpha = Image.fromarray((al * 255).astype(np.uint8))
        cx = random.uniform(0.3, 0.7) * S; cy = random.uniform(0.3, 0.7) * S
        x, y = int(cx - leaf.width / 2), int(cy - leaf.height / 2)
        if random.random() < 0.5:   # soft shadow
            sh = alpha.filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.45))
            dark = Image.new("RGB", leaf.size, (0, 0, 0))
            bg.paste(dark, (x + random.randint(3, 10), y + random.randint(3, 10)), sh)
        bg.paste(leaf, (x, y), alpha)
        return bg


train_tf = T.Compose([
    T.ToImage(),
    T.RandomResizedCrop(IMG, scale=(0.35, 1.0), ratio=(0.75, 1.33), antialias=True),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
    T.RandomGrayscale(p=0.05),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.2, scale=(0.02, 0.12)),
])
eval_tf = T.Compose([T.ToImage(), T.Resize((IMG, IMG), antialias=True),
                     T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


def readable(path):
    try:
        with Image.open(path) as im:
            im.convert("RGB")
        return True
    except Exception:
        return False


def build_train_items():
    pv = json.loads((M.OUT / "pv_split.json").read_text())["training"]
    items = [{"path": p, "allowed": [l], "domain": "PV"} for p, l in pv]
    ftrain, _ = F.load_field_split()
    bad = [t["path"] for t in ftrain if not readable(t["path"])]
    items += [t for t in ftrain if t["path"] not in bad]
    # sampling weights: domain share x within-domain class balance
    w = []
    by_dom = Counter(it["domain"] for it in items)
    cls_cnt = Counter((it["domain"], tuple(it["allowed"])) for it in items)
    raw = [cls_cnt[(it["domain"], tuple(it["allowed"]))] ** -CLASS_POW for it in items]
    dom_sum = Counter()
    for it, r in zip(items, raw):
        dom_sum[it["domain"]] += r
    w = [DOMAIN_W[it["domain"]] * r / dom_sum[it["domain"]] for it, r in zip(items, raw)]
    return items, w, dict(by_dom), bad


# --------------------------------------------------------------------------- #
# model / loss
# --------------------------------------------------------------------------- #
def make_model(arch, pretrained=True):
    import timm
    tid, _, _, dp = ARCHS[arch]
    return timm.create_model(tid, pretrained=pretrained, num_classes=K,
                             drop_path_rate=dp, img_size=IMG) if "vit" in tid else \
        timm.create_model(tid, pretrained=pretrained, num_classes=K, drop_path_rate=dp)


def set_loss(logits, mask):
    logp = torch.log_softmax(logits.float(), -1)
    set_nll = -torch.logsumexp(logp.masked_fill(mask == 0, -1e9), -1)
    uniform = -logp.mean(-1)
    return ((1 - SMOOTH) * set_nll + SMOOTH * uniform).mean()


@torch.no_grad()
def predict(model, items, tta=False, bs=64):
    model.eval()
    dl = DataLoader(ImgDS(items, eval_tf), batch_size=bs, num_workers=4,
                    persistent_workers=False)
    out = []
    for x, _ in dl:
        x = x.to(DEV)
        with torch.autocast("mps", dtype=torch.float16, enabled=DEV.type == "mps"):
            p = torch.softmax(model(x).float(), -1)
            if tta:
                p = p + torch.softmax(model(torch.flip(x, [3])).float(), -1)
                c = int(IMG * 0.85); o = (IMG - c) // 2
                xc = nn.functional.interpolate(x[:, :, o:o + c, o:o + c], size=(IMG, IMG),
                                               mode="bilinear", align_corners=False)
                p = p + torch.softmax(model(xc).float(), -1)
                p = p + torch.softmax(model(torch.flip(xc, [3])).float(), -1)
                p = p / 4
        out.append(p.cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps", type=int, default=500, help="optimizer steps / epoch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=32, help="micro-batch (grad accum)")
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit")
    ap.add_argument("--paste", type=float, default=0.0,
                    help="Step 3: prob. a PV sample is pasted onto a field background")
    ap.add_argument("--tag", default="s2", help="run prefix (s2, s3, ...)")
    a = ap.parse_args()
    torch.manual_seed(M.SEED); random.seed(M.SEED); np.random.seed(M.SEED)

    run = f"{a.tag}_{a.arch}"
    cdir = M.OUT / f"ckpt_{run}"; cdir.mkdir(exist_ok=True)
    items, w, counts, bad = build_train_items()
    paster = None
    if a.paste > 0:
        for it in items:
            if it["domain"] == "PV":
                it["cutout"] = cutout_of(it["path"])
        bgs = [it["path"] for it in items if it["domain"] != "PV"]   # field-TRAIN only
        paster = Paster(bgs, a.paste)
        print(f"[{run}] paste p={a.paste} cutouts="
              f"{sum(1 for it in items if it.get('cutout'))} backgrounds={len(bgs)}", flush=True)
    print(f"[{run}] device={DEV} train={counts} unreadable_dropped={len(bad)}", flush=True)
    _, val = F.load_field_split()
    val = [v for v in val if readable(v["path"])]

    accum = a.batch // a.micro
    total_steps = a.epochs * a.steps
    sampler = WeightedRandomSampler(w, num_samples=a.steps * a.batch, replacement=True)
    dl = DataLoader(ImgDS(items, train_tf, paster), batch_size=a.micro, sampler=sampler,
                    num_workers=6, persistent_workers=True, prefetch_factor=2,
                    drop_last=True)

    model = make_model(a.arch).to(DEV).to(memory_format=torch.channels_last)
    _, blr, hlr, _ = ARCHS[a.arch]
    head = [p for n, p in model.named_parameters() if n.startswith(("head", "fc", "classifier"))]
    hid = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in hid]
    opt = torch.optim.AdamW([{"params": body, "lr": blr}, {"params": head, "lr": hlr}],
                            weight_decay=WD)
    base = [blr, hlr]

    def lr_at(step):
        if step < a.warmup:
            return step / a.warmup
        t = (step - a.warmup) / max(1, total_steps - a.warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))

    scaler_enabled = False  # fp16 autocast on MPS without GradScaler is stable here
    start_ep, step, hist, best = 0, 0, [], {"val_acc_mean": -1}
    last = cdir / "last.pt"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start_ep, step, hist, best = ck["epoch"], ck["step"], ck["hist"], ck["best"]
        print(f"[{run}] resumed at epoch {start_ep} step {step}", flush=True)

    for ep in range(start_ep, a.epochs):
        model.train(); t0 = time.time(); run_loss = run_acc = n = 0
        opt.zero_grad(set_to_none=True)
        for i, (x, m) in enumerate(dl):
            x = x.to(DEV, non_blocking=True).to(memory_format=torch.channels_last)
            m = m.to(DEV)
            with torch.autocast("mps", dtype=torch.float16, enabled=DEV.type == "mps"):
                logits = model(x)
            loss = set_loss(logits, m) / accum
            loss.backward()
            run_loss += loss.item() * accum
            run_acc += m.gather(1, logits.argmax(1, keepdim=True)).mean().item()
            n += 1
            if (i + 1) % accum == 0:
                for g, b in zip(opt.param_groups, base):
                    g["lr"] = b * lr_at(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 50 == 0:
                    print(f"[{run}] ep {ep+1} step {step}/{total_steps} "
                          f"loss {run_loss/n:.4f} acc {run_acc/n:.4f} "
                          f"{(time.time()-t0)/(i+1)*accum:.2f}s/step", flush=True)
                if a.bench and step >= a.bench:
                    print(f"[{run}] BENCH {(time.time()-t0)/step:.3f} s/step, "
                          f"mps alloc {torch.mps.driver_allocated_memory()/1e9:.2f} GB", flush=True)
                    return
        # ---- per-epoch field-VAL ------------------------------------------
        pv_ = np.argmax(predict(model, val), 1)
        v = F.score_field(val, pv_)["FIELD"]
        rec = {"epoch": ep + 1, "train_loss": run_loss / n, "train_set_acc": run_acc / n,
               "val_acc_mean": v["field_acc_mean"], "val_f1_mean": v["field_f1_mean"],
               "val_acc_pooled": v["field_acc_pooled"], "sec": time.time() - t0}
        hist.append(rec)
        print(f"[{run}] EPOCH {ep+1} {json.dumps(rec)}", flush=True)
        torch.save(model.state_dict(), cdir / f"epoch_{ep+1:02d}.pt")
        if rec["val_acc_mean"] > best["val_acc_mean"]:
            best = dict(rec)
            torch.save(model.state_dict(), cdir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                    "step": step, "hist": hist, "best": best}, last)
        if DEV.type == "mps":
            torch.mps.empty_cache()

    # ---- final: selected epoch, TTA decided on VAL, scored once on TEST ----
    model.load_state_dict(torch.load(cdir / "best.pt", map_location="cpu"))
    v_tta = F.score_field(val, np.argmax(predict(model, val, tta=True), 1))["FIELD"]
    use_tta = v_tta["field_acc_mean"] > best["val_acc_mean"]
    test = F.field_test()
    t = F.score_field(test, np.argmax(predict(model, test, tta=use_tta), 1))
    pv = [{"path": p, "allowed": [l], "domain": "PV"}
          for p, l in json.loads((M.OUT / "pv_split.json").read_text())["validation"]]
    pv_acc = float(np.mean(np.argmax(predict(model, pv, tta=use_tta), 1)
                           == np.array([x["allowed"][0] for x in pv])))
    key = f"{run} (epoch_{best['epoch']:02d})" + (" +TTA" if use_tta else "")
    F.merge_result(key, {"tta": use_tta, "val": {"FIELD": v_tta if use_tta else
                                                 {k: best[k] for k in best}},
                         "test": F.strip_private(t), "pv_val_acc": pv_acc})
    (M.OUT / f"{run}_history.json").write_text(json.dumps({
        "arch": a.arch, "timm_id": ARCHS[a.arch][0], "epochs": a.epochs,
        "steps_per_epoch": a.steps, "batch": a.batch, "micro": a.micro,
        "backbone_lr": blr, "head_lr": hlr, "wd": WD, "smooth": SMOOTH,
        "domain_w": DOMAIN_W, "class_pow": CLASS_POW, "paste": a.paste, "train_counts": counts,
        "best": best, "tta_used": use_tta, "history": hist}, indent=1))
    torch.save(model.state_dict(), M.OUT / f"tomato_{run}.pt")
    print(f"[{run}] TEST {key}: field_acc_mean={t['FIELD']['field_acc_mean']:.4f} "
          f"pv_val={pv_acc:.4f}\nSTATUS: {run} complete.", flush=True)


if __name__ == "__main__":
    main()
