"""
Task 3/4 fix — teach the ResNet34 U-Net what a HEALTHY leaf looks like.

Problem: PlantSeg (the only human lesion masks) contains diseased photos only, so the
Task 3 U-Net always finds "lesions" — healthy leaves got ~31% severity in Task 4.

Fix: fine-tune the Task 3 ResNet34 U-Net on PlantSeg train (human masks) PLUS healthy
leaf photos with an EMPTY mask (no lesion anywhere):
  * field-TRAIN healthy photos (CCMT + PlantDoc; src/field_common split)
  * PlantVillage healthy photos from the TRAIN bucket of a fixed hash split
    (md5(file name) % 5 != 0); bucket 0 is held out and used only for evaluation
    (here and in src/25_severity.py).
Healthy images are resized to shorter side 512 (the U-Net's inference scale).

Selection (VAL only): score = PlantSeg-VAL Dice@0.5 - mean predicted-lesion fraction on
healthy VAL photos (field-VAL healthy + 60 held-out PV healthy).  Then threshold on
PlantSeg VAL and PlantSeg TEST scored once, as in Task 3.

Run:  ./venv/bin/python src/26_unet_healthy_ft.py [--epochs 25]
Out:  outputs/task3_unet_resnet34_hneg.pt, outputs/task3_resnet34_hneg_history.json,
      row "U-Net ResNet34 + healthy negatives" in outputs/task3_results.json
"""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import tv_tensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_common as SC

_spec = importlib.util.spec_from_file_location(
    "unet22", Path(__file__).resolve().parent / "22_unet_plantseg.py")
U = importlib.util.module_from_spec(_spec); sys.modules["unet22"] = U
_spec.loader.exec_module(U)

PV_DIR = SC.ROOT / "data" / "plantvillage_tomato"
HCACHE = SC.DATA / "_cache512_healthy"
HEALTHY = 9                     # index of Tomato___healthy in the class list
N_PV_TRAIN = 400
N_PV_VAL = 60
HEALTHY_PER_EPOCH = 240         # ~1/3 of each epoch is healthy photos
NAME = "U-Net ResNet34 + healthy negatives"


def pv_bucket(path):
    return int(hashlib.md5(Path(path).name.encode()).hexdigest(), 16) % 5


def pv_healthy(held_out):
    files = sorted((PV_DIR / "Tomato___healthy").glob("*"))
    return [str(f) for f in files if (pv_bucket(f) == 0) == held_out]


def pv_healthy_heldout_split():
    """Held-out PV healthy photos -> (60 used for checkpoint selection, the rest = test).
    Same order as main(): rng seeded with U.SEED shuffles the train list first."""
    rng = random.Random(U.SEED)
    rng.shuffle(pv_healthy(False))
    va = pv_healthy(True); rng.shuffle(va)
    return va[:N_PV_VAL], va[N_PV_VAL:]


def field_healthy(split):
    import field_common as F
    tr, va = F.load_field_split()
    items = {"train": tr, "val": va}[split] if split != "test" else F.field_test()
    return [x["path"] for x in items if x["allowed"] == [HEALTHY]]


def cache_healthy(paths):
    out = []
    for p in paths:
        c = HCACHE / (hashlib.md5(p.encode()).hexdigest()[:16] + ".png")
        if not c.exists():
            c.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(p).convert("RGB")
            r = U.SHORT / min(im.size)
            im = im.resize((max(32, round(im.width * r)), max(32, round(im.height * r))),
                           Image.BILINEAR)
            im.save(c)
        out.append(str(c))
    return out


class HealthyDS(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = np.asarray(Image.open(self.paths[i]).convert("RGB")).copy()
        img = tv_tensors.Image(torch.from_numpy(a).permute(2, 0, 1))
        msk = tv_tensors.Mask(torch.zeros((1,) + a.shape[:2], dtype=torch.uint8))
        img, msk = U.train_tf(img, msk)
        return U.norm(img), msk.float()


@torch.no_grad()
def healthy_fp(model, paths):
    """Mean fraction of the photo predicted as lesion (thr 0.5) on healthy photos."""
    fr = []
    for p in paths:
        im = Image.open(p)
        fr.append(float((U.predict_full(model, p, (im.height, im.width)) >= 0.5).mean()))
    return float(np.mean(fr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    torch.manual_seed(U.SEED); random.seed(U.SEED); np.random.seed(U.SEED)
    rng = random.Random(U.SEED)
    tag = "task3_resnet34_hneg"

    tr, va = U.cached("train"), U.cached("val")
    pv_tr = pv_healthy(False); rng.shuffle(pv_tr)
    pv_va = pv_healthy(True); rng.shuffle(pv_va)
    h_train = cache_healthy(field_healthy("train") + pv_tr[:N_PV_TRAIN])
    h_val = cache_healthy(field_healthy("val") + pv_va[:N_PV_VAL])
    print(f"[{tag}] healthy train {len(h_train)} (field {len(field_healthy('train'))} + PV "
          f"{N_PV_TRAIN}), healthy val {len(h_val)}", flush=True)

    seg_ds, h_ds = U.SegDS(tr, True), HealthyDS(h_train)
    model = U.make_model("resnet34")
    model.load_state_dict(torch.load(SC.OUT / "task3_unet_resnet34.pt", map_location="cpu"))
    model.to(U.DEV)

    def epoch_loader():
        idx = rng.sample(range(len(h_ds)), min(HEALTHY_PER_EPOCH, len(h_ds)))
        return DataLoader(ConcatDataset([seg_ds, Subset(h_ds, idx)]), batch_size=a.batch,
                          shuffle=True, drop_last=True, num_workers=4)

    steps = (len(seg_ds) + min(HEALTHY_PER_EPOCH, len(h_ds))) // a.batch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * steps; warm = steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.05 + 0.95 * 0.5 * (1 + math.cos(
                                                  math.pi * (s - warm) / max(1, total - warm))))
    vd0, fp0 = float(U.quick_val_dice(model, va)), healthy_fp(model, h_val)
    print(f"[{tag}] START (Task 3 model) val_dice {vd0:.4f} healthy_fp {fp0:.4f}", flush=True)
    best, hist, ck = vd0 - fp0, [{"epoch": 0, "val_dice@0.5": vd0, "healthy_fp": fp0}], \
        SC.OUT / f"{tag}_best.pt"
    torch.save(model.state_dict(), ck)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tl = 0; n = 0
        for x, y in epoch_loader():
            x, y = x.to(U.DEV), y.to(U.DEV)
            loss = U.seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item(); n += 1
        vd, fp = float(U.quick_val_dice(model, va)), healthy_fp(model, h_val)
        sc = vd - fp
        hist.append({"epoch": ep + 1, "train_loss": tl / n, "val_dice@0.5": vd,
                     "healthy_fp": fp, "score": sc, "sec": time.time() - t0})
        if sc > best:
            best = sc; torch.save(model.state_dict(), ck)
        print(f"[{tag}] EPOCH {ep+1} loss {tl/n:.4f} val_dice {vd:.4f} healthy_fp {fp:.4f} "
              f"score {sc:.4f} best {best:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        if U.DEV.type == "mps":
            torch.mps.empty_cache()

    model.load_state_dict(torch.load(ck, map_location="cpu"))
    vp, vg, _ = U.full_eval(model, "val")
    thr = SC.pick_threshold(vp, vg)
    tp_, tg, paths = U.full_eval(model, "test")
    res = SC.evaluate(tp_, tg, thr)
    for p, ip in zip(tp_, paths):
        SC.save_pred("resnet34_hneg", ip, p)
    best_ep = max(hist, key=lambda h: h["val_dice@0.5"] - h["healthy_fp"])["epoch"]
    SC.merge_result(NAME, {"model": "resnet34_hneg", "params_M": 24.4, "best_epoch": best_ep,
                           "train_data": f"PlantSeg train (451) + {len(h_train)} healthy photos "
                                         "(empty masks)",
                           "val": SC.evaluate(vp, vg, thr), "test": res,
                           "test_thr0.5": SC.evaluate(tp_, tg, 0.5),
                           "healthy_val_fp": hist[best_ep]["healthy_fp"]})
    torch.save(model.state_dict(), SC.OUT / "task3_unet_resnet34_hneg.pt")
    (SC.OUT / f"{tag}_history.json").write_text(json.dumps(
        {"epochs": a.epochs, "lr": a.lr, "best_epoch": best_ep, "threshold": thr,
         "healthy_train": len(h_train), "healthy_val": len(h_val), "history": hist}, indent=1))
    print(f"[{tag}] best epoch {best_ep}; TEST thr={thr} micro IoU {res['micro']['iou']:.4f} "
          f"Dice {res['micro']['dice']:.4f} P {res['micro']['precision']:.4f} "
          f"R {res['micro']['recall']:.4f}\nSTATUS: {tag} complete.", flush=True)


if __name__ == "__main__":
    main()
