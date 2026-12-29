"""
Task 3 — lesion segmentation U-Nets on PlantSeg tomato (PyTorch, Apple MPS).

Two models, same data / loss / schedule / augmentation:
  basic     : classic U-Net (4 down / 4 up, 16-256 channels, BatchNorm), from scratch
              (32-512 did not fit 8 GB unified memory at 384 px, batch 8)
  resnet34  : U-Net with an ImageNet-pretrained ResNet34 encoder
              (segmentation_models_pytorch.Unet)

Data  : data/plantseg_tomato  train 451 / val 73 / test 133 (human lesion masks)
        images cached once at shorter side 512 px (data/plantseg_tomato/_cache512)
Train : fp32, NCHW on MPS (measured: channels_last 3x slower, fp16 no gain);
        random-resized 384x384 crops, flips, 90° rotations, colour jitter;
        loss = BCE + soft Dice; AdamW + warmup + cosine; best epoch by VAL Dice.
Eval  : threshold chosen on VAL; TEST scored once at original mask resolution
        (<=1024 px), hflip TTA; IoU, Dice, precision, recall (micro + per-image).

Run:  ./venv/bin/python src/22_unet_plantseg.py --model basic
      ./venv/bin/python src/22_unet_plantseg.py --model resnet34
      ./venv/bin/python src/22_unet_plantseg.py --model resnet34 --bench 20
Out:  outputs/task3_unet_<model>.pt, outputs/task3_<model>_history.json,
      outputs/task3_results.json (merged), outputs/task3_preds/<model>/*.png
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_common as SC

SEED = 42
CROP = 384
SHORT = 512
CACHE = SC.DATA / "_cache512"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
LR = {"basic": 1e-3, "resnet34": 3e-4}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def cached(split):
    """Resize every pair once to shorter side 512 (training speed)."""
    out = []
    for ip, mp in SC.pairs(split):
        ci = CACHE / split / "images" / Path(ip).name
        cm = CACHE / split / "masks" / Path(mp).name
        if not (ci.exists() and cm.exists()):
            ci.parent.mkdir(parents=True, exist_ok=True); cm.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(ip).convert("RGB"); m = Image.open(mp).convert("L")
            r = SHORT / min(im.size)
            if r < 1:
                sz = (round(im.width * r), round(im.height * r))
                im = im.resize(sz, Image.BILINEAR); m = m.resize(sz, Image.NEAREST)
            im.save(ci); m.save(cm)
        out.append((str(ci), str(cm)))
    return out


train_tf = T.Compose([
    T.RandomResizedCrop(CROP, scale=(0.3, 1.0), ratio=(0.75, 1.33), antialias=True),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
    T.ColorJitter(0.3, 0.3, 0.3, 0.03),
])
norm = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


class SegDS(Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, mp = self.items[i]
        img = tv_tensors.Image(torch.from_numpy(
            np.asarray(Image.open(ip).convert("RGB")).copy()).permute(2, 0, 1))
        msk = tv_tensors.Mask(torch.from_numpy(
            (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.uint8))[None])
        if self.train:
            img, msk = train_tf(img, msk)
        return norm(img), msk.float()


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                         nn.ReLU(inplace=True))


class BasicUNet(nn.Module):
    """Ronneberger-style U-Net (BatchNorm, bilinear-free transposed-conv up path)."""

    def __init__(self, ch=(16, 32, 64, 128, 256)):
        super().__init__()
        self.down = nn.ModuleList([block(3 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2)
                                 for i in range(len(ch) - 1, 0, -1)])
        self.dec = nn.ModuleList([block(ch[i - 1] * 2, ch[i - 1])
                                  for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                skips.append(x); x = Fn.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x); x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


def make_model(name):
    if name == "basic":
        return BasicUNet()
    import segmentation_models_pytorch as smp
    return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)


def seg_loss(logits, y):
    logits = logits.float()
    bce = Fn.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3)); den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    return bce + dice.mean()


# --------------------------------------------------------------------------- #
# inference on a full image (any size)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_full(model, img_path, out_shape):
    """Returns lesion probability map at out_shape (H, W). Inference at shorter
    side 512 (longer side <= 1024), padded to /32, hflip TTA."""
    model.eval()
    im = Image.open(img_path).convert("RGB")
    r = min(SHORT / min(im.size), 1024 / max(im.size))
    sz = (max(32, round(im.width * r)), max(32, round(im.height * r)))
    im = im.resize(sz, Image.BILINEAR)
    x = norm(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))[None]
    H, W = x.shape[2:]
    ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
    x = Fn.pad(x, (0, pw, 0, ph), mode="reflect").to(DEV)
    p = torch.sigmoid(model(x)) + torch.sigmoid(model(torch.flip(x, [3]))).flip(3)
    p = (p / 2)[0, 0, :H, :W].float().cpu().numpy()
    return SC.resize_prob(p, out_shape)


def full_eval(model, split):
    probs, gts, paths = [], [], []
    for ip, mp in SC.pairs(split):
        g = SC.load_gt(mp)
        probs.append(predict_full(model, ip, g.shape)); gts.append(g); paths.append(ip)
    return probs, gts, paths


@torch.no_grad()
def quick_val_dice(model, items):
    """Fast VAL Dice (cached 512 px, thr 0.5) for epoch selection."""
    model.eval()
    tp = fp = fn = 0
    for ip, mp in items:
        g = np.asarray(Image.open(mp).convert("L")) > 127
        p = predict_full(model, ip, g.shape) >= 0.5
        tp += (p & g).sum(); fp += (p & ~g).sum(); fn += (~p & g).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["basic", "resnet34"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    tag = f"task3_{a.model}"

    tr, va = cached("train"), cached("val")
    dl = DataLoader(SegDS(tr, True), batch_size=a.batch, shuffle=True, drop_last=True,
                    num_workers=4, persistent_workers=True)
    model = make_model(a.model).to(DEV)   # NCHW: channels_last is ~3x SLOWER on MPS here
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR[a.model], weight_decay=1e-4)
    total = a.epochs * len(dl); warm = min(200, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.02 + 0.98 * 0.5 * (1 + math.cos(
                                                  math.pi * (s - warm) / max(1, total - warm))))
    print(f"[{tag}] device={DEV} params={n_par/1e6:.1f}M train={len(tr)} val={len(va)} "
          f"steps/epoch={len(dl)} epochs={a.epochs}", flush=True)

    best, hist, step, ck = -1, [], 0, SC.OUT / f"{tag}_best.pt"
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tl = 0
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV)
            out = model(x)                 # fp32: fp16 autocast gave no speed-up on MPS
            loss = seg_loss(out, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item(); step += 1
            if a.bench and step == a.bench:
                if DEV.type == "mps":
                    torch.mps.synchronize()
                print(f"[{tag}] BENCH {(time.time()-t0)/step:.3f} s/step", flush=True)
                return
        vd = float(quick_val_dice(model, va))
        hist.append({"epoch": ep + 1, "train_loss": tl / len(dl), "val_dice@0.5": vd,
                     "sec": time.time() - t0})
        if vd > best:
            best = vd; torch.save(model.state_dict(), ck)
        print(f"[{tag}] EPOCH {ep+1} loss {tl/len(dl):.4f} val_dice {vd:.4f} best {best:.4f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        if DEV.type == "mps":
            torch.mps.empty_cache()

    # ---- final: best epoch, threshold on VAL, TEST once ----
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    vp, vg, _ = full_eval(model, "val")
    thr = SC.pick_threshold(vp, vg)
    val_res = SC.evaluate(vp, vg, thr)
    tp_, tg, paths = full_eval(model, "test")
    res = SC.evaluate(tp_, tg, thr)
    res05 = SC.evaluate(tp_, tg, 0.5)
    for p, ip in zip(tp_, paths):
        SC.save_pred(a.model, ip, p)
    best_ep = max(hist, key=lambda h: h["val_dice@0.5"])["epoch"]
    name = {"basic": "Basic U-Net (scratch)", "resnet34": "U-Net ResNet34 (ImageNet)"}[a.model]
    SC.merge_result(name, {"model": a.model, "params_M": n_par / 1e6, "best_epoch": best_ep,
                           "train_data": "PlantSeg tomato train (451, human masks)",
                           "val": val_res, "test": res, "test_thr0.5": res05})
    torch.save(model.state_dict(), SC.OUT / f"task3_unet_{a.model}.pt")
    (SC.OUT / f"{tag}_history.json").write_text(json.dumps(
        {"epochs": a.epochs, "batch": a.batch, "lr": LR[a.model], "crop": CROP,
         "best_epoch": best_ep, "threshold": thr, "history": hist}, indent=1))
    print(f"[{tag}] TEST thr={thr} micro IoU {res['micro']['iou']:.4f} Dice "
          f"{res['micro']['dice']:.4f} P {res['micro']['precision']:.4f} R "
          f"{res['micro']['recall']:.4f} | mean-img Dice {res['mean_per_image']['dice']:.4f}"
          f"\nSTATUS: {tag} complete.", flush=True)


if __name__ == "__main__":
    main()
