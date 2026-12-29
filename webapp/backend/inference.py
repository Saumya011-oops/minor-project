"""Inference service (final models): validate -> classify -> leaf + lesion masks -> severity.

  * Disease:  equal-weight ensemble of DINOv2-S and ConvNeXt-T (outputs/tomato_s4_*.pt),
              the best field model (78.1% mean on PlantDoc/CCMT/PlantSeg test, 99.2% lab).
  * Lesions:  ResNet34 U-Net fine-tuned with healthy photos
              (outputs/task3_unet_resnet34_hneg.pt, PlantSeg test Dice 71.5%).
  * Leaves:   SAM 2.1 hiera-small, point-prompted from the lesions (src/25_severity.py).
  * Severity: lesion area / leaf area x 100; 0% when the classifier says healthy.

The previous MobileNetV2 + colour-rule service is kept in inference_m1_mobilenet.py.
Classifier and U-Net run on the Apple GPU (MPS); SAM 2 runs on the CPU (steadier on 8 GB).
"""
import base64
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # SAM weights are cached: never wait on the network
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, SRC / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S2 = _load("s2", "18_train_torch.py")           # classifier architectures + preprocessing
SEV = _load("sev25", "25_severity.py")          # SAM 2 + U-Net severity

MAX_BYTES = 25 * 1024 * 1024     # phone photos; they are downscaled before analysis
MIN_SIDE = 64
LOW_CONF = 0.40       # chosen on field-VAL: 3.6% of photos fall below, and only 48% of those are right
CLASSIFIERS = {"dinov2_vits": OUT / "tomato_s4_dinov2_vits.pt",
               "convnext_tiny": OUT / "tomato_s4_convnext_tiny.pt"}
UNET = "resnet34_hneg"
MODEL_NAME = "DINOv2-S + ConvNeXt-T ensemble | U-Net ResNet34 + SAM 2"
OVERLAY_SIDE = 768
# severity classes (same as the Task 4 report)
BANDS = [(1, "Trace"), (10, "Low"), (25, "Moderate"), (50, "High"), (101, "Severe")]


class InputError(ValueError):
    """Raised for uploads we refuse, with a message safe to show the user."""


def band_for(pct):
    return next(name for lim, name in BANDS if pct < lim)


class Classifier:
    def __init__(self):
        self.class_names = json.loads((OUT / "class_names.json").read_text())
        assert self.class_names == list(S2.M.CLASS_NAMES)
        self.model_path = Path(MODEL_NAME)          # .name is stored with each prediction
        self.dev = S2.DEV
        self.models = []
        for arch, path in CLASSIFIERS.items():
            m = S2.make_model(arch, pretrained=False)
            m.load_state_dict(torch.load(path, map_location="cpu"))
            self.models.append(m.to(self.dev).eval())
        self.sev = SEV.Severity("cpu", UNET)
        self.lock = threading.Lock()                # one request at a time on the GPU
        self.metrics = self._load_metrics()
        self._warmup()

    def _warmup(self):
        img = Image.new("RGB", (320, 240), (60, 140, 60))
        with self.lock:
            self.predict(img)
            self._severity(img)

    @staticmethod
    def _load_metrics():
        def j(name):
            f = OUT / name
            return json.loads(f.read_text()) if f.exists() else {}
        fr, t3, t4 = j("field_results.json"), j("task3_results.json"), j("task4_summary.json")
        ens = next((v for k, v in fr.items() if "dino16+cnx16" in k), {})
        test = ens.get("test", {})
        seg = {n: r["test"]["micro"] for n, r in t3.items()}
        return {
            "classifier": {
                "lab": ens.get("pv_val_acc"),
                "field_mean": test.get("FIELD", {}).get("field_acc_mean"),
                "domains": {d: test[d]["accuracy"] for d in ("CCMT", "PlantSeg", "PlantDoc") if d in test},
                "baseline_field": 0.280,
            },
            "segmentation": [{"name": n, "dice": s["dice"], "iou": s["iou"]} for n, s in seg.items()],
            "severity": {k: t4.get("plantseg_test", {}).get(k) for k in ("mae", "class_within1", "n")}
                        | {"healthy_class0": {g: v["frac_class0"] for g, v in t4.get("healthy", {}).items()},
                           "leaf_iou": t4.get("pv_leaf_masks", {}).get("leaf_iou_mean")},
        }

    # ---- 1. validate + decode -------------------------------------------------
    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        if not data:
            raise InputError("The file is empty.")
        if len(data) > MAX_BYTES:
            raise InputError("Image is larger than 25 MB. Please upload a smaller photo.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise InputError("That file is not a readable image (use JPG, PNG or WebP).")
        img = ImageOps.exif_transpose(img).convert("RGB")
        if min(img.size) < MIN_SIDE:
            raise InputError(f"Image is too small (minimum {MIN_SIDE}px on each side).")
        if max(img.size) > 2048:                      # keeps SAM / U-Net time and memory bounded
            img.thumbnail((2048, 2048), Image.LANCZOS)
        return img

    # ---- 2. quality hints -----------------------------------------------------
    @staticmethod
    def quality_notes(img: Image.Image):
        import cv2

        g = np.asarray(img.convert("L").resize((256, 256)))
        notes = []
        if cv2.Laplacian(g, cv2.CV_64F).var() < 60:
            notes.append("Photo looks blurry: tap to focus and retake for a better result.")
        m = g.mean()
        if m < 55:
            notes.append("Photo is very dark: try natural daylight.")
        elif m > 215:
            notes.append("Photo is overexposed: avoid direct glare on the leaf.")
        return notes

    # ---- 3. disease -----------------------------------------------------------
    @torch.no_grad()
    def predict(self, img: Image.Image):
        x = S2.eval_tf(img)[None].to(self.dev)
        p = sum(torch.softmax(m(x).float(), -1) for m in self.models) / len(self.models)
        p = p[0].cpu().numpy()
        order = np.argsort(p)[::-1]
        top = [{"label": self.class_names[i], "confidence": float(p[i])} for i in order[:3]]
        entropy = float(-(p * np.log(p + 1e-9)).sum() / np.log(len(p)))
        return top, entropy

    # ---- 4. severity ----------------------------------------------------------
    def _severity(self, img: Image.Image):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        try:
            im = img.copy()
            im.thumbnail((SEV.MAX_SIDE, SEV.MAX_SIDE), Image.BILINEAR)
            im.save(tmp)
            return self.sev.run(tmp)
        finally:
            os.unlink(tmp)

    @staticmethod
    def overlay_png(r, healthy):
        rgb = r["rgb"].astype(np.float32) / 255
        leaf, les = r["leaf"], (r["lesion"] if not healthy else np.zeros_like(r["lesion"]))
        out = rgb * 0.35
        out[leaf] = rgb[leaf]
        out[les] = rgb[les] * 0.35 + np.array([0.84, 0.23, 0.14]) * 0.65
        edge = leaf ^ ndimage.binary_erosion(leaf, iterations=2)
        out[edge] = [0.98, 0.85, 0.25]
        im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
        im.thumbnail((OVERLAY_SIDE, OVERLAY_SIDE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def analyse(self, data: bytes):
        img = self.load_image(data)
        with self.lock:
            top, entropy = self.predict(img)
            best = top[0]
            healthy = best["label"].endswith("healthy")
            r = self._severity(img)
        pct = 0.0 if healthy else round(float(r["severity"]), 1)
        lab, n = ndimage.label(r["lesion"])
        spots = 0 if healthy or not n else int(
            (ndimage.sum(r["lesion"], lab, range(1, n + 1)) >= SEV.MIN_BLOB * r["lesion"].size).sum())
        sev = {
            "percent": pct,
            "band": "None" if healthy else band_for(pct),
            "leaves": len(r["leaves"]),
            "spots": spots,
            "leaf_area_frac": round(float(r["leaf_frac"]), 3),
            "overlay": self.overlay_png(r, healthy),
        }
        warnings = self.quality_notes(img)
        # "is this a leaf at all?"  plant-coloured share of the photo (<5% on only 0.4% of real
        # field test photos) or, for a disease call, almost no leaf and no damage found
        th = img.copy(); th.thumbnail((256, 256))
        plant_frac = float(SEV.plant_pixels(np.asarray(th)).mean())
        not_leaf = plant_frac < 0.05 or (not healthy and r["leaf_frac"] < 0.03 and pct < 1)
        low = best["confidence"] < LOW_CONF or not_leaf
        if not_leaf:
            warnings.append("We could not find a clear tomato leaf in this photo, so the result below "
                            "is not reliable. Photograph one tomato leaf close up.")
        elif low:
            warnings.append(
                "The model is not confident. This usually means a cluttered field photo, "
                "or a leaf outside the 10 tomato classes. Retake close-up on one leaf."
            )
        if not healthy and not not_leaf and r["leaf_frac"] < 0.03:
            warnings.append("Only a small leaf area was found, so the severity estimate is rough. "
                            "Move closer so the leaf fills more of the frame.")
        return {
            "top": top,
            "healthy": healthy,
            "low_confidence": low,
            "not_leaf": not_leaf,
            "uncertainty": round(entropy, 3),
            "severity": sev,
            "warnings": warnings,
            "image": img,
        }
