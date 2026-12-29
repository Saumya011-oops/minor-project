"""Inference service: validation -> preprocessing -> classifier -> severity.

The saved Keras models already contain MobileNetV2 `preprocess_input`, so the
model is fed raw 0-255 RGB at 224x224, exactly like training (src/02_train.py).
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
sys.path.insert(0, str(OUT))

# Inference on CPU: MobileNetV2 is tiny, and TF-Metal can stall inside a
# long-lived server on 8 GB machines (see project notes).
import tensorflow as tf  # noqa: E402

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

IMG_SIZE = (224, 224)
MAX_BYTES = 12 * 1024 * 1024
MIN_SIDE = 64
LOW_CONF = 0.60

# E4 = PlantVillage model continued on field data: best on real-world photos.
MODEL_CANDIDATES = [
    os.environ.get("MODEL_PATH", ""),
    str(OUT / "tomato_mobilenetv2_e4.keras"),
    str(OUT / "tomato_mobilenetv2_finetuned.keras"),
    str(OUT / "tomato_mobilenetv2.keras"),
]


class InputError(ValueError):
    """Raised for uploads we refuse, with a message safe to show the user."""


class Classifier:
    def __init__(self):
        self.class_names = json.loads((OUT / "class_names.json").read_text())
        path = next((p for p in MODEL_CANDIDATES if p and Path(p).exists()), None)
        if path is None:
            raise FileNotFoundError("No trained .keras model found in outputs/")
        self.model_path = Path(path)
        self.model = tf.keras.models.load_model(path, compile=False)
        self.metrics = self._load_metrics()
        # Warm-up so the first user request is not slow.
        self.model.predict(np.zeros((1, *IMG_SIZE, 3), np.float32), verbose=0)
        import severity_pipeline as sp  # reuse the M2 severity code verbatim

        self.sp = sp

    @staticmethod
    def _load_metrics():
        f = OUT / "metrics_m3.json"
        return json.loads(f.read_text()) if f.exists() else {}

    # ---- 1. validate + decode -------------------------------------------------
    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        if not data:
            raise InputError("The file is empty.")
        if len(data) > MAX_BYTES:
            raise InputError("Image is larger than 12 MB. Please upload a smaller photo.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError):
            raise InputError("That file is not a readable image (use JPG, PNG or WebP).")
        img = ImageOps.exif_transpose(img).convert("RGB")
        if min(img.size) < MIN_SIDE:
            raise InputError(f"Image is too small (minimum {MIN_SIDE}px on each side).")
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

    # ---- 3. predict -----------------------------------------------------------
    def predict(self, img: Image.Image):
        x = np.asarray(img.resize(IMG_SIZE, Image.BILINEAR), dtype=np.float32)[None]
        p = self.model.predict(x, verbose=0)[0]
        order = np.argsort(p)[::-1]
        top = [{"label": self.class_names[i], "confidence": float(p[i])} for i in order[:3]]
        entropy = float(-(p * np.log(p + 1e-9)).sum() / np.log(len(p)))
        return top, entropy

    # ---- 4. severity ----------------------------------------------------------
    def severity(self, img: Image.Image):
        rgb = np.asarray(img.resize(IMG_SIZE, Image.BILINEAR), dtype=np.uint8)
        leaf, lesion, pct, band = self.sp.severity_of(rgb)
        overlay = rgb.copy()
        overlay[~leaf] = (overlay[~leaf] * 0.25).astype(np.uint8)
        red = np.array([214, 58, 36], np.float32)
        overlay[lesion] = (overlay[lesion] * 0.35 + red * 0.65).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, "PNG")
        return {
            "percent": round(float(pct), 1),
            "band": band,
            "overlay": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        }

    def analyse(self, data: bytes):
        img = self.load_image(data)
        top, entropy = self.predict(img)
        best = top[0]
        healthy = best["label"].endswith("healthy")
        sev = self.severity(img)
        if healthy:
            sev["band"] = "None"
        warnings = self.quality_notes(img)
        if best["confidence"] < LOW_CONF:
            warnings.append(
                "The model is not confident. This usually means a field photo with clutter, "
                "or a leaf outside the 10 tomato classes. Retake close-up on one leaf."
            )
        return {
            "top": top,
            "healthy": healthy,
            "low_confidence": best["confidence"] < LOW_CONF,
            "uncertainty": round(entropy, 3),
            "severity": sev,
            "warnings": warnings,
            "image": img,
        }
