"""
Task 3 — evaluate the EXISTING lesion models on the same PlantSeg tomato test set
(TensorFlow; separate process from the PyTorch U-Nets).

  * Pseudo-label U-Net (Milestone 2, outputs/unet_lesion.keras): compact U-Net,
    128x128 input, trained on PlantVillage leaves with pseudo-masks from the
    unsupervised pipeline (no human labels).
  * Unsupervised pipeline (outputs/severity_pipeline.py: leaf_mask + lesion_mask),
    i.e. the pseudo-mask generator itself — binary output, no threshold.

Same protocol as src/22: threshold of the pseudo U-Net chosen on VAL (0.5 also
reported), TEST at original mask resolution (<=1024 px), IoU/Dice/P/R micro +
per-image. Results merged into outputs/task3_results.json.

Run: ./venv/bin/python src/23_pseudo_unet_eval.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import os
import tensorflow as tf
from PIL import Image

if os.environ.get("TF_CPU"):          # tiny model: CPU is fine, leaves the GPU free
    tf.config.set_visible_devices([], "GPU")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seg_common as SC

IMG = 128
SEV_SIDE = 256          # resolution the unsupervised pipeline runs at


def custom():
    def dice_loss(y_true, y_pred, eps=1e-6):
        return 0.0
    return {"dice_loss": dice_loss, "bce_dice": dice_loss}


def unet_probs(model, split):
    probs, gts, paths = [], [], []
    for ip, mp in SC.pairs(split):
        g = SC.load_gt(mp)
        x = np.asarray(Image.open(ip).convert("RGB").resize((IMG, IMG), Image.BILINEAR),
                       np.float32)[None] / 255.0
        p = model.predict(x, verbose=0)[0, :, :, 0]
        probs.append(SC.resize_prob(p, g.shape)); gts.append(g); paths.append(ip)
    return probs, gts, paths


def pipeline_masks(split, sev):
    probs, gts, paths = [], [], []
    for ip, mp in SC.pairs(split):
        g = SC.load_gt(mp)
        im = Image.open(ip).convert("RGB")
        im.thumbnail((SEV_SIDE, SEV_SIDE))
        rgb = np.asarray(im, np.uint8)
        try:
            leaf = sev.leaf_mask(rgb)
            les = sev.lesion_mask(rgb, leaf).astype(np.float32)
        except Exception as e:
            print(f"[pseudo] pipeline fail {ip}: {e}", flush=True)
            les = np.zeros(rgb.shape[:2], np.float32)
        probs.append(SC.resize_prob(les, g.shape)); gts.append(g); paths.append(ip)
    return probs, gts, paths


def main():
    model = tf.keras.models.load_model(SC.OUT / "unet_lesion.keras", compile=False)
    vp, vg, _ = unet_probs(model, "val")
    thr = SC.pick_threshold(vp, vg)
    tp, tg, paths = unet_probs(model, "test")
    res = SC.evaluate(tp, tg, thr)
    for p, ip in zip(tp, paths):
        SC.save_pred("pseudo_unet", ip, p)
    SC.merge_result("Pseudo-label U-Net (M2, PlantVillage pseudo-masks)", {
        "model": "pseudo_unet", "params_M": model.count_params() / 1e6,
        "train_data": "PlantVillage 800 leaves, pseudo-masks (no human labels)",
        "val": SC.evaluate(vp, vg, thr), "test": res, "test_thr0.5": SC.evaluate(tp, tg, 0.5)})
    print(f"[pseudo] U-Net TEST thr={thr} micro Dice {res['micro']['dice']:.4f} "
          f"IoU {res['micro']['iou']:.4f}", flush=True)

    spec = importlib.util.spec_from_file_location("sev", SC.OUT / "severity_pipeline.py")
    sev = importlib.util.module_from_spec(spec); spec.loader.exec_module(sev)
    tp, tg, paths = pipeline_masks("test", sev)
    res = SC.evaluate(tp, tg, 0.5)
    for p, ip in zip(tp, paths):
        SC.save_pred("unsupervised", ip, p)
    SC.merge_result("Unsupervised colour pipeline (M2 pseudo-mask generator)", {
        "model": "unsupervised", "params_M": 0.0,
        "train_data": "none (Lab colour thresholds)", "test": res, "test_thr0.5": res})
    print(f"[pseudo] pipeline TEST micro Dice {res['micro']['dice']:.4f} "
          f"IoU {res['micro']['iou']:.4f}\nSTATUS: pseudo eval complete.", flush=True)


if __name__ == "__main__":
    main()
