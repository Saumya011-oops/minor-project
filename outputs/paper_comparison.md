# Our results vs the two reference papers

## The papers
- **Xiang et al. 2025, Appl. Sci. 15:4864** — improved YOLOv7 + U-Net (CBAM, depthwise convs).
  Self-built dataset of 10,000 photos (rice, wheat, corn, cucumber + healthy), taken with one
  camera in one region under "controlled environmental conditions". Random 70/20/10 split, so
  train and test come from the **same source**. Reported: detection precision 97.49%, mAP 96.91%,
  U-Net **Dice 91.76%** (88.23% without YOLOv7), classification 96.25%, field check
  94.93% on 150 photos (50 per class). The authors themselves note that generalisation is limited
  (6.8–8.2% drops in low light or rain-like noise, 21% failure on lesions < 2 mm²).
- **Wang et al. 2025, Remote Sens. 17:698** — review of deep learning for plant disease and pest
  detection. Most numbers it quotes are 90–99%, mostly from lab/same-source tests (e.g.
  PlantVillage 96.7–97.8%). Field/pest detection numbers are lower (mAP 71.6–85.2%), and
  some field classification studies report 79.0% and 83.2%. It names **generalisation to real
  field conditions** as a key open challenge.

## Side by side

| Task | Papers | Ours | Same-source test? |
|---|---|---|---|
| Lab classification (PlantVillage) | 96.7–99.4% (review) | **99.2%** | yes, both |
| Field classification | 94.9% (Xiang, same farm as training); 79–83% (review examples) | **78.1%** mean over 3 independent field datasets (PlantDoc 65.4, CCMT 87.4, PlantSeg 81.6) | papers: mostly yes; ours: **no** |
| Lesion segmentation | Dice 88.2–91.8% (Xiang, own data, simpler scenes) | **Dice 71.3%**, IoU 55.4% on PlantSeg (real field photos, human masks) | — |
| Severity % | qualitative in review (grape black rot, apple) | MAE 14.5 pts, 94% within one severity class | — |

## Why the numbers are not directly comparable
1. **Train/test source.** Xiang et al. split one self-collected dataset randomly, so test
   photos share the camera, farm, lighting and background with training. We test on
   *different* datasets from those we trained on, and we removed near-duplicates.
   This is the harder, more honest setting. Training on PlantVillage and testing on field
   photos is known to give ~30% (Mohanty et al. 2016; the PlantDoc paper). Our own baseline
   was 28.0%, which matches; we raised it to 78.1%.
2. **Images.** PlantSeg photos are real field scenes with many leaves, fruit, hands and
   watermarks, and lesions annotated by humans at pixel level. Xiang et al. used 2560×1920
   photos with one dominant crop organ.
3. **Metric.** Their 97.49% "detection accuracy" is detection precision (boxes), not
   pixel-level segmentation.

## Verdict
For a minor project, the results are good and defensible: the lab number matches the
literature, and the field numbers are in the same range as the field studies cited in the
review, under a stricter evaluation than Xiang et al. They are not "bad" results, but they
should be presented as *cross-dataset field* results, not compared one-to-one with
same-source 95%+ numbers.
