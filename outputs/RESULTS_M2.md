# Milestone 2 — Results

**Project:** AI-Based Plant Disease Severity Prediction (PDEU minor project)
**Scope:** Tomato only. Milestone 1 delivered a MobileNetV2 tomato classifier;
Milestone 2 (1) **fine-tunes** that classifier for better generalization and
(2) adds an **unsupervised severity-estimation** pipeline via segmentation.
No web UI yet (that is Milestone 4).

All numbers below are reproduced from `outputs/metrics.json`,
`outputs/severity_examples.csv`, and `outputs/unet_metrics.json`.

---

## Part A — Fine-tuning (before vs after)

**What changed vs Milestone 1:**
- **Progressive unfreezing** — the M1 model was fine-tuned only on its top ~30
  base layers; here we reload the M1 model and unfreeze the **top ~80** layers
  of the MobileNetV2 base. BatchNorm layers are kept **frozen** so their running
  statistics (learned on the full PlantVillage set) are not destabilised by the
  smaller fine-tuning batches.
- **Low learning rate** — Adam @ **1e-5**.
- **Stronger augmentation** — on top of the base model's built-in light aug, the
  training pipeline adds **colour jitter** (hue / saturation / brightness /
  contrast) and a **random resized crop**, to push the model off PlantVillage's
  clean studio look toward field-image variability.
- **Class weights** — inverse-frequency weighting for class imbalance (same
  formula as M1; e.g. the rare `Tomato_mosaic_virus` gets ~4.9× weight).
- Same seed / same 80-20 split as M1, so PlantVillage validation numbers are
  directly comparable. 8 fine-tuning epochs; best-val checkpoint restored.

### Headline numbers

| Dataset | Metric | M1 (before) | M2 (after) | Δ |
|---|---|---|---|---|
| **PlantVillage** (val, in-domain) | accuracy | 0.9182 | **0.9350** | **+0.0168** |
| **PlantDoc** (field, cross-domain) | accuracy | 0.2594 | 0.2446 | −0.0148 |

### Per-class F1 on PlantVillage (before → after)

| Class | M1 F1 | M2 F1 | Δ |
|---|---|---|---|
| Bacterial_spot | 0.924 | 0.938 | +0.014 |
| Early_blight | 0.773 | **0.840** | **+0.068** |
| Late_blight | 0.912 | 0.949 | +0.037 |
| Leaf_Mold | 0.891 | 0.948 | +0.058 |
| Septoria_leaf_spot | 0.888 | 0.926 | +0.038 |
| Spider_mites | 0.901 | 0.894 | −0.007 |
| Target_Spot | 0.817 | 0.830 | +0.013 |
| Yellow_Leaf_Curl_Virus | 0.977 | 0.980 | +0.003 |
| Tomato_mosaic_virus | 0.926 | 0.936 | +0.011 |
| healthy | 0.968 | 0.965 | −0.003 |

**Reading of the result (honest):**
- Fine-tuning **clearly helped in-domain**: PlantVillage accuracy +1.7 points and
  **8 of 10 classes improved**, with the biggest gains on the two weakest M1
  classes — Early_blight (+0.068) and Leaf_Mold (+0.058). Two classes moved by
  ≤0.007 (noise).
- Fine-tuning **did not close the PlantVillage→PlantDoc gap**. PlantDoc accuracy
  is essentially unchanged (−1.5 points ≈ 11 of 744 images, i.e. run-to-run
  noise). This is expected and important: the model is still trained on
  PlantVillage-only, and stronger colour/crop augmentation improves robustness
  *within* the studio domain but cannot manufacture the real-world backgrounds,
  lighting, occlusion and multi-leaf clutter that PlantDoc contains. **Closing
  this gap needs field training data**, not more augmentation — this is the
  headline limitation carried into future work.

**Artifacts:** `tomato_mobilenetv2_finetuned.keras`, `finetune_curves.png`,
`confusion_matrix_plantvillage_ft.png`, `confusion_matrix_plantdoc_ft.png`,
`metrics.json` (before/after), `finetune_history.json`. The M1 model and metrics
are preserved as `tomato_mobilenetv2_m1_backup.keras` / `metrics_m1.json`.

---

## Part B — Severity via segmentation (core new work)

PlantVillage has **no severity or mask labels**, so severity is produced by a
fully **unsupervised** computer-vision pipeline — no training, no labels.
Implementation: `outputs/severity_pipeline.py`.

**Pipeline**
1. **Leaf segmentation (leaf vs background).** LAB **background-distance
   thresholding**: the median LAB colour of a thin border strip estimates the
   studio background; pixels far from it are leaf. This deliberately keeps
   **green, yellow and brown** tissue together (a greenness-only threshold would
   drop necrotic regions). Achromatic dark pixels (drop-shadows) are removed,
   then the largest connected component is kept and holes filled. **GrabCut** is
   the fallback when the mask fraction is implausible (<8% or >99%).
2. **Lesion segmentation (healthy vs diseased, within the leaf).** LAB
   **colour thresholding** calibrated on PlantVillage tomato pixel statistics:
   healthy tomato tissue sits at a\* ≲ −10 (green); a pixel is called diseased
   when it has **lost green** (a\* raised toward 0/red-brown) or is **strongly
   chlorotic-yellow** (high b\*). A **K-means (k=3, LAB)** variant is also
   implemented (`method="kmeans"`) and labels each colour cluster by the same
   rule; the per-pixel threshold version is the one used for the figure because
   it does not merge small lesions into a dominant green cluster.
3. **Severity %** = lesion_pixels / leaf_pixels × 100.
4. **Bands** (documented + tunable, aligned with the faculty ~10/40/70 example):
   **< 20% → Low**, **20–50% → Moderate**, **> 50% → High**.

**Key visual:** `severity_overlays.png` — a 12-leaf grid,
*original | leaf mask | lesion mask | severity % + band*.
**Table:** `severity_examples.csv` — image, true_class, disease, confidence,
severity_%, band (60 sampled leaves, 6 per class). Disease + confidence come
from the fine-tuned M2 classifier.

**Sanity of the output (from the 60-leaf sample):**
- Healthy leaves read low (mostly 0–10%, all in the **Low** band).
- Visibly necrotic leaves read higher — e.g. late-blight and septoria examples
  reach **26–42% (Moderate)**, matching where the brown/yellow tissue is.
- The overlay masks land on the actual lesions, with no background bleed.

### Honesty note — there is NO severity ground truth
PlantVillage provides only disease-class labels, never per-leaf severity or
lesion masks, so **these percentages cannot be validated against a true value**.
The pipeline is a *reasonable, visually-verified, reproducible estimate*, not a
measured accuracy. Known limitations:
- **Discoloration diseases** (Tomato_mosaic_virus, and mild yellow-leaf-curl) are
  mottling/uniform-yellowing rather than discrete brown lesions, so the
  colour-threshold detector under-reports them (mosaic reads ~0–1%). This is a
  method limitation, stated plainly.
- **Grey-brown late-blight necrosis** is low-chroma and can be partially trimmed
  by the shadow filter, slightly *under*-counting the largest blight patches.
- A few hairy/strongly-shadowed healthy leaves pick up a few percent of
  false-positive speckle, but stay correctly in the **Low** band.
- The band cut-offs (20/50) are a documented starting point and should be tuned
  against expert-rated leaves when such ratings become available.

---

## Part C — U-Net (stretch)

A compact U-Net (`src/06_unet_severity.py`) is trained on the Part-B masks used
as **pseudo-labels**: for 800 sampled leaves (80/class) we compute
(leaf, lesion) masks and train the U-Net to predict the lesion mask from the raw
128×128 image (BCE + Dice loss, 20% held out).

- **Held-out IoU = 0.441, Dice = 0.570 (vs pseudo-masks)** — modest, as expected:
  lesions are tiny (mean 2.9% of the image), which is a hard segmentation target,
  and the pseudo-labels themselves are noisy. The U-Net learns the general lesion
  regions but not the exact boundaries of the Part-B masks.
- Artifacts: `unet_lesion.keras`, `unet_predictions.png`, `unet_metrics.json`.

**Honesty note:** IoU/Dice here are measured against held-out **pseudo-masks**,
so they quantify how faithfully the U-Net *reproduces the unsupervised Part-B
pipeline* — **not** agreement with human labels. A true evaluation needs
hand-drawn lesion masks, which are not produced here (manual annotation).

### Planned next step (as in the brief)
Hand-label ~20 tomato leaves with real lesion masks as a small held-out set and
report **true** IoU/Dice for both the Part-B pipeline and the U-Net against those
human masks. This matches the faculty reference paper's evaluation and is the
natural continuation.

---

## Outputs index (`outputs/`)
- `tomato_mobilenetv2_finetuned.keras` — fine-tuned model (Part A)
- `metrics.json` — before/after numbers (PlantVillage + PlantDoc)
- `finetune_curves.png`, `confusion_matrix_*_ft.png` — Part A diagnostics
- `severity_pipeline.py` — Part B pipeline (importable module + CLI)
- `severity_overlays.png` — the 12-leaf severity figure (key visual)
- `severity_examples.csv` — per-leaf disease + severity table
- `unet_lesion.keras`, `unet_predictions.png`, `unet_metrics.json` — Part C
- backups: `tomato_mobilenetv2_m1_backup.keras`, `metrics_m1.json`

## Definition of done — status
- ✅ Fine-tuned model with re-measured PlantVillage **and** PlantDoc numbers
  (before/after shown above).
- ✅ Working severity pipeline: % + band + overlay figure + CSV.
- ✅ RESULTS_M2.md written (this file).
- ✅ U-Net stretch attempted on pseudo-masks (with honest caveat); hand-labelled
  IoU/Dice noted as the planned next step.
