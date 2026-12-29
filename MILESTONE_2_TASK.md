# Milestone 2 — Task Brief for Claude Code

Continue the PDEU minor project (AI-Based Plant Disease Severity Prediction).
Milestone 1 (Tomato classifier) is done. This milestone = FINE-TUNING the
classifier + adding SEVERITY estimation via segmentation. Do NOT build the
web UI yet (that is Milestone 4). Tomato scope only. Reuse the existing
`venv` and the Milestone 1 model + outputs.

## Part A — Fine-tuning (improve generalization)
- Load the Milestone 1 MobileNetV2 model.
- Progressive unfreezing: unfreeze more of the base, low LR (1e-5).
- Stronger augmentation (color jitter, random crop/zoom, brightness) to
  shrink the PlantVillage->PlantDoc gap. Add class weights for imbalance.
- Re-evaluate on BOTH PlantVillage val AND PlantDoc.
- Report BEFORE vs AFTER numbers so the fine-tuning benefit is visible.
- Save the updated model + updated metrics.json.

## Part B — Severity via segmentation (core new work, NO labels needed)
PlantVillage has no severity/mask labels, so use an UNSUPERVISED pipeline:
1. Leaf segmentation: leaf vs background (HSV/LAB thresholding or ExG +
   Otsu; GrabCut as fallback). Output a leaf mask.
2. Lesion segmentation: within the leaf, healthy vs diseased pixels via
   K-means (k=2-3 in LAB colour space) or colour thresholds (green vs
   brown/yellow/necrotic). Output a lesion mask.
3. Severity % = lesion_pixels / leaf_pixels * 100.
4. Map to bands (document + tune these): <20% Low, 20-50% Moderate,
   >50% High -- aligned with the faculty's ~10/40/70 example.
- Produce an OVERLAY FIGURE for ~12 sample images: original | leaf mask |
  lesion mask | severity % + band. This is the key visual for the faculty.

## Part C — U-Net (stretch, matches the faculty's reference paper)
- Train a small U-Net using the Part B lesion masks as pseudo-masks.
- Hand-label ~20 images as a held-out set; report IoU / Dice.
- Skip if time-limited, but note it as the planned next step.

## Outputs (save in outputs/)
- Updated fine-tuned model + metrics.json (before/after numbers)
- severity_pipeline.py
- severity_overlays.png (the grid figure)
- severity_examples.csv: image, disease, confidence, severity_%, band
- RESULTS_M2.md: fine-tuning before/after, severity method + bands, an
  honesty note on the lack of severity ground truth, U-Net IoU if done.

## Definition of done
Fine-tuned model with re-measured PlantVillage + PlantDoc numbers; a working
severity pipeline that outputs % + band + overlay figure; RESULTS_M2.md written.
