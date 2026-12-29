# Plant Disease Severity Prediction — Project Roadmap

**Course:** PDEU Minor Project · **Student:** Saumya Thacker (23BCP340)
**Project:** AI-Based Plant Disease Severity Prediction
**Initial crop:** Tomato (extend to Potato, Corn later)

---

## The system, in one line
From a leaf image → identify the disease → estimate how bad it is (severity %) → recommend what to do, all through a web interface.

This is **three models/jobs**, not one:
1. **Classification** — *what* disease (MobileNet / EfficientNet)
2. **Severity** — *how bad*, i.e. diseased-area ÷ leaf-area (segmentation, e.g. U-Net)
3. **Recommendation + Web UI** — surface disease, confidence, severity %, symptoms, next steps

> The two papers the faculty shared point straight at this: one is a **YOLOv7-U-Net** network (segmentation is how you measure severity), the other is a deep-learning plant-disease review. Severity ≠ classification confidence — it needs area measurement.

---

## The honest caveat (raise it *before* the faculty does)
Training on **PlantVillage** gives ~97–99% accuracy almost instantly — but PlantVillage is lab photos (single leaf, clean background). On **PlantDoc** (real field photos) accuracy typically drops to **30–60%**. This domain gap is the #1 known weakness of every PlantVillage project — and it is *exactly why* the faculty specified PlantVillage-train / PlantDoc-eval and asked you to collect your own smartphone images.

**Strategy:** report the drop openly. "99% on lab data, X% on real data — here is the plan to close it." That reads as far more sophisticated than reporting 99% and stopping.

---

## Phased plan

### Milestone 1 — Working disease classifier (THIS WEEK) ✅ target
- Env + M2 GPU set up, PlantVillage downloaded, filtered to Tomato
- MobileNetV2 transfer-learning classifier trained
- Train/val accuracy + confusion matrix
- Cross-tested on PlantDoc to surface the honest domain gap
- Numbers + short faculty update
- **Detailed executable brief:** see `MILESTONE_1_TASK.md`

### Milestone 2 — Severity estimation
- Add a segmentation step (U-Net or leaf/lesion masking) to compute % diseased area
- Map % → Low / Moderate / High (≈10% / 40% / 70% bands)
- Validate on a few manually-checked images

### Milestone 3 — Robustness + own data
- Collect smartphone tomato images (varied lighting, backgrounds, occlusion)
- Augmentation + fine-tuning to shrink the PlantVillage→field gap
- Re-measure real-world accuracy

### Milestone 4 — Web interface
- Upload/capture an image → show detected crop, disease, confidence, severity %, category, symptoms, recommended next steps
- Simple stack: Streamlit or FastAPI + a light frontend

### Milestone 5 — Extend crops + writeup
- Add Potato and Corn classes
- Final report / paper aligned with the two reference papers

---

## What to tell the faculty this week
- Environment + GPU pipeline working; PlantVillage integrated (Tomato scope first, per your instruction)
- Trained a MobileNetV2 classifier; here are the accuracy numbers + confusion matrix
- Cross-tested on PlantDoc — documented the lab→field accuracy gap and the plan to close it
- Next: severity via segmentation (the U-Net direction), then the web UI
