# Field-accuracy leaderboard (tomato)

Selection on field-VAL only; FIELD-TEST scored once per model.
Field acc = mean of PlantDoc / CCMT / PlantSeg test accuracies (domain-balanced). Pooled = accuracy over all 1,682 field test images.

| Model | TTA | PV-val (lab) | FIELD acc (mean) | FIELD macro-F1 (mean) | FIELD pooled | PlantDoc | CCMT | PlantSeg | lab−field gap |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | no | 93.5% | **28.0%** | 18.3% | 32.0% | 20.5% | 34.6% | 28.8% | 65.5 pts |
| Baseline +TTA | yes | 94.9% | **29.0%** | 19.2% | 33.5% | 21.7% | 36.4% | 28.8% | 65.9 pts |
| E4 | no | 92.1% | **39.6%** | 38.2% | 36.9% | 40.7% | 35.6% | 42.4% | 52.6 pts |
| E4 +TTA | yes | 93.2% | **42.5%** | 40.5% | 39.2% | 44.5% | 37.6% | 45.6% | 50.6 pts |
| E5 | no | 90.9% | **49.2%** | 45.7% | 56.1% | 35.7% | 60.7% | 51.2% | 41.7 pts |
| E5 +TTA | yes | 92.5% | **50.7%** | 45.8% | 56.9% | 39.2% | 61.0% | 52.0% | 41.7 pts |
| s1 (epoch_12) +TTA | yes | 93.1% | **62.3%** | 58.7% | 66.3% | 50.2% | 69.5% | 67.2% | 30.8 pts |
| s2_dinov2_vits (epoch_08) +TTA | yes | 98.6% | **74.7%** | 74.8% | 78.8% | 64.6% | 81.8% | 77.6% | 23.9 pts |
| s4_dinov2_vits (epoch_13) | no | 98.6% | **75.3%** | 74.9% | 78.8% | 64.3% | 81.7% | 80.0% | 23.3 pts |
| ens_dino+cnx+cnxP (w=0.8/0.0/0.2) +TTA | yes | 98.7% | **75.4%** | 75.5% | 79.7% | 65.0% | 82.8% | 78.4% | 23.3 pts |
| s4_convnext_tiny (epoch_12) | no | 99.4% | **75.4%** | 74.5% | 82.6% | 63.1% | 87.2% | 76.0% | 24.0 pts |
| s2_convnext_tiny (epoch_08) | no | 99.0% | **75.4%** | 74.8% | 80.4% | 63.1% | 84.0% | 79.2% | 23.5 pts |
| s3_convnext_tiny (epoch_08) +TTA | yes | 98.5% | **75.5%** | 76.0% | 81.2% | 64.6% | 85.0% | 76.8% | 23.0 pts |
| ens_dinov2+convnext (w_cnx=0.4) +TTA | yes | 99.0% | **76.8%** | 76.9% | 80.8% | 67.7% | 83.6% | 79.2% | 22.2 pts |
| ens_dino16+cnx16 (equal) | no | 99.2% | **78.1%** | 78.1% | 83.5% | 65.4% | 87.4% | 81.6% | 21.1 pts |
| leafcrops on ens16 (full image only) | no | 99.5% | **78.1%** | 78.1% | 83.5% | 65.4% | 87.4% | 81.6% | 21.4 pts |
