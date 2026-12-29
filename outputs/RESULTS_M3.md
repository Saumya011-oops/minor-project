# Milestone 3 — Domain-Generalization Comparison (Tomato)

Requested by Ma'am (post-M2): compare the classifier across domains, and
fine-tune the PlantVillage-trained model by continuing training on field data.

## Important honesty note — what "field images" means here
No separately-collected field/smartphone photos exist yet, so **PlantDoc**
(real-world, web-scraped tomato leaves) is used as the **field-domain stand-in**.
PlantDoc is split once, deterministically and stratified, into disjoint halves
(`outputs/plantdoc_split.json`): **PlantDoc-TRAIN** (297 test imgs held out)
feeds E4 training only; **PlantDoc-TEST** is the untouched held-out test set for
E3 and E4. Because the two halves never overlap, E4's gain over E3 is a genuine
measure of adding field data — not leakage. When real field photos are collected,
drop them in `data/field_tomato/<class>/` and re-run; the pipeline is unchanged.

## Results

| Exp | Train on | Test on | Model | Acc | Macro-F1 |
|-----|----------|---------|-------|-----|----------|
| E1 | PlantVillage | PlantVillage (val) | PV-trained | 93.5% | 92.1% |
| E2 | PlantVillage | PlantDoc (all) | PV-trained | 24.5% | 13.9% |
| E3 | PlantVillage | PlantDoc-TEST (field) | PV-trained | 21.9% | 12.7% |
| E4 | PV + field + leaf-seg | PlantDoc-TEST (field) | continued | 42.4% | 34.7% |

**E3 -> E4 on the same held-out field test set: 21.9% -> 42.4% (+20.5 pts).**

![comparison](comparison_m3.png)

## Reading the table
- **E1 (in-domain)** is the easy case: train and test are both clean studio
  PlantVillage images -> high accuracy.
- **E2 / E3 (cross-domain, PV-trained)** expose the domain gap: a model that
  only ever saw studio images collapses on real-world leaves. E3 is E2 measured
  on just the held-out test half, so it is directly comparable to E4.
- **E4 (field-adapted)** continues training the PV model on field data
  (PlantDoc-TRAIN) + background-removed leaf-segmentation images. Tested on the
  *same* unseen field images as E3, it shows how much adding real data recovers.

## How to reproduce
```
./venv/bin/python src/07_make_splits.py          # (implicit via m3_common)
./venv/bin/python src/08_make_leafseg_images.py   # leaf-segmentation images
./venv/bin/python src/09_experiment_e4_finetune.py # E4 training
./venv/bin/python src/10_run_comparison.py         # this table + figures
```

## Limitations / next step (for the after-exams meeting)
- PlantDoc is a proxy for field images; true smartphone field photos remain the
  planned next data-collection step and will slot in without code changes.
- PlantDoc lacks Target_Spot and has only ~2 Spider-mite images, so those
  classes are under-represented in the field test.
