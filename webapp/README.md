# Leaf Ledger — web app

FastAPI backend (serves the final PyTorch models) and a React/Vite frontend.

| Step | Model | Tested result |
|---|---|---|
| Disease | DINOv2-S + ConvNeXt-T ensemble (`outputs/tomato_s4_*.pt`) | 99.2% studio, 78.1% field (3 datasets) |
| Lesions | ResNet34 U-Net + healthy negatives (`outputs/task3_unet_resnet34_hneg.pt`) | Dice 71.5% (PlantSeg) |
| Leaf | SAM 2.1 hiera-small, prompted from the lesions | leaf IoU 85% (studio) |
| Severity | lesion area ÷ leaf area; 0% when healthy | 90% within one class |
| Advice | `backend/advice.py`: plan built from condition + measured severity + confidence + runner-up | — |

The Model page reads every number from `outputs/field_results.json`, `task3_results.json` and
`task4_summary.json`, so it updates when the experiments are re-run.
The old MobileNetV2 + colour-rule service is kept in `backend/inference_m1_mobilenet.py`.

## Run for a demo (one terminal, from the project root)

```bash
./venv/bin/uvicorn webapp.backend.app:app --port 8000
```

Open http://localhost:8000 after the "Application startup complete" line (about 10 s: the models load
and warm up once). Each photo takes about 1–3 s: classifier and U-Net on the Apple GPU, SAM 2 on the CPU.
The built frontend in `frontend/dist` is served by the backend. After editing the frontend, rebuild:

```bash
cd webapp/frontend && npm run build
```

Development mode with hot reload (two terminals): run the backend as above, then
`cd webapp/frontend && npm run dev` and open http://localhost:5173.

## Demo photos

`webapp/demo_photos/` has one held-out test photo per condition that the model gets right with high
confidence (≥ 87%). Together they show every severity level and urgency: bacterial spot (low),
late blight (moderate, "act today"), leaf mould / mosaic (high), septoria / early blight (severe),
and a healthy leaf (0%). To show the safety checks, upload a non-leaf picture (e.g. a chart):
the app says it could not find a tomato leaf and gives no treatment advice.

## Before presenting
- Close other heavy apps (8 GB Mac): the server uses about 1 GB of memory.
- Run one photo before the audience arrives (first request is already warmed up, but this checks everything).
- No internet needed: SAM 2 weights are loaded from the local cache (`HF_HUB_OFFLINE=1`).

## Data pipeline (Milestone 1 loop)

```bash
./venv/bin/python pipeline/run.py             # validate data + count own field photos
./venv/bin/python pipeline/run.py --list
```

Corrected labels from the app are copied to `data/field_tomato/<class>/` for future training.
`pipeline/run.py --retrain` still retrains the Milestone 1 MobileNetV2 (not the served models).
