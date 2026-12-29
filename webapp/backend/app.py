"""FastAPI service for the tomato leaf disease web app.

Run from the project root:
    ./venv/bin/uvicorn webapp.backend.app:app --port 8000
"""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import advice, store
from .diseases import DISEASES
from .inference import Classifier, InputError

HERE = Path(__file__).resolve().parent
DIST = HERE.parent / "frontend" / "dist"
state = {}


@asynccontextmanager
async def lifespan(_):
    state["clf"] = Classifier()
    yield


app = FastAPI(title="Tomato Leaf Doctor", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
store.UPLOADS.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=store.UPLOADS), name="uploads")


def _info(label):
    return {"label": label, **DISEASES[label]}


@app.get("/api/health")
def health():
    return {"ok": "clf" in state}


@app.get("/api/model")
def model_info():
    clf = state["clf"]
    return {"file": clf.model_path.name, "classes": len(clf.class_names), "metrics": clf.metrics}


@app.get("/api/diseases")
def diseases():
    return [_info(c) for c in state["clf"].class_names]


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        # heavy work in a worker thread so the server stays responsive during analysis
        result = await run_in_threadpool(state["clf"].analyse, data)
    except InputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    pid = store.save(file.filename, result.pop("image"), result, state["clf"].model_path.name)
    result["id"] = pid
    result["info"] = _info(result["top"][0]["label"])
    result["alternatives"] = [_info(t["label"]) | {"confidence": t["confidence"]} for t in result["top"][1:]]
    result["advice"] = advice.build(result["top"], result["healthy"], result["low_confidence"],
                                    result["severity"], result["severity"]["spots"], result["warnings"])
    return result


@app.get("/api/history")
def history():
    return store.history()


@app.delete("/api/history/{pid}")
def delete(pid: str):
    if not store.delete(pid):
        raise HTTPException(404, "Not found")
    return {"ok": True}


class Feedback(BaseModel):
    label: str


@app.post("/api/history/{pid}/feedback")
def feedback(pid: str, body: Feedback):
    try:
        ok = store.add_feedback(pid, body.label, state["clf"].class_names)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not ok:
        raise HTTPException(404, "Not found")
    return store.get(pid)


@app.get("/api/stats")
def stats():
    return store.stats()


# Serve the built React app (production mode). In dev, Vite serves it on :5173.
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
