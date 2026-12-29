"""SQLite prediction log + feedback loop.

Every analysis is stored. When a user corrects a label, the image is copied to
data/field_tomato/<class>/ — the exact folder the M3 training scripts already
expect for real field photos — so the web app feeds the retraining pipeline.
"""
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "storage"
UPLOADS = DATA / "uploads"
FIELD_DIR = ROOT / "data" / "field_tomato"
DB = DATA / "predictions.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  id TEXT PRIMARY KEY,
  created REAL NOT NULL,
  filename TEXT,
  image_path TEXT NOT NULL,
  label TEXT NOT NULL,
  confidence REAL NOT NULL,
  top3 TEXT NOT NULL,
  severity REAL,
  band TEXT,
  low_confidence INTEGER NOT NULL,
  model TEXT,
  feedback_label TEXT,
  feedback_at REAL
);
"""


def _conn():
    DATA.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def save(filename, image, result, model_name):
    pid = uuid.uuid4().hex[:12]
    path = UPLOADS / f"{pid}.jpg"
    image.save(path, "JPEG", quality=90)
    top = result["top"]
    with _conn() as c:
        c.execute(
            "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
            (pid, time.time(), filename, str(path), top[0]["label"], top[0]["confidence"],
             json.dumps(top), result["severity"]["percent"], result["severity"]["band"],
             int(result["low_confidence"]), model_name),
        )
    return pid


def _row(r):
    d = dict(r)
    d["top3"] = json.loads(d.pop("top3"))
    d["low_confidence"] = bool(d["low_confidence"])
    d["image_url"] = f"/uploads/{Path(d.pop('image_path')).name}"
    return d


def history(limit=60):
    with _conn() as c:
        return [_row(r) for r in c.execute(
            "SELECT * FROM predictions ORDER BY created DESC LIMIT ?", (limit,))]


def get(pid):
    with _conn() as c:
        r = c.execute("SELECT * FROM predictions WHERE id=?", (pid,)).fetchone()
        return _row(r) if r else None


def delete(pid):
    with _conn() as c:
        r = c.execute("SELECT image_path FROM predictions WHERE id=?", (pid,)).fetchone()
        if not r:
            return False
        Path(r["image_path"]).unlink(missing_ok=True)
        c.execute("DELETE FROM predictions WHERE id=?", (pid,))
    return True


def add_feedback(pid, label, class_names):
    if label not in class_names:
        raise ValueError("Unknown class")
    with _conn() as c:
        r = c.execute("SELECT image_path FROM predictions WHERE id=?", (pid,)).fetchone()
        if not r:
            return False
        dest = FIELD_DIR / label
        dest.mkdir(parents=True, exist_ok=True)
        # Clear any earlier correction of the same image so it only lives in one class.
        for old in FIELD_DIR.glob(f"*/{pid}.jpg"):
            old.unlink()
        shutil.copy(r["image_path"], dest / f"{pid}.jpg")
        c.execute("UPDATE predictions SET feedback_label=?, feedback_at=? WHERE id=?",
                  (label, time.time(), pid))
    return True


def stats():
    with _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        by_label = {r["label"]: r["n"] for r in c.execute(
            "SELECT label, COUNT(*) n FROM predictions GROUP BY label")}
        fb = c.execute("SELECT COUNT(*) FROM predictions WHERE feedback_label IS NOT NULL").fetchone()[0]
        agree = c.execute(
            "SELECT COUNT(*) FROM predictions WHERE feedback_label=label").fetchone()[0]
        low = c.execute("SELECT COUNT(*) FROM predictions WHERE low_confidence=1").fetchone()[0]
    field_imgs = sum(1 for _ in FIELD_DIR.glob("*/*.jpg")) if FIELD_DIR.exists() else 0
    return {"total": total, "by_label": by_label, "feedback": fb, "feedback_agree": agree,
            "low_confidence": low, "field_images": field_imgs}
