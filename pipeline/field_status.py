"""Stage — report own field photos collected via the web app (data/field_tomato)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "data" / "field_tomato"
classes = json.loads((ROOT / "outputs" / "class_names.json").read_text())

total = 0
for c in classes:
    n = len(list((FIELD / c).glob("*.jpg"))) if (FIELD / c).exists() else 0
    total += n
    print(f"[field] {c:48s} {n}")
print(f"[field] total own field photos: {total}")
if total == 0:
    print("[field] none yet: scan leaves in the web app and correct labels to build this set.")
