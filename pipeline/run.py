"""Pipeline orchestrator: data -> train -> evaluate -> publish.

    ./venv/bin/python pipeline/run.py                 # validate + report only (safe, fast)
    ./venv/bin/python pipeline/run.py --retrain       # + leaf-seg, E4 fine-tune, comparison
    ./venv/bin/python pipeline/run.py --only validate evaluate
    ./venv/bin/python pipeline/run.py --list

Each stage is an existing project script, run in the project venv. A run log
with per-stage status and timings is written to outputs/pipeline_runs.jsonl.
The web app serves outputs/tomato_mobilenetv2_e4.keras, so a successful
--retrain run updates what users see after restarting the backend.

Retraining overwrites the e4 model; the previous one is backed up first.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PY = sys.executable

STAGES = {
    "validate": ([PY, "pipeline/validate_data.py"], "check images, counts, duplicates, split leakage"),
    "field": ([PY, "pipeline/field_status.py"], "count own field photos collected in the web app"),
    "leafseg": ([PY, "src/08_make_leafseg_images.py"], "make background-removed leaf images"),
    "train_e4": ([PY, "src/09_experiment_e4_finetune.py"], "continue training on PV + field + leaf-seg"),
    "evaluate": ([PY, "src/10_run_comparison.py"], "E1-E4 comparison, metrics_m3.json, figures"),
    "severity": ([PY, "outputs/severity_pipeline.py"], "regenerate severity overlays + CSV"),
}
DEFAULT = ["validate", "field"]
RETRAIN = ["validate", "field", "leafseg", "train_e4", "evaluate"]
HEAVY = {"leafseg", "train_e4"}


def run_stage(name):
    cmd, _ = STAGES[name]
    print(f"\n=== [{name}] {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))}", flush=True)
    if name == "train_e4":
        m = OUT / "tomato_mobilenetv2_e4.keras"
        if m.exists():
            bak = OUT / f"tomato_mobilenetv2_e4.{datetime.now():%Y%m%d-%H%M%S}.bak.keras"
            shutil.copy(m, bak)
            print(f"    backed up current model -> {bak.name}")
    t = time.time()
    rc = subprocess.call(cmd, cwd=ROOT)
    return {"stage": name, "ok": rc == 0, "seconds": round(time.time() - t, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="run the full retraining chain")
    ap.add_argument("--only", nargs="+", choices=STAGES, help="run just these stages, in order")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for k, (_, d) in STAGES.items():
            print(f"{k:10s} {'(slow) ' if k in HEAVY else '       '}{d}")
        return 0

    plan = a.only or (RETRAIN if a.retrain else DEFAULT)
    results = []
    for s in plan:
        r = run_stage(s)
        results.append(r)
        if not r["ok"]:
            print(f"\n!! stage '{s}' failed, stopping (later stages skipped).")
            break

    with open(OUT / "pipeline_runs.jsonl", "a") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), "stages": results}) + "\n")
    print("\n--- summary ---")
    for r in results:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['stage']:10s} {r['seconds']}s")
    return 0 if all(r["ok"] for r in results) and len(results) == len(plan) else 1


if __name__ == "__main__":
    sys.exit(main())
