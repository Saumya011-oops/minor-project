"""
Field-accuracy — ensemble of the PyTorch models (DINOv2 ViT-S, ConvNeXt-T, ConvNeXt-T + paste).

p_ens = sum_i w_i * p_i   (softmax probabilities, weights on a 0.1 simplex grid)

Everything is chosen on field-VAL only (weight w on a 0.1 grid, TTA on/off);
FIELD-TEST and PV-val are scored ONCE with the chosen setting.
Probabilities are cached in outputs/_ens_probs.npz so re-runs are instant.

Run: ./venv/bin/python src/19_ensemble.py                       # all 3 models
     ./venv/bin/python src/19_ensemble.py dinov2_vits convnext_tiny   # a subset
     ./venv/bin/python src/19_ensemble.py s4_dinov2_vits s4_convnext_tiny --equal
       (--equal: fixed equal weights, no weight tuning — tuning a 66-point grid on
        591 val images overfit: VAL 83.5 -> TEST 75.4)
Out: outputs/field_results.json / field_leaderboard.md (row "ens_<models> (w=...)"),
     outputs/ensemble_selection_<models>.json, outputs/cm_field_ens_<models>_<domain>.png
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_common as M
import field_common as F

_spec = importlib.util.spec_from_file_location(
    "s2", Path(__file__).resolve().parent / "18_train_torch.py")
S2 = importlib.util.module_from_spec(_spec)
sys.modules["s2"] = S2          # so DataLoader workers (spawn) can unpickle S2.ImgDS
_spec.loader.exec_module(S2)

# cache name -> (arch, weights file).  Cache names of the first two kept for reuse.
MODELS = {"dinov2_vits": ("dinov2_vits", M.OUT / "tomato_s2_dinov2_vits.pt"),
          "convnext_tiny": ("convnext_tiny", M.OUT / "tomato_s2_convnext_tiny.pt"),
          "s3_convnext_tiny": ("convnext_tiny", M.OUT / "tomato_s3_convnext_tiny.pt"),
          "s4_dinov2_vits": ("dinov2_vits", M.OUT / "tomato_s4_dinov2_vits.pt"),
          "s4_convnext_tiny": ("convnext_tiny", M.OUT / "tomato_s4_convnext_tiny.pt")}
SHORTN = {"dinov2_vits": "dino", "convnext_tiny": "cnx", "s3_convnext_tiny": "cnxP",
          "s4_dinov2_vits": "dino16", "s4_convnext_tiny": "cnx16"}
CACHE = M.OUT / "_ens_probs.npz"
STEP = 0.1


def simplex(n, step=STEP):
    """All weight vectors on an n-simplex grid (sum to 1, every model > 0 weight
    allowed to be 0)."""
    k = int(round(1 / step))
    def rec(n, left):
        if n == 1:
            yield (left,); return
        for i in range(left + 1):
            for r in rec(n - 1, left - i):
                yield (i,) + r
    return [tuple(x / k for x in v) for v in rec(n, k)]


def main(names, equal=False):
    _, val = F.load_field_split()
    test = F.field_test()
    pv = [{"path": p, "allowed": [l], "domain": "PV"}
          for p, l in json.loads((M.OUT / "pv_split.json").read_text())["validation"]]
    sets = {"val": val, "test": test, "pv": pv}

    P = dict(np.load(CACHE)) if CACHE.exists() else {}
    for name in names:
        arch, path = MODELS[name]
        need = [f"{name}|{s}|{t}" for s in sets for t in (0, 1)]
        if all(k in P for k in need):
            continue
        model = S2.make_model(arch, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.to(S2.DEV).to(memory_format=torch.channels_last)
        for s, items in sets.items():
            for t in (0, 1):
                k = f"{name}|{s}|{t}"
                if k not in P:
                    P[k] = S2.predict(model, items, tta=bool(t))
                    print(f"[ens] probs {k} {P[k].shape}", flush=True)
                    np.savez(CACHE, **P)
        del model
        if S2.DEV.type == "mps":
            torch.mps.empty_cache()

    def probs(s, w, t):
        return sum(wi * P[f"{n}|{s}|{t}"] for wi, n in zip(w, names))

    # ---- selection on field-VAL only ----
    sel = []
    for t in (0, 1):
        grid = [tuple([1 / len(names)] * len(names))] if equal else simplex(len(names))
        for w in grid:
            v = F.score_field(val, np.argmax(probs("val", w, t), 1))["FIELD"]
            sel.append({"w": dict(zip(names, w)), "tta": bool(t), **v})
    best = max(sel, key=lambda s: (s["field_acc_mean"], s["field_f1_mean"]))
    eq = [s for s in sel if s["tta"] == best["tta"]
          and max(s["w"].values()) - min(s["w"].values()) < 0.05]
    top = sorted(sel, key=lambda s: -s["field_acc_mean"])[:10]
    for s in top:
        print(f"[ens] VAL top w={ {SHORTN[k]: v for k, v in s['w'].items()} } "
              f"tta={int(s['tta'])} acc_mean={s['field_acc_mean']:.4f} "
              f"f1={s['field_f1_mean']:.4f}", flush=True)
    tag = "+".join(SHORTN[n] for n in names)
    (M.OUT / f"ensemble_selection_{tag}.json").write_text(json.dumps(
        {"models": names, "best": best, "grid": sel}, indent=1))

    # ---- score once ----
    w, t = tuple(best["w"][n] for n in names), int(best["tta"])
    tsc = F.score_field(test, np.argmax(probs("test", w, t), 1))
    pv_acc = float(np.mean(np.argmax(probs("pv", w, t), 1)
                           == np.array([x["allowed"][0] for x in pv])))
    wtxt = "/".join(f"{x:.1f}" for x in w)
    key = f"ens_{tag} ({'equal' if equal else 'w=' + wtxt})" + (" +TTA" if t else "")
    F.merge_result(key, {"tta": bool(t), "weights": best["w"],
                         "val": {"FIELD": {k: best[k] for k in
                                           ("field_acc_mean", "field_f1_mean",
                                            "field_acc_pooled")}},
                         "test": F.strip_private(tsc), "pv_val_acc": pv_acc})
    print(f"[ens] TEST {key}: field_acc_mean={tsc['FIELD']['field_acc_mean']:.4f} "
          f"pv_val={pv_acc:.4f}", flush=True)
    return tsc, tag


if __name__ == "__main__":
    equal = "--equal" in sys.argv   # fixed equal weights: only TTA on/off chosen on VAL
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or \
        ["dinov2_vits", "convnext_tiny", "s3_convnext_tiny"]
    tsc, tag = main(names, equal)
    # confusion matrices (reuse plotting from src/17; importing it loads TF, so do it last)
    spec = importlib.util.spec_from_file_location(
        "sel", Path(__file__).resolve().parent / "17_select_and_eval.py")
    SEL = importlib.util.module_from_spec(spec); spec.loader.exec_module(SEL)
    SEL.save_cms(f"ens_{tag}", tsc)
    print("STATUS: ensemble complete.", flush=True)
