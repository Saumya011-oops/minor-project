"""Result-specific advice: built for each photo from what was measured, not a fixed text.

Inputs per prediction:
  * the predicted condition and its knowledge-base entry (diseases.py)
  * measured severity % and band, number of leaves found, number of lesion spots
  * model confidence and how close the runner-up is
  * photo-quality warnings
Output: urgency, a one-line summary, ordered steps, when to re-check, and a
"could also be" note when two conditions are close.
"""
from .diseases import DISEASES

# How fast each condition spreads and how it is managed.
#   fast   - can destroy a crop in days (late blight)
#   medium - fungal/bacterial leaf spots that build up over weeks
#   slow   - humidity-driven or contained
#   virus  - incurable, managed by removing plants and vectors
#   pest   - mites: knock-down + predators
PROFILE = {
    "Tomato___Bacterial_spot": "medium",
    "Tomato___Early_blight": "medium",
    "Tomato___Late_blight": "fast",
    "Tomato___Leaf_Mold": "slow",
    "Tomato___Septoria_leaf_spot": "medium",
    "Tomato___Spider_mites Two-spotted_spider_mite": "pest",
    "Tomato___Target_Spot": "medium",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "virus",
    "Tomato___Tomato_mosaic_virus": "virus",
}
BAND_RANK = {"Trace": 0, "Low": 1, "Moderate": 2, "High": 3, "Severe": 4}
RECHECK = {"fast": [2, 1, 1, 1, 1], "medium": [7, 5, 3, 2, 2], "slow": [10, 7, 5, 3, 3],
           "virus": [7, 5, 3, 3, 3], "pest": [7, 4, 3, 2, 2]}
CLOSE_CALL = 0.15     # runner-up within 15 points -> say it could be either


def _urgency(profile, rank):
    if profile == "fast":
        return "urgent"
    if profile == "virus":
        return "high" if rank >= 1 else "medium"
    return ["low", "low", "medium", "high", "high"][rank]


def build(top, healthy, low_conf, sev, n_spots, warnings):
    label, conf = top[0]["label"], top[0]["confidence"]
    d = DISEASES[label]
    name = d["common"].lower()
    runner = top[1] if len(top) > 1 else None
    close = runner is not None and conf - runner["confidence"] < CLOSE_CALL
    blurry_or_dark = any(w.startswith("Photo") for w in warnings)

    # ---------- not confident: no treatment advice ----------
    if low_conf:
        steps = ["Do not treat anything based on this result yet."]
        if blurry_or_dark:
            steps.append("Fix the photo problems above (focus, light) and scan again.")
        steps += ["Photograph a single leaf close up, filling most of the frame, in daylight.",
                  f"If it still looks unclear, compare with the Library entries for "
                  f"{d['common']} and {DISEASES[runner['label']]['common'] if runner else 'similar conditions'}, "
                  "or ask a local agronomist."]
        return {"urgency": "unknown", "summary": f"The result is not reliable for this photo "
                f"(best guess: {name}, {conf*100:.0f}%).", "steps": steps, "recheck_days": None,
                "could_also_be": None}

    could = None
    if close:
        alt = DISEASES[runner["label"]]
        could = {"label": runner["label"], "common": alt["common"],
                 "confidence": runner["confidence"],
                 "tip": f"Before treating, check for {alt['common'].lower()} signs: {alt['symptoms']}"}

    # ---------- healthy ----------
    if healthy:
        steps = ["No disease found on this leaf. Nothing to treat."]
        if close:
            steps.append(f"The model also gave {runner['confidence']*100:.0f}% to "
                         f"{could['common'].lower()}, so look the plant over once more.")
        steps += ["Scout the lower, older leaves of nearby plants: most diseases start there.",
                  d["prevention"]]
        return {"urgency": "none", "summary": "The leaf looks healthy.", "steps": steps,
                "recheck_days": 7, "could_also_be": could}

    # ---------- diseased: scale the plan with the measured severity ----------
    band, pct = sev["band"], sev["percent"]
    rank = BAND_RANK.get(band, 2)
    profile = PROFILE.get(label, "medium")
    urg = _urgency(profile, rank)
    acts = d["action"]
    where = f" across {sev['leaves']} leaves" if sev.get("leaves", 0) > 1 else ""
    spots = f", {n_spots} spot{'s' if n_spots != 1 else ''}" if n_spots else ""
    summary = f"{d['common']} on about {pct:.0f}% of the leaf area{where} ({band.lower()}{spots})."

    steps = []
    if profile == "fast":
        steps.append("Act today: late blight can spread through a whole bed in a few days.")
        steps += acts
    elif profile == "virus":
        steps.append("Viral diseases cannot be cured; the goal is to stop the spread.")
        steps += acts if rank >= 1 else [acts[1], "Mark this plant and re-check it; remove it if "
                                         "curling or mottling spreads to new leaves.", acts[-1]]
    elif rank <= 1:                      # trace / low: cultural steps first, no chemicals yet
        steps.append("Very little damage measured (under 1%): look closely at this plant's other leaves."
                     if pct < 1 else f"Early stage ({pct:.0f}%): this is the best time to stop it.")
        steps += [a for a in acts if not _is_chemical(a)] or acts[:1]
        steps.append("Hold off on sprays for now; re-check before deciding.")
    elif rank == 2:                      # moderate: full plan
        steps += acts
        steps.append("Check the neighbouring plants for the same symptoms.")
    else:                                # high / severe
        steps.append(f"Heavy damage ({pct:.0f}% of the leaf): remove this leaf, or the whole plant "
                     "if most leaves look like this.")
        steps += acts
        steps.append("Ask a local agronomist or extension officer for a spray plan.")
    if close:
        steps.insert(0, f"Possible mix-up with {could['common'].lower()}: confirm the symptoms "
                        "below before using any chemical.")
    steps.append(f"Prevention: {d['prevention']}")
    return {"urgency": urg, "summary": summary, "steps": _dedupe(steps),
            "recheck_days": RECHECK[profile][rank], "could_also_be": could}


def _is_chemical(s):
    s = s.lower()
    return any(w in s for w in ("fungicide", "bactericide", "insecticide", "copper", "mancozeb",
                                "chlorothalonil", "spray"))


def _dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x); out.append(x)
    return out
