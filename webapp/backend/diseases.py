"""Static knowledge base for the 10 tomato classes the classifier predicts.

Keys match outputs/class_names.json exactly. Content is general agronomy
guidance (symptoms / management), not a substitute for a local extension
officer's diagnosis.
"""

DISEASES = {
    "Tomato___Bacterial_spot": {
        "common": "Bacterial spot",
        "latin": "Xanthomonas spp.",
        "kind": "Bacterial",
        "symptoms": "Small, dark, water-soaked specks that turn brown-black with a yellow halo; spots can merge and leaves look ragged.",
        "action": [
            "Remove and bag badly spotted leaves; do not compost them.",
            "Switch to drip irrigation; avoid wetting foliage.",
            "Copper-based bactericide early in the outbreak (follow the label).",
        ],
        "prevention": "Certified disease-free seed, 2-3 year crop rotation, no working in wet plants.",
    },
    "Tomato___Early_blight": {
        "common": "Early blight",
        "latin": "Alternaria solani",
        "kind": "Fungal",
        "symptoms": "Brown spots with concentric rings (a target pattern) on older, lower leaves, surrounded by yellowing.",
        "action": [
            "Prune the lowest infected leaves and improve airflow.",
            "Mulch to stop soil splashing onto foliage.",
            "Protectant fungicide (chlorothalonil or copper) if it keeps spreading.",
        ],
        "prevention": "Rotate crops, stake plants, water at the base, clear plant debris at season end.",
    },
    "Tomato___Late_blight": {
        "common": "Late blight",
        "latin": "Phytophthora infestans",
        "kind": "Oomycete",
        "symptoms": "Large greasy grey-green blotches that turn brown, often with white fuzzy growth underneath in humid weather. Moves fast.",
        "action": [
            "Act the same day: remove and destroy infected plants, do not compost.",
            "Warn neighbouring growers; spores travel on wind.",
            "Preventive fungicide on healthy plants nearby (mancozeb or copper).",
        ],
        "prevention": "Resistant varieties, wide spacing, avoid overhead watering, watch cool humid spells.",
    },
    "Tomato___Leaf_Mold": {
        "common": "Leaf mould",
        "latin": "Passalora fulva",
        "kind": "Fungal",
        "symptoms": "Pale green-yellow patches on the upper leaf with olive-purple velvety mould beneath. Mostly in humid, poorly ventilated spaces.",
        "action": [
            "Lower humidity and open up ventilation (greenhouse especially).",
            "Remove affected leaves.",
            "Fungicide only if pressure stays high.",
        ],
        "prevention": "Spacing and pruning for airflow, resistant cultivars, avoid leaf wetness overnight.",
    },
    "Tomato___Septoria_leaf_spot": {
        "common": "Septoria leaf spot",
        "latin": "Septoria lycopersici",
        "kind": "Fungal",
        "symptoms": "Many small round spots with grey-white centres and dark borders, starting on lower leaves; tiny black dots inside the spots.",
        "action": [
            "Strip infected lower leaves, starting from the bottom up.",
            "Mulch and drip-water to stop splash.",
            "Chlorothalonil or copper fungicide at first sign.",
        ],
        "prevention": "Rotation, clean up debris, avoid working among wet plants.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "common": "Spider mites",
        "latin": "Tetranychus urticae",
        "kind": "Pest",
        "symptoms": "Fine yellow stippling on the leaf surface, bronzing, and fine webbing on the underside in hot, dry weather.",
        "action": [
            "Spray the underside of leaves with strong water or insecticidal soap.",
            "Release or protect predatory mites where possible.",
            "Avoid broad-spectrum insecticides that kill the predators.",
        ],
        "prevention": "Keep plants well watered and dust-free; scout leaf undersides weekly in dry heat.",
    },
    "Tomato___Target_Spot": {
        "common": "Target spot",
        "latin": "Corynespora cassiicola",
        "kind": "Fungal",
        "symptoms": "Brown lesions with faint concentric rings and yellow margins on leaves; can also mark stems and fruit.",
        "action": [
            "Remove infected foliage and thin the canopy.",
            "Protectant fungicide on a regular schedule during warm wet spells.",
        ],
        "prevention": "Rotate crops, space plants, avoid overhead irrigation.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "common": "Yellow leaf curl virus",
        "latin": "TYLCV (whitefly-borne)",
        "kind": "Viral",
        "symptoms": "Leaves curl upward and turn yellow at the edges, plants are stunted and flowers drop. Spread by whiteflies.",
        "action": [
            "There is no cure: rogue out infected plants early.",
            "Control whiteflies (yellow sticky traps, neem or approved insecticides).",
            "Use insect-proof netting on seedlings.",
        ],
        "prevention": "Resistant or tolerant varieties, reflective mulch, remove weeds that host whiteflies.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "common": "Mosaic virus",
        "latin": "ToMV",
        "kind": "Viral",
        "symptoms": "Light and dark green mottling, distorted fern-like leaves, stunted growth. Spreads by touch and tools.",
        "action": [
            "Remove infected plants; no chemical cure.",
            "Wash hands and disinfect tools between plants.",
            "Do not smoke or handle tobacco near plants.",
        ],
        "prevention": "Resistant varieties, clean seed, sanitise tools and trellis.",
    },
    "Tomato___healthy": {
        "common": "Healthy leaf",
        "latin": "",
        "kind": "None",
        "symptoms": "Even green colour, no spots, curling, mottling or webbing detected.",
        "action": [
            "Nothing to treat. Keep scouting weekly.",
        ],
        "prevention": "Keep watering at the base, good airflow, and rotate beds each season.",
    },
}
