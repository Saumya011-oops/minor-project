"""A1 portrait poster in the PDEU template's structure and palette.
Run: <scratch venv python> poster_build.py
"""
import sys
from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deck_build as D          # reuse primitives (tb, rect, bullets, pic, arrow, chip) -- builds deck as a side effect
from deck_build import tb, rect, bullets, pic, arrow, chip, rgb

A = HERE.parent / "assets"
OUT = HERE.parent / "Poster_Plant_Disease_Severity.pptx"

PUR, PUR2, LAV, LAV2, PALE = "6B3FA0", "9B6BD1", "E6D3FB", "DBB7FF", "F6EEFF"
BLUE, BLUEP, GREEN, ORANGE, INK, GREY = "4472C4", "D9E2F3", "5F9E3C", "C55A11", "1A1A1A", "595959"
SERIF, SANS = "Times New Roman", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(21388388), Emu(30275213)
W, H = 21388388 / 914400, 30275213 / 914400
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb("FFFFFF")
M = 0.55
CW = W - 2 * M


def band(y, text, x=0, w=None, h=0.62):
    w = w or W
    r = rect(s, x, y, w, h, PUR2, None, 0)
    tb(s, x, y, w, h, text, size=34, font=SERIF, bold=True, color="FFFFFF", align="c", anchor="m")
    return y + h


def panel(x, y, w, h, title, fill=PALE, line=LAV2, tcolor=PUR, tsize=30):
    rect(s, x, y, w, h, fill, line, 0.18, lw=1.5)
    if title:
        tb(s, x + 0.25, y + 0.12, w - 0.5, 0.6, title, size=tsize, font=SERIF, bold=True, color=tcolor)


def bl(x, y, w, h, items, size=22, color=INK, gap=8, bc=PUR):
    return bullets(s, x, y, w, h, items, size=size, color=color, gap=gap, bullet_color=bc)


# ---------------------------------------------------------------- header
rect(s, 0, 0, W, 2.6, LAV, None, 0)
pic(s, A / "brand/pdeu_logo_hi.png", 0.45, 0.2, 2.1)
tb(s, 2.9, 0.2, W - 3.4, 1.5, [[("AI-Based Plant Disease Severity Prediction for Tomato Leaves", {"size": 46, "bold": True, "color": PUR, "font": SERIF})],
                                 [("Disease classification \u00b7 lesion segmentation \u00b7 severity estimation \u00b7 web application", {"size": 24, "italic": True, "color": "4B2A75", "font": SERIF})]],
   align="c", anchor="m", spacing=0)
tb(s, 2.9, 1.9, W - 3.4, 0.55, [[("Project No.: [ ]   |   Roll no. & Name: 23BCP340 Saumya Thacker · 23BCP317 Hiren Prajapati   |   Faculty Guide: Dr. Meera Khanna   |   Dept. of CSE, SoT, PDEU",
                                   {"size": 19, "italic": True, "bold": True, "color": "4B2A75", "font": SERIF})]], align="c", anchor="m")

# ---------------------------------------------------------------- motivation | objective
y = 2.75
half = (W - 0.06) / 2
band(y, "Brief Motivation", 0, half); band(y, "Objective", half + 0.06, half)
y += 0.85
bl(M, y, half - M - 0.3, 3.6, [
    [("Severity decides the action: ", {"bold": True, "color": PUR}), ("a few spots means remove a leaf; half a leaf means treat or pull the plant.", {})],
    [("Lab accuracy is misleading: ", {"bold": True, "color": PUR}), ("our first model scored 93.5% on PlantVillage but only 28.0% on real field photos.", {})],
    [("No ready labels: ", {"bold": True, "color": PUR}), ("lab data has no field look and no severity; field data is small and lesion masks are rare.", {})],
    [("Need: ", {"bold": True, "color": PUR}), ("one photo → disease, % of leaf diseased and advice, measured on unseen field photos.", {})]], size=23, gap=10)
rect(s, half + 0.06 + M, y, half - 2 * M, 1.62, PALE, PUR2, 0.15, lw=2)
tb(s, half + 0.06 + M + 0.25, y + 0.08, half - 2 * M - 0.5, 1.3, [[("PRIMARY OBJECTIVE", {"size": 18, "bold": True, "color": PUR2})],
                                                                     [("Identify tomato leaf diseases from a photo, measure severity as % of leaf area, and deliver both through a web app, tested on field photos never seen in training.",
                                                                       {"size": 22, "bold": True, "color": INK})]], spacing=2)
bl(half + 0.06 + M, y + 1.8, half - 2 * M, 2.0, [
    "Classify 10 tomato conditions robustly across three field datasets",
    "Segment lesions and compare unsupervised vs. supervised U-Nets",
    "Compute severity with SAM 2 leaf masks; validate against human masks",
    "Serve everything in a web app with advice, journal and feedback"], size=22, gap=6)

# ---------------------------------------------------------------- methodology
y = 7.35
band(y, "Methodology")
y += 0.78
tb(s, M, y, 14, 0.6, [[("Leaf Ledger Workflow", {"size": 32, "bold": True, "color": PUR, "font": SERIF})]])
lg = [("Input", PUR), ("Learning", BLUE), ("Measurement", GREEN), ("Output", ORANGE)]
for i, (t, c) in enumerate(lg):
    x = 13.6 + i * 2.3
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + 0.2), Inches(0.24), Inches(0.24))
    o.fill.solid(); o.fill.fore_color.rgb = rgb(c); o.line.fill.background()
    tb(s, x + 0.32, y + 0.08, 2.0, 0.5, t, size=20, color=GREY)
y += 0.8
steps = [("Four datasets", "PlantVillage 18,160 lab · PlantDoc, CCMT, PlantSeg field", PUR),
         ("Leak-free splits", "MD5 + dHash dedup · val picks, test once", PUR),
         ("Balanced training", "34% lab, 22% per field set", BLUE),
         ("Classifier ensemble", "DINOv2-S + ConvNeXt-T, equal weights", BLUE),
         ("Lesion U-Net", "ResNet34, human masks + healthy negatives", BLUE),
         ("SAM 2 leaf mask", "point prompts inside each lesion", GREEN),
         ("Severity %", "lesion area ÷ leaf area → 5 classes", GREEN),
         ("Evaluation", "accuracy, F1, Dice, IoU, MAE, class agreement", GREEN),
         ("Advice engine", "disease + severity + confidence", ORANGE),
         ("Web app", "FastAPI + React · journal · feedback", ORANGE)]
bw, bh, gx = 3.75, 1.5, 0.405
for i, (t, d, c) in enumerate(steps):
    row, col = i // 5, i % 5
    x = M + col * (bw + gx); yy = y + row * (bh + 0.45)
    rect(s, x, yy, bw, bh, "FFFFFF", c, 0.15, lw=2.5)
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.15), Inches(yy + 0.15), Inches(0.5), Inches(0.5))
    o.fill.solid(); o.fill.fore_color.rgb = rgb(c); o.line.fill.background()
    tf = o.text_frame; tf.margin_left = tf.margin_right = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(i + 1); r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = rgb("FFFFFF")
    tb(s, x + 0.75, yy + 0.1, bw - 0.85, 0.6, t, size=21, bold=True, anchor="m")
    tb(s, x + 0.15, yy + 0.72, bw - 0.3, 0.7, d, size=17, color=GREY)
    if col < 4:
        arrow(s, x + bw + 0.03, yy + bh / 2, x + bw + gx - 0.03, yy + bh / 2, INK, 2)
# snake connector row1 -> row2
ry = y + bh
xr = M + 4 * (bw + gx) + bw / 2; xl = M + bw / 2
c1 = s.shapes.add_connector(1, Inches(xr), Inches(ry), Inches(xr), Inches(ry + 0.22)); c1.line.color.rgb = rgb(INK); c1.line.width = Pt(2)
c2 = s.shapes.add_connector(1, Inches(xl), Inches(ry + 0.22), Inches(xr), Inches(ry + 0.22)); c2.line.color.rgb = rgb(INK); c2.line.width = Pt(2)
arrow(s, xl, ry + 0.22, xl, ry + 0.45, INK, 2)

y = y + 2 * bh + 0.45 + 0.35
pw = (CW - 2 * 0.35) / 3
ph = 5.55
# panel 1: data funnel
x = M
panel(x, y, pw, ph, "Data & Evaluation Protocol")
fun = [("18,160", "PlantVillage lab images (10 classes)", PUR, 1.0), ("5,698", "field photos: PlantDoc · CCMT · PlantSeg", "7E57B5", 0.92),
       ("3,425", "field training images", BLUE, 0.84), ("591", "field validation (all choices)", "6F95D6", 0.76), ("1,682", "field test photos, scored once", GREEN, 0.68),
       ("133", "PlantSeg photos with human lesion masks (test)", ORANGE, 0.6)]
for i, (n, t, c, f) in enumerate(fun):
    ww = (pw - 0.5) * f; xx = x + 0.25 + ((pw - 0.5) - ww) / 2; yy = y + 0.8 + i * 0.66
    r = rect(s, xx, yy, ww, 0.6, c, None, 0.12)
    tb(s, xx, yy, ww, 0.6, [[(n + "  ", {"bold": True, "size": 21, "color": "FFFFFF"}), (t, {"size": 15.5, "color": "FFFFFF"})]], align="c", anchor="m")
tb(s, x + 0.25, y + 4.8, pw - 0.5, 0.7, "Near-duplicate photos (perceptual hash) never cross a split. One duplicate leak once inflated our PlantDoc score to 42.4%.",
   size=16, italic=True, color=GREY)
# panel 2: severity pipeline with real masks
x = M + pw + 0.35
panel(x, y, pw, ph, "Severity: Two Masks, One Number")
iw = (pw - 0.5 - 3 * 0.15) / 4
labs = ["photo", "lesions (U-Net)", "leaf (SAM 2)", "damage map"]
for j in range(4):
    xx = x + 0.25 + j * (iw + 0.15)
    pic(s, A / f"stages/septoria_leaf_spot_{j}{['photo','lesion','leaf','overlay'][j]}.png", xx, y + 0.9, iw, iw, radius=0.05)
    tb(s, xx, y + 0.95 + iw, iw, 0.4, labs[j], size=15, align="c", color=GREY)
yy = y + 1.4 + iw
rect(s, x + 0.25, yy, pw - 0.5, 1.05, BLUEP, BLUE, 0.12, lw=1.5)
tb(s, x + 0.25, yy, pw - 0.5, 1.05, [[("Severity = lesion ÷ leaf × 100 = ", {"size": 20, "font": SERIF, "bold": True}),
                                      ("65.0% (Severe)", {"size": 20, "font": SERIF, "bold": True, "color": ORANGE})]], align="c", anchor="m")
bands = [("Trace", "<1%", "8CC063"), ("Low", "1–10", GREEN), ("Moderate", "10–25", "E8B21E"), ("High", "25–50", "E07B1F"), ("Severe", "≥50", ORANGE)]
bw2 = (pw - 0.5 - 4 * 0.1) / 5
for j, (n, r_, c) in enumerate(bands):
    xx = x + 0.25 + j * (bw2 + 0.1)
    rect(s, xx, yy + 1.2, bw2, 0.85, c, None, 0.1)
    tb(s, xx, yy + 1.2, bw2, 0.85, [[(n, {"bold": True, "size": 16, "color": "FFFFFF"})], [(r_ + ("" if "%" in r_ else "%"), {"size": 14, "color": "FFFFFF"})]], align="c", anchor="m")
# panel 3: three-step classifier
x = M + 2 * (pw + 0.35)
panel(x, y, pw, ph, "Classifier: Step by Step")
lad = [("Baseline MobileNetV2 (lab only)", "28.0%", "BBBBC6"), ("+ field images, set-valued loss", "49.2%", "A99BD0"),
       ("Full fine-tune, domain-balanced", "62.3%", "8F7CC8"), ("DINOv2-S / ConvNeXt-T", "75.4%", PUR2), ("Equal ensemble (final)", "78.1%", PUR)]
for i, (t, v, c) in enumerate(lad):
    yy = y + 0.85 + i * 0.8
    rect(s, x + 0.25, yy, pw - 0.5, 0.72, c, None, 0.12)
    tb(s, x + 0.45, yy, pw - 2.3, 0.72, t, size=18, bold=True, color="FFFFFF", anchor="m")
    tb(s, x + pw - 2.0, yy, 1.6, 0.72, v, size=24, bold=True, color="FFFFFF", anchor="m", align="r", font=SERIF)
tb(s, x + 0.25, y + 4.85, pw - 0.5, 0.65, "Mean accuracy over 3 independent field test sets. Lab accuracy stayed 91–99% throughout.", size=16, italic=True, color=GREY)

# ---------------------------------------------------------------- results
y = y + ph + 0.3
band(y, "Results")
y += 0.85
ch_h = 5.25
charts = [("Field Accuracy by Stage (%)", A / "figs/field_progress_poster.png",
           "Field accuracy 28.0 → 78.1% while lab stays 99.2%. The lab–field gap fell from 65.5 to 21.1 points."),
          ("Lesion Segmentation (PlantSeg test, %)", A / "figs/seg_bars_poster.png",
           "Human masks + ImageNet encoder: Dice 29.2 → 71.5%, IoU 17.1 → 55.7% on 133 field photos."),
          ("Severity vs Human-Mask Reference", A / "figs/severity_scatter_poster.png",
           "90% within one severity class; MAE 16.2 pts (median 8.2); healthy leaves < 1%: 100% lab, 91% field.")]
for i, (t, img, cap) in enumerate(charts):
    x = M + i * (pw + 0.35)
    panel(x, y, pw, ch_h, t, fill="FFFFFF", line=LAV2, tsize=27)
    pic(s, img, x + 0.25, y + 0.72, pw - 0.5, 3.4, fit="contain")
    tb(s, x + 0.25, y + 4.18, pw - 0.5, 1.0, cap, size=17, color=INK)
y += ch_h + 0.25
bh3 = 3.95
# key results
x = M
rect(s, x, y, pw, bh3, "FFFFFF", GREEN, 0.15, lw=2.5)
tb(s, x + 0.25, y + 0.1, pw - 0.5, 0.6, "Key Results", size=27, bold=True, font=SERIF, color=GREEN)
bl(x + 0.25, y + 0.75, pw - 0.5, 3.9, [
    [("Field: ", {"bold": True}), ("CCMT 87.4%, PlantSeg 81.6%, PlantDoc 65.4% (lab 99.2%)", {})],
    [("Strong: ", {"bold": True}), ("healthy 99%, leaf curl 85–100%, late blight 79–100%", {})],
    [("Weak: ", {"bold": True}), ("bacterial spot 46–59%, mosaic 44–48%", {})],
    [("Leaf masks: ", {"bold": True}), ("SAM 2 IoU 85.2% (median 94%) on lab leaves", {})]], size=18.5, gap=6, bc=GREEN)
# web app
x = M + pw + 0.35
rect(s, x, y, pw, bh3, "FFFFFF", BLUE, 0.15, lw=2.5)
tb(s, x + 0.25, y + 0.1, pw - 0.5, 0.6, "Web App: Leaf Ledger", size=27, bold=True, font=SERIF, color=BLUE)
pic(s, A / "ui/view_late_blight.png", x + 0.25, y + 0.72, pw - 0.5, 2.25, fit="contain", border="C9CEC6")
tb(s, x + 0.25, y + 3.0, pw - 0.5, 0.9, "Late blight, 93% · 11.4% of leaf · “act today”. 1–3 s per photo, offline; safety gates for non-leaf and low-confidence inputs.",
   size=16, color=INK)
# limitations
x = M + 2 * (pw + 0.35)
rect(s, x, y, pw, bh3, "FFFFFF", ORANGE, 0.15, lw=2.5)
tb(s, x + 0.25, y + 0.1, pw - 0.5, 0.6, "Limitations", size=27, bold=True, font=SERIF, color=ORANGE)
bl(x + 0.25, y + 0.75, pw - 0.5, 3.9, [
    "Cluttered web photos (PlantDoc) still far below lab accuracy",
    "No smartphone photos from local farms yet",
    "Severity reference uses SAM leaves, not human leaf outlines",
    "Small test sets for some classes (n < 20)"], size=18.5, gap=6, bc=ORANGE)

# ---------------------------------------------------------------- outcomes + refs
y += bh3 + 0.3
band(y, "Outcomes", 0, half); band(y, "Bibliography & References", half + 0.06, half)
y += 0.8
bl(M, y, half - M - 0.3, 3.3, [
    [("Working end-to-end system: ", {"bold": True, "color": PUR}), ("photo → disease → lesion + leaf masks → severity % → advice.", {})],
    [("Honest field evaluation: ", {"bold": True, "color": PUR}), ("3 independent test sets, duplicates removed, scored once.", {})],
    [("78.1% field accuracy, 71.5% lesion Dice, 90% severity within one class.", {"bold": True})],
    [("Next: ", {"bold": True, "color": PUR}), ("own phone photos, potato and corn, an offline phone model.", {})]], size=19.5, gap=6)
refs = ["[1] S. P. Mohanty et al., “Using deep learning for image-based plant disease detection,” Front. Plant Sci., 2016.",
        "[2] D. Singh et al., “PlantDoc: A dataset for visual plant disease detection,” CoDS-COMAD, 2020.",
        "[3] T. Wei et al., “PlantSeg: In-the-wild dataset for plant disease segmentation,” arXiv:2409.04038, 2024.",
        "[4] W. Xiang et al., “Crop pest and disease recognition based on improved YOLOv7-U-Net,” Appl. Sci., 15:4864, 2025.",
        "[5] S. Wang et al., “Deep learning for plant disease and pest detection: A review,” Remote Sens., 17:698, 2025.",
        "[6] M. Oquab et al., “DINOv2,” TMLR, 2024; Z. Liu et al., “A ConvNet for the 2020s,” CVPR, 2022.",
        "[7] N. Ravi et al., “SAM 2: Segment anything in images and videos,” arXiv:2408.00714, 2024."]
tb(s, half + 0.06 + M, y, half - 2 * M, 3.3, [[(r, {"size": 14})] for r in refs], spacing=3, color=INK)

prs.save(OUT)
print("saved", OUT)
