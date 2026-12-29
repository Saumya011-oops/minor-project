"""Builds the final-evaluation presentation (16:9) with python-pptx.
Native shapes and charts; entrance animations and transitions are written as OOXML timing.
Run: <scratch venv python> deck_build.py
"""
import copy, json
from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.oxml.ns import qn
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A = HERE.parent / "assets"
OUT = HERE.parent / "Presentation_Plant_Disease_Severity.pptx"

FOREST, LEAF, LEAF2, SOFT = "1F3A2B", "2F5D3A", "447A52", "E9F0E6"
TOMATO, TOMSOFT, AMBER, AMBSOFT = "C8442F", "F8E4DF", "B9821F", "F6EDD8"
BLUE, BLUESOFT = "3B6E8F", "E1EBF2"
INK, MUTE, LINE, WHITE, PAPER = "1D221E", "5C635C", "D3D9D0", "FFFFFF", "F6F8F4"
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def rgb(h): return RGBColor.from_string(h)


# ------------------------------------------------------------------ primitives
def tb(s, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align="l", anchor="t",
       italic=False, spacing=None, margin=0.0, name=None):
    """paras: str | list of paragraphs; paragraph = str | list of (text, opts) runs."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
    if isinstance(paras, str): paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
        if spacing: para.space_after = Pt(spacing)
        runs = [(p, {})] if isinstance(p, str) else p
        for text, o in runs:
            r = para.add_run(); r.text = text
            f = r.font; f.size = Pt(o.get("size", size)); f.name = o.get("font", font)
            f.bold = o.get("bold", bold); f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    if name: box.name = name
    return box


def bullets(s, x, y, w, h, items, size=16, color=INK, gap=8, bullet_color=LEAF, sym="●"):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True
    for side in ("left", "right", "top", "bottom"): setattr(tf, f"margin_{side}", 0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.26))); pPr.set("indent", str(-Inches(0.26)))
        bu = etree.SubElement(pPr, qn("a:buClr")); c = etree.SubElement(bu, qn("a:srgbClr")); c.set("val", bullet_color)
        bs = etree.SubElement(pPr, qn("a:buSzPct")); bs.set("val", "80000")
        bf = etree.SubElement(pPr, qn("a:buFont")); bf.set("typeface", "Arial")
        bc = etree.SubElement(pPr, qn("a:buChar")); bc.set("char", sym)
        runs = [(it, {})] if isinstance(it, str) else it
        for text, o in runs:
            r = p.add_run(); r.text = text
            r.font.size = Pt(o.get("size", size)); r.font.name = BODY; r.font.bold = o.get("bold", False)
            r.font.italic = o.get("italic", False); r.font.color.rgb = rgb(o.get("color", color))
    return box


def rect(s, x, y, w, h, fill=WHITE, line=None, radius=0.08, shadow=False, lw=1.0):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = min(0.5, radius / min(w, h))
    if fill is None: shp.fill.background()
    else: shp.fill.solid(); shp.fill.fore_color.rgb = rgb(fill)
    if line: shp.line.color.rgb = rgb(line); shp.line.width = Pt(lw)
    else: shp.line.fill.background()
    if not shadow:
        sp = shp._element.spPr; ef = etree.SubElement(sp, qn("a:effectLst"))
    else:
        sp = shp._element.spPr; ef = etree.SubElement(sp, qn("a:effectLst"))
        sh = etree.SubElement(ef, qn("a:outerShdw"), blurRad="76200", dist="19050", dir="5400000", algn="t", rotWithShape="0")
        c = etree.SubElement(sh, qn("a:srgbClr"), val="000000"); etree.SubElement(c, qn("a:alpha"), val="18000")
    shp.text_frame.text = ""
    return shp


def card(s, x, y, w, h, title, body, fill=WHITE, line=LINE, tcolor=INK, bsize=14, tsize=17, num=None, numfill=LEAF, shadow=True):
    g = s.shapes.add_group_shape()
    r = rect(g, x, y, w, h, fill, line, 0.12, shadow=shadow)
    tx = x + 0.22
    if num is not None:
        c = g.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.22), Inches(y + 0.22), Inches(0.42), Inches(0.42))
        c.fill.solid(); c.fill.fore_color.rgb = rgb(numfill); c.line.fill.background()
        etree.SubElement(c._element.spPr, qn("a:effectLst"))
        c.text_frame.text = ""; p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        rr = p.add_run(); rr.text = str(num); rr.font.size = Pt(14); rr.font.bold = True; rr.font.name = BODY; rr.font.color.rgb = rgb(WHITE)
        c.text_frame.margin_left = c.text_frame.margin_right = 0; c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        tb(g, x + 0.75, y + 0.2, w - 0.95, 0.5, title, size=tsize, bold=True, color=tcolor, anchor="m")
        tb(g, x + 0.22, y + 0.78, w - 0.44, h - 0.9, body, size=bsize, color=MUTE)
    else:
        tb(g, tx, y + 0.18, w - 0.44, 0.45, title, size=tsize, bold=True, color=tcolor)
        tb(g, tx, y + 0.66, w - 0.44, h - 0.75, body, size=bsize, color=MUTE)
    return g


def pic(s, path, x, y, w, h=None, fit="cover", border=None, radius=None):
    path = str(path)
    im = Image.open(path); iw, ih = im.size
    if h is None:
        h = w * ih / iw
        p = s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    elif fit == "contain":
        sc = min(w / iw, h / ih); ww, hh = iw * sc, ih * sc
        p = s.shapes.add_picture(path, Inches(x + (w - ww) / 2), Inches(y + (h - hh) / 2), Inches(ww), Inches(hh))
    else:
        p = s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
        box, img = w / h, iw / ih
        if img > box:
            c = (1 - box / img) / 2; p.crop_left = p.crop_right = c
        else:
            c = (1 - img / box) / 2; p.crop_top = p.crop_bottom = c
    if radius:
        sp = p._element.spPr
        geom = sp.find(qn("a:prstGeom"))
        geom.set("prst", "roundRect"); av = geom.find(qn("a:avLst"))
        gd = etree.SubElement(av, qn("a:gd"), name="adj", fmla=f"val {int(radius * 50000 / 0.5)}")
    if border:
        p.line.color.rgb = rgb(border); p.line.width = Pt(0.75)
    return p


def arrow(s, x1, y1, x2, y2, color=INK, w=1.75):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color); c.line.width = Pt(w)
    ln = c.line._get_or_add_ln(); te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
    return c


def chip(s, x, y, text, fill=SOFT, color=LEAF, size=11, w=None, bold=True):
    w = w or (0.16 + 0.085 * len(text) * size / 11)
    r = rect(s, x, y, w, 0.32, fill, None, 0.16)
    tf = r.text_frame; tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    rr = p.add_run(); rr.text = text; rr.font.size = Pt(size); rr.font.bold = bold; rr.font.name = BODY; rr.font.color.rgb = rgb(color)
    return r


def stat(s, x, y, w, big, label, color=LEAF, bsize=44, lsize=13, lcolor=MUTE, align="l"):
    g = s.shapes.add_group_shape()
    tb(g, x, y, w, 0.85, big, size=bsize, font=HEAD, bold=True, color=color, align=align)
    tb(g, x, y + 0.85, w, 0.6, label, size=lsize, color=lcolor, align=align)
    return g


# ------------------------------------------------------------------ animation
SEQ = {}


def anim(s, shp, eff="fade", delay=None, dur=500):
    """Queue an entrance effect; plays automatically after the slide appears, in order."""
    SEQ.setdefault(id(s), (s, []))[1].append((shp, eff, delay, dur))
    return shp


_ID = [100]


def nid():
    _ID[0] += 1; return str(_ID[0])


P = "http://schemas.openxmlformats.org/presentationml/2006/main"


def E(tag, **a):
    el = etree.Element(qn(tag))
    for k, v in a.items(): el.set(k, str(v))
    return el


def sub(parent, tag, **a):
    el = E(tag, **a); parent.append(el); return el


def beh_target(cbhvr, spid):
    t = sub(cbhvr, "p:tgtEl"); sub(t, "p:spTgt", spid=spid)


def effect_par(spid, eff, delay, dur, first):
    preset = {"fade": ("10", "0"), "wipeL": ("22", "8"), "wipeU": ("22", "4"), "up": ("42", "0"), "zoom": ("53", "16"),
              "left": ("2", "8")}[eff]
    par = E("p:par")
    ctn = sub(par, "p:cTn", id=nid(), presetID=preset[0], presetClass="entr", presetSubtype=preset[1], fill="hold",
              nodeType="afterEffect" if first else "withEffect")
    st = sub(ctn, "p:stCondLst"); sub(st, "p:cond", delay=str(delay))
    ch = sub(ctn, "p:childTnLst")
    # visibility
    st_ = sub(ch, "p:set"); cb = sub(st_, "p:cBhvr"); c2 = sub(cb, "p:cTn", id=nid(), dur="1", fill="hold")
    s2 = sub(c2, "p:stCondLst"); sub(s2, "p:cond", delay="0"); beh_target(cb, spid)
    al = sub(cb, "p:attrNameLst"); an = sub(al, "p:attrName"); an.text = "style.visibility"
    to = sub(st_, "p:to"); sub(to, "p:strVal", val="visible")
    if eff in ("fade", "up", "zoom"):
        ae = sub(ch, "p:animEffect", transition="in", filter="fade"); cb = sub(ae, "p:cBhvr")
        sub(cb, "p:cTn", id=nid(), dur=str(dur)); beh_target(cb, spid)
    if eff in ("wipeL", "wipeU"):
        ae = sub(ch, "p:animEffect", transition="in", filter="wipe(left)" if eff == "wipeL" else "wipe(down)")
        cb = sub(ae, "p:cBhvr"); sub(cb, "p:cTn", id=nid(), dur=str(dur)); beh_target(cb, spid)
    if eff in ("up", "left"):
        for attr, frm in (("ppt_x", "#ppt_x" if eff == "up" else "#ppt_x-0.08"), ("ppt_y", "#ppt_y+0.06" if eff == "up" else "#ppt_y")):
            a = sub(ch, "p:anim", calcmode="lin", valueType="num"); cb = sub(a, "p:cBhvr", additive="base")
            sub(cb, "p:cTn", id=nid(), dur=str(dur), fill="hold"); beh_target(cb, spid)
            al = sub(cb, "p:attrNameLst"); an = sub(al, "p:attrName"); an.text = attr
            tl = sub(a, "p:tavLst")
            for tm, v in (("0", frm), ("100000", f"#{attr}")):
                tav = sub(tl, "p:tav", tm=tm); vv = sub(tav, "p:val"); sub(vv, "p:strVal", val=v)
        if eff == "left":
            ae = sub(ch, "p:animEffect", transition="in", filter="fade"); cb = sub(ae, "p:cBhvr")
            sub(cb, "p:cTn", id=nid(), dur=str(dur)); beh_target(cb, spid)
    if eff == "zoom":
        a = sub(ch, "p:animScale"); cb = sub(a, "p:cBhvr"); sub(cb, "p:cTn", id=nid(), dur=str(dur), fill="hold"); beh_target(cb, spid)
        sub(a, "p:from", x="60000", y="60000"); sub(a, "p:to", x="100000", y="100000")
    return par


def build_timing(s, items, transition):
    sld = s._element
    for old in sld.findall(qn("p:timing")) + sld.findall(qn("p:transition")): sld.remove(old)
    tr = E("p:transition", spd="med")
    if transition == "push": tr.set("spd", "slow"); sub(tr, "p:push", dir="u")
    elif transition == "wipe": sub(tr, "p:wipe", dir="r")
    elif transition == "cover": sub(tr, "p:cover", dir="l")
    else: sub(tr, "p:fade")
    sld.append(tr)
    if not items: return
    _ID[0] = 2
    timing = E("p:timing"); tl = sub(timing, "p:tnLst"); par = sub(tl, "p:par")
    root = sub(par, "p:cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot")
    rc = sub(root, "p:childTnLst"); seq = sub(rc, "p:seq", concurrent="1", nextAc="seek")
    ms = sub(seq, "p:cTn", id="2", dur="indefinite", nodeType="mainSeq"); mc = sub(ms, "p:childTnLst")
    outer = sub(mc, "p:par"); oc = sub(outer, "p:cTn", id=nid(), fill="hold")
    st = sub(oc, "p:stCondLst"); sub(st, "p:cond", delay="indefinite")
    cnd = sub(st, "p:cond", evt="onBegin", delay="0"); tn = sub(cnd, "p:tn", val="2")
    och = sub(oc, "p:childTnLst")
    inner = sub(och, "p:par"); ic = sub(inner, "p:cTn", id=nid(), fill="hold")
    st2 = sub(ic, "p:stCondLst"); sub(st2, "p:cond", delay="0"); ich = sub(ic, "p:childTnLst")
    t = 0; bld = []
    for i, (shp, eff, delay, dur) in enumerate(items):
        t = t + (delay if delay is not None else (0 if i == 0 else 220))
        ich.append(effect_par(shp.shape_id, eff, t, dur, i == 0))
        if shp.has_text_frame if hasattr(shp, "has_text_frame") else False:
            bld.append(shp.shape_id)
    pl = sub(seq, "p:prevCondLst"); c = sub(pl, "p:cond", evt="onPrev", delay="0"); tg = sub(c, "p:tgtEl"); sub(tg, "p:sldTgt")
    nl = sub(seq, "p:nextCondLst"); c = sub(nl, "p:cond", evt="onNext", delay="0"); tg = sub(c, "p:tgtEl"); sub(tg, "p:sldTgt")
    if bld:
        bl = sub(timing, "p:bldLst")
        for sid in bld: sub(bl, "p:bldP", spid=sid, grpId="0", animBg="1")
    sld.append(timing)


# ------------------------------------------------------------------ slide frame
N = [0]
TRANS = {}


def new_slide(kicker=None, title=None, dark=False, transition="fade", notes=None):
    s = prs.slides.add_slide(BLANK); N[0] += 1
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = rgb(FOREST if dark else WHITE)
    if kicker:
        tb(s, 0.6, 0.38, 9, 0.3, kicker.upper(), size=11.5, bold=True, color=TOMATO if not dark else "E8B4A8")
        s.shapes[-1].text_frame.paragraphs[0].runs[0].font._element.set("spc", "200")
    if title:
        tb(s, 0.6, 0.62, 12.1, 0.8, title, size=32, font=HEAD, bold=True, color=WHITE if dark else INK)
    if not dark and N[0] > 1:
        tb(s, 0.6, 7.03, 8, 0.28, "Plant disease severity prediction  ·  Minor Project  ·  PDEU",
           size=10, color="8A9088")
        tb(s, 11.9, 7.03, 0.85, 0.28, f"{N[0]:02d}", size=10, color="8A9088", align="r", bold=True)
    if notes: s.notes_slide.notes_text_frame.text = notes
    TRANS[id(s)] = transition
    return s


# ================================================================== SLIDES
info = json.load(open(A / "stages/info.json"))

# 1 ---------------------------------------------------------------- TITLE
s = new_slide(dark=True, transition="fade", notes=(
    "Good morning. We are Saumya Thacker and Hiren Prajapati. Our project is AI-based plant disease severity "
    "prediction for tomato leaves: from one photo, the system names the disease, measures how much of the leaf is "
    "damaged, and tells the grower what to do."))
ph = pic(s, A / "stages/septoria_leaf_spot_3overlay.png", 8.05, 0, 5.283, 7.5)
logo = pic(s, A / "brand/pdeu_logo_hi.png", 0.6, 0.55, 0.85)
k = tb(s, 1.6, 0.7, 6, 0.6, [[("MINOR PROJECT  ·  FINAL EVALUATION", {"bold": True, "color": "E8B4A8", "size": 12})],
                             [("B.Tech CSE  ·  Semester VII  ·  PDEU", {"color": "B9C7BC", "size": 12})]])
t1 = tb(s, 0.6, 1.95, 7.2, 2.3, [[("How sick is this leaf?", {"size": 44, "bold": True, "color": WHITE, "font": HEAD})],
                                  [("AI-based plant disease severity prediction for tomato", {"size": 22, "color": "CFE0D2", "font": HEAD, "italic": True})]],
        spacing=6)
t2 = tb(s, 0.6, 4.35, 7.2, 1.0, "Disease classification · lesion segmentation · severity estimation · web app",
        size=15, color="B9C7BC")
team = s.shapes.add_group_shape()
rect(team, 0.6, 5.2, 7.0, 1.6, "28503A", None, 0.12)
tb(team, 0.85, 5.35, 3.4, 1.4, [[("TEAM", {"bold": True, "size": 10.5, "color": "E8B4A8"})],
                                 [("Saumya Thacker  ·  23BCP340", {"size": 15, "color": WHITE, "bold": True})],
                                 [("Hiren Prajapati  ·  23BCP317", {"size": 15, "color": WHITE, "bold": True})]], spacing=3)
tb(team, 4.45, 5.35, 3.0, 1.4, [[("GUIDE", {"bold": True, "size": 10.5, "color": "E8B4A8"})],
                                 [("Dr. Meera Khanna", {"size": 15, "color": WHITE, "bold": True})],
                                 [("Dept. of CSE, School of Technology", {"size": 12, "color": "B9C7BC"})],
                                 [("Evaluation: [date]", {"size": 12, "color": "B9C7BC"})]], spacing=2)
cap = tb(s, 8.25, 6.85, 4.9, 0.4, "Real output: Septoria leaf spot, 65% of the leaf measured as diseased", size=10.5,
         color=WHITE, italic=True)
for shp, e in ((ph, "fade"), (logo, "fade"), (k, "fade"), (t1, "up"), (t2, "up"), (team, "up"), (cap, "fade")):
    anim(s, shp, e)

# 2 ---------------------------------------------------------------- INTRODUCTION
s = new_slide("01 · Introduction", "A leaf photo should answer two questions", notes=(
    "Tomato diseases start on the leaves. Pathogens and pests cost 17 to 30 percent of yield in major crops. "
    "A grower needs two answers: which disease, and how much of the leaf it has taken. The second decides the action: "
    "remove a leaf, spray, or pull the plant. Severity is measured as percent of leaf area, and visual estimates vary a lot "
    "between people."))
c1 = card(s, 0.6, 1.75, 3.9, 2.25, "Which disease?", "Ten tomato conditions: blights, leaf spots, mould, mites and two viruses, plus healthy.", num=1)
c2 = card(s, 0.6, 4.2, 3.9, 2.25, "How much of the leaf?", "Severity = % of leaf area with symptoms. This decides whether to remove a leaf, spray, or pull the plant.", num=2, numfill=TOMATO)
p1 = pic(s, A / "stages/late_blight_0photo.png", 4.85, 1.75, 3.6, 4.7, radius=0.06)
p2 = pic(s, A / "stages/late_blight_3overlay.png", 8.65, 1.75, 4.08, 2.85, radius=0.06)
st1 = stat(s, 8.75, 4.75, 4.0, "17–30%", "of yield in major food crops is lost to pathogens and pests (Savary et al., 2019)", color=TOMATO)
lab = tb(s, 4.85, 6.5, 7.9, 0.35, "Same late-blight leaf: photo (left) and what our system measures (right, 11.4% of the leaf)", size=11, color=MUTE, italic=True)
for shp, e in ((c1, "up"), (c2, "up"), (p1, "fade"), (p2, "wipeL"), (st1, "zoom"), (lab, "fade")): anim(s, shp, e)

# 3 ---------------------------------------------------------------- PROBLEM
s = new_slide("02 · Problem statement & motivation", "99% in the lab is not 99% in the field", notes=(
    "Most projects train on PlantVillage, which is leaves on a plain grey sheet. Our own first model scored 93.5 percent "
    "there but only 28 percent on real field photos. Field data is small and messy, and pixel-level lesion labels are rare. "
    "So the problem had to be defined and measured on field photos from day one."))
mont = pic(s, A / "figs/lab_vs_field.png", 0.6, 1.65, 8.1)
g = s.shapes.add_group_shape()
rect(g, 9.05, 1.65, 3.68, 3.35, SOFT, None, 0.12)
tb(g, 9.3, 1.8, 3.3, 0.35, "OUR FIRST MODEL (MobileNetV2)", size=11, bold=True, color=LEAF)
tb(g, 9.3, 2.2, 1.7, 0.8, "93.5%", size=36, font=HEAD, bold=True, color=LEAF)
tb(g, 9.3, 2.95, 1.6, 0.4, "lab photos", size=12, color=MUTE)
tb(g, 11.0, 2.2, 1.7, 0.8, "28.0%", size=36, font=HEAD, bold=True, color=TOMATO)
tb(g, 11.0, 2.95, 1.6, 0.4, "field photos", size=12, color=MUTE)
tb(g, 9.3, 3.5, 3.25, 1.4, "Clean grey backgrounds teach the model shortcuts that do not exist on a farm.", size=13.5, color=INK)
pb = bullets(s, 0.6, 5.35, 12.1, 1.6, [
    [("Problem: ", {"bold": True}), ("from one uncontrolled photo, name the disease, measure the diseased leaf area, give a severity class and next steps.", {})],
    [("Why it is hard: ", {"bold": True}), ("lab data has labels but no field look and no severity; field data is small, noisy and named differently; lesion masks are rare.", {})],
    [("Who benefits: ", {"bold": True}), ("small growers and extension workers, who need specific, early advice they can trust.", {})]], size=15, gap=6)
for shp, e in ((mont, "fade"), (g, "left"), (pb, "up")): anim(s, shp, e)

# 4 ---------------------------------------------------------------- AIM / OBJECTIVES / SCOPE
s = new_slide("03 · Aim, objectives & scope", "Build it, and measure it where it matters", notes=(
    "Our aim: one photo in, disease, severity percent and advice out, with accuracy reported on field photos never seen in "
    "training. Six objectives are complete; collecting our own smartphone photos is the one still pending. Scope: tomato, "
    "ten classes, one laptop with 8 GB memory, no cloud GPU."))
aim = s.shapes.add_group_shape()
rect(aim, 0.6, 1.6, 12.13, 0.95, FOREST, None, 0.1)
tb(aim, 0.85, 1.6, 11.7, 0.95, [[("AIM  ", {"bold": True, "color": "E8B4A8", "size": 13}),
                                 ("Identify tomato leaf diseases from a photo, estimate severity as % of leaf area, and deliver both through a web app, "
                                  "with accuracy reported on unseen field photos.", {"color": WHITE, "size": 16})]], anchor="m")
objs = [("Classifier on PlantVillage; measure lab and field accuracy", True), ("Clean field datasets; leak-free splits", True),
        ("Shrink the lab–field gap; compare backbones", True), ("Segment lesions; compare against human masks", True),
        ("Measure leaf area and severity %; validate", True), ("Web app with advice, journal, feedback", True),
        ("Collect our own smartphone photos", False)]
og = []
for i, (o, done) in enumerate(objs):
    col, row = i % 2, i // 2
    x = 0.6 + col * 4.25; y = 2.85 + row * 0.98
    g = s.shapes.add_group_shape()
    rect(g, x, y, 4.05, 0.82, PAPER, LINE, 0.1)
    c = g.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18), Inches(y + 0.2), Inches(0.42), Inches(0.42))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(LEAF if done else AMBER); c.line.fill.background(); etree.SubElement(c._element.spPr, qn("a:effectLst"))
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = tf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER; rr = pp.add_run(); rr.text = f"O{i+1}"; rr.font.size = Pt(11); rr.font.bold = True; rr.font.color.rgb = rgb(WHITE); rr.font.name = BODY
    tb(g, x + 0.75, y + 0.06, 3.2, 0.7, [[(o, {"size": 13.5})], [("Completed" if done else "Pipeline ready · pending", {"size": 11, "bold": True, "color": LEAF if done else AMBER})]], anchor="m")
    og.append(g)
sc = s.shapes.add_group_shape()
rect(sc, 9.25, 2.85, 3.48, 3.75, SOFT, None, 0.12)
tb(sc, 9.47, 3.0, 3.1, 0.35, "SCOPE", size=11, bold=True, color=LEAF)
bullets(sc, 9.47, 3.4, 3.1, 3.1, ["Tomato, 10 classes (9 diseases + healthy)", "One RGB photo, ideally one leaf",
                                   "PlantVillage + 3 public field sets", "MacBook Air M2, 8 GB, no cloud GPU",
                                   "Advice = general guidance"], size=13, gap=5)
anim(s, aim, "wipeL")
for g in og: anim(s, g, "up", delay=120)
anim(s, sc, "left")

# 5 ---------------------------------------------------------------- LITERATURE + GAP
s = new_slide("04 · Existing work & research gap", "Strong numbers, mostly on easy tests", notes=(
    "High numbers in the literature usually come from tests drawn from the same source as training. Mohanty already showed "
    "accuracy falling to about 31 percent on other images. Xiang et al., our reference paper, reach 91.8 Dice, but with a "
    "random split of one farm's photos. The review by Wang et al. names field generalisation as the open problem. That "
    "is the gap we target: honest field evaluation, quantified severity, and a usable app."))
rows = [["Work", "Data", "Method", "Result", "Limitation"],
        ["Mohanty et al. 2016", "PlantVillage", "AlexNet, GoogLeNet", "99.35% (lab)", "~31% on other images"],
        ["Singh et al. 2020", "PlantDoc (web)", "CNN classifiers", "field training helps a lot", "small, noisy, no masks"],
        ["Xiang et al. 2025 *", "own 10k photos", "YOLOv7 + U-Net", "Dice 91.8%", "random split, one source"],
        ["Wang et al. 2025 *", "review", "survey of DL", "90–99%, mostly lab", "field generalisation open"],
        ["Ravi et al. 2024", "SA-V", "SAM 2", "zero-shot masks", "not disease-aware"]]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.6), Inches(1.65), Inches(7.6), Inches(3.6)).table
for j, wv in enumerate([1.75, 1.35, 1.5, 1.5, 1.5]): tbl.columns[j].width = Inches(wv)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell = tbl.cell(i, j); cell.text = ""
        cell.fill.solid(); cell.fill.fore_color.rgb = rgb(FOREST if i == 0 else (PAPER if i % 2 else WHITE))
        p = cell.text_frame.paragraphs[0]; rr = p.add_run(); rr.text = v
        rr.font.size = Pt(12.5 if i else 12); rr.font.name = BODY; rr.font.bold = (i == 0 or j == 0)
        rr.font.color.rgb = rgb(WHITE if i == 0 else (TOMATO if j == 4 else INK))
        cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.05)
tframe = s.shapes[-1]
note = tb(s, 0.6, 5.35, 7.6, 0.3, "* reference papers shared by our guide", size=11, color=MUTE, italic=True)
gaps = [("Evaluation", "Same-source tests hide the field drop. Few report several independent field sets with duplicates removed.", TOMATO),
        ("Severity", "Usually shown, rarely measured against human lesion masks on field photos.", AMBER),
        ("Usability", "Metrics stop at the model: no safety checks, advice or feedback loop.", BLUE)]
gg = []
for i, (t, b, col) in enumerate(gaps):
    g = s.shapes.add_group_shape(); y = 1.65 + i * 1.33
    rect(g, 8.55, y, 4.18, 1.18, WHITE, LINE, 0.1, shadow=True)
    c = g.shapes.add_shape(MSO_SHAPE.OVAL, Inches(8.75), Inches(y + 0.2), Inches(0.36), Inches(0.36))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(col); c.line.fill.background(); etree.SubElement(c._element.spPr, qn("a:effectLst"))
    tb(g, 9.25, y + 0.12, 3.35, 0.4, f"Gap {i+1}: {t}", size=15, bold=True)
    tb(g, 9.25, y + 0.5, 3.35, 0.68, b, size=12, color=MUTE)
    gg.append(g)
ours = s.shapes.add_group_shape()
rect(ours, 8.55, 5.68, 4.18, 1.15, FOREST, None, 0.1)
tb(ours, 8.78, 5.75, 3.8, 1.0, [[("Our answer  ", {"bold": True, "color": "E8B4A8", "size": 13})],
                                 [("3 field test sets, scored once · severity vs human masks · a working app", {"color": WHITE, "size": 13.5})]], anchor="m")
anim(s, tframe, "fade"); anim(s, note, "fade")
for g in gg: anim(s, g, "left", delay=250)
anim(s, ours, "up")

# 6 ---------------------------------------------------------------- ARCHITECTURE (native, animated)
s = new_slide("05 · Proposed solution", "One photo in, a measured diagnosis out", transition="push", notes=(
    "This is the full pipeline with real outputs. The photo goes through input checks, then the classifier ensemble names "
    "the disease. A U-Net marks every lesion pixel, SAM 2 outlines the leaf using points inside those lesions, and severity "
    "is lesion area over leaf area. Finally the advice engine turns disease, severity and confidence into a plan."))
steps = [("Input photo", "checks: format, size, blur, light", A / "stages/septoria_leaf_spot_0photo.png", INK),
         ("Disease", "DINOv2-S + ConvNeXt-T ensemble → Septoria, 87%", None, LEAF),
         ("Lesion mask", "ResNet34 U-Net, trained on human masks", A / "stages/septoria_leaf_spot_1lesion.png", TOMATO),
         ("Leaf mask", "SAM 2.1, prompted inside each lesion", A / "stages/septoria_leaf_spot_2leaf.png", AMBER),
         ("Severity", "lesion ÷ leaf area = 65.0% → Severe", A / "stages/septoria_leaf_spot_3overlay.png", BLUE)]
x0, wcard, gap = 0.6, 2.2, 0.28
cards = []
for i, (t, d, img, col) in enumerate(steps):
    x = x0 + i * (wcard + gap)
    g = s.shapes.add_group_shape()
    rect(g, x, 1.7, wcard, 3.65, PAPER, LINE, 0.1)
    if img:
        pic(g, img, x + 0.15, 1.85, wcard - 0.3, 1.9, radius=0.05)
    else:
        bx = rect(g, x + 0.15, 1.85, wcard - 0.3, 1.9, SOFT, None, 0.08)
        tb(g, x + 0.2, 1.95, wcard - 0.4, 1.75, [[("Septoria leaf spot", {"bold": True, "size": 15, "color": LEAF, "font": HEAD})],
                                                [("87%", {"bold": True, "size": 34, "color": LEAF, "font": HEAD})],
                                                [("runner-up: early blight", {"size": 11, "color": MUTE})]], align="c", anchor="m")
    c = g.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.15), Inches(3.92), Inches(0.38), Inches(0.38))
    c.fill.solid(); c.fill.fore_color.rgb = rgb(col); c.line.fill.background(); etree.SubElement(c._element.spPr, qn("a:effectLst"))
    tf = c.text_frame; tf.margin_left = tf.margin_right = 0; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = tf.paragraphs[0]; pp.alignment = PP_ALIGN.CENTER; rr = pp.add_run(); rr.text = str(i + 1); rr.font.size = Pt(12); rr.font.bold = True; rr.font.color.rgb = rgb(WHITE); rr.font.name = BODY
    tb(g, x + 0.62, 3.9, wcard - 0.7, 0.42, t, size=16, bold=True, anchor="m")
    tb(g, x + 0.15, 4.4, wcard - 0.3, 0.9, d, size=12.5, color=MUTE)
    cards.append(g)
    if i < 4:
        cards.append(arrow(s, x + wcard + 0.03, 3.0, x + wcard + gap - 0.03, 3.0, INK, 2))
adv = s.shapes.add_group_shape()
rect(adv, 0.6, 5.6, 12.13, 1.25, FOREST, None, 0.1)
tb(adv, 0.85, 5.68, 2.2, 1.1, [[("6 · Advice", {"bold": True, "size": 17, "color": WHITE})], [("rule engine", {"size": 12, "color": "B9C7BC"})]], anchor="m")
tb(adv, 3.0, 5.68, 9.5, 1.1, [[("“Heavy damage (65% of the leaf): remove this leaf, or the whole plant if most leaves look like this. "
                                 "Act soon.”", {"size": 14.5, "color": WHITE, "italic": True})],
                               [("Built from disease + measured severity + confidence + runner-up.  Safety gates: not-a-leaf, low confidence, healthy → 0%.", {"size": 12, "color": "B9C7BC"})]], anchor="m")
for i, c in enumerate(cards): anim(s, c, "fade" if i % 2 else "up", delay=None if i == 0 else 300)
anim(s, adv, "wipeL", delay=350)

# 7 ---------------------------------------------------------------- METHODOLOGY + DATA
s = new_slide("06 · Methodology & data", "Four datasets, one strict rule: test once", notes=(
    "We used PlantVillage for lab images and three field datasets: PlantDoc web photos, CCMT farm photos from Ghana, and "
    "PlantSeg, which also has human lesion masks. Web datasets repeat photos, which once inflated our PlantDoc score, so "
    "every dataset was de-duplicated with perceptual hashes. Field validation picks every setting; each test set is scored "
    "only once at the end."))
dsets = [("PlantVillage", "lab · plain background", "18,160", "train + lab test", LEAF),
         ("PlantDoc", "web photos, cluttered", "710", "field train / val / test", TOMATO),
         ("CCMT", "farm photos, Ghana", "4,339", "field train / val / test", AMBER),
         ("PlantSeg", "field + lesion masks", "657", "classification + segmentation", BLUE)]
dg = []
for i, (n, t, c, r, col) in enumerate(dsets):
    y = 1.65 + i * 1.02
    g = s.shapes.add_group_shape()
    rect(g, 0.6, y, 5.3, 0.88, PAPER, LINE, 0.1)
    c_ = g.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(y + 0.27), Inches(0.34), Inches(0.34))
    c_.fill.solid(); c_.fill.fore_color.rgb = rgb(col); c_.line.fill.background(); etree.SubElement(c_._element.spPr, qn("a:effectLst"))
    tb(g, 1.3, y + 0.08, 2.6, 0.75, [[(n, {"bold": True, "size": 16})], [(t, {"size": 12, "color": MUTE})]], anchor="m")
    tb(g, 3.85, y + 0.08, 1.95, 0.75, [[(c, {"bold": True, "size": 20, "font": HEAD, "color": col})], [(r, {"size": 11, "color": MUTE})]], align="r", anchor="m")
    dg.append(g)
prow = [["", "Train", "Validation", "Test"], ["PlantVillage", "14,528", "\u2014", "3,632"], ["PlantDoc", "383", "64", "263"],
        ["CCMT", "2,588", "457", "1,294"], ["PlantSeg", "454 \u00b7 seg 451", "70 \u00b7 seg 73", "125 \u00b7 seg 133"]]
pfr = s.shapes.add_table(5, 4, Inches(6.25), Inches(1.65), Inches(6.48), Inches(3.0))
pt_ = pfr.table
for j, wv in enumerate([1.5, 1.66, 1.66, 1.66]): pt_.columns[j].width = Inches(wv)
hdr = [None, (SOFT, LEAF), (AMBSOFT, AMBER), (TOMSOFT, TOMATO)]
for i, r in enumerate(prow):
    for j, v in enumerate(r):
        cell = pt_.cell(i, j); cell.text = ""; cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(hdr[j][0] if (i == 0 and j) else (PAPER if j == 0 else WHITE))
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        pp = cell.text_frame.paragraphs[0]; pp.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        rr = pp.add_run(); rr.text = v; rr.font.name = BODY; rr.font.size = Pt(14 if i == 0 else 14)
        rr.font.bold = (i == 0 or j == 0); rr.font.color.rgb = rgb(hdr[j][1] if (i == 0 and j) else INK)
proto = pfr
pcap = tb(s, 6.25, 4.75, 6.48, 0.9, [[("Validation", {"bold": True, "color": AMBER}), (" picks every setting.  ", {}), ("Test", {"bold": True, "color": TOMATO}),
                                       (" is scored once, at the end. Near-duplicate photos never cross a split.", {})]], size=13, color=INK)
rules = s.shapes.add_group_shape()
rect(rules, 0.6, 5.85, 12.13, 1.0, SOFT, None, 0.1)
items = [("Dedup", "MD5 + dHash (≤ 4 bits); duplicate groups never split"), ("Labels", "CCMT “leaf blight” = {early, late}; wilt excluded"),
         ("Selection", "epochs, thresholds, TTA, weights chosen on field val")]
for i, (a, b) in enumerate(items):
    tb(rules, 0.85 + i * 4.0, 5.92, 3.8, 0.86, [[(a, {"bold": True, "size": 14, "color": LEAF})], [(b, {"size": 12.5})]], anchor="m")
for g in dg: anim(s, g, "left", delay=150)
anim(s, proto, "fade"); anim(s, pcap, "fade"); anim(s, rules, "up")

# 8 ---------------------------------------------------------------- CLASSIFICATION APPROACH
s = new_slide("07 · Disease classification", "From MobileNetV2 to a two-model ensemble", notes=(
    "Each step changed one thing. First we added field images, then we trained the whole network with domain-balanced "
    "batches so the 14 thousand lab photos did not swamp the field photos. Then we swapped in DINOv2 and ConvNeXt, which "
    "were pre-trained on far more varied images. The final model averages both with equal weights. The loss accepts "
    "either blight for CCMT's combined label."))
ladder = [("Baseline", "MobileNetV2, lab only", "28.0"), ("E4 / E5", "+ field images, set-valued loss", "49.2"),
          ("S1", "full unfreeze, domain-balanced batches", "62.3"), ("DINOv2-S / ConvNeXt-T", "stronger pre-training, 16 epochs", "75.4"),
          ("Equal ensemble", "average of both models' probabilities", "78.1")]
lg = []
for i, (a, b, v) in enumerate(ladder):
    y = 1.65 + i * 0.9; x = 0.6 + i * 0.28
    g = s.shapes.add_group_shape()
    last = i == len(ladder) - 1
    rect(g, x, y, 6.4 - i * 0.28, 0.76, FOREST if last else PAPER, None if last else LINE, 0.1)
    tb(g, x + 0.2, y + 0.04, 4.6 - i * 0.28, 0.7, [[(a, {"bold": True, "size": 15, "color": WHITE if last else INK})],
                                                    [(b, {"size": 12, "color": "CFE0D2" if last else MUTE})]], anchor="m")
    tb(g, x + 4.7 - i * 0.28, y + 0.04, 1.5, 0.7, v + "%", size=22, font=HEAD, bold=True, color="F3C2B6" if last else LEAF, align="r", anchor="m")
    lg.append(g)
lgcap = tb(s, 0.6, 6.25, 6.4, 0.6, "Mean accuracy over three field test sets after each step", size=12, color=MUTE, italic=True)
ens = s.shapes.add_group_shape()
pic(ens, A / "stages/late_blight_0photo.png", 7.35, 1.65, 1.15, 2.05, radius=0.06)
for k_, (nm, sb) in enumerate([("DINOv2-S", "ViT \u00b7 22 M"), ("ConvNeXt-T", "CNN \u00b7 28 M")]):
    yy = 1.65 + k_ * 1.1
    rect(ens, 8.85, yy, 1.75, 0.95, SOFT, LEAF2, 0.08)
    tb(ens, 8.9, yy, 1.65, 0.95, [[(nm, {"bold": True, "size": 14})], [(sb, {"size": 11.5, "color": MUTE})]], align="c", anchor="m")
    arrow(ens, 8.55, 2.67, 8.82, yy + 0.47, INK, 1.25)
    arrow(ens, 10.63, yy + 0.47, 10.9, 2.67, INK, 1.25)
rect(ens, 10.93, 2.25, 0.85, 0.85, AMBSOFT, AMBER, 0.08)
tb(ens, 10.93, 2.25, 0.85, 0.85, [[("avg", {"bold": True, "size": 14})]], align="c", anchor="m")
arrow(ens, 11.8, 2.67, 12.0, 2.67, INK, 1.25)
rect(ens, 12.02, 1.95, 0.71, 1.45, TOMSOFT, TOMATO, 0.08)
tb(ens, 12.02, 1.95, 0.71, 1.45, [[("93%", {"bold": True, "size": 13, "color": TOMATO})], [("late blight", {"size": 9.5})]], align="c", anchor="m")
rec = s.shapes.add_group_shape()
rect(rec, 7.35, 3.95, 5.38, 2.9, SOFT, None, 0.1)
tb(rec, 7.6, 4.08, 5.0, 0.35, "TRAINING RECIPE", size=11, bold=True, color=LEAF)
bullets(rec, 7.6, 4.48, 4.95, 2.3, ["Batches: 34% lab, 22% each field set; class weight ∝ n⁻⁰·⁷",
                                     "AdamW, warm-up + cosine decay, label smoothing 0.1",
                                     "Loss accepts any label in the allowed set (CCMT blight)",
                                     "Best epoch picked on field validation (13 and 12)"], size=13, gap=5)
for g in lg: anim(s, g, "left", delay=200)
anim(s, lgcap, "fade"); anim(s, ens, "fade"); anim(s, rec, "up")

# 9 ---------------------------------------------------------------- SEVERITY APPROACH
s = new_slide("08 · Segmentation & severity", "Two masks, one number", notes=(
    "Severity needs two masks. For lesions, we compared colour rules, a U-Net trained on colour-rule masks, and U-Nets "
    "trained on PlantSeg's human masks. The ResNet34 U-Net won. Because PlantSeg has only sick leaves, we fine-tuned it with "
    "698 healthy photos as empty masks. For the leaf, no dataset has masks, so SAM 2 outlines it, prompted from inside "
    "the lesions. Severity is lesion pixels over leaf pixels, mapped to five classes."))
un = pic(s, A / "diagrams/unet_leaf.png", 0.6, 1.55, 7.0, 2.75, fit="contain")
lesion = s.shapes.add_group_shape()
rect(lesion, 0.6, 4.45, 3.4, 2.4, TOMSOFT, None, 0.1)
tb(lesion, 0.8, 4.55, 3.05, 0.35, "LESION MASK", size=11, bold=True, color=TOMATO)
bullets(lesion, 0.8, 4.95, 3.05, 2.05, ["U-Net, ResNet34 encoder (24 M)", "451 PlantSeg photos, human masks", "+ 698 healthy photos as empty masks", "BCE + Dice loss, 384 px crops"], size=13.5, gap=5, bullet_color=TOMATO)
leafm = s.shapes.add_group_shape()
rect(leafm, 4.2, 4.45, 3.4, 2.4, AMBSOFT, None, 0.1)
tb(leafm, 4.4, 4.55, 3.05, 0.35, "LEAF MASK", size=11, bold=True, color=AMBER)
bullets(leafm, 4.4, 4.95, 3.05, 2.05, ["SAM 2.1 (hiera-small), no training", "one point prompt per lesion blob", "keep mask < 90% of frame, ≥ 25% green", "leaf = SAM leaves ∪ lesions"], size=12.5, gap=4, bullet_color=AMBER)
form = s.shapes.add_group_shape()
rect(form, 7.95, 1.6, 4.78, 1.75, FOREST, None, 0.1)
tb(form, 8.15, 1.7, 4.4, 1.55, [[("Severity = lesion ÷ leaf pixels × 100", {"size": 18, "font": HEAD, "color": WHITE, "bold": True})],
                                 [("Healthy prediction → 0%. The damage map shows both masks so the user can check.", {"size": 12.5, "color": "CFE0D2"})]], anchor="m", spacing=6)
bands = [("Trace", "< 1%", "8FB996"), ("Low", "1–10%", "5F9E6E"), ("Moderate", "10–25%", AMBER), ("High", "25–50%", "D2693A"), ("Severe", "≥ 50%", TOMATO)]
bg_ = []
for i, (n_, r_, col) in enumerate(bands):
    g = s.shapes.add_group_shape(); x = 7.95 + i * 0.97
    rect(g, x, 3.6, 0.9, 1.15, col, None, 0.08)
    tb(g, x, 3.66, 0.9, 1.05, [[(n_, {"bold": True, "size": 12.5, "color": WHITE})], [(r_, {"size": 11.5, "color": WHITE})]], align="c", anchor="m")
    bg_.append(g)
ex = pic(s, A / "stages/late_blight_3overlay.png", 7.95, 4.95, 2.3, 1.9, radius=0.05)
ex2 = pic(s, A / "stages/septoria_leaf_spot_3overlay.png", 10.43, 4.95, 2.3, 1.9, radius=0.05)
exl = tb(s, 7.95, 6.86, 4.8, 0.3, "late blight 11.4% (moderate)  ·  Septoria 65.0% (severe)", size=10.5, color=MUTE, italic=True)
anim(s, un, "wipeL", dur=800); anim(s, lesion, "up"); anim(s, leafm, "up"); anim(s, form, "fade")
for g in bg_: anim(s, g, "zoom", delay=100)
anim(s, ex, "fade"); anim(s, ex2, "fade", delay=150); anim(s, exl, "fade")

# 10 ---------------------------------------------------------------- SYSTEM REQUIREMENTS
s = new_slide("09 · System requirements & setup", "Everything ran on one student laptop", notes=(
    "All training and inference ran on a MacBook Air M2 with 8 GB memory. We started in TensorFlow with Metal, but in-loop "
    "validation deadlocked on 8 GB, so the final models moved to PyTorch on the Apple GPU. The app needs about 1 GB of "
    "memory, takes 1 to 3 seconds per photo, and works offline. All data is public; no personal data is stored."))
hw = [("Hardware", "MacBook Air M2 · 8 GB unified memory · 8-core GPU"), ("Training", "PyTorch 2 on Apple GPU (MPS); TensorFlow-Metal for milestones 1–3"),
      ("Models", "timm (DINOv2, ConvNeXt) · segmentation-models-pytorch · SAM 2.1"), ("Backend", "FastAPI + Uvicorn, Python 3.10"),
      ("Frontend", "React 18 + Vite, plain CSS, works on phone browsers"), ("Data", "PlantVillage, PlantDoc, CCMT, PlantSeg (public, research use)")]
hg = []
for i, (a, b) in enumerate(hw):
    col, row = i % 2, i // 2
    g = card(s, 0.6 + col * 4.15, 1.65 + row * 1.6, 3.95, 1.42, a, b, fill=PAPER, line=LINE, tsize=16, bsize=13.5, shadow=False)
    hg.append(g)
st_ = s.shapes.add_group_shape()
rect(st_, 9.05, 1.65, 3.68, 4.62, FOREST, None, 0.12)
tb(st_, 9.3, 1.8, 3.3, 0.35, "RUN-TIME", size=11, bold=True, color="E8B4A8")
for i, (big, lab_) in enumerate([("1–3 s", "per photo"), ("~1 GB", "server memory"), ("0", "internet needed for a demo")]):
    tb(st_, 9.3, 2.25 + i * 1.3, 3.3, 0.7, big, size=34, font=HEAD, bold=True, color=WHITE)
    tb(st_, 9.3, 2.93 + i * 1.3, 3.3, 0.4, lab_, size=12.5, color="CFE0D2")
note = tb(s, 0.6, 6.45, 12.1, 0.45, "Lesson learned: TensorFlow-Metal deadlocked with in-loop validation on 8 GB, and channels-last memory made U-Net training 3× slower on MPS.",
          size=12.5, color=MUTE, italic=True)
for g in hg: anim(s, g, "up", delay=130)
anim(s, st_, "left"); anim(s, note, "fade")

# 11 ---------------------------------------------------------------- WORK COMPLETED
s = new_slide("10 · Work completed", "Every milestone ended in a measured result", notes=(
    "Here is the status by milestone. Everything up to the web app version two is complete and measured. The only pending "
    "item is our own smartphone photo collection; the app already saves corrected scans into the training folder, so "
    "that data will slot in without code changes."))
ms = [("M1", "MobileNetV2 classifier", "93.5% lab, 25.9% PlantDoc: the gap is real", "done"),
      ("M2", "Fine-tuning + colour-rule severity + pseudo U-Net", "first severity %, Low/Moderate/High overlays", "done"),
      ("M3", "Field data + leak-free domain comparison", "CCMT added; duplicate leak found and fixed", "done"),
      ("T1–2", "Field programme: S1, DINOv2, ConvNeXt, ensemble", "field accuracy 28.0% → 78.1%", "done"),
      ("T3", "Lesion U-Nets on PlantSeg human masks", "Dice 29.2% → 71.5%", "done"),
      ("T4", "SAM 2 severity + healthy-leaf fix", "90% within one severity class", "done"),
      ("App", "Leaf Ledger web app v2", "advice, journal, feedback, safety gates", "done"),
      ("Data", "Own smartphone photos", "pipeline and folder ready", "pending")]
mg = []
for i, (a, b, c, stt) in enumerate(ms):
    col, row = i // 4, i % 4
    x = 0.6 + col * 6.17; y = 1.65 + row * 1.3
    g = s.shapes.add_group_shape()
    rect(g, x, y, 5.96, 1.12, PAPER, LINE, 0.1)
    tb(g, x + 0.2, y + 0.1, 0.9, 0.9, a, size=17, font=HEAD, bold=True, color=LEAF if stt == "done" else AMBER, anchor="m")
    tb(g, x + 1.1, y + 0.08, 3.6, 0.96, [[(b, {"bold": True, "size": 14})], [(c, {"size": 12, "color": MUTE})]], anchor="m")
    chip(g, x + 4.65, y + 0.4, "COMPLETED" if stt == "done" else "PENDING", fill=SOFT if stt == "done" else AMBSOFT,
         color=LEAF if stt == "done" else AMBER, size=10, w=1.12)
    mg.append(g)
for g in mg: anim(s, g, "up", delay=110)

# 12 ---------------------------------------------------------------- RESULT: FIELD ACCURACY (native chart)
s = new_slide("11 · Results: disease classification", "Field accuracy: 28% → 78%", transition="push", notes=(
    "This is the main result. Bars are the mean accuracy on three field test sets, the gold line is lab accuracy. The lab "
    "number barely moves; the field number climbs from 28 to 78 percent, and the gap shrinks from 65.5 to 21.1 points. "
    "Field images, balanced batches and stronger pre-training each added more than ten points."))
cd = CategoryChartData()
cd.categories = ["Baseline\nlab 93.5", "E4\nlab 92.1", "E5\nlab 90.9", "S1\nlab 93.1", "DINOv2-S\nlab 98.6", "ConvNeXt-T\nlab 99.4", "Ensemble\nlab 99.2"]
cd.add_series("Field test (mean of 3)", (28.0, 39.6, 49.2, 62.3, 75.3, 75.4, 78.1))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.95), Inches(8.3), Inches(4.95), cd)
ch = gf.chart
ch.has_title = False
ch.has_legend = False
plot = ch.plots[0]; plot.gap_width = 55; plot.has_data_labels = True
dl = plot.data_labels; dl.number_format = '0.0'; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(13); dl.font.bold = True; dl.font.color.rgb = rgb(INK); dl.font.name = BODY
ser = plot.series[0]
cols = ["A5A9A1", "A5A9A1", "A5A9A1", "9DB89A", LEAF, LEAF, TOMATO]
for i, cl in enumerate(cols):
    pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = rgb(cl)
va = ch.value_axis; va.maximum_scale = 100; va.minimum_scale = 0; va.major_unit = 20
va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = rgb("E3E6E0")
va.tick_labels.font.size = Pt(12); va.tick_labels.font.color.rgb = rgb(MUTE); va.format.line.fill.background()
ca = ch.category_axis; ca.tick_labels.font.size = Pt(12.5); ca.tick_labels.font.color.rgb = rgb(INK); ca.format.line.color.rgb = rgb("BFC4BC")
ch.font.name = BODY
lab_line = tb(s, 0.6, 1.58, 8.3, 0.35, "Bars: mean field test accuracy (%)  \u00b7  under each bar: lab accuracy", size=12, color=MUTE, italic=True)
lv = []
big = s.shapes.add_group_shape()
rect(big, 9.25, 1.6, 3.48, 2.45, FOREST, None, 0.12)
tb(big, 9.48, 1.72, 3.1, 0.35, "LAB – FIELD GAP", size=11, bold=True, color="E8B4A8")
tb(big, 9.48, 2.1, 3.1, 1.0, [[("65.5", {"size": 30, "color": "B9C7BC", "font": HEAD})], ], anchor="m")
tb(big, 10.75, 2.1, 1.9, 1.0, [[("21.1", {"size": 44, "bold": True, "color": WHITE, "font": HEAD})]], anchor="m")
tb(big, 9.48, 3.15, 3.1, 0.8, "percentage points, baseline → final", size=12.5, color="CFE0D2")
take = s.shapes.add_group_shape()
rect(take, 9.25, 4.25, 3.48, 2.6, SOFT, None, 0.12)
tb(take, 9.48, 4.37, 3.1, 0.35, "WHAT MOVED IT", size=11, bold=True, color=LEAF)
bullets(take, 9.48, 4.77, 3.1, 2.0, [[("+21 ", {"bold": True, "color": LEAF}), ("field images in training", {})],
                                     [("+13 ", {"bold": True, "color": LEAF}), ("balanced batches, full fine-tune", {})],
                                     [("+13 ", {"bold": True, "color": LEAF}), ("DINOv2 / ConvNeXt", {})],
                                     [("+3 ", {"bold": True, "color": LEAF}), ("ensemble of the two", {})]], size=13.5, gap=4)
anim(s, gf, "wipeU", dur=900); anim(s, lab_line, "fade")
for t_ in lv: anim(s, t_, "fade", delay=60)
anim(s, big, "zoom"); anim(s, take, "up")

# 13 ---------------------------------------------------------------- RESULT: PER DATASET / CLASS
s = new_slide("12 · Results: by dataset and class", "Good on farm photos, weakest on web clutter", notes=(
    "By dataset, CCMT farm photos reach 87 percent and PlantSeg 82. PlantDoc web photos are hardest at 65 percent: many "
    "plants per photo, text overlays, tiny leaves. Healthy leaves, leaf-curl virus and late blight are reliable. The "
    "small-spot diseases, bacterial spot, early blight and Septoria, get confused with each other, and mosaic virus is "
    "subtle. On the lab set we keep 99.2 percent."))
cd = CategoryChartData(); cd.categories = ["PlantDoc (n=263)", "CCMT (n=1,294)", "PlantSeg (n=125)"]
cd.add_series("Baseline", (20.5, 34.6, 28.8)); cd.add_series("Final ensemble", (65.4, 87.4, 81.6))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.6), Inches(6.6), Inches(5.25), cd)
ch = gf.chart; ch.has_title = False; ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
ch.legend.font.size = Pt(12.5); ch.legend.font.color.rgb = rgb(INK)
plot = ch.plots[0]; plot.gap_width = 70; plot.overlap = -10; plot.has_data_labels = True
dl = plot.data_labels; dl.number_format = '0.0'; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(13); dl.font.bold = True; dl.font.color.rgb = rgb(INK)
for sr, cl in zip(plot.series, ["A5A9A1", LEAF]): sr.format.fill.solid(); sr.format.fill.fore_color.rgb = rgb(cl)
va = ch.value_axis; va.maximum_scale = 100; va.minimum_scale = 0; va.major_unit = 20
va.major_gridlines.format.line.color.rgb = rgb("E3E6E0"); va.tick_labels.font.size = Pt(12); va.tick_labels.font.color.rgb = rgb(MUTE); va.format.line.fill.background()
ca = ch.category_axis; ca.tick_labels.font.size = Pt(12.5); ca.tick_labels.font.color.rgb = rgb(INK); ca.format.line.color.rgb = rgb("BFC4BC")
strong = s.shapes.add_group_shape()
rect(strong, 7.55, 1.6, 5.18, 2.45, SOFT, None, 0.12)
tb(strong, 7.8, 1.72, 4.8, 0.35, "RELIABLE", size=11, bold=True, color=LEAF)
bullets(strong, 7.8, 2.12, 4.8, 1.9, [[("Healthy  ", {"bold": True}), ("99% (CCMT)", {"color": MUTE})],
                                       [("Yellow leaf curl virus  ", {"bold": True}), ("85–100%", {"color": MUTE})],
                                       [("Late blight  ", {"bold": True}), ("79–100%", {"color": MUTE})],
                                       [("Leaf mould (PlantSeg)  ", {"bold": True}), ("94%", {"color": MUTE})]], size=14, gap=4)
weak = s.shapes.add_group_shape()
rect(weak, 7.55, 4.25, 5.18, 2.6, TOMSOFT, None, 0.12)
tb(weak, 7.8, 4.37, 4.8, 0.35, "STILL HARD", size=11, bold=True, color=TOMATO)
bullets(weak, 7.8, 4.77, 4.8, 2.0, [[("Bacterial spot  ", {"bold": True}), ("46–59%", {"color": MUTE})],
                                     [("Mosaic virus  ", {"bold": True}), ("44–48%: only subtle mottling", {"color": MUTE})],
                                     [("Small-spot diseases ", {"bold": True}), ("look alike: bacterial spot, early blight, Septoria", {"color": MUTE})]],
        size=14, gap=4, bullet_color=TOMATO)
anim(s, gf, "wipeU", dur=900); anim(s, strong, "left"); anim(s, weak, "left")

# 14 ---------------------------------------------------------------- RESULT: SEGMENTATION
s = new_slide("13 · Results: lesion segmentation", "Human masks more than doubled the Dice score", notes=(
    "On 133 held-out PlantSeg field photos, colour rules reach only 29 percent Dice, because soil, stems and dead leaves "
    "are brown too. Training on human masks gives 58 percent from scratch and 71.5 percent with the pre-trained ResNet34 "
    "encoder. On the right you can see the colour rules lighting up background, while the U-Net finds individual spots."))
cd = CategoryChartData(); cd.categories = ["Colour rules", "Pseudo U-Net", "Basic U-Net", "ResNet34 U-Net", "+ healthy (final)"]
cd.add_series("Dice", (29.2, 26.9, 58.3, 71.3, 71.5)); cd.add_series("IoU", (17.1, 15.6, 41.1, 55.4, 55.7))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.6), Inches(6.0), Inches(5.25), cd)
ch = gf.chart; ch.has_title = False; ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(12.5)
plot = ch.plots[0]; plot.gap_width = 45; plot.overlap = -5; plot.has_data_labels = True
dl = plot.data_labels; dl.number_format = '0.0'; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(12); dl.font.bold = True
for sr, cl in zip(plot.series, [TOMATO, "E3B3A6"]): sr.format.fill.solid(); sr.format.fill.fore_color.rgb = rgb(cl)
va = ch.value_axis; va.maximum_scale = 85; va.minimum_scale = 0; va.major_unit = 20
va.major_gridlines.format.line.color.rgb = rgb("E3E6E0"); va.tick_labels.font.size = Pt(11.5); va.tick_labels.font.color.rgb = rgb(MUTE); va.format.line.fill.background()
ca = ch.category_axis; ca.tick_labels.font.size = Pt(12.5); ca.reverse_order = True; ca.format.line.color.rgb = rgb("BFC4BC")
va.crosses  # keep
heads = ["Photo", "Human mask", "Colour rules", "Our U-Net"]
hd = []
for j, h_ in enumerate(heads):
    hd.append(tb(s, 6.95 + j * 1.46, 1.62, 1.4, 0.3, h_, size=12, bold=True, color=TOMATO if j == 3 else INK, align="c"))
grid = []
for i, rk in enumerate(["r3", "r5", "r6"]):
    for j, ck in enumerate(["img", "gt", "uns", "r34h"]):
        grid.append(pic(s, A / f"crops/seg_{rk}_{ck}.png", 6.95 + j * 1.46, 2.0 + i * 1.18, 1.38, 1.08, border="BFC4BC"))
segnote = tb(s, 6.95, 5.6, 5.8, 1.25, [[("133 held-out PlantSeg field photos, scored at full resolution. ", {"size": 12.5}),
                                        ("Healthy negatives fixed false lesions on healthy leaves at no cost in Dice.", {"size": 12.5, "bold": True})]], color=MUTE)
anim(s, gf, "wipeL", dur=900)
for t_ in hd: anim(s, t_, "fade", delay=60)
for k_, g_ in enumerate(grid): anim(s, g_, "fade", delay=0 if k_ % 4 else 200, dur=400)
anim(s, segnote, "fade")

# 15 ---------------------------------------------------------------- RESULT: SEVERITY
s = new_slide("14 · Results: severity", "Within one severity class 90% of the time", notes=(
    "We compare our severity with a reference built from the human lesion mask inside the same SAM leaf. Average error is "
    "16 points, median 8, and 90 percent of photos land within one class. Healthy leaves matter just as much: after adding "
    "healthy negatives, every held-out lab healthy leaf and 91 percent of field healthy leaves read below 1 percent."))
heads = ["Field photo", "Human lesions", "Our U-Net"]
sev_rows = [("mold", "Leaf mould · ref 30.1% · ours 27.9%"), ("sept", "Septoria · ref 15.4% · ours 22.0%"), ("ylcv", "Leaf curl · ref 70.9% · ours 74.7%")]
sv = []
for j, h_ in enumerate(heads):
    sv.append(tb(s, 0.6 + j * 2.42, 1.6, 2.32, 0.3, h_, size=12, bold=True, align="c", color=TOMATO if j == 2 else INK))
for i, (k_, lab_) in enumerate(sev_rows):
    y = 1.95 + i * 1.66
    row = []
    for j in range(3):
        row.append(pic(s, A / f"crops/sev_{k_}_{j}.png", 0.6 + j * 2.42, y, 2.32, 1.32, radius=0.04))
    row.append(tb(s, 0.6, y + 1.33, 7.2, 0.3, lab_, size=11.5, color=MUTE, italic=True))
    sv.extend(row)
stats = [("90%", "within one class\nof the reference", LEAF), ("16.2", "points mean error\n(median 8.2)", INK), ("85%", "SAM 2 leaf IoU on\nlab leaves (median 94%)", AMBER)]
sg = []
for i, (b_, l_, col) in enumerate(stats):
    g = s.shapes.add_group_shape(); x = 8.1 + (i % 3) * 1.6
    tb(g, x, 1.6, 1.55, 0.8, b_, size=30, font=HEAD, bold=True, color=col)
    tb(g, x, 2.38, 1.55, 0.9, l_, size=11.5, color=MUTE)
    sg.append(g)
hl = s.shapes.add_group_shape()
rect(hl, 8.1, 3.45, 4.63, 3.4, FOREST, None, 0.12)
tb(hl, 8.35, 3.57, 4.2, 0.35, "HEALTHY LEAVES READ AS < 1%", size=11, bold=True, color="E8B4A8")
tb(hl, 8.35, 3.97, 2.0, 0.8, "100%", size=34, font=HEAD, bold=True, color=WHITE)
tb(hl, 8.35, 4.75, 2.0, 0.5, "60 held-out lab leaves", size=12, color="CFE0D2")
tb(hl, 10.45, 3.97, 2.1, 0.8, "91%", size=34, font=HEAD, bold=True, color=WHITE)
tb(hl, 10.45, 4.75, 2.1, 0.5, "159 field healthy photos", size=12, color="CFE0D2")
tb(hl, 8.35, 5.35, 4.2, 1.4, "Before the fix, healthy lab leaves averaged 52.7% “severity” because the U-Net had never seen one. "
   "Adding 698 healthy photos as empty masks fixed it.", size=12.5, color=WHITE)
for g in sv: anim(s, g, "fade", delay=90, dur=400)
for g in sg: anim(s, g, "zoom", delay=200)
anim(s, hl, "up")

# 16 ---------------------------------------------------------------- PROTOTYPE
s = new_slide("15 · Prototype: Leaf Ledger web app", "What the grower actually sees", transition="cover", notes=(
    "This is the working app. Upload or take a photo; in one to three seconds you get the condition, confidence, the "
    "percent of the leaf affected and a plan sized to that severity. Late blight is marked act today. The damage map shows "
    "exactly what was measured. Wrong answers can be corrected, and those photos go into the training folder. If it is "
    "not a leaf, or the model is unsure, it says so instead of recommending treatment."))
u1 = pic(s, A / "ui/view_late_blight.png", 0.6, 1.6, 6.3, 3.94, border="C9CEC6")
u2 = pic(s, A / "ui/map_septoria_leaf_spot.png", 7.15, 1.6, 2.7, 1.69, border="C9CEC6")
u3 = pic(s, A / "ui/map_early_blight.png", 10.03, 1.6, 2.7, 1.69, border="C9CEC6")
u4 = pic(s, A / "ui/01_home.png", 7.15, 3.47, 2.7, 1.69, border="C9CEC6")
u5 = pic(s, A / "ui/page_journal.png", 10.03, 3.47, 2.7, 1.69, border="C9CEC6")
caps = [tb(s, 0.6, 5.58, 6.3, 0.3, "Result: late blight, 93% · 11.4% of leaf · “act today”", size=11.5, color=MUTE, italic=True),
        tb(s, 7.15, 5.2, 5.6, 0.3, "Damage maps (top) · upload page and scan journal (bottom)", size=11.5, color=MUTE, italic=True)]
feat = s.shapes.add_group_shape()
fts = [("Measured advice", "plan depends on disease, severity %, confidence"), ("Safety gates", "not-a-leaf, low confidence, healthy → 0%"),
       ("Feedback loop", "corrections saved as new training data")]
for i, (a, b) in enumerate(fts):
    x = 0.6 + i * 4.1
    rect(feat, x, 6.0, 3.95, 0.85, SOFT, None, 0.1)
    tb(feat, x + 0.2, 6.03, 3.6, 0.8, [[(a, {"bold": True, "size": 14, "color": LEAF})], [(b, {"size": 12})]], anchor="m")
anim(s, u1, "zoom", dur=600)
for u in (u2, u3, u4, u5): anim(s, u, "fade", delay=200)
for c_ in caps: anim(s, c_, "fade")
anim(s, feat, "up")

# 17 ---------------------------------------------------------------- TESTING & EVALUATION
s = new_slide("16 · Testing & evaluation", "Honest tests, including what failed", notes=(
    "Evaluation: accuracy and macro F1 per field set; Dice and IoU against human masks; severity error and class "
    "agreement. Three ideas were tested and dropped: pasting lab leaves onto field backgrounds, classifying SAM leaf "
    "crops, and tuning ensemble weights, which looked great on validation and lost 8 points on test. Compared with the "
    "reference paper, our numbers are lower but come from a much harder cross-dataset test."))
mt = s.shapes.add_group_shape()
rect(mt, 0.6, 1.6, 3.85, 5.25, PAPER, LINE, 0.12)
tb(mt, 0.82, 1.72, 3.5, 0.35, "METRICS", size=11, bold=True, color=LEAF)
bullets(mt, 0.82, 2.12, 3.45, 4.6, [[("Classification: ", {"bold": True}), ("accuracy, macro-F1 per field set; mean of 3 sets", {})],
                                     [("Segmentation: ", {"bold": True}), ("Dice, IoU, precision, recall (pixel-pooled)", {})],
                                     [("Severity: ", {"bold": True}), ("MAE, Pearson r, exact / within-one class", {})],
                                     [("App: ", {"bold": True}), ("end-to-end runs on held-out photos, non-leaf input, timing", {})]], size=15, gap=12)
fl = s.shapes.add_group_shape()
rect(fl, 4.7, 1.6, 3.85, 5.25, TOMSOFT, None, 0.12)
tb(fl, 4.92, 1.72, 3.5, 0.35, "TESTED, DID NOT HELP", size=11, bold=True, color=TOMATO)
bullets(fl, 4.92, 2.12, 3.45, 4.6, [[("Paste augmentation: ", {"bold": True}), ("75.5% vs 75.4%, within noise", {})],
                                     [("SAM leaf crops: ", {"bold": True}), ("lower field-val accuracy; SAM often picks a healthy leaf or a hand", {})],
                                     [("Tuned ensemble weights: ", {"bold": True}), ("83.5% on val but 75.4% on test: over-fit. Equal weights kept", {})]],
        size=15, gap=12, bullet_color=TOMATO)
cp = s.shapes.add_group_shape()
rect(cp, 8.8, 1.6, 3.93, 5.25, FOREST, None, 0.12)
tb(cp, 9.02, 1.72, 3.5, 0.35, "VS. REFERENCE PAPER", size=11, bold=True, color="E8B4A8")
rowsx = [("Lab accuracy", "96.7–99.4%", "99.2%"), ("Field accuracy", "94.9%*", "78.1%"), ("Lesion Dice", "91.8%*", "71.5%")]
tb(cp, 9.02, 2.1, 3.55, 0.3, "papers        ours", size=11, color="B9C7BC", align="r")
for i, (a, b, c) in enumerate(rowsx):
    y = 2.45 + i * 0.85
    tb(cp, 9.02, y, 1.6, 0.7, a, size=13.5, color=WHITE, bold=True, anchor="m")
    tb(cp, 10.45, y, 1.15, 0.7, b, size=13.5, color="B9C7BC", anchor="m", align="r")
    tb(cp, 11.6, y, 0.98, 0.7, c, size=16, color=WHITE, bold=True, anchor="m", align="r", font=HEAD)
tb(cp, 9.02, 5.05, 3.6, 1.7, "* Xiang et al.: random split of one farm's photos. Ours: three independent field sets, duplicates removed. Lower, but a harder and more honest test.",
   size=11.5, color="CFE0D2")
anim(s, mt, "up"); anim(s, fl, "up", delay=300); anim(s, cp, "up", delay=300)

# 18 ---------------------------------------------------------------- CHALLENGES
s = new_slide("17 · Challenges, risks & mitigation", "What went wrong, and what we did about it", notes=(
    "The biggest scare was a data leak: duplicate photos across our split inflated a result. Fixing the protocol early made "
    "everything after it trustworthy. Other challenges were memory on an 8 GB laptop, mismatched labels, a U-Net that had "
    "never seen a healthy leaf, and the remaining risk that web photos do not match Indian farm conditions."))
chs = [("Duplicate photos inflated a score (42.4%)", "dHash dedup across all field sets; test scored once"),
       ("8 GB memory: TF-Metal deadlocks, slow U-Net", "moved to PyTorch MPS; no in-loop TF validation; NCHW layout"),
       ("Labels differ between datasets", "explicit mapping; set-valued loss for CCMT “leaf blight”"),
       ("U-Net called healthy leaves 52.7% diseased", "698 healthy photos as empty masks → 0.0%"),
       ("Field photos are web/Ghana, not local farms", "journal saves corrected scans; own photo collection next")]
cg = []
tb(s, 0.6, 1.55, 5.7, 0.35, "CHALLENGE / RISK", size=11, bold=True, color=TOMATO)
tb(s, 7.0, 1.55, 5.7, 0.35, "MITIGATION", size=11, bold=True, color=LEAF)
for i, (a, b) in enumerate(chs):
    y = 1.95 + i * 0.98
    g = s.shapes.add_group_shape()
    rect(g, 0.6, y, 5.95, 0.82, TOMSOFT, None, 0.1)
    tb(g, 0.82, y, 5.6, 0.82, a, size=14.5, bold=True, anchor="m")
    arrow(g, 6.62, y + 0.41, 6.93, y + 0.41, INK, 1.75)
    rect(g, 7.0, y, 5.73, 0.82, SOFT, None, 0.1)
    tb(g, 7.22, y, 5.4, 0.82, b, size=14, anchor="m")
    cg.append(g)
for g in cg: anim(s, g, "left", delay=250)

# 19 ---------------------------------------------------------------- TIMELINE
s = new_slide("18 · Project timeline", "August to December 2026", notes=(
    "The project ran from August to December. Milestones one and two were done before the mid-semester review; the field "
    "programme, segmentation and severity tasks ran in November, and the report, poster and this presentation close the "
    "project."))
gt = pic(s, A / "diagrams/gantt_leaf.png", 0.6, 1.55, 12.13, 5.3, fit="contain")
anim(s, gt, "wipeL", dur=1200)

# 20 ---------------------------------------------------------------- OUTCOMES + CONCLUSION
s = new_slide("19 · Outcomes & conclusion", "What we deliver, and what comes next", notes=(
    "To conclude: a working system, a classifier at 78 percent on unseen field photos, a lesion U-Net at 71.5 Dice, "
    "severity within one class 90 percent of the time, and an app that explains itself. Next we want our own phone photos "
    "from local farms, better handling of the small-spot diseases, potato and corn, and an on-device version."))
outs = [("78.1%", "field accuracy over 3 unseen sets (lab 99.2%)", LEAF, "O1–O3"),
        ("71.5%", "lesion Dice on field photos (from 29.2%)", TOMATO, "O4"),
        ("90%", "severity within one class; healthy ≈ 0%", AMBER, "O5"),
        ("App", "Leaf Ledger: advice, damage map, journal", BLUE, "O6")]
og = []
for i, (b_, l_, col, o_) in enumerate(outs):
    g = s.shapes.add_group_shape(); x = 0.6 + i * 3.08
    rect(g, x, 1.6, 2.9, 2.2, PAPER, LINE, 0.12)
    tb(g, x + 0.2, 1.7, 2.5, 0.85, b_, size=34, font=HEAD, bold=True, color=col)
    tb(g, x + 0.2, 2.55, 2.5, 0.8, l_, size=13, color=INK)
    chip(g, x + 0.2, 3.35, o_, fill=SOFT, color=LEAF, size=10, w=0.95)
    og.append(g)
nx = s.shapes.add_group_shape()
rect(nx, 0.6, 4.05, 6.0, 2.8, SOFT, None, 0.12)
tb(nx, 0.85, 4.17, 5.5, 0.35, "NEXT STEPS", size=11, bold=True, color=LEAF)
bullets(nx, 0.85, 4.57, 5.55, 2.2, ["Collect labelled phone photos from nearby farms", "More examples of bacterial spot and mosaic virus",
                                    "Add potato and corn with the same pipeline", "Distil to a phone model that works offline"], size=14, gap=5)
cc = s.shapes.add_group_shape()
rect(cc, 6.85, 4.05, 5.88, 2.8, FOREST, None, 0.12)
tb(cc, 7.1, 4.17, 5.4, 0.35, "TAKEAWAY", size=11, bold=True, color="E8B4A8")
tb(cc, 7.1, 4.6, 5.45, 2.1, "The evaluation protocol decides what a number means. Data that looks like the target, "
   "balanced training and human lesion masks did more than any architecture change.", size=16, color=WHITE, font=HEAD, italic=True)
for g in og: anim(s, g, "zoom", delay=180)
anim(s, nx, "up"); anim(s, cc, "up", delay=250)

# 21 ---------------------------------------------------------------- REFERENCES
s = new_slide("20 · References", "References", notes="References in IEEE style; full list in the report.")
refs = ["[1] S. P. Mohanty, D. P. Hughes, M. Salathé, “Using deep learning for image-based plant disease detection,” Front. Plant Sci., 7:1419, 2016.",
        "[2] D. Singh et al., “PlantDoc: A dataset for visual plant disease detection,” CoDS-COMAD, pp. 249–253, 2020.",
        "[3] P. K. Mensah et al., “CCMT: Dataset for crop pest and disease detection,” Data in Brief, 49:109306, 2023.",
        "[4] T. Wei et al., “PlantSeg: A large-scale in-the-wild dataset for plant disease segmentation,” arXiv:2409.04038, 2024.",
        "[5] W. Xiang et al., “Crop pest and disease recognition based on the improved YOLOv7-U-Net combined network,” Appl. Sci., 15:4864, 2025.",
        "[6] S. Wang et al., “Advances in deep learning applications for plant disease and pest detection: A review,” Remote Sens., 17:698, 2025.",
        "[7] M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” TMLR, 2024.",
        "[8] Z. Liu et al., “A ConvNet for the 2020s,” CVPR, pp. 11976–11986, 2022.",
        "[9] O. Ronneberger, P. Fischer, T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” MICCAI, pp. 234–241, 2015.",
        "[10] N. Ravi et al., “SAM 2: Segment anything in images and videos,” arXiv:2408.00714, 2024.",
        "[11] S. Savary et al., “The global burden of pathogens and pests on major food crops,” Nat. Ecol. Evol., 3:430–439, 2019.",
        "[12] M. Sandler et al., “MobileNetV2: Inverted residuals and linear bottlenecks,” CVPR, pp. 4510–4520, 2018."]
r1 = tb(s, 0.6, 1.6, 12.1, 5.3, [[(r, {"size": 14})] for r in refs], spacing=7, color=INK)
anim(s, r1, "fade")

# 22 ---------------------------------------------------------------- THANK YOU
s = new_slide(dark=True, transition="fade", notes="Thank you. We are happy to take questions, and we can run the live demo.")
pa = pic(s, A / "stages/late_blight_0photo.png", 0, 0, 4.4, 7.5)
pb_ = pic(s, A / "stages/late_blight_3overlay.png", 4.47, 0, 4.4, 7.5)
ty = tb(s, 9.2, 2.0, 3.8, 1.6, [[("Thank you", {"size": 44, "bold": True, "color": WHITE, "font": HEAD})],
                                [("Questions & live demo", {"size": 20, "color": "CFE0D2", "font": HEAD, "italic": True})]], spacing=6)
tm = tb(s, 9.2, 4.3, 3.9, 2.0, [[("Saumya Thacker · 23BCP340", {"size": 14, "color": WHITE, "bold": True})],
                                [("Hiren Prajapati · 23BCP317", {"size": 14, "color": WHITE, "bold": True})],
                                [("Guide: Dr. Meera Khanna", {"size": 13, "color": "B9C7BC"})],
                                [("Dept. of CSE · PDEU, Gandhinagar", {"size": 13, "color": "B9C7BC"})]], spacing=3)
anim(s, pa, "fade")
if pb_ is not None: anim(s, pb_, "fade", delay=250)
anim(s, ty, "up"); anim(s, tm, "up")

# ------------------------------------------------------------------ finish
for sl in prs.slides:
    items = SEQ.get(id(sl), (sl, []))[1]
    build_timing(sl, items, TRANS.get(id(sl), "fade"))
prs.core_properties.title = "AI-Based Plant Disease Severity Prediction"
prs.core_properties.author = "Saumya Thacker, Hiren Prajapati"
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
