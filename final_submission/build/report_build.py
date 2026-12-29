"""Builds the project report as PDF (HTML -> headless Chrome, two passes for real TOC page numbers)
and as an editable DOCX.  Run from anywhere:  <scratch venv python> report_build.py
"""
import asyncio, html, re, sys
from pathlib import Path
import pymupdf
from playwright.async_api import async_playwright

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_content as C

OUTDIR = HERE.parent
REFKEYS = sorted(C.REFS)                       # alphabetical by first author
REFNUM = {k: i + 1 for i, k in enumerate(REFKEYS)}

# ------------------------------------------------------------------ numbering
figs, tabs, eqs = {}, {}, {}
chap = 0
for b in C.B:
    if b[0] == "h1":
        m = re.match(r"Chapter (\d+)", b[1]); chap = int(m.group(1)) if m else chap
    elif b[0] in ("fig", "figrow"):
        figs[b[1]] = f"{chap}.{sum(1 for v in figs.values() if v.startswith(f'{chap}.')) + 1}"
    elif b[0] == "table":
        tabs[b[1]] = f"{chap}.{sum(1 for v in tabs.values() if v.startswith(f'{chap}.')) + 1}"


def inline(t):
    t = re.sub(r"\{cite:(\w+)\}", lambda m: f"[{REFNUM[m.group(1)]}]", t)
    t = re.sub(r"\[\[(\d+)\]\]", r"[\1]", t)                 # table cells written as [{cite:x}]
    t = re.sub(r"\{fig:(\w+)\}", lambda m: f"Figure {figs[m.group(1)]}", t)
    t = re.sub(r"\{tab:(\w+)\}", lambda m: f"Table {tabs[m.group(1)]}", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", t)
    return t


# ------------------------------------------------------------------ HTML
CSS = """
@page { size: A4; margin: 1in 1in 1in 1.5in; }
* { box-sizing: border-box; }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.5; color: #000; margin: 0; }
p { margin: 0 0 9pt; text-align: justify; hyphens: auto; }
h1 { font-size: 16pt; text-transform: uppercase; margin: 0 0 16pt; break-before: page; letter-spacing: .02em; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt; break-after: avoid; }
h3 { font-size: 12pt; font-style: italic; margin: 12pt 0 4pt; break-after: avoid; }
ul, ol { margin: 0 0 9pt; padding-left: 22pt; } li { margin-bottom: 3pt; text-align: justify; }
.mk { color: #fff; font-size: 1pt; line-height: 0; letter-spacing: 0; text-transform: none; font-style: normal; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; display: inline-block; }
figure.row { display: block; } figure.row .imgs { display: flex; gap: 10pt; justify-content: center; align-items: flex-start; }
figure.row .imgs img { width: 49%; border: .5pt solid #bbb; }
figure img.ui { border: .5pt solid #bbb; }
figcaption, .tcap { font-size: 11pt; line-height: 1.3; margin-top: 5pt; text-align: center; }
figcaption b, .tcap b { font-weight: bold; }
.tcap { margin: 10pt 0 4pt; }
table.t { width: 100%; border-collapse: collapse; font-size: 10.5pt; line-height: 1.3; margin-bottom: 12pt; break-inside: avoid; }
table.t th, table.t td { border: .6pt solid #000; padding: 3.5pt 5pt; vertical-align: top; text-align: left; }
table.t th { background: #E8E8E8; font-weight: bold; }
.eq { display: flex; align-items: center; margin: 6pt 0 10pt; font-size: 12pt; }
.eq .e { flex: 1; text-align: center; font-style: normal; }
.eq .n { width: 40pt; text-align: right; }
.toc { width: 100%; border-collapse: collapse; line-height: 1.5; table-layout: fixed; }
.toc td { padding: 0; vertical-align: bottom; }
.toc td.l { overflow: hidden; white-space: nowrap; }
.toc td.l span.d::after { content: " . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . ."; }
.toc td.p { width: 34pt; text-align: right; }
.toc.nl td.l { white-space: normal; padding: 2pt 8pt 2pt 0; line-height: 1.35; }
.toc.nl td.l span.d::after { content: ""; }
.toc tr.c1 td { font-weight: bold; padding-top: 6pt; }
.toc tr.c2 td.l { padding-left: 18pt; } .toc tr.c3 td.l { padding-left: 36pt; }
.front { break-before: page; }
.center { text-align: center; }
.cover { height: 9.55in; display: flex; flex-direction: column; align-items: center; justify-content: space-between; text-align: center; break-after: page; padding: 6pt 0 10pt; }
.cover .grp { display: flex; flex-direction: column; align-items: center; }
.cover .small { font-size: 13pt; }
.cover .ttl { font-size: 22pt; font-weight: bold; line-height: 1.25; margin: 8pt 0 6pt; }
.cover .sub { font-size: 13pt; font-style: italic; }
.cover .nm { font-size: 15pt; font-weight: bold; line-height: 1.45; }
.cover .inst { font-size: 15pt; font-weight: bold; line-height: 1.4; }
.cover.color .ttl { color: #13306B; } .cover.color .inst { color: #13306B; }
.cover.color .rule { width: 60%; height: 2.5pt; background: linear-gradient(90deg, #13306B, #C8442F); margin: 10pt auto; }
.cover.bw .rule { width: 60%; height: 1pt; background: #000; margin: 10pt auto; }
.cover.bw img { filter: grayscale(1); }
.sig { display: flex; justify-content: space-between; margin-top: 60pt; font-weight: bold; line-height: 1.5; }
.refs p { text-align: left; line-height: 1.2; padding-left: 26pt; text-indent: -26pt; margin-bottom: 6pt; font-size: 11.5pt; }
pre.code { font-family: Menlo, Courier, monospace; font-size: 8.8pt; line-height: 1.3; background: #F4F4F4; border: .5pt solid #bbb; padding: 8pt; white-space: pre-wrap; }
"""

marks = []          # (marker id, kind, level, label) in document order


def mk(kind, level, label):
    i = len(marks); marks.append((f"QQM{i:03d}QQ", kind, level, label)); return f'<span class="mk">QQM{i:03d}QQ</span>'


def cover(cls, logo):
    s = C.STUDENTS
    names = "<br>".join(f"{n} &mdash; {r}" for n, r in s)
    return f"""<div class="cover {cls}">
      <div class="grp"><div class="small">A Seminar Report</div><div class="small">on</div></div>
      <div class="grp" style="width:100%"><div class="rule"></div>
        <div class="ttl">{C.TITLE.upper()}</div><div class="sub">{C.SUBTITLE}</div><div class="rule"></div></div>
      <div class="grp"><div class="small"><b>by</b></div><div class="nm" style="margin-top:6pt">{names}</div></div>
      <div class="grp"><div class="small"><b>Under the Guidance of</b></div>
        <div class="nm" style="font-size:14pt;margin-top:4pt">{C.GUIDE}<br><span style="font-weight:normal">{C.GUIDE_DESIG}</span></div></div>
      <div class="grp"><div class="small"><b>Submitted to</b></div><img src="{logo}" style="width:1.45in;margin:10pt 0 8pt">
        <div class="inst">{C.DEPT},<br>School of Technology,<br>Pandit Deendayal Energy University,<br>Gandhinagar</div></div>
      <div class="inst">{C.YEAR}</div>
    </div>"""


def body_html(pages=None):
    """pages: dict marker -> displayed page string (None on the first pass)."""
    marks.clear()
    logo = "../assets/brand/pdeu_logo_hi.png"
    H = [f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>"]
    H.append(cover("color", logo))
    H.append(cover("bw", logo))
    st = " and ".join(f"{n} ({r})" for n, r in C.STUDENTS)
    # certificate
    H.append(f"""<div class="front"><h2 class="center" style="font-size:16pt;margin-top:0">CERTIFICATE</h2>{mk('toc',1,'Certificate')}
      <p style="text-indent:36pt;line-height:1.8">This is to certify that the seminar report entitled &ldquo;{C.TITLE},&rdquo; submitted by
      {st}, has been conducted under the supervision of {C.GUIDE}, {C.GUIDE_DESIG}, and is hereby approved for the partial
      fulfillment of the requirements for the award of the degree of Bachelor of Technology in the {C.DEPT} at Pandit
      Deendayal Energy University, Gandhinagar. This work is original and has not been submitted to any other institution
      for the award of any degree.</p>
      <div class="sig"><div>Sign: ____________________<br>{C.GUIDE}<br>{C.GUIDE_DESIG}<br>{C.DEPT.replace('Department of ','Dept. of ')}<br>School of Technology<br>Pandit Deendayal Energy University</div>
      <div>Sign: ____________________<br>Name of Examiner<br>Designation<br>{C.DEPT.replace('Department of ','Dept. of ')}<br>School of Technology<br>Pandit Deendayal Energy University</div></div></div>""")
    # acknowledgement
    ack = "".join(f"<p>{inline(p.format(guide=C.GUIDE, desig=C.GUIDE_DESIG, dept=C.DEPT))}</p>" for p in C.ACK)
    sign = "<br>".join(f"<b>{n}</b> ({r})" for n, r in C.STUDENTS)
    H.append(f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>ACKNOWLEDGEMENT</h2>{mk('toc',1,'Acknowledgement')}{ack}<p style='text-align:right;margin-top:24pt;line-height:1.6'>{sign}</p></div>")
    # abstract
    ab = "".join(f"<p>{inline(p)}</p>" for p in C.ABSTRACT)
    H.append(f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>ABSTRACT</h2>{mk('toc',1,'Abstract')}{ab}<p><b>Keywords:</b> {C.KEYWORDS}</p></div>")

    # TOC / LoT / LoF placeholders: built after we know the headings
    toc_rows, lot_rows, lof_rows = [], [], []
    chapters = []
    chap_label = ""
    for b in C.B:
        k = b[0]
        if k == "h1":
            chapters.append(("h1", b[1]))
        elif k == "h2":
            chapters.append(("h2", b[1]))
        elif k == "h3":
            chapters.append(("h3", b[1]))

    def pg(m):
        return pages.get(m, "") if pages else "000"

    # Body first (to register markers), then assemble with lists in front
    BODY = []
    in_back = False
    for b in C.B:
        k = b[0]
        if k == "h1":
            BODY.append(f"<h1>{b[1]}{mk('toc',1,b[1])}</h1>")
        elif k == "h2":
            BODY.append(f"<h2>{b[1]}{mk('toc',2,b[1])}</h2>")
        elif k == "h3":
            BODY.append(f"<h3>{b[1]}{mk('toc',3,b[1])}</h3>")
        elif k == "p":
            BODY.append(f"<p>{inline(b[1])}</p>")
        elif k in ("ul", "ol"):
            BODY.append(f"<{k}>" + "".join(f"<li>{inline(x)}</li>" for x in b[1]) + f"</{k}>")
        elif k == "fig":
            _, fid, path, cap, w = b
            cls = ' class="ui"' if "/ui/" in path else ""
            BODY.append(f"<figure><img{cls} src='{path}' style='width:{w*100:.0f}%'><figcaption><b>Figure {figs[fid]}:</b> {inline(cap)}{mk('lof',0,f'Figure {figs[fid]}: {cap}')}</figcaption></figure>")
        elif k == "figrow":
            _, fid, paths, cap = b
            ims = "".join(f"<img src='{p}'>" for p in paths)
            BODY.append(f"<figure class='row'><div class='imgs'>{ims}</div><figcaption><b>Figure {figs[fid]}:</b> {inline(cap)}{mk('lof',0,f'Figure {figs[fid]}: {cap}')}</figcaption></figure>")
        elif k == "table":
            _, tid, cap, head, rows, cw = b
            cols = "".join(f"<col style='width:{w*100:.0f}%'>" for w in cw) if cw else ""
            th = "".join(f"<th>{inline(h)}</th>" for h in head)
            trs = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            BODY.append(f"<div style='break-inside:avoid'><div class='tcap'><b>Table {tabs[tid]}:</b> {inline(cap)}{mk('lot',0,f'Table {tabs[tid]}: {cap}')}</div>"
                        f"<table class='t'><colgroup>{cols}</colgroup><tr>{th}</tr>{trs}</table></div>")
        elif k == "eq":
            BODY.append(f"<div class='eq'><div class='e'>{b[1]}</div><div class='n'>({b[2]})</div></div>")

    # appendices + references
    BODY.append(appendices_html())
    BODY.append(f"<h1>References{mk('toc',1,'References')}</h1><div class='refs'>" +
                "".join(f"<p>[{REFNUM[k]}]&nbsp; {C.REFS[k]}</p>" for k in REFKEYS) + "</div>")

    def rows_for(kind):
        out = []
        for mid, kd, lvl, label in marks:
            if kd != kind: continue
            lab = html.unescape(re.sub(r"<[^>]+>", "", inline(label)))
            lab = html.escape(lab)
            if kind == "toc" and lvl == 1 and label.startswith("Chapter"):
                lab = lab.upper()
            elif kind == "toc" and lvl == 1:
                lab = lab.upper()
            out.append(f"<tr class='c{lvl or 2}'><td class='l'><span class='d'>{lab}</span></td><td class='p'>{pg(mid)}</td></tr>")
        return "".join(out)

    body_str = "".join(BODY)          # registers body markers
    # front lists: their own markers must be registered before rendering rows
    lists_marks = [mk('toc', 1, 'Table of Contents'), mk('toc', 1, 'List of Tables'), mk('toc', 1, 'List of Figures'),
                   mk('toc', 1, 'List of Symbols, Abbreviations and Nomenclature')]
    # reorder: front markers must appear in TOC before chapters -> sort TOC by document position later.
    order = ["Certificate", "Acknowledgement", "Abstract", "Table of Contents", "List of Tables", "List of Figures",
             "List of Symbols, Abbreviations and Nomenclature"]
    front_marks = [m for m in marks if m[1] == "toc" and m[3] in order]
    front_marks.sort(key=lambda m: order.index(m[3]))
    rest = [m for m in marks if m not in front_marks]
    marks[:] = front_marks + rest
    toc = f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>TABLE OF CONTENTS</h2>{lists_marks[0]}<table class='toc'>{rows_for('toc')}</table></div>"
    lot = f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>LIST OF TABLES</h2>{lists_marks[1]}<table class='toc nl'>{rows_for('lot')}</table></div>"
    lof = f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>LIST OF FIGURES</h2>{lists_marks[2]}<table class='toc nl'>{rows_for('lof')}</table></div>"
    ab_rows = "".join(f"<tr><td style='width:32%'><b>{a}</b></td><td>{b_}</td></tr>" for a, b_ in C.ABBR)
    abbr = (f"<div class='front'><h2 class='center' style='font-size:16pt;margin-top:0'>LIST OF SYMBOLS, ABBREVIATIONS AND NOMENCLATURE</h2>{lists_marks[3]}"
            f"<table class='t' style='font-size:11.5pt;line-height:1.5'><tr><th>Symbol / Abbreviation</th><th>Meaning</th></tr>{ab_rows}</table></div>")
    H.extend([toc, lot, lof, abbr, body_str, "</body></html>"])
    return "".join(H)


def appendices_html():
    sample = """{
  "label": "Tomato___Late_blight",       "confidence": 0.93,
  "top3": [["Late blight", 0.93], ["Bacterial spot", 0.01], ["Mosaic virus", 0.01]],
  "severity": {"percent": 11.4, "band": "Moderate", "lesion_spots": 4,
               "leaves_found": 1, "leaf_area_frac": 0.44},
  "overlay": "data:image/jpeg;base64,...",
  "advice": {"urgency": "act today", "recheck_days": 1,
             "steps": ["Act the same day: remove and destroy infected plants ...", "..."]},
  "quality_notes": [],  "not_a_leaf": false
}"""
    st = C.STUDENTS
    return f"""<h1>Appendices{mk('toc',1,'Appendices')}</h1>
    <h2>Appendix A: Sample API Response{mk('toc',2,'Appendix A: Sample API Response')}</h2>
    <p>Shortened response of <i>POST /api/predict</i> for the late-blight test photograph shown in Chapter 5.</p>
    <pre class="code">{html.escape(sample)}</pre>
    <h2>Appendix B: Running the System{mk('toc',2,'Appendix B: Running the System')}</h2>
    <p>From the project root, with the project virtual environment installed from <i>requirements.txt</i>:</p>
    <pre class="code"># start the web app, then open http://localhost:8000
./venv/bin/uvicorn webapp.backend.app:app --port 8000

# rebuild the frontend (only after editing it)
cd webapp/frontend &amp;&amp; npm run build

# re-score the classifier, segmentation and severity results
./venv/bin/python src/19_ensemble.py s4_dinov2_vits s4_convnext_tiny --equal
./venv/bin/python src/24_task3_report.py
./venv/bin/python src/25_severity.py</pre>
    <h2>Appendix C: Dataset Sources{mk('toc',2,'Appendix C: Dataset Sources')}</h2>
    <table class="t"><tr><th>Dataset</th><th>Source</th></tr>
    <tr><td>PlantVillage (colour)</td><td>Kaggle mirror abdallahalidev/plantvillage-dataset; original by Hughes and Salath&eacute; [{REFNUM['hughes']}]</td></tr>
    <tr><td>PlantDoc</td><td>github.com/pratikkayal/PlantDoc-Dataset [{REFNUM['singh']}]</td></tr>
    <tr><td>CCMT</td><td>Mendeley Data, doi:10.17632/bwh3zbpkpv.1 [{REFNUM['mensah']}]</td></tr>
    <tr><td>PlantSeg</td><td>Zenodo record 17719108 [{REFNUM['wei']}]</td></tr></table>
    <h2>Appendix D: Declaration on the Use of AI Tools{mk('toc',2,'Appendix D: Declaration on the Use of AI Tools')}</h2>
    <p style="line-height:1.7">We hereby declare that the seminar report entitled &ldquo;{C.TITLE}&rdquo; is the result of our own work.
    The use of artificial-intelligence-based tools is listed below with its purpose. The experiments, the results and the
    conclusions in this report were produced and checked by us, and we take responsibility for them.</p>
    <p><b>List of tools used for the report, with purpose:</b></p>
    <ul><li>[Tool name] : [purpose]</li><li>[Tool name] : [purpose]</li></ul>
    <p style="line-height:1.6;margin-top:18pt">{'<br>'.join(f'<b>{n}</b> &mdash; {r}' for n, r in st)}<br>{C.DEPT}<br>School of Technology, Pandit Deendayal Energy University, Gandhinagar<br>
    Date: ____________ &nbsp;&nbsp; Place: Gandhinagar</p>"""


def roman(n):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    s = ""
    for v, r in vals:
        while n >= v: s += r; n -= v
    return s


async def render(html_str, pdf_path):
    tmp = HERE / "_report.html"
    tmp.write_text(html_str, encoding="utf-8")
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True)
        pg = await b.new_page()
        await pg.goto(tmp.as_uri()); await pg.wait_for_timeout(800)
        await pg.pdf(path=str(pdf_path), format="A4", prefer_css_page_size=True, print_background=True)
        await b.close()


def page_map(pdf_path):
    d = pymupdf.open(pdf_path)
    where = {}
    for i, page in enumerate(d):
        for m in re.findall(r"QQM\d{3}QQ", page.get_text()):
            where.setdefault(m, i)
    return d, where


def display(i, first_body):
    # pages 0,1 = covers (no number). front matter roman from page 2; body arabic from first_body
    if i < 2: return ""
    if i < first_body: return roman(i - 1)
    return str(i - first_body + 1)


def stamp(d, first_body, out):
    for page in d:                                   # remove the invisible page markers
        for r in page.search_for("QQM"):
            page.add_redact_annot(pymupdf.Rect(r.x0, r.y0, r.x0 + 12, r.y1))
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
    for i, page in enumerate(d):
        lab = display(i, first_body)
        if not lab: continue
        w, h = page.rect.width, page.rect.height
        # text area: left 1.5in, right 1in
        x0, x1 = 108, w - 72
        page.insert_textbox(pymupdf.Rect(x0, h - 52, x1, h - 34), lab, fontname="Times-Roman", fontsize=11, align=1)
        if i >= first_body:
            page.insert_textbox(pymupdf.Rect(x0, 40, x1, 56), C.TITLE, fontname="Times-Italic", fontsize=9.5, align=1, color=(0.25, 0.25, 0.25))
            page.draw_line(pymupdf.Point(x0, 58), pymupdf.Point(x1, 58), color=(0.6, 0.6, 0.6), width=0.5)
    d.save(out, garbage=3, deflate=True)


def main():
    p1 = HERE / "_pass1.pdf"
    asyncio.run(render(body_html(None), p1))
    d, where = page_map(p1)
    first_body = min(where[m] for m, k, l, lab in marks if k == "toc" and lab.startswith("Chapter 1"))
    pages = {m: display(where[m], first_body) for m in where}
    d.close()
    p2 = HERE / "_pass2.pdf"
    asyncio.run(render(body_html(pages), p2))
    d, where2 = page_map(p2)
    moved = [m for m in where if where2.get(m) != where[m]]
    print("pages:", d.page_count, "first body page index:", first_body, "markers moved:", len(moved))
    out = OUTDIR / "Report_Plant_Disease_Severity.pdf"
    stamp(d, first_body, str(out))
    print("wrote", out)


if __name__ == "__main__":
    main()
