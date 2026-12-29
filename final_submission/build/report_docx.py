"""Editable Word version of the report, from the same content as the PDF.
Word fills the Table of Contents / lists when the file is opened (it asks to update fields).
"""
import html, re, sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_content as C
from report_build import figs, tabs, REFNUM, REFKEYS, inline

OUT = HERE.parent / "Report_Plant_Disease_Severity.docx"
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
sec.top_margin = sec.bottom_margin = sec.right_margin = Inches(1); sec.left_margin = Inches(1.5)
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.5; st.paragraph_format.space_after = Pt(6)
for lvl, size in ((1, 16), (2, 13.5), (3, 12)):
    hs = doc.styles[f"Heading {lvl}"]; hs.font.name = "Times New Roman"; hs.font.size = Pt(size); hs.font.bold = True
    hs.font.color.rgb = RGBColor(0, 0, 0); hs.font.italic = (lvl == 3)
    hs.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = hs.element.rPr.find(qn("w:rFonts"))
    for a in list(rf.attrib): del rf.attrib[a]
    rf.set(qn("w:ascii"), "Times New Roman"); rf.set(qn("w:hAnsi"), "Times New Roman")
cap = doc.styles["Caption"]; cap.font.name = "Times New Roman"; cap.font.size = Pt(11); cap.font.italic = False
cap.font.color.rgb = RGBColor(0, 0, 0)


def field(par, instr):
    r = par.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin"); r._r.append(f1)
    r2 = par.add_run(); it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; r2._r.append(it)
    r3 = par.add_run(); f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate"); r3._r.append(f2)
    par.add_run("Right-click and choose Update Field.")
    r4 = par.add_run(); f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end"); r4._r.append(f3)


def rich(par, text, size=None):
    t = inline(text)
    for tok in re.split(r"(<[^>]+>)", t):
        if not tok: continue
        if tok.startswith("<"):
            tag = tok.strip("<>/ ").split()[0]; closing = tok.startswith("</")
            rich.state[tag] = not closing; continue
        r = par.add_run(html.unescape(tok))
        r.bold = rich.state.get("b", False); r.italic = rich.state.get("i", False)
        r.font.superscript = rich.state.get("sup", False); r.font.subscript = rich.state.get("sub", False)
        if size: r.font.size = Pt(size)
    rich.state = {}


rich.state = {}


def para(text="", align=None, bold=False, size=None, space_before=0, tight=False):
    p = doc.add_paragraph()
    if tight: p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(2)
    if align == "c": p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "r": p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    elif align == "j": p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(space_before)
    if text:
        r = p.add_run(text); r.bold = bold
        if size: r.font.size = Pt(size)
    return p


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# --- cover / title (same content; cover in colour)
for colour in (True, False):
    para("A Seminar Report", "c", size=13, tight=True); para("on", "c", size=13, tight=True)
    p = para(C.TITLE.upper(), "c", True, 20, 14, tight=True)
    if colour: p.runs[0].font.color.rgb = RGBColor(0x13, 0x30, 0x6B)
    p = para(C.SUBTITLE, "c", size=12, tight=True); p.runs[0].italic = True
    para("by", "c", True, 13, 16, tight=True)
    for n, r in C.STUDENTS: para(f"{n} — {r}", "c", True, 15)
    para("Under the Guidance of", "c", True, 13, 16, tight=True); para(C.GUIDE, "c", True, 14, tight=True); para(C.GUIDE_DESIG, "c", size=13, tight=True)
    para("Submitted to", "c", True, 13, 16, tight=True)
    lp = para(align="c", tight=True); lp.add_run().add_picture(str(HERE.parent / "assets/brand/pdeu_logo_hi.png"), width=Inches(1.35))
    for line in (C.DEPT + ",", "School of Technology,", "Pandit Deendayal Energy University,", "Gandhinagar"):
        p = para(line, "c", True, 15, tight=True)
        if colour: p.runs[0].font.color.rgb = RGBColor(0x13, 0x30, 0x6B)
    para(C.YEAR, "c", True, 15, 14, tight=True)
    page_break()

st_ = " and ".join(f"{n} ({r})" for n, r in C.STUDENTS)
doc.add_heading("CERTIFICATE", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
para(f"This is to certify that the seminar report entitled “{C.TITLE},” submitted by {st_}, has been conducted under the "
     f"supervision of {C.GUIDE}, {C.GUIDE_DESIG}, and is hereby approved for the partial fulfillment of the requirements for the award "
     f"of the degree of Bachelor of Technology in the {C.DEPT} at Pandit Deendayal Energy University, Gandhinagar. This work is "
     "original and has not been submitted to any other institution for the award of any degree.", "j")
t = doc.add_table(rows=1, cols=2); t.alignment = WD_TABLE_ALIGNMENT.CENTER
for c, lines in zip(t.rows[0].cells, [["Sign: ____________________", C.GUIDE, C.GUIDE_DESIG, C.DEPT, "School of Technology", "Pandit Deendayal Energy University"],
                                      ["Sign: ____________________", "Name of Examiner", "Designation", C.DEPT, "School of Technology", "Pandit Deendayal Energy University"]]):
    c.paragraphs[0].add_run("\n" * 3)
    for ln in lines:
        r = c.add_paragraph().add_run(ln); r.bold = True
page_break()
doc.add_heading("ACKNOWLEDGEMENT", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
for p in C.ACK: rich(para(align="j"), p.format(guide=C.GUIDE, desig=C.GUIDE_DESIG, dept=C.DEPT))
for n, r in C.STUDENTS: para(f"{n} ({r})", "r", True)
page_break()
doc.add_heading("ABSTRACT", 1).alignment = WD_ALIGN_PARAGRAPH.CENTER
for p in C.ABSTRACT: rich(para(align="j"), p)
p = para(align="j"); r = p.add_run("Keywords: "); r.bold = True; p.add_run(C.KEYWORDS)
page_break()
for title, instr in (("TABLE OF CONTENTS", 'TOC \\o "1-3" \\h \\z \\u'), ("LIST OF TABLES", 'TOC \\h \\z \\t "TabCap,1"'), ("LIST OF FIGURES", 'TOC \\h \\z \\t "FigCap,1"')):
    para(title, "c", True, 16); field(para(), instr); page_break()
para("LIST OF SYMBOLS, ABBREVIATIONS AND NOMENCLATURE", "c", True, 16)
tt = doc.add_table(rows=1, cols=2); tt.style = "Table Grid"
tt.rows[0].cells[0].text = "Symbol / Abbreviation"; tt.rows[0].cells[1].text = "Meaning"
for a, b in C.ABBR:
    row = tt.add_row().cells; row[0].text = a; row[1].text = b

# new section for body (arabic page numbers)
from docx.enum.section import WD_SECTION
body = doc.add_section(WD_SECTION.NEW_PAGE)
body.footer.is_linked_to_previous = False; body.header.is_linked_to_previous = False
fp = body.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER; field(fp, "PAGE")
hp = body.header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
hr = hp.add_run(C.TITLE); hr.italic = True; hr.font.size = Pt(9.5)
pg = body._sectPr; pn = OxmlElement("w:pgNumType"); pn.set(qn("w:start"), "1"); pg.append(pn)


from docx.enum.style import WD_STYLE_TYPE
for nm in ("FigCap", "TabCap"):
    stl = doc.styles.add_style(nm, WD_STYLE_TYPE.PARAGRAPH); stl.base_style = doc.styles["Normal"]
    stl.font.size = Pt(11); stl.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    stl.paragraph_format.line_spacing = 1.15; stl.paragraph_format.space_after = Pt(8)


def caption(kind, num, text):
    p = doc.add_paragraph(style="FigCap" if kind == "Figure" else "TabCap")
    r = p.add_run(f"{kind} {num}: "); r.bold = True
    rich(p, text)


first = True
TW = 5.77
for b in C.B:
    k = b[0]
    if k == "h1":
        if not first: page_break()
        first = False; doc.add_heading(b[1].upper(), 1)
    elif k == "h2": doc.add_heading(b[1], 2)
    elif k == "h3": doc.add_heading(b[1], 3)
    elif k == "p": rich(para(align="j"), b[1])
    elif k in ("ul", "ol"):
        for n_, it in enumerate(b[1], 1):
            if k == "ul":
                rich(doc.add_paragraph(style="List Bullet"), it)
            else:
                pp = doc.add_paragraph(); pp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                pp.paragraph_format.left_indent = Inches(0.35); pp.paragraph_format.first_line_indent = Inches(-0.3)
                pp.add_run(f"{n_}.\t"); rich(pp, it)
    elif k == "fig":
        _, fid, path, capt, w = b
        pth = (HERE / path).resolve()
        p = para(align="c"); p.add_run().add_picture(str(pth), width=Inches(TW * w))
        caption("Figure", figs[fid], capt)
    elif k == "figrow":
        _, fid, paths, capt = b
        p = para(align="c")
        for pth in paths: p.add_run().add_picture(str((HERE / pth).resolve()), width=Inches(TW * 0.48)); p.add_run("  ")
        caption("Figure", figs[fid], capt)
    elif k == "table":
        _, tid, capt, head, rows, cw = b
        caption("Table", tabs[tid], capt)
        tb_ = doc.add_table(rows=1, cols=len(head)); tb_.style = "Table Grid"
        for j, h in enumerate(head):
            c = tb_.rows[0].cells[j]; c.text = ""; rr = c.paragraphs[0]; rich(rr, f"**{h}**" if h else "", 10.5)
        for r in rows:
            cells = tb_.add_row().cells
            for j, v in enumerate(r): cells[j].text = ""; rich(cells[j].paragraphs[0], v, 10.5)
        for row in tb_.rows:
            for c in row.cells:
                for pp in c.paragraphs: pp.paragraph_format.line_spacing = 1.15; pp.paragraph_format.space_after = Pt(0)
        para()
    elif k == "eq":
        p = para(align="c"); rich(p, b[1]); p.add_run(f"\t({b[2]})")

page_break(); doc.add_heading("APPENDICES", 1)
doc.add_heading("Appendix A: Sample API Response", 2)
para("See the PDF version for the formatted JSON sample of POST /api/predict.", "j")
doc.add_heading("Appendix B: Running the System", 2)
for ln in ["./venv/bin/uvicorn webapp.backend.app:app --port 8000", "cd webapp/frontend && npm run build",
           "./venv/bin/python src/19_ensemble.py s4_dinov2_vits s4_convnext_tiny --equal", "./venv/bin/python src/25_severity.py"]:
    p = para(ln); p.runs[0].font.name = "Courier New"; p.runs[0].font.size = Pt(10)
doc.add_heading("Appendix C: Dataset Sources", 2)
for ln in ["PlantVillage: Kaggle mirror abdallahalidev/plantvillage-dataset", "PlantDoc: github.com/pratikkayal/PlantDoc-Dataset",
           "CCMT: Mendeley Data, doi:10.17632/bwh3zbpkpv.1", "PlantSeg: Zenodo record 17719108"]:
    doc.add_paragraph(ln, style="List Bullet")
doc.add_heading("Appendix D: Declaration on the Use of AI Tools", 2)
para(f"We hereby declare that the seminar report entitled “{C.TITLE}” is the result of our own work. The use of "
     "artificial-intelligence-based tools is listed below with its purpose. The experiments, the results and the conclusions in this "
     "report were produced and checked by us, and we take responsibility for them.", "j")
para("List of tools used for the report, with purpose:", bold=True)
for _ in range(2): doc.add_paragraph("[Tool name] : [purpose]", style="List Bullet")
for n, r in C.STUDENTS: para(f"{n} — {r}", bold=True)
para("Date: ____________     Place: Gandhinagar")
page_break(); doc.add_heading("REFERENCES", 1)
for kk in REFKEYS:
    p = para(); p.paragraph_format.line_spacing = 1.0
    rich(p, f"[{REFNUM[kk]}] " + C.REFS[kk].replace("<i>", "*").replace("</i>", "*"))

# ask Word to refresh TOC/lists when opened
upd = OxmlElement("w:updateFields"); upd.set(qn("w:val"), "true")
doc.settings.element.append(upd)
doc.save(OUT)
print("saved", OUT)
