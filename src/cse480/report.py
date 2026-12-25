"""Report builder: Word document from tables / figures / text, then PDF through Microsoft Word.

The milestone report scripts (scripts/report_m1.py, scripts/report_m2.py) read the CSV
tables and JSON summaries in results/ and write report/<milestone>.docx and .pdf.
Layout: cover, abstract, contents and lists, then black ruled headings, 12 pt justified
text, dark-blue table headers, a blue page border and "N | Page" footers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Twips

from .config import FIGURES_DIR, ROOT
from .cover import add_cover

REPORT_DIR = ROOT / "report"
MAX_FIGURE_HEIGHT = Cm(17.5)  # leaves room for the caption and its paragraph on the same page
TEXT_WIDTH = Cm(17.0)
HEADER_FILL = "1F4E79"
BAND_FILL = "EAF1F8"
BOLD_LEAD = re.compile(r"^((?:[^.:]|\.(?=\d)){2,60}:) ")  # "Seeds: 42 for ..." in a bullet


def _clean(text: str) -> str:
    """Typographic symbols instead of their ASCII stand-ins."""
    text = text.replace("->", "\u2192").replace("+-", "\u00b1").replace(">>", "\u226b")
    return re.sub(r"(?<=\d)x(?=\d)", "\u00d7", text)


def _element(tag: str, **attributes: str):
    element = OxmlElement(f"w:{tag}")
    for key, value in attributes.items():
        element.set(qn(f"w:{key}"), value)
    return element


def _field(par, instruction: str, bold: bool = False) -> None:
    for kind, text in (("begin", None), (None, instruction), ("separate", None), ("text", "1"), ("end", None)):
        run = par.add_run()
        run.bold = bold
        if kind is None:
            node = _element("instrText")
            node.set(qn("xml:space"), "preserve")
            node.text = text
            run._r.append(node)
        elif kind == "text":
            run.text = text
        else:
            run._r.append(_element("fldChar", fldCharType=kind))


def _bottom_rule(par_properties) -> None:
    borders = _element("pBdr")
    borders.append(_element("bottom", val="single", sz="6", space="2", color="000000"))
    par_properties.insert_element_before(borders, "w:shd", "w:tabs", "w:spacing", "w:ind", "w:jc", "w:outlineLvl", "w:rPr")


class Report:
    def __init__(self, title: str, subtitle: str, report_name: str, team: dict, abstract: str):
        self.doc = Document()
        self.team = team
        self._fig = 0
        self._setup_styles()
        section = self.doc.sections[0]
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin = section.right_margin = Cm(2.0)
        section.top_margin = section.bottom_margin = Cm(2.0)
        add_cover(self.doc, title, subtitle, report_name, team)
        self._footer()
        self.p(abstract, bold_lead="Abstract.")
        self.page_break()
        self._list_page("Table of Contents", 'TOC \\o "1-2" \\h \\z')
        self.page_break()
        self._list_page("List of Figures", 'TOC \\h \\z \\t "Figure Caption,3"')
        self._list_page("List of Tables", 'TOC \\h \\z \\t "Table Caption,3"')
        self.page_break()

    # ------------------------------------------------------------------ styles
    def _setup_styles(self) -> None:
        styles = self.doc.styles
        normal = styles["Normal"]
        normal.font.name = "Calibri"
        normal.font.size = Pt(12)
        for level, size, before, after in ((1, 16, 11, 4.5), (2, 13, 7, 2.5), (3, 12, 6, 2)):
            style = styles[f"Heading {level}"]
            fonts = style.element.rPr.find(qn("w:rFonts"))
            if fonts is not None:
                style.element.rPr.remove(fonts)  # drop the theme font so the heading is Calibri too
            style.font.name = "Calibri"
            style.font.size = Pt(size)
            style.font.bold = True
            style.font.color.rgb = RGBColor(0, 0, 0)
            style.paragraph_format.space_before = Pt(before)
            style.paragraph_format.space_after = Pt(after)
            style.paragraph_format.keep_with_next = True
        _bottom_rule(styles["Heading 1"].element.get_or_add_pPr())
        for name in ("Table Caption", "Figure Caption"):
            style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = normal
            style.font.size = Pt(10.5)
            style.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
        styles["Table Caption"].paragraph_format.space_before = Pt(4)
        styles["Table Caption"].paragraph_format.space_after = Pt(2.5)
        styles["Table Caption"].paragraph_format.keep_with_next = True
        styles["Figure Caption"].paragraph_format.space_after = Pt(7)
        styles["Figure Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for level, bold, indent, size in ((1, True, 0, 12), (2, False, 0.63, 12), (3, False, 0, 10.5)):
            style = styles.add_style(f"toc {level}", WD_STYLE_TYPE.PARAGRAPH, builtin=True)
            style.base_style = normal
            style.font.bold = bold
            style.font.size = Pt(size)
            style.paragraph_format.left_indent = Cm(indent)
            style.paragraph_format.right_indent = Cm(0.8 if level == 3 else 0)
            style.paragraph_format.space_before = Pt(4 if level == 1 else 1)
            style.paragraph_format.space_after = Pt(1 if level == 3 else 2)
            style.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    def _footer(self) -> None:
        """Bold page number, then "| Page" in grey, on every page except the cover."""
        footer = self.doc.sections[-1].footer
        footer.is_linked_to_previous = False
        par = footer.paragraphs[0]
        _field(par, " PAGE ", bold=True)
        par.add_run(" | ").bold = True
        word = par.add_run("Page")
        word.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)
        word._r.get_or_add_rPr().append(_element("spacing", val="60"))

    def _list_page(self, title: str, instruction: str) -> None:
        par = self.doc.add_paragraph()
        run = par.add_run(title)
        run.bold = True
        run.font.size = Pt(16)
        par.paragraph_format.space_before = Pt(11)
        par.paragraph_format.space_after = Pt(12)
        _bottom_rule(par._p.get_or_add_pPr())
        _field(self.doc.add_paragraph(), f" {instruction} ")

    # ------------------------------------------------------------------ text
    def h1(self, text: str):
        self.doc.add_heading(text, level=1)

    def h2(self, text: str):
        self.doc.add_heading(text, level=2)

    def h3(self, text: str):
        self.doc.add_heading(text, level=3)

    def _body(self, par, text: str, bold_lead: str | None = None):
        text = _clean(text)
        if bold_lead is None and text.startswith("Interpretation. "):
            bold_lead, text = "Interpretation.", text[16:]
        if bold_lead:
            par.add_run(bold_lead + " ").bold = True
        par.add_run(text)
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        par.paragraph_format.space_after = Pt(5)
        par.paragraph_format.line_spacing = 1.05
        return par

    def p(self, text: str, bold_lead: str | None = None):
        return self._body(self.doc.add_paragraph(), text, bold_lead)

    def bullets(self, items: list[str]):
        for item in items:
            par = self.doc.add_paragraph()
            par.add_run("\u2013\t")
            match = BOLD_LEAD.match(item)
            self._body(par, item[match.end() :] if match else item, bold_lead=_clean(match.group(1)) if match else None)
            par.paragraph_format.left_indent = Cm(0.9)
            par.paragraph_format.first_line_indent = Cm(-0.5)
            par.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            par.paragraph_format.space_after = Pt(3)

    def link(self, par, url: str):
        rel = par.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
        node = _element("hyperlink")
        node.set(qn("r:id"), rel)
        run = par.add_run(url)
        run.font.color.rgb = RGBColor(0x05, 0x63, 0xC1)
        run.font.underline = True
        node.append(run._r)
        par._p.append(node)

    def repository(self, text: str):
        """Paragraph that ends with the clickable address of the project repository."""
        par = self.p(text + " ", bold_lead="Repository.")
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        self.link(par, self.team["repository"])

    def contributions(self, number: str, ai_reference: int):
        self.p(f"Each team member's individual contribution is recorded in Table {number}. The use of AI assistance during the project is declared in reference [{ai_reference}].")
        self.p(f"Team: {self.team['team_name']}   Team number: {self.team['team_number']}")
        key = "m" + number.split(".")[0]
        rows = [{"#": i, "Name": m["name"], "ID": m["id"], "Contribution": m["contributions"][key]} for i, m in enumerate(self.team["members"], 1)]
        note = None if self.team["contributions_confirmed"] else "Draft split: each member must confirm or correct their row before submission."
        self.table(pd.DataFrame(rows), f"{number}: individual contribution log.", font_pt=10, note=note, widths_cm=[0.8, 4.7, 2.0, 9.5])

    def references(self, items: list[str]):
        self.h1("References")
        for i, item in enumerate(items, 1):
            par = self.doc.add_paragraph()
            run = par.add_run(f"[{i}]\t{item}")
            run.font.size = Pt(10.5)
            par.paragraph_format.left_indent = Cm(1.0)
            par.paragraph_format.first_line_indent = Cm(-1.0)
            par.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
            par.paragraph_format.space_after = Pt(3)

    def page_break(self):
        self.doc.add_page_break()

    # ------------------------------------------------------------------ tables / figures
    def table(self, df: pd.DataFrame, caption: str, float_fmt: str = "{:.4f}", font_pt: float = 9.0, note: str | None = None, widths_cm: list[float] | None = None):
        number, _, text = caption.partition(": ")
        cap = self.doc.add_paragraph(style="Table Caption")
        cap.add_run(f"Table {number}.").bold = True
        cap.add_run(" " + _clean(text if text.startswith("mRMR") else text[0].upper() + text[1:]))
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(lambda v: "" if pd.isna(v) else float_fmt.format(v))
        t = self.doc.add_table(rows=1 + len(df), cols=len(df.columns))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        properties = t._tbl.tblPr
        borders = _element("tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            borders.append(_element(side, val="single", sz="4", space="0", color="808080"))
        properties.append(borders)
        margins = _element("tblCellMar")
        for side in ("left", "right"):
            margins.append(_element(side, w="70", type="dxa"))
        properties.append(margins)
        rows = [list(df.columns)] + df.values.tolist()
        long_text = [any(len(str(v)) > 22 for v in df.iloc[:, i]) for i in range(len(df.columns))]
        for r, (row, values) in enumerate(zip(t.rows, rows)):
            row._tr.get_or_add_trPr().append(_element("cantSplit"))
            if r == 0:
                row._tr.get_or_add_trPr().append(_element("tblHeader"))  # repeat the header on every page
            for i, (cell, value) in enumerate(zip(row.cells, values)):
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if r == 0 or r % 2 == 0:
                    cell._tc.get_or_add_tcPr().append(_element("shd", val="clear", color="auto", fill=HEADER_FILL if r == 0 else BAND_FILL))
                par = cell.paragraphs[0]
                par.paragraph_format.space_before = par.paragraph_format.space_after = Pt(1.5)
                par.paragraph_format.keep_with_next = len(rows) <= 14 and r < len(rows) - 1  # keep short tables on one page
                mark = _element("rPr")
                mark.append(_element("sz", val=str(round(2 * font_pt))))  # empty cells get the same height
                par._p.get_or_add_pPr().append(mark)
                left = r > 0 and (long_text[i] or (i == 0 and df.columns[0] != "#"))
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
                run = par.add_run(_clean(str(value)))
                run.font.size = Pt(font_pt)
                if r == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        if widths_cm:
            t.autofit = False
            for column, width in zip(t.columns, widths_cm):
                for cell in column.cells:
                    cell.width = Cm(width)
        else:
            properties.find(qn("w:tblW")).set(qn("w:type"), "pct")
            properties.find(qn("w:tblW")).set(qn("w:w"), "5000")
        if note:
            self.p(note).paragraph_format.space_before = Pt(6)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def figure(self, name: str, caption: str, width_cm: float = 15.0, note: str | None = None):
        path = FIGURES_DIR / f"{name}.png" if not str(name).endswith(".png") else Path(name)
        if not path.exists():
            self.p(f"[missing figure {path.name}]")
            return
        self._fig += 1
        picture = self.doc.add_picture(str(path), width=Cm(width_cm))
        if picture.height > MAX_FIGURE_HEIGHT:
            picture.width = int(picture.width * MAX_FIGURE_HEIGHT / picture.height)
            picture.height = MAX_FIGURE_HEIGHT
        holder = self.doc.paragraphs[-1]
        holder.alignment = WD_ALIGN_PARAGRAPH.CENTER
        holder.paragraph_format.keep_with_next = True  # never separate a figure from its caption
        cap = self.doc.add_paragraph(style="Figure Caption")
        cap.add_run(f"Figure {self._fig}.").bold = True
        cap.add_run(" " + _clean(caption))
        if note:
            cap.paragraph_format.keep_with_next = True
            self.p(note)

    # ------------------------------------------------------------------ output
    def save(self, stem: str) -> tuple[Path, Path | None]:
        REPORT_DIR.mkdir(exist_ok=True)
        docx_path = REPORT_DIR / f"{stem}.docx"
        self.doc.save(docx_path)
        pdf_path = docx_to_pdf(docx_path)
        return docx_path, pdf_path


def docx_to_pdf(docx_path: Path) -> Path | None:
    """Convert with Microsoft Word through COM (Windows). Returns None if Word is unavailable."""
    pdf_path = docx_path.with_suffix(".pdf")
    try:
        import win32com.client  # pywin32

        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        try:
            doc = word.Documents.Open(str(docx_path.resolve()))
            for contents in doc.TablesOfContents:  # contents, figures and tables lists
                contents.Update()
            doc.Save()
            doc.SaveAs(str(pdf_path.resolve()), FileFormat=17)
            doc.Close(False)
        finally:
            word.Quit()
        return pdf_path
    except Exception as exc:  # noqa: BLE001
        print("PDF conversion failed:", exc)
        return None


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"
