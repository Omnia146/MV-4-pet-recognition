"""Report builder: Word document from tables / figures / text, then PDF through Microsoft Word.

The milestone report scripts (scripts/report_m1.py, scripts/report_m2.py) read the CSV
tables and JSON summaries in results/ and write report/<milestone>.docx and .pdf.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt

from .config import FIGURES_DIR, ROOT
from .cover import add_cover

REPORT_DIR = ROOT / "report"
MAX_FIGURE_HEIGHT = Cm(18.5)  # leaves room for the caption and its paragraph on the same page


class Report:
    def __init__(self, title: str, subtitle: str, report_name: str, team: dict):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"
        st.font.size = Pt(10.5)
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Cm(2.0)
            s.top_margin = s.bottom_margin = Cm(2.0)
        add_cover(self.doc, title, subtitle, report_name, team)
        self._fig = 0
        self._tab = 0

    # ------------------------------------------------------------------ text
    def h1(self, text: str):
        self.doc.add_heading(text, level=1)

    def h2(self, text: str):
        self.doc.add_heading(text, level=2)

    def h3(self, text: str):
        self.doc.add_heading(text, level=3)

    def p(self, text: str, bold_lead: str | None = None):
        para = self.doc.add_paragraph()
        if bold_lead:
            para.add_run(bold_lead + " ").bold = True
        para.add_run(text)
        return para

    def bullets(self, items: list[str]):
        for it in items:
            self.doc.add_paragraph(it, style="List Bullet")

    def page_break(self):
        self.doc.add_page_break()

    # ------------------------------------------------------------------ tables / figures
    def table(self, df: pd.DataFrame, caption: str, float_fmt: str = "{:.4f}", max_rows: int | None = None, font_pt: float = 8.0, note: str | None = None):
        self._tab += 1
        cap = self.doc.add_paragraph()
        cap.add_run(f"Table {caption}").bold = True
        cap.paragraph_format.keep_with_next = True
        if max_rows is not None and len(df) > max_rows:
            df = df.head(max_rows)
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(lambda v: "" if pd.isna(v) else float_fmt.format(v))
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        for i, c in enumerate(df.columns):
            cell = t.rows[0].cells[i]
            cell.text = str(c)
            for par in cell.paragraphs:
                for r in par.runs:
                    r.font.size = Pt(font_pt)
                    r.font.bold = True
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
                for par in cells[i].paragraphs:
                    for r in par.runs:
                        r.font.size = Pt(font_pt)
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))  # repeat the header on every page
        for row in t.rows:
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        after = self.p(note or "")
        after.paragraph_format.space_before = Pt(6 if note else 0)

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
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.add_run(f"Figure {self._fig}. {caption}").italic = True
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
