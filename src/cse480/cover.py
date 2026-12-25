"""Cover page for the milestone reports (logos, titles, team table, submission details).

The first section of the document holds only the cover and has the double blue page
border; the report body starts in a second section without a border.
"""

from __future__ import annotations

from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Pt, RGBColor, Twips

from .config import ROOT

ASSETS_DIR = ROOT / "report" / "assets"
BLUE = "0B3C6B"
BLACK = "000000"


def _style(par, before: float = 0, after: float = 0, align=WD_ALIGN_PARAGRAPH.CENTER):
    par.alignment = align
    par.paragraph_format.space_before = Pt(before)
    par.paragraph_format.space_after = Pt(after)
    par.paragraph_format.line_spacing = 1.0
    return par


def _write(par, text: str, size: float, bold: bool = False, colour: str = BLACK):
    run = par.add_run(text)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(colour)


def _line(doc, text: str, size: float, before: float = 0, after: float = 0, bold: bool = False, colour: str = BLACK):
    _write(_style(doc.add_paragraph(), before, after), text, size, bold, colour)


def _fill(cell, colour: str) -> None:
    shd = OxmlElement("w:shd")
    for key, value in (("val", "clear"), ("color", "auto"), ("fill", colour)):
        shd.set(qn(f"w:{key}"), value)
    cell._tc.get_or_add_tcPr().append(shd)


def _set_widths(table, widths: list[int]) -> None:
    table.autofit = False
    for column, width in zip(table.columns, widths):
        column.width = Twips(width)
        for cell in column.cells:
            cell.width = Twips(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def _page_border(section) -> None:
    borders = OxmlElement("w:pgBorders")
    borders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        edge = OxmlElement(f"w:{side}")
        for key, value in (("val", "double"), ("sz", "6"), ("space", "24"), ("color", BLUE)):
            edge.set(qn(f"w:{key}"), value)
        borders.append(edge)
    section._sectPr.find(qn("w:pgMar")).addnext(borders)


def add_cover(doc, title: str, subtitle: str, report_name: str, team: dict) -> None:
    """Write the cover at the start of ``doc``; ``team`` is the content of report/team.json."""
    logos = doc.add_table(rows=1, cols=2)
    _set_widths(logos, [4819, 4819])
    left, right = logos.rows[0].cells
    _style(left.paragraphs[0], align=WD_ALIGN_PARAGRAPH.LEFT).add_run().add_picture(str(ASSETS_DIR / "asu_logo.png"), width=Emu(1729375))
    _style(right.paragraphs[0], after=3, align=WD_ALIGN_PARAGRAPH.RIGHT).add_run().add_picture(str(ASSETS_DIR / "mechatronics_logo.png"), width=Emu(1325880))
    _write(_style(right.add_paragraph(), align=WD_ALIGN_PARAGRAPH.RIGHT), "Mechatronics Engineering Department", 11, True, BLUE)

    _line(doc, f"{team['course']}  \u00b7  {team['term']}", 13, before=40, after=6, bold=True, colour=BLUE)
    _line(doc, title, 26, before=14, after=3, bold=True, colour=BLUE)
    _line(doc, subtitle, 15, after=18, colour=BLUE)
    _line(doc, report_name, 17, after=30, bold=True)
    _line(doc, f"Team: {team['team_name']}         Team No.: {team['team_number']}", 14, after=10)

    rows = [("#", "Name", "ID")] + [(str(i), m["name"], m["id"]) for i, m in enumerate(team["members"], 1)]
    table = doc.add_table(rows=len(rows), cols=3)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_widths(table, [700, 5200, 2200])
    for r, row in enumerate(rows):
        for cell, text in zip(table.rows[r].cells, row):
            if r == 0:
                _fill(cell, BLUE)
            _write(_style(cell.paragraphs[0], 3, 3), text, 11, r == 0, "FFFFFF" if r == 0 else BLACK)

    for i, name in enumerate(team["submitted_to"]):
        _line(doc, f"Submitted to: {name}" if i == 0 else name, 12, before=24 if i == 0 else 2)
    _line(doc, team["date"], 12, before=18)

    doc.add_section(WD_SECTION.NEW_PAGE)
    _page_border(doc.sections[0])  # only the cover section; the body has no border
