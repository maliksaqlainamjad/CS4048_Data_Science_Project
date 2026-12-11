"""Small reportlab helpers shared by build_report.py and build_slides.py."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
RESULTS = ROOT / "reports" / "results"

ACCENT = colors.HexColor("#3B4C8C")
LIGHT = colors.HexColor("#EEF1F8")

_base = getSampleStyleSheet()
STYLES = {
    "title": ParagraphStyle("title", parent=_base["Title"], fontSize=24, leading=30, textColor=ACCENT),
    "subtitle": ParagraphStyle("subtitle", parent=_base["Normal"], fontSize=13, leading=18, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=_base["Heading1"], fontSize=17, leading=22, textColor=ACCENT, spaceBefore=6),
    "h2": ParagraphStyle("h2", parent=_base["Heading2"], fontSize=13, leading=17, textColor=ACCENT, spaceBefore=8),
    "body": ParagraphStyle("body", parent=_base["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", parent=_base["BodyText"], fontSize=9.6, leading=13, leftIndent=12,
                             bulletIndent=2, spaceAfter=1),
    "caption": ParagraphStyle("caption", parent=_base["Italic"], fontSize=8.2, leading=10.5,
                              textColor=colors.HexColor("#444444"), spaceAfter=8),
    "cell": ParagraphStyle("cell", parent=_base["BodyText"], fontSize=7.6, leading=9.2),
    "cell_bold": ParagraphStyle("cell_bold", parent=_base["BodyText"], fontSize=7.6, leading=9.2,
                                fontName="Helvetica-Bold"),
}


def load_json(name):
    with open(RESULTS / name, encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(name, **kwargs):
    return pd.read_csv(RESULTS / name, **kwargs)


def para(text, style="body"):
    return Paragraph(text, STYLES[style])


def bullets(items, style="bullet"):
    return [Paragraph(item, STYLES[style], bulletText="•") for item in items]


def figure(name, width_cm, caption=None):
    """Image scaled to a width, keeping its aspect ratio."""
    path = FIGURES / f"{name}.png"
    image = Image(str(path))
    ratio = image.imageHeight / image.imageWidth
    image.drawWidth = width_cm * cm
    image.drawHeight = width_cm * cm * ratio
    parts = [image]
    if caption:
        parts.append(para(caption, "caption"))
    return parts


def table(rows, col_widths_cm=None, header=True, font_size=7.6):
    """rows: list of lists (strings/numbers). Strings are wrapped as paragraphs."""
    cell = ParagraphStyle("c", parent=STYLES["cell"], fontSize=font_size, leading=font_size * 1.22)
    bold = ParagraphStyle("cb", parent=STYLES["cell_bold"], fontSize=font_size, leading=font_size * 1.22)
    data = [[Paragraph(str(v), bold if (header and r == 0) else cell) for v in row] for r, row in enumerate(rows)]
    widths = [w * cm for w in col_widths_cm] if col_widths_cm else None
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B0B6C8")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), LIGHT)]
    t.setStyle(TableStyle(style))
    return t


def fmt(value, digits=4):
    return f"{value:.{digits}f}"
