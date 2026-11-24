"""Mise en page commune des PDF d'étapes (reportlab, polices Windows Segoe UI / Consolas).

Usage : uv run --no-project --with reportlab python docsEtape/_sources/etapeN.py
"""

from __future__ import annotations

import math
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# --- Polices -----------------------------------------------------------------
_FONTS = Path("C:/Windows/Fonts")
for name, file in {
    "Segoe": "segoeui.ttf",
    "Segoe-Bold": "segoeuib.ttf",
    "Segoe-Italic": "segoeuii.ttf",
    "Segoe-Semi": "seguisb.ttf",
    "Mono": "consola.ttf",
    "Mono-Bold": "consolab.ttf",
}.items():
    pdfmetrics.registerFont(TTFont(name, str(_FONTS / file)))
registerFontFamily(
    "Segoe", normal="Segoe", bold="Segoe-Bold", italic="Segoe-Italic", boldItalic="Segoe-Bold"
)
registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")

# --- Couleurs ----------------------------------------------------------------
NAVY = HexColor("#1E293B")
TEXT = HexColor("#1F2937")
GREY = HexColor("#64748B")
GREY_LIGHT = HexColor("#F1F5F9")
BORDER = HexColor("#CBD5E1")
TEAL = HexColor("#0F766E")
TEAL_LIGHT = HexColor("#CCFBF1")
BLUE = HexColor("#1D4ED8")
BLUE_LIGHT = HexColor("#DBEAFE")
VIOLET = HexColor("#6D28D9")
VIOLET_LIGHT = HexColor("#EDE9FE")
AMBER = HexColor("#B45309")
AMBER_LIGHT = HexColor("#FEF3C7")
RED = HexColor("#B91C1C")
RED_LIGHT = HexColor("#FEE2E2")
GREEN = HexColor("#15803D")
GREEN_LIGHT = HexColor("#DCFCE7")

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm
CONTENT_W = PAGE_W - 2 * MARGIN

# --- Styles de paragraphe ----------------------------------------------------
BODY = ParagraphStyle(
    "body", fontName="Segoe", fontSize=10.3, leading=15, textColor=TEXT, spaceAfter=6
)
H1 = ParagraphStyle(
    "h1", fontName="Segoe-Bold", fontSize=16, leading=20, textColor=NAVY,
    spaceBefore=16, spaceAfter=8,
)
H2 = ParagraphStyle(
    "h2", fontName="Segoe-Semi", fontSize=12.3, leading=16, textColor=TEAL,
    spaceBefore=10, spaceAfter=4,
)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=14, bulletIndent=3, spaceAfter=3)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=8.4, leading=11, textColor=TEXT)
CAPTION = ParagraphStyle(
    "caption", fontName="Segoe-Italic", fontSize=8.8, leading=11, textColor=GREY,
    alignment=TA_CENTER, spaceBefore=4, spaceAfter=10,
)
CELL = ParagraphStyle("cell", fontName="Segoe", fontSize=9.2, leading=12.2, textColor=TEXT)
CELL_HEAD = ParagraphStyle("cellhead", parent=CELL, fontName="Segoe-Bold", textColor=white)


# --- Briques de contenu ------------------------------------------------------
def h1(text: str) -> Paragraph:
    return Paragraph(text, H1)


def h2(text: str) -> Paragraph:
    return Paragraph(text, H2)


def p(text: str) -> Paragraph:
    return Paragraph(text, BODY)


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(item, BULLET, bulletText="•") for item in items]


def code(text: str) -> Table:
    """Bloc de code sur fond gris."""
    t = Table([[Preformatted(text.strip("\n"), CODE)]], colWidths=[CONTENT_W])
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), GREY_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )
    return KeepTogether([t, Spacer(1, 8)])


_CALLOUTS = {
    "info": (BLUE, BLUE_LIGHT),
    "why": (TEAL, TEAL_LIGHT),
    "warn": (AMBER, AMBER_LIGHT),
    "bug": (RED, RED_LIGHT),
    "ok": (GREEN, GREEN_LIGHT),
}


def callout(title: str, body: str | list[str], kind: str = "info") -> KeepTogether:
    """Encadré coloré (info, why, warn, bug, ok)."""
    accent, bg = _CALLOUTS[kind]
    title_style = ParagraphStyle("ct", parent=BODY, fontName="Segoe-Bold", textColor=accent,
                                 spaceAfter=2)
    rows = [[Paragraph(title, title_style)]]
    items = body if isinstance(body, list) else [body]
    for item in items:
        rows.append([Paragraph(item, ParagraphStyle("cb", parent=BODY, spaceAfter=2))])
    t = Table(rows, colWidths=[CONTENT_W])
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
            ("LEFTPADDING", (0, 0), (-1, -1), 11),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
        ])
    )
    return KeepTogether([t, Spacer(1, 10)])


def table(rows: list[list[str]], widths: list[float], mono_cols: tuple[int, ...] = ()) -> Table:
    """Tableau avec en-tête foncé et lignes alternées. `widths` en fractions de la largeur."""
    mono = ParagraphStyle("cellmono", parent=CELL, fontName="Mono", fontSize=8.6)
    data = [[Paragraph(c, CELL_HEAD) for c in rows[0]]]
    for row in rows[1:]:
        data.append([Paragraph(c, mono if i in mono_cols else CELL) for i, c in enumerate(row)])
    t = Table(data, colWidths=[w * CONTENT_W for w in widths], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, r), (-1, r), GREY_LIGHT))
    t.setStyle(TableStyle(style))
    return t


def kpis(items: list[tuple[str, str]]) -> Table:
    """Rangée d'indicateurs (valeur, libellé)."""
    big = ParagraphStyle("kv", fontName="Segoe-Bold", fontSize=17, leading=21, textColor=TEAL,
                         alignment=TA_CENTER)
    small = ParagraphStyle("kl", fontName="Segoe", fontSize=8.6, leading=11, textColor=GREY,
                           alignment=TA_CENTER)
    cells = [[Paragraph(v, big), Spacer(1, 2), Paragraph(lbl, small)] for v, lbl in items]
    w = CONTENT_W / len(items)
    t = Table([cells], colWidths=[w] * len(items))
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), GREY_LIGHT),
            ("LINEAFTER", (0, 0), (-2, -1), 1.5, white),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ])
    )
    return t


def figure(drawing: Drawing, caption: str) -> KeepTogether:
    return KeepTogether([Spacer(1, 4), drawing, Paragraph(caption, CAPTION)])


def cover(step: str, title: str, subtitle: str, meta: str) -> Table:
    """Bandeau de titre de la première page."""
    s_step = ParagraphStyle("cs", fontName="Segoe-Semi", fontSize=10, leading=13,
                            textColor=HexColor("#5EEAD4"))
    s_title = ParagraphStyle("ct", fontName="Segoe-Bold", fontSize=24, leading=29,
                             textColor=white, spaceBefore=4)
    s_sub = ParagraphStyle("csub", fontName="Segoe", fontSize=11.5, leading=15,
                           textColor=HexColor("#E2E8F0"), spaceBefore=6)
    s_meta = ParagraphStyle("cm", fontName="Segoe", fontSize=8.8, leading=11,
                            textColor=HexColor("#94A3B8"), spaceBefore=12)
    t = Table(
        [[[Paragraph(step, s_step), Paragraph(title, s_title), Paragraph(subtitle, s_sub),
           Paragraph(meta, s_meta)]]],
        colWidths=[CONTENT_W],
    )
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("LEFTPADDING", (0, 0), (-1, -1), 20),
            ("RIGHTPADDING", (0, 0), (-1, -1), 20),
            ("TOPPADDING", (0, 0), (-1, -1), 20),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 20),
        ])
    )
    return t


# --- Primitives de schéma ----------------------------------------------------
def box(
    d: Drawing, x: float, y: float, w: float, h: float, text: str,
    fill: Color = GREY_LIGHT, stroke: Color = BORDER, size: float = 8.6,
    color: Color = NAVY, dashed: bool = False, radius: float = 5,
    sub_color: Color = TEXT,
) -> None:
    """Boîte arrondie ; 1re ligne en gras, police réduite automatiquement si trop large."""
    d.add(Rect(x, y, w, h, rx=radius, ry=radius, fillColor=fill, strokeColor=stroke,
               strokeWidth=1, strokeDashArray=[3, 2] if dashed else None))
    lines = text.split("\n")
    fonts = ["Segoe-Bold"] + ["Segoe"] * (len(lines) - 1)
    fs = size
    while fs > 5.5 and any(stringWidth(t, f, fs) > w - 8 for t, f in zip(lines, fonts)):
        fs -= 0.2
    lh = fs * 1.32
    y0 = y + h / 2 + (len(lines) - 1) * lh / 2 - fs * 0.33
    for i, (t, f) in enumerate(zip(lines, fonts)):
        d.add(String(x + w / 2, y0 - i * lh, t, fontName=f, fontSize=fs,
                     fillColor=color if i == 0 else sub_color, textAnchor="middle"))


def arrow(
    d: Drawing, x1: float, y1: float, x2: float, y2: float, color: Color = GREY,
    label: str | None = None, dashed: bool = False, label_pos: str = "above", size: float = 7.6,
) -> None:
    """Flèche de (x1, y1) vers (x2, y2), avec libellé optionnel."""
    d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.2,
               strokeDashArray=[3, 2] if dashed else None))
    ang = math.atan2(y2 - y1, x2 - x1)
    ln, wd = 7, 3.4
    bx, by = x2 - ln * math.cos(ang), y2 - ln * math.sin(ang)
    px, py = -math.sin(ang) * wd, math.cos(ang) * wd
    d.add(Polygon([x2, y2, bx + px, by + py, bx - px, by - py],
                  fillColor=color, strokeColor=color))
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if label_pos == "above":
            d.add(String(mx, my + 4, label, fontName="Segoe-Italic", fontSize=size,
                         fillColor=GREY, textAnchor="middle"))
        elif label_pos == "below":
            d.add(String(mx, my - size - 3, label, fontName="Segoe-Italic", fontSize=size,
                         fillColor=GREY, textAnchor="middle"))
        else:  # right
            d.add(String(mx + 5, my - size / 3, label, fontName="Segoe-Italic", fontSize=size,
                         fillColor=GREY, textAnchor="start"))


def label(d: Drawing, x: float, y: float, text: str, size: float = 8, color: Color = GREY,
          font: str = "Segoe", anchor: str = "middle") -> None:
    d.add(String(x, y, text, fontName=font, fontSize=size, fillColor=color, textAnchor=anchor))


def dot(d: Drawing, x: float, y: float, r: float = 4.5, color: Color = TEAL) -> None:
    d.add(Circle(x, y, r, fillColor=color, strokeColor=white, strokeWidth=1.5))


PHASES = [
    "A. Fondations\nÉtapes 1 – 2\nGit · uv · DVC\npipeline de données",
    "B. Modélisation\nÉtapes 3 – 5\nbaseline · CamemBERT\nOptuna · registre",
    "C. Service\nÉtapes 6 – 7\nAPI FastAPI\ndocker-compose",
    "D. Monitoring\nÉtapes 8 – 9\nPrometheus · Grafana\nEvidently · drift",
    "E. CI & doc\nÉtapes 10 – 11\nGitHub Actions\nREADME final",
]


def roadmap(active: int, tag: str) -> Drawing:
    """Feuille de route des 5 phases ; `active` = index de la phase en cours, `tag` = repère."""
    d = Drawing(CONTENT_W, 118)
    gap = 14
    bw = (CONTENT_W - 4 * gap) / 5
    for i, txt in enumerate(PHASES):
        x = i * (bw + gap)
        on = i == active
        box(d, x, 34, bw, 76, txt, fill=TEAL_LIGHT if on else GREY_LIGHT,
            stroke=TEAL if on else BORDER, color=TEAL if on else NAVY, size=8.4)
        if i < 4:
            arrow(d, x + bw + 2, 72, x + bw + gap - 2, 72)
    cx = active * (bw + gap) + bw / 2
    d.add(Line(cx, 33, cx, 22, strokeColor=TEAL, strokeWidth=1.2))
    tw = bw * 1.7
    tx = min(max(cx - tw / 2, 0), CONTENT_W - tw)
    box(d, tx, 2, tw, 20, tag, fill=TEAL, stroke=TEAL, color=GREY_LIGHT, size=8)
    return d


# --- Construction du document ------------------------------------------------
def build(path: Path, story: list, header_right: str, title: str) -> None:
    """Génère le PDF avec en-tête (sauf page 1) et pied de page numéroté."""

    def decorate(canvas, doc) -> None:  # noqa: ANN001
        canvas.saveState()
        canvas.setFont("Segoe", 8)
        canvas.setFillColor(GREY)
        if doc.page > 1:
            canvas.drawString(MARGIN, PAGE_H - 1.3 * cm, "Projet MLOps · Sentiment des avis français")
            canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.3 * cm, header_right)
            canvas.setStrokeColor(BORDER)
            canvas.setLineWidth(0.5)
            canvas.line(MARGIN, PAGE_H - 1.45 * cm, PAGE_W - MARGIN, PAGE_H - 1.45 * cm)
        canvas.drawRightString(PAGE_W - MARGIN, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    # Un titre ne reste jamais seul en bas de page : saut si l'espace restant est trop court.
    flow: list = []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            flow.append(CondPageBreak((3.2 if f.style.name == "h1" else 2.4) * cm))
        flow.append(f)

    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=2 * cm, bottomMargin=1.8 * cm, title=title,
        author="Projet MLOps - Sentiment FR", subject=header_right,
    )
    doc.build(flow, onFirstPage=decorate, onLaterPages=decorate)
