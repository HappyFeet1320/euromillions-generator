"""
pdf_export.py — Génération du PDF des grilles avec ReportLab.
Format A4 portrait, compatible impression noir & blanc.
"""
import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak,
)
# pdfmetrics / TTFont réservés si on ajoute des polices personnalisées ultérieurement

Grid = tuple[list[int], list[int]]

# Couleurs
COLOR_HEADER = colors.HexColor("#1a1a2e")
COLOR_NUM_BG = colors.HexColor("#2d6a4f")
COLOR_STAR_BG = colors.HexColor("#d4a017")
COLOR_WHITE = colors.white
COLOR_LIGHT_GRAY = colors.HexColor("#f0f0f0")
COLOR_BORDER = colors.HexColor("#cccccc")


def _circle_table(nums: list[int], stars: list[int]) -> Table:
    """Crée un tableau représentant les numéros et étoiles comme des badges."""
    num_cells = []
    for n in nums:
        num_cells.append(Paragraph(
            f'<font color="white"><b>{n:02d}</b></font>',
            ParagraphStyle("num", fontSize=14, alignment=TA_CENTER, leading=16),
        ))
    for s in stars:
        num_cells.append(Paragraph(
            f'<font color="white"><b>{s:02d}</b></font>',
            ParagraphStyle("star", fontSize=14, alignment=TA_CENTER, leading=16),
        ))

    table = Table([num_cells], colWidths=[2.2 * cm] * 7, rowHeights=[1.0 * cm])

    style = TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROUNDEDCORNERS", [5]),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ])
    # Fond vert pour numéros
    for i in range(5):
        style.add("BACKGROUND", (i, 0), (i, 0), COLOR_NUM_BG)
    # Fond doré pour étoiles
    style.add("BACKGROUND", (5, 0), (5, 0), COLOR_STAR_BG)
    style.add("BACKGROUND", (6, 0), (6, 0), COLOR_STAR_BG)

    table.setStyle(style)
    return table


def build_pdf_bytes(
    grids: list[Grid],
    settings_summary: str,
    one_per_page: bool = False,
) -> bytes:
    """
    Construit le PDF et retourne les bytes.
    settings_summary : texte court décrivant les réglages utilisés.
    one_per_page : True = une grille par page, False = toutes regroupées.
    """
    if not grids:
        raise ValueError("Aucune grille à exporter : la liste est vide.")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "Title",
        fontSize=20,
        alignment=TA_CENTER,
        spaceAfter=0.3 * cm,
        textColor=COLOR_HEADER,
        fontName="Helvetica-Bold",
    )
    subtitle_style = ParagraphStyle(
        "Sub",
        fontSize=9,
        alignment=TA_CENTER,
        spaceAfter=0.2 * cm,
        textColor=colors.gray,
    )
    ticket_title_style = ParagraphStyle(
        "TicketTitle",
        fontSize=11,
        alignment=TA_LEFT,
        spaceBefore=0.4 * cm,
        spaceAfter=0.2 * cm,
        fontName="Helvetica-Bold",
        textColor=COLOR_HEADER,
    )
    label_style = ParagraphStyle(
        "Label",
        fontSize=8,
        alignment=TA_CENTER,
        spaceAfter=0.1 * cm,
        textColor=colors.gray,
    )
    settings_style = ParagraphStyle(
        "Settings",
        fontSize=8,
        alignment=TA_LEFT,
        spaceAfter=0.5 * cm,
        textColor=colors.darkgray,
        borderPad=0.3 * cm,
        backColor=COLOR_LIGHT_GRAY,
    )

    story = []

    # --- En-tête ---
    now = datetime.now().strftime("%d/%m/%Y à %H:%M")
    story.append(Paragraph("Mes grilles Euromillions", title_style))
    story.append(Paragraph(f"Générées le {now}", subtitle_style))
    story.append(Paragraph(f"Réglages : {settings_summary}", settings_style))
    story.append(HRFlowable(width="100%", thickness=1, color=COLOR_BORDER, spaceAfter=0.4 * cm))

    # --- Légende ---
    legend_data = [
        [
            Paragraph('<font color="white"><b>N°</b></font>',
                      ParagraphStyle("lg", fontSize=9, alignment=TA_CENTER)),
            Paragraph("Numéros (1–50)", ParagraphStyle("lg2", fontSize=9)),
            Paragraph(" "),
            Paragraph('<font color="white"><b>★</b></font>',
                      ParagraphStyle("lg", fontSize=9, alignment=TA_CENTER)),
            Paragraph("Étoiles", ParagraphStyle("lg2", fontSize=9)),
        ]
    ]
    legend_table = Table(legend_data, colWidths=[1.2 * cm, 4 * cm, 0.5 * cm, 1.2 * cm, 3 * cm])
    legend_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), COLOR_NUM_BG),
        ("BACKGROUND", (3, 0), (3, 0), COLOR_STAR_BG),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(legend_table)
    story.append(Spacer(1, 0.4 * cm))

    # --- Grilles ---
    for idx, (nums, stars) in enumerate(grids, start=1):
        story.append(Paragraph(f"🎟 Ticket {idx}", ticket_title_style))

        # Étiquettes — basées sur len() réel pour robustesse
        labels_nums = [Paragraph(f"<font size='7' color='gray'>N{i}</font>", label_style) for i in range(1, len(nums) + 1)]
        labels_stars = [Paragraph(f"<font size='7' color='gray'>E{i}</font>", label_style) for i in range(1, len(stars) + 1)]
        label_table = Table([labels_nums + labels_stars], colWidths=[2.2 * cm] * 7)
        story.append(label_table)

        # Numéros
        story.append(_circle_table(nums, stars))
        story.append(Spacer(1, 0.1 * cm))

        # Ligne séparatrice légère entre tickets
        if idx < len(grids):
            story.append(HRFlowable(width="80%", thickness=0.5, color=COLOR_BORDER,
                                    spaceAfter=0.3 * cm, spaceBefore=0.2 * cm))

        if one_per_page and idx < len(grids):
            story.append(PageBreak())

    try:
        doc.build(story)
    except Exception as e:
        raise RuntimeError(f"Erreur lors de la construction du PDF : {e}") from e

    return buf.getvalue()
