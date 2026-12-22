"""Exports for the OBE Attainment Checker: SAR tables (Excel) and the PDF report.

Both take a :class:`copo_mapper.semester_checker.CheckerResult` and return the
file as bytes. ``openpyxl`` and ``reportlab`` are imported inside the functions
so the rest of the package stays dependency-free.
"""

from __future__ import annotations

from io import BytesIO

from .semester_checker import CheckerResult, Rules

BLUE = "1D4ED8"
ORANGE = "C2410C"
GREEN_BG = "DCFCE7"
RED_BG = "FEE2E2"
HEAD_BG = "EEF2F9"


def _f2(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def _f1(value: float) -> str:
    """At least one decimal: 2 -> 2.0, 2.25 -> 2.25."""
    return f"{value:.1f}" if round(value, 1) == round(value, 6) else f"{value:g}"


def _status(attained: bool) -> str:
    return "Attained" if attained else "Not attained"


def _context(rules: Rules) -> str:
    return f"{rules.programme} · AY {rules.academic_year} · Semester {rules.semester}"


def _rule_rows(rules: Rules) -> list[tuple[str, str]]:
    return [
        ("Programme", rules.programme),
        ("Academic year", rules.academic_year),
        ("Semester", rules.semester),
        ("Target attainment level (0-3 scale)", _f1(rules.target)),
        ("Pass mark for a CO", f"{rules.pass_mark:g}%"),
        ("Theory: internal / external", f"{rules.theory_internal:g}% / {rules.theory_external:g}%"),
        (
            "Practical: internal / external",
            f"{rules.practical_internal:g}% / {rules.practical_external:g}%",
        ),
        ("Direct / indirect", f"{rules.direct:g}% / {rules.indirect:g}%"),
        *[(name, rule) for name, rule, _ in rules.levels()],
    ]


# -------------------------------------------------------------------- Excel


def build_sar_workbook(result: CheckerResult) -> bytes:
    """Course and PO attainment tables for NBA SAR Criterion 3, as .xlsx."""

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    rules = result.rules
    po_ids = [p.po_id for p in result.pos]
    wb = Workbook()

    head_font = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor=BLUE)
    bold = Font(bold=True)
    thin = Side(style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    good = PatternFill("solid", fgColor=GREEN_BG)
    bad = PatternFill("solid", fgColor=RED_BG)
    total_fill = PatternFill("solid", fgColor=HEAD_BG)

    def sheet(title: str, heading: str, header: list[str], widths: list[float]):
        ws = wb.create_sheet(title)
        ws.append([heading])
        ws["A1"].font = Font(bold=True, size=13)
        ws.append([_context(rules)])
        ws.append([])
        ws.append(header)
        for cell in ws[4]:
            cell.font = head_font
            cell.fill = head_fill
            cell.border = border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "B5"
        return ws

    def style_row(ws, number_format: str | None = "0.00", fill=None, font=None):
        for cell in ws[ws.max_row]:
            cell.border = border
            if fill is not None:
                cell.fill = fill
            if font is not None:
                cell.font = font
            if isinstance(cell.value, float) and number_format:
                cell.number_format = number_format
                cell.alignment = Alignment(horizontal="center")
            elif cell.column > 1:
                cell.alignment = Alignment(horizontal="center", wrap_text=True, vertical="top")
            else:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    # 1. Course articulation matrix (course x PO strength)
    ws = sheet(
        "Course-PO matrix",
        "Course articulation matrix (average CO-PO strength per course)",
        ["Subject code", *po_ids],
        [16] + [8] * len(po_ids),
    )
    for c in result.courses:
        strengths = result.course_strengths.get(c.course.code, {})
        ws.append([c.course.code, *[round(strengths[po], 2) if po in strengths else None for po in po_ids]])
        style_row(ws)

    # 2. Course attainment
    ws = sheet(
        "Course attainment",
        "Course-wise attainment",
        [
            "Subject code",
            "Type",
            "Students",
            "Internal",
            "External",
            "Indirect",
            "Direct",
            "Course attainment",
            "Target",
            "Gap",
            "Status",
        ],
        [16, 12, 10, 10, 10, 10, 10, 12, 9, 9, 14],
    )
    for c in result.courses:
        ws.append(
            [
                c.course.code,
                c.course.course_type,
                c.course.students,
                float(c.course.internal),
                float(c.course.external),
                float(c.course.indirect),
                round(c.direct, 2),
                round(c.attainment, 2),
                float(c.target),
                float(c.gap) if not c.attained else None,
                _status(c.attained),
            ]
        )
        style_row(ws)
        ws.cell(row=ws.max_row, column=11).fill = good if c.attained else bad

    # 3. PO attainment (course attainment carried to each mapped PO)
    ws = sheet(
        "PO attainment",
        "PO attainment = sum(strength x course attainment) / sum(strength)",
        ["Subject code", "Course attainment", *po_ids],
        [18, 12] + [8] * len(po_ids),
    )
    for c in result.courses:
        strengths = result.course_strengths.get(c.course.code, {})
        ws.append(
            [
                c.course.code,
                round(c.attainment, 2),
                *[round(strengths[po], 2) if po in strengths else None for po in po_ids],
            ]
        )
        style_row(ws)
    ws.append(["PO attainment", None, *[round(p.value, 2) if p.value is not None else "–" for p in result.pos]])
    style_row(ws, fill=total_fill, font=bold)
    ws.append(["Target", None, *[float(p.target) for p in result.pos]])
    style_row(ws)
    ws.append(
        ["Status", None, *["Not mapped" if p.value is None else _status(p.attained) for p in result.pos]]
    )
    style_row(ws)
    for i, p in enumerate(result.pos, start=3):
        if p.value is not None:
            ws.cell(row=ws.max_row, column=i).fill = good if p.attained else bad
    ws.row_dimensions[ws.max_row].height = 30

    # 4. Gaps
    ws = sheet(
        "Gaps",
        f"Gaps to close (target {_f1(rules.target)})",
        ["Item", "Attainment", "Gap", "Why it fell short", "Suggested action"],
        [18, 12, 9, 52, 62],
    )
    for g in result.gaps:
        ws.append(
            [
                g.item,
                round(g.attainment, 2) if g.attainment is not None else "–",
                float(g.gap) if g.gap is not None else "–",
                g.why,
                g.action,
            ]
        )
        style_row(ws)
        for col in (4, 5):
            ws.cell(row=ws.max_row, column=col).alignment = Alignment(wrap_text=True, vertical="top")
    if not result.gaps:
        ws.append(["No gaps: every course and PO is at or above the target."])

    # 5. Rules
    ws = sheet("Rules", "Programme and attainment rules", ["Rule", "Value"], [38, 58])
    for name, value in _rule_rows(rules):
        ws.append([name, value])
        style_row(ws)
        ws.cell(row=ws.max_row, column=2).alignment = Alignment(horizontal="left", wrap_text=True)

    del wb["Sheet"]
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------- PDF


def _bar_chart(items: list[tuple[str, float | None, bool]], target: float, width: float, height: float):
    """Bar chart drawing: (label, value or None, attained) per bar, 0-3 axis."""

    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib import colors
    from reportlab.pdfbase.pdfmetrics import stringWidth

    d = Drawing(width, height)
    left, bottom, top = 26, 24, 18
    plot_w, plot_h = width - left - 6, height - bottom - top
    ink = colors.HexColor("#334155")
    grid = colors.HexColor("#E2E8F0")

    for tick in (0, 1, 2, 3):
        y = bottom + plot_h * tick / 3
        d.add(Line(left, y, left + plot_w, y, strokeColor=grid, strokeWidth=0.5))
        d.add(String(left - 5, y - 3, str(tick), fontSize=7, fillColor=ink, textAnchor="end", fontName="Helvetica"))

    slot = plot_w / max(len(items), 1)
    bar_w = min(slot * 0.58, 30)
    labels = []
    for i, (label, value, attained) in enumerate(items):
        cx = left + slot * (i + 0.5)
        d.add(String(cx, bottom - 11, label, fontSize=7, fillColor=ink, textAnchor="middle", fontName="Helvetica"))
        if value is None:
            labels.append((cx, bottom + 4, "not mapped"))
            continue
        h = plot_h * min(max(value, 0), 3) / 3
        d.add(
            Rect(
                cx - bar_w / 2,
                bottom,
                bar_w,
                h,
                fillColor=colors.HexColor("#" + (BLUE if attained else ORANGE)),
                strokeColor=None,
            )
        )
        labels.append((cx, bottom + h + 3, f"{value:.2f}" if attained else f"{value:.2f} below"))

    y = bottom + plot_h * target / 3
    d.add(Line(left, y, left + plot_w, y, strokeColor=colors.HexColor("#0F172A"), strokeWidth=0.9, strokeDashArray=[4, 3]))
    for cx, ty, text in labels:  # white backing keeps a label readable on the target line
        half = stringWidth(text, "Helvetica", 7) / 2 + 1.5
        d.add(Rect(cx - half, ty - 1.5, 2 * half, 8, fillColor=colors.white, strokeColor=None))
        d.add(String(cx, ty, text, fontSize=7, fillColor=ink, textAnchor="middle", fontName="Helvetica"))
    d.add(String(left + 2, height - 9, f"Dashed line: target {_f1(target)}", fontSize=7, fillColor=ink, fontName="Helvetica"))
    return d


def build_pdf_report(result: CheckerResult) -> bytes:
    """Course-wise and PO-wise results with the gap list, as a PDF."""

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    rules = result.rules
    styles = getSampleStyleSheet()
    ink = colors.HexColor("#0F172A")
    muted = colors.HexColor("#475569")
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=18, leading=22, alignment=0, textColor=ink, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=12, leading=15, textColor=ink, spaceBefore=12, spaceAfter=5)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9, leading=12, textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=muted)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="OBE attainment report",
        author="OBE Attainment Checker",
    )
    width = A4[0] - 32 * mm

    def table(rows, col_widths, status_col: int | None = None, statuses: list[bool | None] | None = None):
        t = Table(rows, colWidths=col_widths, repeatRows=1)
        style = [
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#" + HEAD_BG)),
            ("TEXTCOLOR", (0, 0), (-1, -1), ink),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]
        if status_col is not None and statuses:
            for i, ok in enumerate(statuses, start=1):
                if ok is None:
                    continue
                style.append(
                    (
                        "BACKGROUND",
                        (status_col, i),
                        (status_col, i),
                        colors.HexColor("#" + (GREEN_BG if ok else RED_BG)),
                    )
                )
        t.setStyle(TableStyle(style))
        return t

    story = [
        Paragraph("OBE attainment report", h1),
        Paragraph(_context(rules), small),
        Spacer(1, 6),
    ]

    avg = result.programme_average
    lowest = result.lowest_po
    story.append(
        Paragraph(
            f"<b>{result.courses_attained} of {len(result.courses)}</b> courses and "
            f"<b>{result.pos_attained} of {len(result.mapped_pos)}</b> programme outcomes are at or "
            f"above the target of {_f1(rules.target)}. Programme average: <b>{_f2(avg)}</b>."
            + (f" Lowest PO: <b>{lowest.po_id}</b> at {_f2(lowest.value)}." if lowest else ""),
            body,
        )
    )

    story.append(Paragraph("Rules used", h2))
    rule_rows = [["Rule", "Value"]] + [[a, b] for a, b in _rule_rows(rules)]
    story.append(table(rule_rows, [width * 0.42, width * 0.58]))
    story.append(
        Paragraph(
            "Direct = Internal × weight + External × weight. Course attainment = Direct × direct "
            "weight + Indirect × indirect weight. PO attainment = sum(strength × course attainment) "
            "÷ sum(strength), where strength is the course's average CO-PO correlation for that PO. "
            "Values are compared with the target after rounding to two decimals.",
            small,
        )
    )

    story.append(Paragraph("Course-wise attainment", h2))
    story.append(
        _bar_chart([(c.course.code, c.attainment, c.attained) for c in result.courses], rules.target, width, 150)
    )
    rows = [["Subject code", "Type", "Students", "Internal", "External", "Indirect", "Direct", "Course att.", "Target", "Status"]]
    for c in result.courses:
        rows.append(
            [
                c.course.code,
                c.course.course_type,
                str(c.course.students),
                _f1(c.course.internal),
                _f1(c.course.external),
                _f1(c.course.indirect),
                _f2(c.direct),
                _f2(c.attainment),
                _f1(c.target),
                _status(c.attained),
            ]
        )
    story.append(Spacer(1, 4))
    story.append(
        table(rows, [width * w for w in (0.13, 0.11, 0.09, 0.09, 0.09, 0.09, 0.09, 0.11, 0.08, 0.12)], 9, [c.attained for c in result.courses])
    )

    story.append(Paragraph("PO-wise attainment", h2))
    story.append(_bar_chart([(p.po_id, p.value, p.attained) for p in result.pos], rules.target, width, 150))
    rows = [["PO", "Attainment", "Target", "Gap", "Status", "Courses mapped"]]
    for p in result.pos:
        rows.append(
            [
                p.po_id,
                _f2(p.value),
                _f1(p.target),
                f"{p.gap:.2f}" if p.value is not None and not p.attained else "–",
                "Not mapped" if p.value is None else _status(p.attained),
                Paragraph(", ".join(code for code, _, _ in p.contributions) or "–", cell),
            ]
        )
    story.append(Spacer(1, 4))
    story.append(
        table(rows, [width * w for w in (0.09, 0.12, 0.09, 0.08, 0.14, 0.48)], 4, [None if p.value is None else p.attained for p in result.pos])
    )

    story.append(Paragraph("Gaps to close", h2))
    if result.gaps:
        rows = [["Item", "Attainment", "Gap", "Why it fell short", "Suggested action"]]
        for g in result.gaps:
            rows.append(
                [
                    Paragraph(g.item, cell),
                    _f2(g.attainment),
                    f"{g.gap:.2f}" if g.gap is not None else "–",
                    Paragraph(g.why, cell),
                    Paragraph(g.action, cell),
                ]
            )
        story.append(table(rows, [width * w for w in (0.15, 0.11, 0.07, 0.30, 0.37)]))
    else:
        story.append(Paragraph("No gaps: every course and PO is at or above the target.", body))

    doc.build(story)
    return buf.getvalue()
