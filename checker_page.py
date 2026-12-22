"""OBE Attainment Checker: the landing page of the Streamlit app.

Three screens: set the rules and load the semester sheet, see the results as
graphs, then the gap list with the SAR (Excel) and PDF exports. All the maths
lives in ``copo_mapper.semester_checker``; this file only draws.
"""

from __future__ import annotations

from html import escape

import altair as alt
import streamlit as st

from copo_mapper import semester_checker as sc
from copo_mapper.checker_report import build_pdf_report, build_sar_workbook

BLUE = "#1d4ed8"
ORANGE = "#c2410c"
INK = "#0f172a"
MUTED = "#64748b"

STEPS = ["Set rules", "Results", "Gaps and report"]

_CSS = """
<style>
.stApp { background: #f4f6fb; }
.block-container { max-width: 1180px; padding-top: 4.6rem; }
[class*="st-key-chkcard"] { background: #ffffff; border-radius: 14px; border-color: #e3e8f1; }
.chk-top { display:flex; justify-content:space-between; align-items:baseline; gap:12px;
  padding-bottom:14px; margin-bottom:6px; border-bottom:1px solid #e3e8f1; flex-wrap:wrap; }
.chk-top b { font-size:1.05rem; color:#0f172a; }
.chk-top span { color:#64748b; font-size:.85rem; }
.chk-h1 { font-size:1.75rem; font-weight:700; color:#0f172a; margin:18px 0 2px; }
.chk-sub { color:#64748b; margin-bottom:14px; }
.chk-h3 { font-weight:650; font-size:1.02rem; color:#0f172a; margin-bottom:4px; }
.chk-note { color:#64748b; font-size:.82rem; margin:2px 0 8px; }
.chk-table { width:100%; border-collapse:collapse; font-size:.88rem; margin:0; }
.chk-table th, .chk-table td { border-left:none !important; border-right:none !important; border-bottom:none !important; }
.chk-table th { border-top:none !important; }
.chk-table th.gap { color:#475569; }
.chk-table .strong { white-space:nowrap; }
.chk-wrap { border:1px solid #e3e8f1; border-radius:10px; overflow-x:auto; }
.chk-table th { background:#f4f6fb; color:#475569; font-weight:600; font-size:.78rem;
  text-align:left; padding:9px 12px; white-space:nowrap; }
.chk-table td { padding:10px 12px; border-top:1px solid #e9edf4; color:#1e293b; vertical-align:top; }
.chk-table .num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.chk-table .strong { font-weight:650; }
.chk-table .gap { color:#b91c1c; font-weight:650; }
.chk-pill { display:inline-block; padding:2px 9px; border-radius:999px; font-size:.76rem;
  font-weight:650; white-space:nowrap; }
.chk-pass { background:#dcfce7; color:#166534; }
.chk-review { background:#fef3c7; color:#92400e; }
.chk-fail { background:#fee2e2; color:#b91c1c; }
.chk-tiles { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:14px; margin-bottom:14px; }
.chk-tile { background:#fff; border:1px solid #e3e8f1; border-radius:14px; padding:16px 18px; }
.chk-tile small { color:#64748b; font-size:.8rem; display:block; }
.chk-tile div { font-size:1.7rem; font-weight:700; color:#0f172a; margin:6px 0 4px;
  font-variant-numeric:tabular-nums; }
.chk-chips span { display:inline-block; border:1px solid #e3e8f1; background:#f8fafc;
  border-radius:8px; padding:3px 9px; margin:0 6px 6px 0; font-size:.8rem; color:#1e293b; }
@media (max-width: 800px) { .chk-tiles { grid-template-columns:repeat(2, minmax(0,1fr)); } }
</style>
"""


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _pill(status: str) -> str:
    cls = {sc.PASS: "chk-pass", sc.REVIEW: "chk-review", sc.FAIL: "chk-fail"}.get(status, "chk-pass")
    return f'<span class="chk-pill {cls}">{escape(status)}</span>'


def _status_pill(attained: bool) -> str:
    cls, text = ("chk-pass", "Attained") if attained else ("chk-fail", "Not attained")
    return f'<span class="chk-pill {cls}">{text}</span>'


def _table(header: list[tuple[str, str]], rows: list[list[str]]) -> str:
    """header: (label, css class). Cells are already-escaped HTML."""
    head = "".join(f'<th class="{cls}">{escape(label)}</th>' for label, cls in header)
    body = "".join(
        "<tr>" + "".join(f'<td class="{header[i][1]}">{cell}</td>' for i, cell in enumerate(row)) + "</tr>"
        for row in rows
    )
    return f'<div class="chk-wrap"><table class="chk-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _f2(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def _f1(value: float) -> str:
    """At least one decimal: 2 -> 2.0, 2.25 -> 2.25."""
    return f"{value:.1f}" if round(value, 1) == round(value, 6) else f"{value:g}"


# -------------------------------------------------------------------- state


def _rules() -> sc.Rules:
    if "chk_rules" not in st.session_state:
        st.session_state["chk_rules"] = sc.Rules()
    return st.session_state["chk_rules"]


def _data() -> sc.SemesterData | None:
    return st.session_state.get("chk_data")


def _go(step: int) -> None:
    st.session_state["chk_step"] = step


def _header(rules: sc.Rules, data: sc.SemesterData | None) -> None:
    context = f"{rules.programme} · AY {rules.academic_year} · Semester {rules.semester}"
    if data is not None and data.source:
        context += f" · {data.source}"
    _md(f'<div class="chk-top"><b>OBE Attainment Checker</b><span>{escape(context)}</span></div>')


def _stepper(step: int, ready: bool) -> None:
    cols = st.columns(len(STEPS))
    for i, (col, label) in enumerate(zip(cols, STEPS), start=1):
        col.button(
            f"{i}  {label}",
            key=f"chk_step_btn_{i}",
            type="primary" if i == step else "secondary",
            disabled=i > 1 and not ready,
            use_container_width=True,
            on_click=_go,
            args=(i,),
        )


# ------------------------------------------------------------------- step 1


def _pct(label: str, value: float, key: str, help: str | None = None) -> float:
    return float(
        st.number_input(label, min_value=0, max_value=100, value=int(round(value)), step=5, key=key, help=help)
    )


def _step_rules(rules: sc.Rules) -> None:
    _md('<div class="chk-h1">Programme and attainment rules</div>'
        '<div class="chk-sub">Set once per programme. Every later step uses these weights and targets, '
        "so no one re-types a formula.</div>")

    left, right = st.columns([1.2, 1])
    with left.container(border=True, key="chkcard_programme"):
        _md('<div class="chk-h3">Programme</div>')
        a, b, c = st.columns(3)
        rules.programme = a.text_input("Programme", rules.programme, key="chk_programme")
        rules.academic_year = b.text_input("Academic year", rules.academic_year, key="chk_year")
        rules.semester = c.text_input("Semester", rules.semester, key="chk_semester")
        _md('<div class="chk-h3" style="margin-top:8px">Target</div>')
        a, b = st.columns(2)
        rules.target = float(
            a.number_input(
                "Target attainment level", min_value=0.1, max_value=3.0, value=float(rules.target),
                step=0.1, format="%.1f", key="chk_target",
            )
        )
        a.caption("On the 0–3 scale. A course or PO at or above this is “attained”.")
        with b:
            rules.pass_mark = _pct("Pass mark for a CO (%)", rules.pass_mark, "chk_pass")
        b.caption("A student counts toward a CO at or above this mark.")

    with right.container(border=True, key="chkcard_weights"):
        _md('<div class="chk-h3">Weights</div>'
            '<div class="chk-note">Defaults shown. Change them to match your institution’s approved '
            "policy; they apply to every course. Each pair adds up to 100%.</div>")
        a, b = st.columns(2)
        with a:
            rules.theory_internal = _pct("Theory: internal (%)", rules.theory_internal, "chk_ti")
        rules.theory_external = 100.0 - rules.theory_internal
        b.text_input("Theory: external", f"{rules.theory_external:g}%", disabled=True)
        a, b = st.columns(2)
        with a:
            rules.practical_internal = _pct("Practical: internal (%)", rules.practical_internal, "chk_pi")
        rules.practical_external = 100.0 - rules.practical_internal
        b.text_input("Practical: external", f"{rules.practical_external:g}%", disabled=True)
        a, b = st.columns(2)
        with a:
            rules.direct = _pct("Direct assessment (%)", rules.direct, "chk_direct")
        rules.indirect = 100.0 - rules.direct
        b.text_input("Indirect (surveys)", f"{rules.indirect:g}%", disabled=True)

    with st.container(border=True, key="chkcard_levels"):
        _md('<div class="chk-h3">Attainment levels</div>'
            '<div class="chk-note">How marks become the 0–3 averages entered in the semester sheet.</div>')
        _md(
            _table(
                [("Level", "strong"), ("Rule", ""), ("Scale value", "num")],
                [
                    [escape(name), escape(rule.replace("the pass mark", f"the {rules.pass_mark:g}% pass mark")), str(value)]
                    for name, rule, value in rules.levels()
                ],
            )
        )

    _sheet_card()

    data = _data()
    problems = rules.problems()
    for p in problems:
        st.error(p)
    _, nxt = st.columns([4, 1.4])
    nxt.button(
        "Next: Results",
        type="primary",
        use_container_width=True,
        disabled=bool(problems) or data is None or not data.ok,
        on_click=_go,
        args=(2,),
        key="chk_next_1",
    )


def _use_sample() -> None:
    st.session_state["chk_data"] = sc.sample_data()


def _clear_sheet() -> None:
    st.session_state.pop("chk_data", None)
    st.session_state["chk_upload_nonce"] = st.session_state.get("chk_upload_nonce", 0) + 1


def _sheet_card() -> None:
    with st.container(border=True, key="chkcard_sheet"):
        _md('<div class="chk-h3">Semester sheet</div>'
            '<div class="chk-note">One sheet replaces the manual attainment workbook. It is checked '
            "before anything is calculated.</div>")
        left, right = st.columns([1.2, 1])
        with left:
            nonce = st.session_state.get("chk_upload_nonce", 0)
            uploads = st.file_uploader(
                "Excel workbook (Courses + Mapping sheets), or a courses CSV and a mapping CSV",
                type=["xlsx", "csv"],
                accept_multiple_files=True,
                key=f"chk_upload_{nonce}",
            )
            if uploads:
                try:
                    st.session_state["chk_data"] = sc.load_uploads((f.name, f.getvalue()) for f in uploads)
                except Exception as exc:  # unreadable or corrupt file
                    st.session_state.pop("chk_data", None)
                    st.error(f"Could not read the file: {exc}")
        with right:
            _md('<div class="chk-note" style="margin-bottom:6px"><b>Courses</b> sheet, one row per course</div>'
                '<div class="chk-chips">' + "".join(f"<span>{escape(c)}</span>" for c in sc.COURSE_COLUMNS) + "</div>"
                '<div class="chk-note" style="margin:4px 0 6px"><b>Mapping</b> sheet, one row per CO</div>'
                '<div class="chk-chips"><span>Subject code</span><span>CO</span><span>PO1 … PO12</span></div>'
                '<div class="chk-note">Averages are on the 0–3 attainment scale. Indirect average comes '
                "from course-exit surveys. Mapping strength is 1, 2 or 3; blank means no correlation.</div>")
            a, b = st.columns(2)
            a.download_button(
                "Blank template",
                sc.sheet_workbook_bytes(blank=True),
                file_name="semester_sheet_template.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key="chk_dl_template",
            )
            b.button("Use sample data", on_click=_use_sample, use_container_width=True, key="chk_sample")

        data = _data()
        if data is None:
            return
        n_fail = sum(1 for c in data.checks if c.status == sc.FAIL)
        n_review = sum(1 for c in data.checks if c.status == sc.REVIEW)
        summary = f"Loaded: {data.source} · {len(data.courses)} courses"
        if n_fail:
            st.error(f"{summary}. {n_fail} check(s) failed. Fix the sheet and upload it again.")
        elif n_review:
            st.warning(f"{summary}. Ready to calculate; {n_review} item(s) to review.")
        else:
            st.success(f"{summary}. All checks passed.")
        with st.expander("Automatic checks", expanded=bool(n_fail or n_review)):
            _md(
                _table(
                    [("Check", "strong"), ("Result", ""), ("Status", "")],
                    [[escape(c.name), escape(c.result), _pill(c.status)] for c in data.checks],
                )
            )
        st.button("Remove this sheet", on_click=_clear_sheet, key="chk_clear")


# ------------------------------------------------------------------- step 2


def _bar_chart(rows: list[dict], target: float, x_title: str) -> alt.LayerChart:
    """Bars on the 0-3 scale with a dashed target line; below-target bars are flagged."""

    order = [r["label"] for r in rows]
    base = alt.Chart(alt.Data(values=rows)).encode(
        x=alt.X(
            "label:N",
            sort=order,
            title=x_title,
            scale=alt.Scale(paddingInner=0.42, paddingOuter=0.25),
            axis=alt.Axis(labelAngle=0, ticks=False, labelPadding=8),
        ),
    )
    bars = base.transform_filter("datum.value != null").mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4
    ).encode(
        y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 3]), title="Attainment (0–3)",
                axis=alt.Axis(values=[0, 1, 2, 3], format="d")),
        color=alt.Color(
            "status:N",
            scale=alt.Scale(domain=["Attained", "Below target"], range=[BLUE, ORANGE]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        tooltip=[
            alt.Tooltip("label:N", title=x_title),
            alt.Tooltip("value:Q", title="Attainment", format=".2f"),
            alt.Tooltip("target:Q", title="Target", format=".1f"),
            alt.Tooltip("status:N", title="Status"),
            alt.Tooltip("detail:N", title="From"),
        ],
    )
    text = base.transform_filter("datum.value != null").encode(y="value:Q", text="text:N")
    halo = text.mark_text(dy=-8, fontSize=12, fontWeight=600, stroke="#ffffff", strokeWidth=4, strokeJoin="round")
    labels = text.mark_text(dy=-8, color=INK, fontSize=12, fontWeight=600)
    unmapped = base.transform_filter("datum.value == null").mark_text(
        color=MUTED, fontSize=11, dy=-8
    ).encode(y=alt.datum(0), text=alt.value("not mapped"))
    rule = alt.Chart(alt.Data(values=[{"t": target}])).mark_rule(
        color=INK, strokeDash=[6, 4], strokeWidth=1.5
    ).encode(y="t:Q")
    return (
        (bars + rule + halo + labels + unmapped)
        .properties(height=320)
        .configure_view(stroke=None)
        .configure_axis(grid=True, gridColor="#e9edf4", domainColor="#cbd5e1", labelColor="#334155",
                        titleColor=MUTED, labelFontSize=12, titleFontSize=12)
        .configure_legend(labelColor="#334155", labelFontSize=12, symbolType="square")
    )


def _chart_rows(items: list[tuple[str, float | None, bool, str]], target: float) -> list[dict]:
    rows = []
    for label, value, attained, detail in items:
        rows.append(
            {
                "label": label,
                "value": None if value is None else round(value, 2),
                "status": "Attained" if attained else "Below target",
                "text": "" if value is None else (f"{value:.2f}" if attained else f"{value:.2f} below"),
                "target": target,
                "detail": detail,
            }
        )
    return rows


def _step_results(result: sc.CheckerResult) -> None:
    rules = result.rules
    _md('<div class="chk-h1">Results</div>'
        '<div class="chk-sub">Course attainment is worked out from the sheet, then rolled up to each PO '
        "through the mapping strengths.</div>")

    lowest = result.lowest_po
    tiles = [
        ("POs attained", f"{result.pos_attained} of {len(result.mapped_pos)}", f"At or above the {_f1(rules.target)} target"),
        ("Programme average", _f2(result.programme_average), "Mean of the mapped POs"),
        ("Lowest PO", f"{lowest.po_id} · {_f2(lowest.value)}" if lowest else "–", "Furthest from the target"),
        ("Courses attained", f"{result.courses_attained} of {len(result.courses)}", result.data.type_counts),
    ]
    _md('<div class="chk-tiles">' + "".join(
        f'<div class="chk-tile"><small>{escape(a)}</small><div>{escape(b)}</div><small>{escape(c)}</small></div>'
        for a, b, c in tiles
    ) + "</div>")

    with st.container(border=True, key="chkcard_po"):
        _md('<div class="chk-h3">PO attainment</div>'
            '<div class="chk-note">PO attainment = sum of (mapping strength × course attainment) ÷ sum of '
            f"mapping strengths, across every course mapped to that PO. Dashed line: target {_f1(rules.target)}.</div>")
        st.altair_chart(
            _bar_chart(
                _chart_rows(
                    [
                        (p.po_id, p.value, p.attained, ", ".join(code for code, _, _ in p.contributions))
                        for p in result.pos
                    ],
                    rules.target,
                ),
                rules.target,
                "Programme outcome",
            ),
            use_container_width=True,
        )
        with st.expander("PO attainment as a table"):
            _md(
                _table(
                    [("PO", "strong"), ("Attainment", "num strong"), ("Target", "num"), ("Status", ""), ("Courses mapped", "")],
                    [
                        [
                            escape(p.po_id),
                            _f2(p.value),
                            _f1(p.target),
                            '<span class="chk-pill chk-review">Not mapped</span>' if p.value is None else _status_pill(p.attained),
                            escape(", ".join(code for code, _, _ in p.contributions) or "–"),
                        ]
                        for p in result.pos
                    ],
                )
            )

    with st.container(border=True, key="chkcard_course"):
        w = rules
        _md('<div class="chk-h3">Course-wise attainment</div>'
            f'<div class="chk-note">Direct = Internal × weight + External × weight (Theory {w.theory_internal:g} / '
            f"{w.theory_external:g}, Practical {w.practical_internal:g} / {w.practical_external:g}). "
            f"Course attainment = {w.direct:g}% × Direct + {w.indirect:g}% × Indirect. "
            f"Dashed line: target {_f1(w.target)}.</div>")
        st.altair_chart(
            _bar_chart(
                _chart_rows(
                    [(c.course.code, c.attainment, c.attained, c.course.course_type) for c in result.courses],
                    rules.target,
                ),
                rules.target,
                "Course",
            ),
            use_container_width=True,
        )
        _md(
            _table(
                [
                    ("Subject code", "strong"), ("Type", ""), ("Students", "num"), ("Internal", "num"),
                    ("External", "num"), ("Indirect", "num"), ("Direct", "num"),
                    ("Course attainment", "num strong"), ("Target", "num"), ("Status", ""),
                ],
                [
                    [
                        escape(c.course.code), escape(c.course.course_type), str(c.course.students),
                        _f1(c.course.internal), _f1(c.course.external), _f1(c.course.indirect),
                        _f2(c.direct), _f2(c.attainment), _f1(c.target), _status_pill(c.attained),
                    ]
                    for c in result.courses
                ],
            )
        )

    _, back, nxt = st.columns([4, 1, 1.6])
    back.button("Back", use_container_width=True, on_click=_go, args=(1,), key="chk_back_2")
    nxt.button("Next: Gaps and report", type="primary", use_container_width=True, on_click=_go, args=(3,), key="chk_next_2")


# ------------------------------------------------------------------- step 3


def _step_report(result: sc.CheckerResult) -> None:
    rules = result.rules
    _md('<div class="chk-h1">Gaps and NBA report</div>'
        '<div class="chk-sub">What fell short, why, and what to do next, ready to export for the SAR.</div>')

    with st.container(border=True, key="chkcard_gaps"):
        _md('<div class="chk-h3">Gaps to close</div>'
            f'<div class="chk-note">Every course or PO below the {_f1(rules.target)} target, with the input '
            "that pulled it down.</div>")
        if result.gaps:
            _md(
                _table(
                    [("Item", "strong"), ("Attainment", "num"), ("Gap", "num gap"), ("Why it fell short", ""), ("Suggested action", "")],
                    [
                        [
                            escape(g.item),
                            _f2(g.attainment),
                            f"{g.gap:.2f}" if g.gap is not None else "–",
                            escape(g.why),
                            escape(g.action),
                        ]
                        for g in result.gaps
                    ],
                )
            )
        else:
            st.success("No gaps: every course and PO is at or above the target.")

    with st.container(border=True, key="chkcard_export"):
        _md('<div class="chk-h3">Export</div>')
        stem = "_".join(
            "".join(ch for ch in part if ch.isalnum() or ch in "-") or "x"
            for part in (rules.programme, f"Sem{rules.semester}", rules.academic_year)
        )
        a, b = st.columns(2)
        a.download_button(
            "Export SAR tables (Excel)",
            build_sar_workbook(result),
            file_name=f"SAR_tables_{stem}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
            key="chk_dl_xlsx",
        )
        a.caption("Course and PO attainment tables for NBA SAR Criterion 3, plus the gap list and rules.")
        b.download_button(
            "Download PDF report",
            build_pdf_report(result),
            file_name=f"Attainment_report_{stem}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="chk_dl_pdf",
        )
        b.caption("Course-wise and PO-wise results with graphs and the gap list.")

    _, back = st.columns([5, 1])
    back.button("Back", use_container_width=True, on_click=_go, args=(2,), key="chk_back_3")


# --------------------------------------------------------------------- page


def render() -> None:
    _md(_CSS)
    rules = _rules()
    data = _data()
    ready = data is not None and data.ok and not rules.problems()
    step = int(st.session_state.get("chk_step", 1))
    if step > 1 and not ready:
        step = 1
        st.session_state["chk_step"] = 1

    header = st.empty()
    _stepper(step, ready)

    if step == 1:
        _step_rules(rules)
        with header:  # drawn last so it shows what was just typed
            _header(rules, _data())
        return
    with header:
        _header(rules, data)
    result = sc.run_checker(data, rules)
    if step == 2:
        _step_results(result)
    else:
        _step_report(result)
