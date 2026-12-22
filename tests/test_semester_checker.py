"""Tests for the OBE Attainment Checker engine and its exports."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from copo_mapper import semester_checker as sc

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _result(rules: sc.Rules | None = None) -> sc.CheckerResult:
    return sc.run_checker(sc.sample_data(), rules or sc.Rules())


def test_worked_example_from_the_spec():
    # CS301 (Theory): 0.3*2.4 + 0.7*2.0 = 2.12 direct; 0.8*2.12 + 0.2*2.6 = 2.22.
    course = sc.Course("CS301", sc.THEORY, 60, 2.4, 2.0, 2.6)
    res = sc.compute_course(course, sc.Rules())
    assert res.direct == pytest.approx(2.12)
    assert res.attainment == pytest.approx(2.216)
    assert res.attained and res.gap == 0.0


def test_practical_uses_its_own_weights():
    course = sc.Course("CS351", sc.PRACTICAL, 60, 2.8, 2.6, 2.5)
    res = sc.compute_course(course, sc.Rules())
    assert res.direct == pytest.approx(2.70)
    assert res.attainment == pytest.approx(2.66)


def test_sample_course_table_matches_expected_values():
    got = {c.course.code: (round(c.attainment, 2), c.attained) for c in _result().courses}
    assert got == {
        "CS301": (2.22, True),
        "CS302": (2.05, True),
        "MA201": (1.66, False),
        "CS303": (2.41, True),
        "EC210": (1.80, False),
        "CS351": (2.66, True),
        "CS352": (2.34, True),
    }


def test_course_strength_is_mean_of_non_blank_cos():
    strengths = sc.course_strengths(sc.sample_data())["EC210"]
    assert strengths["PO1"] == 3.0  # 3, 3, 3, 3 (CO4 is blank)
    assert strengths["PO3"] == 1.0  # 1, 1, blank, blank, 1
    assert "PO9" not in strengths and "PO11" not in strengths


def test_po_is_strength_weighted_average_of_course_attainment():
    result = _result()
    by_code = {c.course.code: c.attainment for c in result.courses}
    po7 = next(p for p in result.pos if p.po_id == "PO7")
    assert [code for code, _, _ in po7.contributions] == ["EC210"]
    assert po7.value == pytest.approx(by_code["EC210"])
    assert not po7.attained and po7.gap == pytest.approx(0.20)

    po6 = next(p for p in result.pos if p.po_id == "PO6")
    num = sum(s * by_code[code] for code, s, _ in po6.contributions)
    den = sum(s for _, s, _ in po6.contributions)
    assert po6.value == pytest.approx(num / den)


def test_summary_numbers():
    result = _result()
    assert result.courses_attained == 5
    assert len(result.mapped_pos) == 12
    assert result.pos_attained == 10
    assert result.lowest_po.po_id == "PO7"


def test_gaps_name_the_weakest_input_and_unmapped_co():
    gaps = {g.item: g for g in _result().gaps}
    assert gaps["MA201 course"].gap == pytest.approx(0.34)
    assert gaps["MA201 course"].why == "External average is the lowest input (1.4)"
    assert gaps["PO7"].why == "Fed by EC210; EC210 below target"
    assert "second course" in gaps["PO7"].action
    assert gaps["EC210 · CO4"].why == "CO4 has no PO mapped"
    assert gaps["EC210 · CO4"].attainment is None


def test_rounding_decides_attainment():
    # 1.996 shows as 2.00 in every report, so it counts as attained.
    course = sc.Course("X1", sc.THEORY, 10, 1.996, 1.996, 1.996)
    assert sc.compute_course(course, sc.Rules()).attained
    course = sc.Course("X2", sc.THEORY, 10, 1.99, 1.99, 1.99)
    assert not sc.compute_course(course, sc.Rules()).attained


def test_rules_change_the_outcome():
    result = _result(sc.Rules(target=1.5))
    assert result.courses_attained == 7 and result.pos_attained == 12
    assert [g.kind for g in result.gaps] == ["mapping"]


def test_checks_flag_review_but_stay_calculable():
    data = sc.sample_data()
    assert data.ok
    status = {c.name: c.status for c in data.checks}
    assert status["Every CO maps to at least one PO"] == sc.REVIEW
    assert status["Averages are within 0-3"] == sc.PASS


def test_bad_rows_fail_the_checks():
    courses = [
        list(sc.COURSE_COLUMNS),
        ["CS1", "Theory", 60, 2.0, 2.0, 2.0],
        ["CS1", "Theory", 60, 2.0, 2.0, 2.0],
        ["CS2", "Seminar", 60, 2.0, 2.0, 2.0],
        ["CS3", "Practical", 0, 3.4, 2.0, 2.0],
    ]
    mapping = [["Subject code", "CO", "PO1", "PO2"], ["CS1", "CO1", 3, 5]]
    data = sc.build_semester_data(courses, mapping)
    status = {c.name: c.status for c in data.checks}
    assert not data.ok
    assert status["Subject codes are unique"] == sc.FAIL
    assert status["Type is Theory or Practical"] == sc.FAIL
    assert status["Averages are within 0-3"] == sc.FAIL
    assert status["Student count is above zero"] == sc.FAIL
    assert status["Mapping strengths are 1, 2 or 3"] == sc.FAIL


def test_missing_column_and_missing_mapping():
    data = sc.build_semester_data([["Subject code", "Type"], ["CS1", "Theory"]], None)
    assert not data.ok and data.checks[0].name == "Required columns"
    data = sc.build_semester_data([list(sc.COURSE_COLUMNS), ["CS1", "Theory", 60, 2, 2, 2]], None)
    assert not data.ok and data.checks[-1].name == "CO-PO mapping sheet"


def test_course_without_matrix_is_reported_and_feeds_no_po():
    courses = [
        list(sc.COURSE_COLUMNS),
        ["CS1", "Theory", 60, 2.5, 2.5, 2.5],
        ["CS2", "Theory", 60, 1.0, 1.0, 1.0],
    ]
    mapping = [["Subject code", "CO", "PO1", "PO2"], ["CS1", "CO1", 3, ""]]
    data = sc.build_semester_data(courses, mapping)
    assert data.ok
    result = sc.run_checker(data, sc.Rules())
    po1, po2 = result.pos
    assert po1.value == pytest.approx(2.5) and po2.value is None
    assert any(g.item == "CS2 mapping" for g in result.gaps)


def test_workbook_round_trip_and_example_files():
    sample = sc.sample_data()
    from_xlsx = sc.load_workbook_bytes(sc.sheet_workbook_bytes())
    assert from_xlsx.mapping == sample.mapping
    assert [c.code for c in from_xlsx.courses] == [c.code for c in sample.courses]

    from_file = sc.load_uploads(
        [("semester_sheet_sample.xlsx", (EXAMPLES / "semester_sheet_sample.xlsx").read_bytes())]
    )
    assert from_file.ok and from_file.mapping == sample.mapping

    from_csv = sc.load_uploads(
        [
            ("semester_mapping.csv", (EXAMPLES / "semester_mapping.csv").read_bytes()),
            ("semester_courses.csv", (EXAMPLES / "semester_courses.csv").read_bytes()),
        ]
    )
    assert from_csv.ok and from_csv.mapping == sample.mapping

    blank = sc.load_workbook_bytes(sc.sheet_workbook_bytes(blank=True))
    assert not blank.ok


def test_exports_build_and_carry_the_numbers():
    pytest.importorskip("reportlab")
    from openpyxl import load_workbook

    from copo_mapper.checker_report import build_pdf_report, build_sar_workbook

    result = _result()
    wb = load_workbook(BytesIO(build_sar_workbook(result)))
    assert wb.sheetnames == ["Course-PO matrix", "Course attainment", "PO attainment", "Gaps", "Rules"]
    ws = wb["PO attainment"]
    rows = {r[0]: r for r in ws.iter_rows(values_only=True) if r[0]}
    header = rows["Subject code"]
    assert rows["PO attainment"][header.index("PO7")] == pytest.approx(1.80)
    assert rows["Status"][header.index("PO7")] == "Not attained"
    assert wb["Course attainment"]["H7"].value == pytest.approx(1.66)  # MA201

    pdf = build_pdf_report(result)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000

    empty = sc.run_checker(sc.sample_data(), sc.Rules(target=0.5))
    assert build_pdf_report(empty).startswith(b"%PDF")
