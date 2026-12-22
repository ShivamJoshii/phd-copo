"""OBE Attainment Checker: one semester sheet in, course and PO attainment out.

This is the engine behind the checker page of the Streamlit app. It works at
course level, the way the manual attainment workbook does:

    Direct     = Internal x w_internal + External x w_external   (by course type)
    Course     = Direct x w_direct + Indirect x w_indirect
    PO         = sum(strength x Course) / sum(strength)          (courses mapped to the PO)
    Attained   = value, rounded to 2 decimals, is at or above the target

``strength`` is the course's correlation with the PO: the average of the
non-blank CO strengths in that PO's column of the course's CO-PO matrix.

The module is pure standard library. ``openpyxl`` is imported only when an
Excel workbook is read.
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass, field
from io import BytesIO, StringIO
from typing import Iterable, Sequence

from .io_utils import decode_text_bytes

THEORY = "Theory"
PRACTICAL = "Practical"

PASS = "Pass"
REVIEW = "Review"
FAIL = "Fail"

COURSE_COLUMNS = (
    "Subject code",
    "Type",
    "Student count",
    "Internal average",
    "External average",
    "Indirect average",
)
DEFAULT_PO_IDS = tuple(f"PO{i}" for i in range(1, 13))

INPUT_LABELS = {"internal": "Internal", "external": "External", "indirect": "Indirect"}

COURSE_ACTIONS = {
    "external": "Remedial classes and end-semester question practice on the weakest COs",
    "internal": "Review the internal assessments and add tutorials or assignments on the weakest COs",
    "indirect": "Review the course-exit survey results with students and adjust course delivery",
}


# ---------------------------------------------------------------- data model


@dataclass
class Rules:
    """Programme rules. Weights and thresholds are percentages (30 means 30%)."""

    programme: str = "B.Tech CSE"
    academic_year: str = "2025-26"
    semester: str = "5"
    target: float = 2.0
    pass_mark: float = 60.0
    theory_internal: float = 30.0
    theory_external: float = 70.0
    practical_internal: float = 50.0
    practical_external: float = 50.0
    direct: float = 80.0
    indirect: float = 20.0
    level3: float = 70.0
    level2: float = 60.0
    level1: float = 50.0

    def internal_external(self, course_type: str) -> tuple[float, float]:
        if course_type == PRACTICAL:
            return self.practical_internal, self.practical_external
        return self.theory_internal, self.theory_external

    def problems(self) -> list[str]:
        out: list[str] = []
        if not 0 < self.target <= 3:
            out.append("Target attainment level must be above 0 and at most 3.")
        for label, a, b in (
            ("Theory internal + external", self.theory_internal, self.theory_external),
            ("Practical internal + external", self.practical_internal, self.practical_external),
            ("Direct + indirect", self.direct, self.indirect),
        ):
            if a < 0 or b < 0 or a + b <= 0:
                out.append(f"{label} weights must be positive.")
        if not self.level3 >= self.level2 >= self.level1 >= 0:
            out.append("Attainment levels must go down from Level 3 to Level 1.")
        return out

    def levels(self) -> list[tuple[str, str, int]]:
        rule = "{:g}% or more of students score at or above the pass mark"
        return [
            ("Level 3", rule.format(self.level3), 3),
            ("Level 2", rule.format(self.level2), 2),
            ("Level 1", rule.format(self.level1), 1),
        ]

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Course:
    code: str
    course_type: str
    students: int
    internal: float
    external: float
    indirect: float
    name: str = ""


@dataclass
class Check:
    name: str
    result: str
    status: str


@dataclass
class SemesterData:
    courses: list[Course] = field(default_factory=list)
    # course code -> CO id -> PO id -> strength (blank cells are absent)
    mapping: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    po_ids: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    source: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.courses) and not any(c.status == FAIL for c in self.checks)

    @property
    def type_counts(self) -> str:
        theory = sum(1 for c in self.courses if c.course_type == THEORY)
        practical = sum(1 for c in self.courses if c.course_type == PRACTICAL)
        return f"{theory} Theory, {practical} Practical"


@dataclass
class CourseResult:
    course: Course
    direct: float
    attainment: float
    target: float
    attained: bool
    gap: float
    weakest_input: str  # "internal" | "external" | "indirect"
    weakest_value: float


@dataclass
class POResult:
    po_id: str
    value: float | None  # None when no course maps to this PO
    target: float
    attained: bool
    gap: float
    # (course code, strength, course attainment)
    contributions: list[tuple[str, float, float]] = field(default_factory=list)


@dataclass
class Gap:
    item: str
    kind: str  # "course" | "po" | "mapping"
    attainment: float | None
    gap: float | None
    why: str
    action: str


@dataclass
class CheckerResult:
    rules: Rules
    data: SemesterData
    courses: list[CourseResult]
    pos: list[POResult]
    course_strengths: dict[str, dict[str, float]]
    gaps: list[Gap]

    @property
    def courses_attained(self) -> int:
        return sum(1 for c in self.courses if c.attained)

    @property
    def mapped_pos(self) -> list[POResult]:
        return [p for p in self.pos if p.value is not None]

    @property
    def pos_attained(self) -> int:
        return sum(1 for p in self.mapped_pos if p.attained)

    @property
    def programme_average(self) -> float | None:
        mapped = self.mapped_pos
        if not mapped:
            return None
        return sum(p.value for p in mapped) / len(mapped)

    @property
    def lowest_po(self) -> POResult | None:
        mapped = self.mapped_pos
        return min(mapped, key=lambda p: p.value) if mapped else None


# ------------------------------------------------------------------ parsing


def _norm(text: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


_COURSE_ALIASES = {
    "code": ("subjectcode", "coursecode", "subject", "course", "code", "courseid", "subjectid"),
    "name": ("subjectname", "coursename", "name", "title"),
    "type": ("type", "coursetype", "subjecttype", "typetheorypractical"),
    "students": ("studentcount", "students", "noofstudents", "numberofstudents", "strength", "count"),
    "internal": ("internalaverage", "internal", "internalavg", "ma", "maattainment", "internalattainment"),
    "external": ("externalaverage", "external", "externalavg", "ea", "eaattainment", "externalattainment"),
    "indirect": ("indirectaverage", "indirect", "indirectavg", "indirectattainment", "survey"),
}
_MAPPING_CODE = _COURSE_ALIASES["code"]
_MAPPING_CO = ("co", "outcome", "courseoutcome", "coid")
_PO_RE = re.compile(r"^(PSO|PO)\s*[-_]?\s*(\d+)$", re.IGNORECASE)


def _po_id(header: object) -> str | None:
    m = _PO_RE.match(str(header or "").strip())
    return f"{m.group(1).upper()}{int(m.group(2))}" if m else None


def _po_sort_key(po_id: str) -> tuple[int, int]:
    m = _PO_RE.match(po_id)
    return (0 if m.group(1).upper() == "PO" else 1, int(m.group(2)))


def _find(headers: Sequence[str], aliases: Sequence[str]) -> int | None:
    normed = [_norm(h) for h in headers]
    for alias in aliases:
        if alias in normed:
            return normed.index(alias)
    return None


def _cell(row: Sequence[object], idx: int | None) -> str:
    if idx is None or idx >= len(row) or row[idx] is None:
        return ""
    return str(row[idx]).strip()


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def _course_type(text: str) -> str | None:
    t = _norm(text)
    if t in ("theory", "th", "t", "lecture"):
        return THEORY
    if t in ("practical", "pr", "p", "lab", "laboratory"):
        return PRACTICAL
    return None


def _is_blank_row(row: Sequence[object]) -> bool:
    return all(str(c or "").strip() == "" for c in row)


def _fmt(value: float) -> str:
    """At least one decimal: 2 -> 2.0, 2.25 -> 2.25."""
    return f"{value:.1f}" if round(value, 1) == round(value, 6) else f"{value:g}"


def build_semester_data(
    course_table: Sequence[Sequence[object]],
    mapping_table: Sequence[Sequence[object]] | None,
    source: str = "",
) -> SemesterData:
    """Turn the two raw tables (header row first) into validated data."""

    data = SemesterData(source=source)
    checks = data.checks

    rows = [r for r in course_table if not _is_blank_row(r)]
    if not rows:
        checks.append(Check("Rows read", "The Courses sheet is empty", FAIL))
        return data

    headers = [str(h or "") for h in rows[0]]
    cols = {key: _find(headers, aliases) for key, aliases in _COURSE_ALIASES.items()}
    missing = [
        label
        for key, label in zip(
            ("code", "type", "students", "internal", "external", "indirect"), COURSE_COLUMNS
        )
        if cols[key] is None
    ]
    if missing:
        checks.append(Check("Required columns", "Missing: " + ", ".join(missing), FAIL))
        return data

    skipped: list[str] = []
    bad_type: list[str] = []
    out_of_range: list[str] = []
    bad_count: list[str] = []
    seen: dict[str, int] = {}

    for line, row in enumerate(rows[1:], start=2):
        code = _cell(row, cols["code"]).upper()
        if not code:
            skipped.append(f"row {line} (no subject code)")
            continue
        seen[code] = seen.get(code, 0) + 1

        ctype = _course_type(_cell(row, cols["type"]))
        if ctype is None:
            bad_type.append(f"{code} ({_cell(row, cols['type']) or 'blank'})")

        values = {k: _number(_cell(row, cols[k])) for k in ("internal", "external", "indirect")}
        for key, value in values.items():
            if value is None:
                out_of_range.append(f"{code} {INPUT_LABELS[key].lower()} (not a number)")
            elif not 0 <= value <= 3:
                out_of_range.append(f"{code} {INPUT_LABELS[key].lower()} ({_fmt(value)})")

        count = _number(_cell(row, cols["students"]))
        if count is None or count <= 0 or count != int(count):
            bad_count.append(f"{code} ({_cell(row, cols['students']) or 'blank'})")

        if ctype is None or None in values.values() or count is None:
            continue
        if seen[code] > 1:
            continue
        data.courses.append(
            Course(
                code=code,
                course_type=ctype,
                students=int(count),
                internal=values["internal"],
                external=values["external"],
                indirect=values["indirect"],
                name=_cell(row, cols["name"]),
            )
        )

    checks.append(
        Check(
            "Rows read",
            f"{len(data.courses)} courses, {len(skipped)} skipped"
            + (": " + "; ".join(skipped) if skipped else ""),
            PASS if data.courses and not skipped else (REVIEW if data.courses else FAIL),
        )
    )
    dupes = sorted(code for code, n in seen.items() if n > 1)
    checks.append(
        Check(
            "Subject codes are unique",
            "Duplicates: " + ", ".join(dupes) if dupes else "No duplicates",
            FAIL if dupes else PASS,
        )
    )
    checks.append(
        Check(
            "Type is Theory or Practical",
            "Not recognised: " + ", ".join(bad_type) if bad_type else data.type_counts,
            FAIL if bad_type else PASS,
        )
    )
    checks.append(
        Check(
            "Averages are within 0-3",
            "Fix: " + ", ".join(out_of_range)
            if out_of_range
            else f"All {3 * len(data.courses)} values in range",
            FAIL if out_of_range else PASS,
        )
    )
    checks.append(
        Check(
            "Student count is above zero",
            "Fix: " + ", ".join(bad_count)
            if bad_count
            else "Lowest count: " + str(min((c.students for c in data.courses), default=0)),
            FAIL if bad_count else PASS,
        )
    )

    _read_mapping(data, mapping_table)
    return data


def _read_mapping(data: SemesterData, mapping_table: Sequence[Sequence[object]] | None) -> None:
    checks = data.checks
    rows = [r for r in (mapping_table or []) if not _is_blank_row(r)]
    if not rows:
        checks.append(Check("CO-PO mapping sheet", "No Mapping sheet found", FAIL))
        return

    headers = [str(h or "") for h in rows[0]]
    code_idx = _find(headers, _MAPPING_CODE)
    co_idx = _find(headers, _MAPPING_CO)
    po_cols = [(i, _po_id(h)) for i, h in enumerate(headers) if _po_id(h)]
    if code_idx is None or co_idx is None or not po_cols:
        checks.append(
            Check(
                "CO-PO mapping sheet",
                "Needs the columns Subject code, CO and PO1, PO2, ...",
                FAIL,
            )
        )
        return

    data.po_ids = sorted({po for _, po in po_cols}, key=_po_sort_key)
    known = {c.code for c in data.courses}
    bad_strength: list[str] = []
    unknown: set[str] = set()
    last_code = ""

    for row in rows[1:]:
        code = _cell(row, code_idx).upper() or last_code
        co = re.sub(r"\s+", "", _cell(row, co_idx).upper())
        if not code or not co:
            continue
        last_code = code
        if code not in known:
            unknown.add(code)
            continue
        strengths: dict[str, float] = {}
        for idx, po in po_cols:
            raw = _cell(row, idx)
            if raw in ("", "-", "–", "0", "0.0"):
                continue
            value = _number(raw)
            if value is None or value not in (1, 2, 3):
                bad_strength.append(f"{code} {co} {po} ({raw})")
                continue
            strengths[po] = float(value)
        data.mapping.setdefault(code, {})[co] = strengths

    unmapped = [
        f"{code}: {co} has no PO mapped"
        for code in (c.code for c in data.courses)
        for co, strengths in data.mapping.get(code, {}).items()
        if not strengths
    ]
    no_matrix = [c.code for c in data.courses if c.code not in data.mapping]

    checks.append(
        Check(
            "Every course has a CO-PO matrix",
            "No matrix for: " + ", ".join(no_matrix)
            if no_matrix
            else f"{len(data.mapping)} matrices read"
            + (f"; ignored unknown codes: {', '.join(sorted(unknown))}" if unknown else ""),
            REVIEW if no_matrix or unknown else PASS,
        )
    )
    checks.append(
        Check(
            "Mapping strengths are 1, 2 or 3",
            "Fix: " + ", ".join(bad_strength) if bad_strength else "No value outside the scale",
            FAIL if bad_strength else PASS,
        )
    )
    checks.append(
        Check(
            "Every CO maps to at least one PO",
            "; ".join(unmapped) if unmapped else "All COs mapped",
            REVIEW if unmapped else PASS,
        )
    )


def _csv_table(data: bytes) -> list[list[str]]:
    text = decode_text_bytes(data)
    return [row for row in csv.reader(StringIO(text))]


def _looks_like_mapping(table: Sequence[Sequence[object]]) -> bool:
    if not table:
        return False
    headers = [str(h or "") for h in table[0]]
    return _find(headers, _MAPPING_CO) is not None and any(_po_id(h) for h in headers)


def load_workbook_bytes(data: bytes, source: str = "") -> SemesterData:
    """Read an .xlsx with a Courses sheet and a Mapping sheet."""

    from openpyxl import load_workbook

    wb = load_workbook(BytesIO(data), data_only=True, read_only=True)
    tables = {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}
    wb.close()

    course_table: list[list[object]] | None = None
    mapping_table: list[list[object]] | None = None
    for title, table in tables.items():
        table = [r for r in table if not _is_blank_row(r)]
        if not table:
            continue
        if _looks_like_mapping(table):
            mapping_table = mapping_table or table
        elif course_table is None and (
            _norm(title).startswith("course") or _find([str(h or "") for h in table[0]], _COURSE_ALIASES["internal"]) is not None
        ):
            course_table = table
    return build_semester_data(course_table or [], mapping_table, source=source)


def load_uploads(files: Iterable[tuple[str, bytes]]) -> SemesterData:
    """Read uploaded files: one .xlsx, or a courses CSV plus a mapping CSV."""

    files = list(files)
    for name, data in files:
        if name.lower().endswith((".xlsx", ".xlsm")):
            return load_workbook_bytes(data, source=name)

    course_table: list[list[str]] = []
    mapping_table: list[list[str]] | None = None
    names: list[str] = []
    for name, data in files:
        table = _csv_table(data)
        names.append(name)
        if _looks_like_mapping(table):
            mapping_table = table
        else:
            course_table = table
    return build_semester_data(course_table, mapping_table, source=" + ".join(names))


# -------------------------------------------------------------- calculation


def _r2(value: float) -> float:
    return round(value + 1e-9, 2)


def course_strengths(data: SemesterData) -> dict[str, dict[str, float]]:
    """Course-to-PO strength: mean of the non-blank CO strengths in each PO column."""

    out: dict[str, dict[str, float]] = {}
    for code, matrix in data.mapping.items():
        per_po: dict[str, list[float]] = {}
        for strengths in matrix.values():
            for po, value in strengths.items():
                per_po.setdefault(po, []).append(value)
        out[code] = {po: sum(v) / len(v) for po, v in per_po.items()}
    return out


def compute_course(course: Course, rules: Rules) -> CourseResult:
    w_int, w_ext = rules.internal_external(course.course_type)
    direct = (course.internal * w_int + course.external * w_ext) / (w_int + w_ext)
    attainment = (direct * rules.direct + course.indirect * rules.indirect) / (
        rules.direct + rules.indirect
    )
    inputs = {"external": course.external, "internal": course.internal, "indirect": course.indirect}
    weakest = min(inputs, key=lambda k: inputs[k])
    attained = _r2(attainment) >= _r2(rules.target)
    return CourseResult(
        course=course,
        direct=direct,
        attainment=attainment,
        target=rules.target,
        attained=attained,
        gap=0.0 if attained else round(_r2(rules.target) - _r2(attainment), 2),
        weakest_input=weakest,
        weakest_value=inputs[weakest],
    )


def run_checker(data: SemesterData, rules: Rules) -> CheckerResult:
    courses = [compute_course(c, rules) for c in data.courses]
    by_code = {c.course.code: c for c in courses}
    strengths = course_strengths(data)

    pos: list[POResult] = []
    for po in data.po_ids or list(DEFAULT_PO_IDS):
        contributions = [
            (code, strengths[code][po], by_code[code].attainment)
            for code in by_code
            if strengths.get(code, {}).get(po)
        ]
        total = sum(s for _, s, _ in contributions)
        if not contributions or total <= 0:
            pos.append(POResult(po, None, rules.target, False, 0.0))
            continue
        value = sum(s * a for _, s, a in contributions) / total
        attained = _r2(value) >= _r2(rules.target)
        pos.append(
            POResult(
                po_id=po,
                value=value,
                target=rules.target,
                attained=attained,
                gap=0.0 if attained else round(_r2(rules.target) - _r2(value), 2),
                contributions=contributions,
            )
        )

    return CheckerResult(
        rules=rules,
        data=data,
        courses=courses,
        pos=pos,
        course_strengths=strengths,
        gaps=_build_gaps(data, courses, pos),
    )


def _join(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _build_gaps(
    data: SemesterData, courses: Sequence[CourseResult], pos: Sequence[POResult]
) -> list[Gap]:
    gaps: list[Gap] = []
    by_code = {c.course.code: c for c in courses}

    for c in sorted((c for c in courses if not c.attained), key=lambda c: -c.gap):
        label = INPUT_LABELS[c.weakest_input]
        gaps.append(
            Gap(
                item=f"{c.course.code} course",
                kind="course",
                attainment=c.attainment,
                gap=c.gap,
                why=f"{label} average is the lowest input ({_fmt(c.weakest_value)})",
                action=COURSE_ACTIONS[c.weakest_input],
            )
        )

    for p in sorted((p for p in pos if p.value is not None and not p.attained), key=lambda p: -p.gap):
        feeders = [code for code, _, _ in p.contributions]
        below = [code for code in feeders if not by_code[code].attained]
        fed = _join(feeders) if len(feeders) <= 3 else f"{len(feeders)} courses"
        why = f"Fed by {fed}; {_join(below)} below target"
        if len(feeders) == 1:
            action = "Add a second course, project or activity that maps to this PO"
        else:
            # The below-target course that pulls this PO down the most.
            drag = max(
                (c for c in p.contributions if c[0] in below),
                key=lambda c: c[1] * (p.target - c[2]),
            )[0]
            action = f"Raise attainment in {drag}; it pulls this PO down the most"
        gaps.append(Gap(p.po_id, "po", p.value, p.gap, why, action))

    for course in data.courses:
        matrix = data.mapping.get(course.code)
        if matrix is None:
            gaps.append(
                Gap(
                    item=f"{course.code} mapping",
                    kind="mapping",
                    attainment=None,
                    gap=None,
                    why="No CO-PO matrix in the sheet, so the course feeds no PO",
                    action="Add the course to the Mapping sheet, then recalculate",
                )
            )
            continue
        for co, strengths in matrix.items():
            if not strengths:
                gaps.append(
                    Gap(
                        item=f"{course.code} · {co}",
                        kind="mapping",
                        attainment=None,
                        gap=None,
                        why=f"{co} has no PO mapped",
                        action="Enter the mapping strength, then recalculate",
                    )
                )
    return gaps


# -------------------------------------------------- sample data and template

_SAMPLE_COURSES = [
    ("CS301", THEORY, 60, 2.4, 2.0, 2.6),
    ("CS302", THEORY, 58, 2.1, 1.9, 2.4),
    ("MA201", THEORY, 62, 1.8, 1.4, 2.2),
    ("CS303", THEORY, 60, 2.6, 2.3, 2.5),
    ("EC210", THEORY, 61, 2.0, 1.6, 2.1),
    ("CS351", PRACTICAL, 60, 2.8, 2.6, 2.5),
    ("CS352", PRACTICAL, 58, 2.5, 2.2, 2.3),
]

# One string per CO, twelve characters for PO1..PO12; "." is a blank cell.
_SAMPLE_MAPPING = {
    "CS301": ["32.1.......1", "331.2......1", "2331.......1", "32.12......2", "223.1...1..1"],
    "CS302": ["321.........", "332.1.......", "23.12......1", "322.1......1", "2.3.2...1..1"],
    "MA201": ["33.1.......1", "32.1........", "33.2.......1", "23.1.......1"],
    "CS303": ["221..1.1....", "232..1.2...1", "123..2.1..1.", "222..1.2..11", "13...2.1..2."],
    "EC210": ["32111221.1.1", "3211.22..1.1", "32.112.1...1", "............", "321.1.21.1.."],
    "CS351": ["2.3.3...22.1", "1.3.3...32..", "2.2.3...23.1", "1.3.2...33.1"],
    "CS352": ["2.3.3..132.1", "1.2.3..123..", "2.3.2..1321.", "1.3.3...2311"],
}


def _sample_tables(blank: bool = False) -> tuple[list[list[object]], list[list[object]]]:
    courses: list[list[object]] = [list(COURSE_COLUMNS)]
    mapping: list[list[object]] = [["Subject code", "CO", *DEFAULT_PO_IDS]]
    if blank:
        return courses, mapping
    for row in _SAMPLE_COURSES:
        courses.append(list(row))
    for code, rows in _SAMPLE_MAPPING.items():
        for i, cells in enumerate(rows, start=1):
            mapping.append([code, f"CO{i}", *[None if ch == "." else int(ch) for ch in cells]])
    return courses, mapping


def sample_data() -> SemesterData:
    courses, mapping = _sample_tables()
    return build_semester_data(courses, mapping, source="Sample data")


def sheet_workbook_bytes(blank: bool = False) -> bytes:
    """The semester sheet as .xlsx: the blank template, or the filled sample."""

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    courses, mapping = _sample_tables(blank=blank)
    wb = Workbook()
    head_font = Font(bold=True, color="FFFFFF")
    head_fill = PatternFill("solid", fgColor="1D4ED8")

    def fill(ws, table, widths):
        for row in table:
            ws.append(row)
        for cell in ws[1]:
            cell.font = head_font
            cell.fill = head_fill
            cell.alignment = Alignment(horizontal="center")
        for i, width in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "A2"

    ws = wb.active
    ws.title = "Courses"
    fill(ws, courses, [16, 12, 15, 17, 17, 17])

    ws = wb.create_sheet("Mapping")
    fill(ws, mapping, [16, 8] + [7] * len(DEFAULT_PO_IDS))

    ws = wb.create_sheet("Read me")
    for line in (
        "Courses: one row per course.",
        "Type is Theory or Practical.",
        "Internal, External and Indirect averages are on the 0-3 attainment scale.",
        "Indirect average comes from the course-exit survey.",
        "Mapping: one row per CO of each course. Strength is 3 (strong), 2 (moderate) or 1 (slight).",
        "Leave a cell blank when the CO does not relate to that PO.",
        "Add PSO1, PSO2 ... columns after PO12 if the programme uses them.",
    ):
        ws.append([line])
    ws.column_dimensions["A"].width = 95

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
