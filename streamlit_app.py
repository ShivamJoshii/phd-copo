from __future__ import annotations

import csv
import json
import tempfile
from io import StringIO
from pathlib import Path

import streamlit as st

from copo_mapper.aggregate import (
    CreditRow,
    compute_program_po,
    compute_semester_po,
    load_credit_rows,
)
from copo_mapper.attainment import (
    COAttainmentInput,
    WeightConfig,
    compute_co_attainment,
    compute_po_attainment,
    load_co_attainment_input,
    load_mapping_matrix,
    run_attainment_analysis_from_objects,
)
from copo_mapper import cqi_learning, store as cqi_store
from copo_mapper.cqi_rules import (
    ACTION_CATALOG,
    COURSE_TYPES,
    REASON_ACTION_CODES,
    REASON_CODES,
    Context,
    action_label,
    actions_for,
    rule_table_csv,
    severity,
    slab,
)
from copo_mapper.demo_data import generate_demo_rows
from copo_mapper.mapping_eval import labelled_pairs_from_review
from copo_mapper.features import detect_bloom, token_set
from copo_mapper.preprocess import normalize_text
from copo_mapper.diagnostics import diagnose_course
from copo_mapper.non_attainment import build_non_attainment_report, report_to_csv
from copo_mapper.action_plan import (
    ActionPlanRecord,
    MIN_TRAIN_SAMPLES,
    REASON_ORDER,
    REASON_TAXONOMY,
    merge_records,
    predict_reason,
    record_from_co,
    record_from_po,
    records_from_csv,
    records_to_csv,
    suggest_for_course,
    train_reason_tree,
)
from copo_mapper.ml_drivers import (
    observation_from_co,
    rank_drivers,
    summarize_drivers,
)
from copo_mapper.io_utils import decode_text_bytes, normalize_keys
from copo_mapper.pipeline import (
    CO_ID_KEY,
    CO_TEXT_KEY,
    PO_ID_KEY,
    PO_TEXT_KEY,
    run_pairwise_mapping,
)
from copo_mapper.ui_helpers import (
    DEFAULT_PO_KINDS,
    available_po_kinds,
    canonical_co_csv_text,
    canonical_po_csv_text,
    course_from_option,
    course_options,
    parse_raw_co_bytes,
    parse_raw_po_bytes,
)
from copo_mapper.ingest import to_canonical_co_rows, to_canonical_po_rows
from copo_mapper.mapping_review import (
    OVERRIDE_CATEGORIES,
    annotate_pair_rows,
    apply_overrides,
    build_overrides,
    diff_matrices,
    matrix_from_rows,
    matrix_to_rows,
    overrides_from_csv,
    overrides_to_csv,
)
from copo_mapper.calibration import (
    DRIFT_TOLERANCE,
    calibrate,
)

OUTCOME_UPLOAD_TYPES = ["json", "csv"]
FORMAT_RAW = "Raw faculty export"
CO_FORMAT_OPTIONS = [f"Canonical ({CO_ID_KEY},{CO_TEXT_KEY})", FORMAT_RAW]
PO_FORMAT_OPTIONS = [f"Canonical ({PO_ID_KEY},{PO_TEXT_KEY})", FORMAT_RAW]
TABULAR_UPLOAD_TYPES = ["json", "csv"]

COLOR_BY_STRENGTH = {
    0: "#f8d7da",
    1: "#fff3cd",
    2: "#d1ecf1",
    3: "#d4edda",
}


def _upload_suffix(uploaded_file) -> str:
    name = (uploaded_file.name or "").lower()
    if name.endswith(".csv"):
        return ".csv"
    if name.endswith(".json"):
        return ".json"
    raise ValueError(f"Unsupported file type: {uploaded_file.name}. Use .json or .csv.")


def _load_outcome_upload(uploaded_file, id_key: str, text_key: str) -> list[dict[str, str]]:
    suffix = _upload_suffix(uploaded_file)
    raw = decode_text_bytes(uploaded_file.getvalue(), source=uploaded_file.name or "upload")
    if suffix == ".csv":
        rows: list[dict[str, str]] = list(csv.DictReader(StringIO(raw)))
    else:
        rows = json.loads(raw)
        if not isinstance(rows, list):
            raise ValueError(
                f"JSON must be a list of objects with '{id_key}' and '{text_key}' fields."
            )
    id_target = id_key.strip().lower()
    text_target = text_key.strip().lower()
    for item in rows:
        normalized = normalize_keys(item)
        if id_target not in normalized or text_target not in normalized:
            raise ValueError(
                f"Each row must include '{id_key}' and '{text_key}' (case-insensitive)."
            )
    return rows


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _read_matrix(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8-sig") as f:
        reader = list(csv.reader(f))
    return reader[0], reader[1:]


def _read_matrix_from_string(text: str) -> tuple[list[str], list[list[str]]]:
    reader = list(csv.reader(StringIO(text)))
    return reader[0], reader[1:]


def _co_attainment_template_csv(co_ids: list[str]) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["co_id", "ma_attainment", "ea_attainment", "indirect_attainment"])
    for cid in co_ids:
        writer.writerow([cid, 0.0, 0.0, 0.0])
    return buffer.getvalue()


def _matrix_html(
    header: list[str], rows: list[list[str]], overridden: set[tuple[str, str]] | None = None
) -> str:
    html = [
        "<table style='border-collapse: collapse; width: 100%;'>",
        "<thead><tr>",
    ]
    for col in header:
        html.append(f"<th style='border:1px solid #ccc; padding:6px; background:#f2f2f2'>{col}</th>")
    html.append("</tr></thead><tbody>")

    for row in rows:
        html.append("<tr>")
        for i, val in enumerate(row):
            if i == 0:
                html.append(f"<td style='border:1px solid #ccc; padding:6px; font-weight:600'>{val}</td>")
            else:
                strength = int(val)
                bg = COLOR_BY_STRENGTH.get(strength, "#ffffff")
                is_override = overridden is not None and (row[0], header[i]) in overridden
                border = "2px solid #333" if is_override else "1px solid #ccc"
                label = f"{val}*" if is_override else f"{val}"
                html.append(
                    f"<td style='border:{border}; padding:6px; text-align:center; "
                    f"background:{bg}; font-weight:{700 if is_override else 400}'>{label}</td>"
                )
        html.append("</tr>")

    html.append("</tbody></table>")
    return "".join(html)


def _csv_from_rows(rows: list[dict[str, str]]) -> str:
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _csv_from_matrix(header: list[str], rows: list[list[str]]) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _raw_co_rows_ui(co_upload) -> list[dict[str, str]] | None:
    """Parse a raw CO export upload, let the user pick a course, and preview.

    Returns canonical ``CO,description`` rows, or None when parsing/conversion
    failed (an st.error has already been shown).
    """
    st.markdown("### Raw CO export → canonical rows")
    try:
        records = parse_raw_co_bytes(co_upload.getvalue())
    except ValueError as err:
        st.error(f"Could not parse raw CO export '{co_upload.name}': {err}")
        return None

    selected_option = st.selectbox(
        "Course to map",
        options=course_options(records),
        key="raw_co_course",
        help=(
            "Pick a single course to map its COs with plain ids (CO1, CO2, ...), "
            "or keep all courses with course-prefixed ids (KMBN101-CO1, ...)."
        ),
    )
    try:
        rows = to_canonical_co_rows(records, course=course_from_option(selected_option))
    except ValueError as err:
        st.error(f"Could not convert CO export: {err}")
        return None

    st.caption(f"{len(rows)} CO row(s) ready for mapping.")
    st.dataframe(rows, width="stretch")
    st.download_button(
        "Download canonical CO CSV",
        data=canonical_co_csv_text(rows),
        file_name="co_canonical.csv",
        mime="text/csv",
    )
    return rows


def _raw_po_rows_ui(po_upload) -> list[dict[str, str]] | None:
    """Parse a raw PO export upload, let the user pick kinds, and preview.

    Returns canonical ``PO,description`` rows, or None when parsing/conversion
    failed (an st.error has already been shown).
    """
    st.markdown("### Raw PO export → canonical rows")
    try:
        records = parse_raw_po_bytes(po_upload.getvalue())
    except ValueError as err:
        st.error(f"Could not parse raw PO export '{po_upload.name}': {err}")
        return None

    kinds = available_po_kinds(records)
    selected_kinds = st.multiselect(
        "Outcome kinds to include",
        options=kinds,
        default=[k for k in kinds if k in DEFAULT_PO_KINDS],
        key="raw_po_kinds",
        help="PEO statements are program educational objectives; excluded by default.",
    )
    if not selected_kinds:
        st.error("Select at least one outcome kind (PO / PSO / PEO) to include.")
        return None
    rows = to_canonical_po_rows(records, include=selected_kinds)

    st.caption(f"{len(rows)} PO row(s) ready for mapping.")
    st.dataframe(rows, width="stretch")
    st.download_button(
        "Download canonical PO CSV",
        data=canonical_po_csv_text(rows),
        file_name="po_canonical.csv",
        mime="text/csv",
    )
    return rows


def _mapping_tab() -> None:
    st.subheader("Stage 1 — CO-PO Mapping")
    st.write(
        "Upload CO/PO files (canonical, or raw faculty exports converted in-app), "
        "generate pairwise mapping, and inspect matrix + pair details."
    )

    with st.sidebar:
        st.header("Stage 1 Inputs")
        co_format = st.radio(
            "CO file format",
            options=CO_FORMAT_OPTIONS,
            key="co_format",
            help=(
                "Canonical: a clean file with CO id and description columns. "
                "Raw faculty export: a single-column institutional dump with course "
                "header rows and lines like 'CO1: ...'."
            ),
        )
        co_upload = st.file_uploader(
            f"Upload CO file (columns: {CO_ID_KEY}, {CO_TEXT_KEY})"
            if co_format != FORMAT_RAW
            else "Upload raw CO export (CSV)",
            type=OUTCOME_UPLOAD_TYPES,
            key="co_upload",
        )
        po_format = st.radio(
            "PO file format",
            options=PO_FORMAT_OPTIONS,
            key="po_format",
            help=(
                "Canonical: a clean file with PO id and description columns. "
                "Raw faculty export: an institutional dump with 'PEO1:', 'PO1:', "
                "'PSO1:' statement lines."
            ),
        )
        po_upload = st.file_uploader(
            f"Upload PO file (columns: {PO_ID_KEY}, {PO_TEXT_KEY})"
            if po_format != FORMAT_RAW
            else "Upload raw PO/PSO/PEO export (CSV)",
            type=OUTCOME_UPLOAD_TYPES,
            key="po_upload",
        )
        semantic_backend = st.selectbox(
            "Semantic Backend",
            options=["tfidf", "sbert", "bert"],
            index=0,
            help=(
                "Choose similarity engine for Stage 1 mapping. "
                "SBERT/BERT runs require their dependencies and model load to succeed."
            ),
            key="semantic_backend",
        )
        default_model_by_backend = {
            "tfidf": "",
            "sbert": "sentence-transformers/all-MiniLM-L6-v2",
            "bert": "google-bert/bert-base-uncased",
        }
        semantic_model_override = st.text_input(
            "Semantic Model (optional override)",
            value="",
            help=(
                "Model checkpoint name for selected backend. "
                "Leave empty to use backend default."
            ),
            key="semantic_model",
        ).strip()
        semantic_model = semantic_model_override or default_model_by_backend[semantic_backend]

    if co_upload is None or po_upload is None:
        st.info("Please upload both CO and PO files (JSON or CSV) to run mapping.")
        return

    co_raw_rows: list[dict[str, str]] | None = None
    po_raw_rows: list[dict[str, str]] | None = None
    if co_format == FORMAT_RAW:
        co_raw_rows = _raw_co_rows_ui(co_upload)
        if co_raw_rows is None:
            return
    if po_format == FORMAT_RAW:
        po_raw_rows = _raw_po_rows_ui(po_upload)
        if po_raw_rows is None:
            return

    if st.button("Run Mapping", type="primary"):
        try:
            if co_raw_rows is not None:
                co_bytes = canonical_co_csv_text(co_raw_rows).encode("utf-8")
                co_suffix = ".csv"
            else:
                _load_outcome_upload(co_upload, CO_ID_KEY, CO_TEXT_KEY)
                co_bytes = co_upload.getvalue()
                co_suffix = _upload_suffix(co_upload)
            if po_raw_rows is not None:
                po_bytes = canonical_po_csv_text(po_raw_rows).encode("utf-8")
                po_suffix = ".csv"
            else:
                _load_outcome_upload(po_upload, PO_ID_KEY, PO_TEXT_KEY)
                po_bytes = po_upload.getvalue()
                po_suffix = _upload_suffix(po_upload)
        except ValueError as err:
            st.error(str(err))
            return

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                co_path = tmp_path / f"co{co_suffix}"
                po_path = tmp_path / f"po{po_suffix}"
                out_dir = tmp_path / "out"

                co_path.write_bytes(co_bytes)
                po_path.write_bytes(po_bytes)
                pair_path, matrix_path = run_pairwise_mapping(
                    str(co_path),
                    str(po_path),
                    str(out_dir),
                    semantic_backend=semantic_backend,
                    semantic_model=semantic_model or None,
                )

                pair_rows = _read_csv_rows(pair_path)
                matrix_header, matrix_rows = _read_matrix(matrix_path)
        except RuntimeError as err:
            st.error(f"Mapping failed for backend '{semantic_backend}': {err}")
            st.info(
                "Install required dependencies (`pip install -e '.[nlp]'`) and retry. "
                "No fallback is used."
            )
            return

        st.session_state["pair_rows"] = pair_rows
        st.session_state["matrix_header"] = matrix_header
        st.session_state["predicted_matrix_rows"] = matrix_rows
        st.session_state["mapping_overrides"] = []
        st.session_state["mapping_reason_drafts"] = {}
        st.session_state["matrix_editor_version"] = st.session_state.get("matrix_editor_version", 0) + 1

    if "pair_rows" not in st.session_state:
        return

    pair_rows: list[dict[str, str]] = st.session_state["pair_rows"]
    matrix_header: list[str] = st.session_state["matrix_header"]
    po_ids = matrix_header[1:]
    predicted = matrix_from_rows(matrix_header, st.session_state["predicted_matrix_rows"])
    overrides = st.session_state.get("mapping_overrides", [])

    # Reviewed matrix (predicted + faculty overrides) is what Stage 2 consumes.
    reviewed = apply_overrides(predicted, overrides)
    matrix_rows = matrix_to_rows(reviewed, po_ids)
    st.session_state["matrix_rows"] = matrix_rows
    st.session_state["matrix_csv"] = _csv_from_matrix(matrix_header, matrix_rows)
    overridden_cells = {(o.co_id, o.po_id) for o in overrides}
    override_by_cell = {(o.co_id, o.po_id): o for o in overrides}

    st.markdown(_matrix_html(matrix_header, matrix_rows, overridden_cells), unsafe_allow_html=True)
    st.caption(
        "Color scale: 0=red, 1=yellow, 2=blue, 3=green. "
        "Cells marked * were changed by faculty review; Stage 2 uses this reviewed matrix."
    )

    co_ids = sorted({row["co_id"] for row in pair_rows})
    pair_po_ids = sorted({row["po_id"] for row in pair_rows})

    left, right = st.columns(2)
    with left:
        selected_co = st.selectbox("Select CO", co_ids)
    with right:
        selected_po = st.selectbox("Select PO", pair_po_ids)

    selected = next(
        (row for row in pair_rows if row["co_id"] == selected_co and row["po_id"] == selected_po),
        None,
    )

    st.subheader("Pair Details")
    if selected is not None:
        st.write(f"**CO ({selected['co_id']}):** {selected['co_text']}")
        st.write(f"**PO ({selected['po_id']}):** {selected['po_text']}")
        st.write(f"**Predicted strength:** {selected['predicted_strength']}")
        st.info(f"**Why this mapping:** {selected.get('reasoning', 'N/A')}")
        ov = override_by_cell.get((selected["co_id"], selected["po_id"]))
        if ov is not None:
            who = f" by {ov.reviewer}" if ov.reviewer else ""
            st.warning(
                f"**Faculty review{who}:** changed {ov.predicted_strength} → {ov.final_strength} "
                f"({ov.category}). {ov.reason}"
            )
        with st.expander("Technical scores"):
            st.write(f"**Confidence:** {selected.get('confidence', 'N/A')}")
            st.write(f"**Semantic method used:** {selected.get('semantic_method', 'N/A')}")
            st.write(f"**Explanation:** {selected.get('explanation', 'N/A')}")

    _render_mapping_review(predicted, reviewed, po_ids, pair_rows)

    annotated = annotate_pair_rows(pair_rows, st.session_state.get("mapping_overrides", []))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "Export Pair Predictions CSV",
            data=_csv_from_rows(annotated),
            file_name="pair_predictions.csv",
            mime="text/csv",
        )
    with c2:
        st.download_button(
            "Export Reviewed Matrix CSV",
            data=st.session_state["matrix_csv"],
            file_name="matrix.csv",
            mime="text/csv",
        )
    st.download_button(
        "Export training labels CSV (for scripts/train_mapper.py)",
        data=_csv_from_rows(
            labelled_pairs_from_review(annotated, str(st.session_state.get("cqi_course_id") or "course"))
        ),
        file_name="labelled_pairs.csv",
        mime="text/csv",
        help="The reviewed matrix in long format: one row per CO-PO pair with the final level. "
        "Collect these across courses to train and test the DistilBERT mapper.",
        key="dl_training_labels",
    )
    with c3:
        st.download_button(
            "Export Faculty Overrides CSV",
            data=overrides_to_csv(st.session_state.get("mapping_overrides", [])),
            file_name="mapping_overrides.csv",
            mime="text/csv",
        )


def _render_mapping_review(predicted, reviewed, po_ids: list[str], pair_rows: list[dict[str, str]]) -> None:
    """Editable matrix + required reason per changed cell."""
    st.subheader("Review & edit mapping")
    st.write(
        "Change any cell below, give a reason for each change, then **Save review**. "
        "The predicted matrix is kept unchanged; only the reviewed matrix flows into Stage 2."
    )
    version = st.session_state.get("matrix_editor_version", 0)

    r1, r2 = st.columns(2)
    with r1:
        reviewer = st.text_input("Reviewer name", key="mapping_reviewer")
    with r2:
        upload = st.file_uploader(
            "Re-apply saved overrides (mapping_overrides.csv)", type=["csv"], key="mapping_overrides_upload"
        )
    if upload is not None and st.session_state.get("_mapping_ov_fid") != upload.file_id:
        try:
            loaded = overrides_from_csv(decode_text_bytes(upload.getvalue(), source=upload.name or "overrides"))
        except (ValueError, KeyError) as err:
            st.error(f"Could not read overrides: {err}")
        else:
            known = [o for o in loaded if o.co_id in predicted and o.po_id in predicted[o.co_id]]
            st.session_state["mapping_overrides"] = known
            st.session_state["_mapping_ov_fid"] = upload.file_id
            st.session_state["matrix_editor_version"] = version + 1
            skipped = len(loaded) - len(known)
            note = f" ({skipped} skipped: CO/PO not in this run)" if skipped else ""
            st.success(f"Applied {len(known)} override(s){note}.")
            st.rerun()

    editor_rows = [{"co_id": co, **{po: int(cells[po]) for po in po_ids}} for co, cells in reviewed.items()]
    column_config = {"co_id": st.column_config.TextColumn("CO", disabled=True)}
    for po in po_ids:
        column_config[po] = st.column_config.SelectboxColumn(po, options=[0, 1, 2, 3], required=True)
    edited_rows = st.data_editor(
        editor_rows,
        key=f"matrix_editor_v{version}",
        num_rows="fixed",
        width="stretch",
        column_config=column_config,
    )
    edited = {str(r["co_id"]): {po: int(r[po]) for po in po_ids} for r in edited_rows}

    changes = diff_matrices(predicted, edited)
    if not changes:
        st.caption("No changes from the predicted matrix.")
        if st.session_state.get("mapping_overrides"):
            if st.button("Save review", key="save_mapping_review_clear"):
                st.session_state["mapping_overrides"] = []
                st.rerun()
        return

    existing = {(o.co_id, o.po_id): o for o in st.session_state.get("mapping_overrides", [])}
    drafts: dict = st.session_state.setdefault("mapping_reason_drafts", {})
    reasoning_by_cell = {(r["co_id"], r["po_id"]): r.get("reasoning", "") for r in pair_rows}
    reason_rows = []
    for co, po, old, new in changes:
        prev = existing.get((co, po))
        draft = drafts.get((co, po))
        default_cat = OVERRIDE_CATEGORIES[0] if new > old else OVERRIDE_CATEGORIES[1]
        reason_rows.append(
            {
                "CO": co,
                "PO": po,
                "Predicted": old,
                "New": new,
                "Category": draft[0] if draft else (prev.category if prev else default_cat),
                "Reason": draft[1] if draft else (prev.reason if prev else ""),
                "System reasoning": reasoning_by_cell.get((co, po), ""),
            }
        )
    st.markdown(f"**{len(changes)} changed cell(s), reason required for each:**")
    edited_reasons = st.data_editor(
        reason_rows,
        key=f"mapping_reason_editor_v{version}_{len(changes)}_{hash(tuple(changes))}",
        num_rows="fixed",
        width="stretch",
        column_config={
            "CO": st.column_config.TextColumn(disabled=True),
            "PO": st.column_config.TextColumn(disabled=True),
            "Predicted": st.column_config.NumberColumn(disabled=True),
            "New": st.column_config.NumberColumn(disabled=True),
            "Category": st.column_config.SelectboxColumn(options=list(OVERRIDE_CATEGORIES), required=True),
            "Reason": st.column_config.TextColumn(required=True, width="large"),
            "System reasoning": st.column_config.TextColumn(disabled=True, width="large"),
        },
    )

    reasons = {
        (str(r["CO"]), str(r["PO"])): (str(r.get("Category") or ""), str(r.get("Reason") or ""))
        for r in edited_reasons
    }
    drafts.update(reasons)  # keep typed reasons if another cell is edited before saving

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Save review", type="primary", key="save_mapping_review"):
            try:
                saved = build_overrides(
                    predicted,
                    edited,
                    reasons,
                    reviewer=reviewer,
                    previous=st.session_state.get("mapping_overrides", []),
                )
            except ValueError as err:
                st.error(str(err))
            else:
                st.session_state["mapping_overrides"] = saved
                st.success(f"Saved {len(saved)} override(s). Stage 2 now uses the reviewed matrix.")
                st.rerun()
    with b2:
        if st.button("Revert to predicted matrix", key="revert_mapping_review"):
            st.session_state["mapping_overrides"] = []
            st.session_state["mapping_reason_drafts"] = {}
            st.session_state["matrix_editor_version"] = version + 1
            st.rerun()
    if {
        (o.co_id, o.po_id, o.final_strength) for o in st.session_state["mapping_overrides"]
    } != {(c, p, n) for c, p, _, n in changes}:
        st.caption("Unsaved changes: Stage 2 still uses the last saved review until you click Save review.")


def _render_non_attainment(rows) -> None:
    """Why each missed CO / PO was not achieved, from Internal / External / Indirect."""
    st.markdown("### Reason for non-attainment")
    if not rows:
        st.success("Every CO and PO reached its target — no non-attainment to explain.")
        return
    st.caption(
        "Where the marks were lost is exact arithmetic (each input's weighted shortfall "
        "below the required level). The reason is an assumption from the decision tree, "
        "shown with the evidence it rests on, for faculty to confirm or override below."
    )
    for r in rows:
        with st.expander(
            f"❌ {r.level} {r.outcome_id}: {r.attained:.2f} vs target {r.target:.2f} "
            f"(gap {r.gap:.2f}) — {r.assumed_reason}"
        ):
            if r.level == "CO":
                st.write(
                    f"**Inputs:** Internal {r.internal} · External {r.external} · "
                    f"Direct {r.direct} · Indirect {r.indirect}"
                )
            st.write(f"**Main cause:** {r.main_cause}")
            st.write(f"**Loss by input:** {r.loss_breakdown}")
            st.write(f"**Severity:** slab {r.slab}. {r.severity}")
            st.write(f"**Assumed reason:** {r.reason_code} {r.assumed_reason}")
            st.write(f"**Assumption:** {r.assumption}")
            st.write(f"**Cheapest single fix:** {r.cheapest_fix}")
            st.write("**Suggested actions:**")
            codes = r.action_codes.split(", ")
            for i, action in enumerate(r.suggested_actions.split(" | ")):
                st.write(f"- **{codes[i] if i < len(codes) else ''}** {action}")
            st.caption("Decision path: " + r.decision_path)
    st.download_button(
        "Export Non-Attainment Reasons CSV",
        data=report_to_csv(rows),
        file_name="non_attainment_reasons.csv",
        mime="text/csv",
        key="dl_non_attainment",
    )


def _render_diagnosis(diagnosis) -> None:
    """Render the deterministic root-cause analysis for missed CO/PO targets."""
    st.markdown("### Why did targets miss? (root-cause diagnosis)")
    missed_cos = diagnosis.missed_cos
    missed_pos = diagnosis.missed_pos

    if not missed_cos and not missed_pos:
        st.success("All COs and POs met their target levels — nothing to diagnose.")
        return

    st.caption(
        "Deterministic decomposition of each miss: the weakest input / the CO that "
        "drags the PO down most, plus the cheapest single change that reaches target."
    )

    if missed_pos:
        st.markdown("**Missed POs**")
        for exp in missed_pos:
            with st.expander(f"❌ {exp.po_id} — gap {exp.gap:.2f} (scaled {exp.scaled:.2f} / target {exp.target:.2f})"):
                st.write(exp.reason)
                st.dataframe(
                    [
                        {
                            "CO": c.co_id,
                            "mapping": c.map_strength,
                            "weight %": round(c.weight_share * 100, 1),
                            "CO final": c.co_final,
                            "drag (scaled)": c.drag_scaled,
                        }
                        for c in exp.contributions
                    ],
                    width="stretch",
                )
                if exp.levers:
                    st.caption(
                        "Cheapest fixes (raise a CO's final attainment to this value): "
                        + ", ".join(f"{lv.name}→{lv.needed:.2f}" for lv in exp.levers[:3])
                    )

    if missed_cos:
        st.markdown("**Missed COs**")
        for exp in missed_cos:
            with st.expander(f"❌ {exp.co_id} — gap {exp.gap:.2f} (scaled {exp.scaled:.2f} / target {exp.target:.2f})"):
                st.write(exp.reason)
                st.dataframe(
                    [{"component": k, "value": v} for k, v in exp.components.items()],
                    width="stretch",
                )
                if exp.levers:
                    st.caption(
                        "Single-input fixes: "
                        + ", ".join(f"{lv.name} {lv.current:.2f}→{lv.needed:.2f}" for lv in exp.levers)
                    )


def _db_rows(include_demo: bool = True) -> list[dict]:
    """All CQI records from the SQLite store (empty list if it cannot be read)."""
    try:
        conn = cqi_store.connect()
        try:
            return cqi_store.fetch_rows(conn, include_demo=include_demo)
        finally:
            conn.close()
    except Exception as err:  # noqa: BLE001 - never let storage break the analysis UI
        st.warning(f"CQI database unavailable: {err}")
        return []


def _db_faculty_records(rows: list[dict]) -> list:
    """Faculty-labelled CO rows from the database as training records."""
    out = []
    for r in rows:
        if r.get("level") != "CO" or r.get("is_demo") or not r.get("faculty_reason") or r.get("ma") is None:
            continue
        out.append(
            ActionPlanRecord(
                course_id=r["course_id"],
                level="CO",
                outcome_id=r["outcome_id"],
                ma=r["ma"],
                ea=r["ea"],
                indirect=r["indirect"],
                final=float(r["final"] or 0.0),
                target=float(r["target"] or 0.0),
                gap=float(r["gap"] or 0.0),
                weakest=r.get("weakest") or "",
                suggested_reason=r.get("rule_reason") or "",
                reason=r["faculty_reason"],
                reasoning_text=r.get("reasoning_text") or "",
                action_plan=r.get("action_plan") or "",
                academic_year=r["academic_year"],
                semester=r["semester"],
                course_type=r.get("course_type") or "",
                bloom_level=r.get("bloom_level") or "",
                map_strength=r.get("map_strength"),
                class_size=r.get("class_size"),
                prev_attained=cqi_learning.prev_attained(rows, r["course_id"], r["outcome_id"], r),
                action_code=r.get("action_code") or "",
                responsible=r.get("responsible") or "",
                review_date=r.get("review_date") or "",
            )
        )
    return out


def _run_context(level: str, outcome_id: str, course_label: str, db_rows: list[dict]) -> dict:
    """Term key + context fields for one outcome of the current Stage 2 run."""
    run = st.session_state.get("stage2_run", {})
    term = {"academic_year": run.get("academic_year", ""), "semester": run.get("semester", "")}
    prev = None
    if level == "CO":
        prev = cqi_learning.prev_attained(db_rows, course_label, outcome_id, term)
    return {
        **term,
        "course_type": run.get("course_type", ""),
        "class_size": run.get("class_size"),
        "bloom_level": run.get("bloom_by_co", {}).get(outcome_id, "") if level == "CO" else "",
        "map_strength": run.get("map_by_co", {}).get(outcome_id) if level == "CO" else None,
        "prev_attained": prev,
    }


def _context_of(extra: dict) -> Context:
    return Context(
        course_type=extra.get("course_type", ""),
        bloom_level=extra.get("bloom_level", ""),
        map_strength=extra.get("map_strength"),
        class_size=extra.get("class_size"),
        prev_attained=extra.get("prev_attained"),
    )


def _reason_selectbox(key: str, default_reason: str) -> str:
    options = REASON_ORDER
    labels = {rid: REASON_TAXONOMY[rid].label for rid in options}
    index = options.index(default_reason) if default_reason in options else 0
    return st.selectbox(
        "Reason (confirm or override)",
        options,
        index=index,
        format_func=lambda rid: labels[rid],
        key=key,
    )


def _save_action_plan_record(record) -> None:
    existing = st.session_state.get("action_plan_records", [])
    st.session_state["action_plan_records"] = merge_records(existing, [record])


def _render_one_action_plan(
    exp, level: str, course_label: str, suggestion, ml_model, db_rows: list[dict], followups
) -> None:
    outcome_id = exp.co_id if level == "CO" else exp.po_id
    key_base = f"ap_{course_label}_{level}_{outcome_id}"
    extra = _run_context(level, outcome_id, course_label, db_rows)
    course_type = extra["course_type"]
    with st.expander(f"📋 {outcome_id} — {REASON_TAXONOMY[suggestion.reason_id].label}"):
        st.markdown("**Decision path (expert tree):**")
        for step in suggestion.decision_path:
            st.write(f"→ {step}")

        if ml_model is not None and level == "CO":
            predicted = predict_reason(ml_model, exp, _context_of(extra))
            if predicted is not None:
                reason_id, probability = predicted
                agrees = reason_id == suggestion.reason_id
                st.caption(
                    f"🤖 Learned tree predicts: **{REASON_TAXONOMY.get(reason_id, REASON_TAXONOMY['other']).label}** "
                    f"(p={probability:.0%}) — "
                    + ("agrees with the expert tree." if agrees else "differs from the expert tree; decide which fits.")
                )

        reason_id = _reason_selectbox(f"{key_base}_reason", suggestion.reason_id)
        st.caption(REASON_TAXONOMY[reason_id].description)
        reasoning_text = st.text_area(
            "Reasoning (why did this outcome miss?)",
            value="",
            placeholder="e.g. Unit 3 & 4 were compressed after the mid-term reschedule; "
            "internal Q3 mapped to this CO was above Bloom level taught.",
            key=f"{key_base}_why",
        )
        if level == "CO" and extra["prev_attained"] is not None:
            st.caption(f"Previous offering of this CO attained {extra['prev_attained']:.2f}.")
        if level == "CO":
            query = {
                "ma": exp.components.get("MA"), "ea": exp.components.get("EA"),
                "indirect": exp.components.get("Indirect"), "course_type": course_type,
                "bloom_level": extra["bloom_level"],
            }
            recs = cqi_learning.recommend_actions(query, followups)
            if recs:
                st.caption(
                    "📚 In similar past cases: "
                    + "; ".join(
                        f"{action_label(r.action)} improved {r.improved}/{r.similar_cases} "
                        f"(avg {r.mean_change:+.2f})"
                        for r in recs[:3]
                    )
                )
        chosen_codes = st.multiselect(
            "Action code(s)",
            options=list(ACTION_CATALOG),
            default=list(REASON_ACTION_CODES.get(reason_id, ("A99",))),
            format_func=action_label,
            key=f"{key_base}_codes_{reason_id}",
        )
        default_actions = "\n".join(
            f"- {ACTION_CATALOG[c].text(course_type)}" for c in chosen_codes
        )
        action_plan = st.text_area(
            "Action plan (how will it be fixed?)",
            value=default_actions,
            key=f"{key_base}_plan_{reason_id}_{'-'.join(chosen_codes)}",
        )
        f1, f2 = st.columns(2)
        with f1:
            responsible = st.text_input("Responsible faculty", key=f"{key_base}_resp")
        with f2:
            review_date = st.text_input("Review date", placeholder="YYYY-MM-DD", key=f"{key_base}_review")
        if st.button("Save reasoning & action plan", key=f"{key_base}_save"):
            maker = record_from_co if level == "CO" else record_from_po
            record = maker(
                exp,
                course_id=course_label,
                suggested_reason=suggestion.reason_id,
                reason=reason_id,
                reasoning_text=reasoning_text,
                action_plan=action_plan,
                action_code=", ".join(chosen_codes),
                responsible=responsible,
                review_date=review_date,
                **extra,
            )
            _save_action_plan_record(record)
            st.success(f"Recorded {level} {outcome_id} ({REASON_TAXONOMY[reason_id].label}).")


def _render_action_plans(diagnosis, course_label: str) -> None:
    st.markdown("### Reasoning & CQI action plans")
    st.caption(
        "For every missed outcome, an expert decision tree proposes the likely reason and a "
        "corrective action plan; confirm or override it and save. Saved records become the "
        "labelled dataset the learned (ML) decision tree trains on. With no labels yet, the "
        "ML tree bootstraps from exemplars distilled from the expert rules — it works from "
        "the very first run and adapts as your confirmations accumulate."
    )

    suggestions = suggest_for_course(diagnosis)
    records = st.session_state.get("action_plan_records", [])
    db_rows = _db_rows()
    real_rows = [r for r in db_rows if not r.get("is_demo")]
    include_demo = st.session_state.get("cqi_include_demo", True)
    followups = cqi_learning.link_outcomes(db_rows if include_demo else real_rows)

    # Learned tree: bootstrapped from expert-rule exemplars until enough
    # faculty labels exist, then trained on faculty labels alone. Labels saved
    # in the CQI database in earlier sessions count too (demo rows never do).
    training_records = merge_records(_db_faculty_records(real_rows), records)
    ml_model, ml_message = train_reason_tree(training_records)
    st.session_state["stage2_ml_model"] = ml_model

    if not suggestions:
        st.success("No missed outcomes — nothing needs an action plan for this course.")
    else:
        missed_cos = {e.co_id: e for e in diagnosis.missed_cos}
        missed_pos = {e.po_id: e for e in diagnosis.missed_pos}

        if st.button(
            f"✅ Accept all {len(suggestions)} suggested reason(s) & action plans",
            key=f"ap_accept_all_{course_label}",
            help="Records every missed outcome with the expert tree's suggested reason and "
            "action template in one click — the fastest way to build the labelled dataset. "
            "You can still edit and re-save individual outcomes afterwards.",
        ):
            new_records = []
            for (level, outcome_id), suggestion in suggestions.items():
                exp = missed_cos.get(outcome_id) if level == "CO" else missed_pos.get(outcome_id)
                if exp is None:
                    continue
                maker = record_from_co if level == "CO" else record_from_po
                extra = _run_context(level, outcome_id, course_label, db_rows)
                acts = actions_for(suggestion.reason_id, extra["course_type"])
                new_records.append(
                    maker(
                        exp,
                        course_id=course_label,
                        suggested_reason=suggestion.reason_id,
                        reason=suggestion.reason_id,
                        reasoning_text="; ".join(suggestion.decision_path),
                        action_plan="\n".join(f"- {text}" for _, text in acts),
                        action_code=", ".join(code for code, _ in acts),
                        **extra,
                    )
                )
            st.session_state["action_plan_records"] = merge_records(records, new_records)
            st.success(f"Recorded {len(new_records)} outcome(s) with their suggested reasons.")
            st.rerun()

        for (level, outcome_id), suggestion in suggestions.items():
            exp = missed_cos.get(outcome_id) if level == "CO" else missed_pos.get(outcome_id)
            if exp is not None:
                _render_one_action_plan(
                    exp, level, course_label, suggestion, ml_model, db_rows, followups
                )

    st.markdown("**Recorded action plans**")
    if records:
        st.dataframe(
            [
                {
                    "course": r.course_id,
                    "level": r.level,
                    "outcome": r.outcome_id,
                    "reason": REASON_TAXONOMY.get(r.reason, REASON_TAXONOMY["other"]).label,
                    "suggested": REASON_TAXONOMY.get(
                        r.suggested_reason, REASON_TAXONOMY["other"]
                    ).label,
                    "actions": r.action_code,
                    "reasoning": (r.reasoning_text or "")[:80],
                    "action plan": (r.action_plan or "")[:80],
                    "responsible": r.responsible,
                    "review": r.review_date,
                }
                for r in records
            ],
            width="stretch",
        )
        st.download_button(
            "Download action-plan records (CSV)",
            data=records_to_csv(records),
            file_name="action_plan_records.csv",
            mime="text/csv",
        )
    else:
        st.info("No action plans recorded yet in this session.")

    upload = st.file_uploader(
        "Load previously saved records (CSV) to keep training the learned tree across sessions",
        type=["csv"],
        key="ap_upload",
    )
    if upload is not None and st.session_state.get("_ap_upload_fid") != upload.file_id:
        loaded = records_from_csv(decode_text_bytes(upload.getvalue()))
        st.session_state["action_plan_records"] = merge_records(records, loaded)
        st.session_state["_ap_upload_fid"] = upload.file_id
        st.success(f"Merged {len(loaded)} record(s); total now {len(st.session_state['action_plan_records'])}.")
        st.rerun()

    stage_labels = {
        "bootstrapped": "Stage 0 · bootstrapped from expert rules",
        "hybrid": "Stage 1 · hybrid (faculty labels + expert exemplars)",
        "faculty": "Stage 2 · trained on faculty labels",
    }
    stage_suffix = f" — {stage_labels.get(ml_model.stage, ml_model.stage)}" if ml_model else ""
    with st.expander(f"🌳 Learned decision tree (ML){stage_suffix}"):
        if ml_model is None:
            st.info(ml_message)
        else:
            st.write(f"Model status: {ml_message}")
            if ml_model.stage != "faculty":
                st.progress(
                    min(1.0, ml_model.n_faculty / MIN_TRAIN_SAMPLES),
                    text=f"{ml_model.n_faculty}/{MIN_TRAIN_SAMPLES} faculty labels toward "
                    "a fully faculty-trained model",
                )
            st.write(
                "Class counts: "
                + ", ".join(
                    f"{REASON_TAXONOMY.get(c, REASON_TAXONOMY['other']).label}: {n}"
                    for c, n in ml_model.class_counts.items()
                )
            )
            st.caption(
                "Learned rules (features: MA/EA/Indirect attainment, final, gap, which input is "
                "weakest, plus context: course type, Bloom level, mapping strength, class size, "
                "previous attainment; -1 = unknown). Every prediction follows these branches:"
            )
            st.code(ml_model.rules_text, language="text")


def _render_save_run() -> None:
    """Persist the current Stage 2 run (all COs/POs + faculty decisions) to SQLite."""
    run = st.session_state.get("stage2_run")
    diagnosis = st.session_state.get("diagnosis")
    if not run or diagnosis is None:
        return
    course_label = st.session_state.get("diagnosis_course", "course")
    st.markdown("### Save to the CQI database")
    st.caption(
        f"Saves every CO and PO of **{course_label}**, {run['academic_year']} semester "
        f"{run['semester']}, with the reasons and actions recorded above. Next time this "
        "course is run, the app compares the results and marks each action as worked or not."
    )
    if not run["academic_year"] or not run["semester"]:
        st.warning("Enter the academic year and semester under Course details, then run again.")
        return
    if st.button("💾 Save this run to the CQI database", key="save_run_db"):
        suggestions = suggest_for_course(diagnosis)
        ml_model = st.session_state.get("stage2_ml_model")
        db_rows = _db_rows()
        ml_reasons = {}
        if ml_model is not None:
            for exp in diagnosis.missed_cos:
                extra = _run_context("CO", exp.co_id, course_label, db_rows)
                predicted = predict_reason(ml_model, exp, _context_of(extra))
                if predicted is not None:
                    ml_reasons[exp.co_id] = predicted[0]
        rows = cqi_store.rows_from_run(
            academic_year=run["academic_year"],
            semester=run["semester"],
            course_id=course_label,
            course_type=run["course_type"],
            class_size=run["class_size"],
            co_results=run["co_results"],
            po_results=run["po_results"],
            diagnosis=diagnosis,
            config=run["config"],
            suggestions=suggestions,
            bloom_by_co=run["bloom_by_co"],
            map_strength_by_co=run["map_by_co"],
            ml_reasons=ml_reasons,
            action_records=st.session_state.get("action_plan_records", []),
        )
        try:
            conn = cqi_store.connect()
            try:
                saved = cqi_store.upsert_rows(conn, rows)
            finally:
                conn.close()
        except Exception as err:  # noqa: BLE001
            st.error(f"Could not save: {err}")
        else:
            missed = sum(1 for r in rows if not r["achieved"])
            labelled = sum(1 for r in rows if r["faculty_reason"])
            st.success(
                f"Saved {saved} outcome(s): {missed} not attained, {labelled} with a recorded "
                "reason/action. See the CQI History tab."
            )


def _render_systemic_drivers() -> None:
    """Cross-course driver analysis built up from each course you run."""
    store = st.session_state.get("co_observations_by_course", {})
    all_obs = [o for rows in store.values() for o in rows]
    n_courses = len(store)

    st.markdown("### Systemic drivers across analysed courses (experimental)")
    st.caption(
        "Builds a dataset from every course you run here, then ranks which input "
        "(internal MA, external EA, indirect) most tracks with missed CO targets. "
        "This is the interpretable, small-data ML layer — directional, not a verdict."
    )

    if n_courses < 2 or len(all_obs) < 6:
        st.info(
            f"Analysed {n_courses} course(s), {len(all_obs)} CO rows so far. "
            "Run at least 2 courses (≥6 CO rows) to unlock driver analysis. "
            "Tip: set distinct Course IDs below before each run so they don't overwrite."
        )
        return

    scores = rank_drivers(all_obs)
    for line in summarize_drivers(scores, len(all_obs)):
        st.write(f"- {line}")
    st.dataframe(
        [
            {
                "feature": s.feature,
                "corr. with miss": s.correlation,
                "mean (met)": s.mean_when_met,
                "mean (missed)": s.mean_when_missed,
                "direction": s.direction,
            }
            for s in scores
        ],
        width="stretch",
    )


def _attainment_tab() -> None:
    st.subheader("Stage 2 — Attainment Analysis")
    st.write(
        "Fill the CO table with MA (Internal) / EA (End-Semester) / Indirect values, pick the "
        "weight splits and target level, then run. The mapping matrix from Stage 1 provides the "
        "CO list and the PO/PSO columns."
    )

    with st.sidebar:
        st.header("Stage 2 Inputs")
        matrix_upload = st.file_uploader(
            "Optional: Upload Mapping Matrix CSV",
            type=["csv"],
            key="matrix_upload",
            help="If omitted, Stage 2 uses the Stage 1 matrix from this app session.",
        )
        prefill_upload = st.file_uploader(
            "Optional: Pre-fill CO Attainment (CSV or JSON)",
            type=TABULAR_UPLOAD_TYPES,
            key="co_att_prefill",
            help="Columns: co_id, ma_attainment, ea_attainment, indirect_attainment. "
            "Values populate the editable table below; you can still edit them.",
        )

    if matrix_upload is not None:
        matrix_csv = decode_text_bytes(matrix_upload.getvalue(), source=matrix_upload.name or "matrix upload")
    else:
        matrix_csv = st.session_state.get("matrix_csv")

    if matrix_csv is None:
        st.info("No mapping matrix available. Run Stage 1 first, or upload a matrix CSV in the sidebar.")
        return

    _matrix_header, matrix_body = _read_matrix_from_string(matrix_csv)
    co_ids = [row[0] for row in matrix_body]

    table_key = "co_attainment_table"
    version_key = "co_editor_version"

    if st.session_state.get("co_attainment_ids") != co_ids:
        prior = {row["co_id"]: row for row in st.session_state.get(table_key, [])}
        st.session_state[table_key] = [
            prior.get(cid, {"co_id": cid, "MA": 0.0, "EA": 0.0, "Indirect": 0.0})
            for cid in co_ids
        ]
        st.session_state["co_attainment_ids"] = co_ids
        st.session_state[version_key] = st.session_state.get(version_key, 0) + 1

    if prefill_upload is not None and st.session_state.get("_prefill_fid") != prefill_upload.file_id:
        prefill_error: str | None = None
        loaded: list[COAttainmentInput] = []
        try:
            suffix = _upload_suffix(prefill_upload)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(prefill_upload.getvalue())
                tmp_name = tf.name
            try:
                loaded = load_co_attainment_input(tmp_name)
            finally:
                Path(tmp_name).unlink(missing_ok=True)
        except (ValueError, KeyError) as err:
            prefill_error = str(err)

        if prefill_error is not None:
            st.error(f"Prefill failed: {prefill_error}")
        else:
            by_id = {item.co_id: item for item in loaded}
            new_rows = []
            for row in st.session_state[table_key]:
                item = by_id.get(row["co_id"])
                if item is None:
                    new_rows.append(row)
                else:
                    new_rows.append(
                        {
                            "co_id": row["co_id"],
                            "MA": item.ma_attainment,
                            "EA": item.ea_attainment,
                            "Indirect": item.indirect_attainment,
                        }
                    )
            st.session_state[table_key] = new_rows
            st.session_state["_prefill_fid"] = prefill_upload.file_id
            st.session_state[version_key] = st.session_state.get(version_key, 0) + 1
            st.rerun()

    st.markdown("### CO Attainment (edit values per CO)")
    edited = st.data_editor(
        st.session_state[table_key],
        key=f"co_editor_v{st.session_state.get(version_key, 0)}",
        num_rows="fixed",
        width="stretch",
        column_config={
            "co_id": st.column_config.TextColumn("CO", disabled=True),
            "MA": st.column_config.NumberColumn(
                "MA (Internal)", min_value=0.0, max_value=1.0, step=0.0001, format="%.4f"
            ),
            "EA": st.column_config.NumberColumn(
                "EA (End-Semester)", min_value=0.0, max_value=1.0, step=0.0001, format="%.4f"
            ),
            "Indirect": st.column_config.NumberColumn(
                "Indirect", min_value=0.0, max_value=1.0, step=0.0001, format="%.4f"
            ),
        },
    )
    st.session_state[table_key] = edited

    st.download_button(
        "Download CO Attainment Template (CSV)",
        data=_co_attainment_template_csv(co_ids),
        file_name="co_attainment_template.csv",
        mime="text/csv",
    )

    st.markdown("### Course details")
    st.caption(
        "These identify the run in the CQI database (year + semester + course + CO) and give "
        "the reasoning its context: practical courses get lab-specific actions."
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.text_input("Course code", value="Course1", key="cqi_course_id")
    with k2:
        st.text_input("Academic year", value="2026-27", key="cqi_year")
    with k3:
        st.text_input("Semester", value="1", key="cqi_semester")
    with k4:
        st.selectbox("Course type", list(COURSE_TYPES), key="cqi_course_type")
    with k5:
        st.number_input("Class size", min_value=0, value=60, step=1, key="cqi_class_size")

    st.markdown("### Weights & Target")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        ma_weight = st.number_input(
            "MA weight", min_value=0.0, max_value=1.0, value=0.4, step=0.05, key="ma_weight"
        )
        st.caption(f"EA weight = {1 - ma_weight:.2f}")
    with col_b:
        direct_weight = st.number_input(
            "Direct weight", min_value=0.0, max_value=1.0, value=0.8, step=0.05, key="direct_weight"
        )
        st.caption(f"Indirect weight = {1 - direct_weight:.2f}")
    with col_c:
        target_level = st.number_input(
            "Target level (scaled 0–3)",
            min_value=0.0,
            max_value=3.0,
            value=1.4,
            step=0.1,
            key="target_level",
        )

    if st.button("Run Attainment Analysis", type="primary"):
        try:
            co_inputs = [
                COAttainmentInput(
                    co_id=str(row["co_id"]),
                    ma_attainment=float(row.get("MA") or 0.0),
                    ea_attainment=float(row.get("EA") or 0.0),
                    indirect_attainment=float(row.get("Indirect") or 0.0),
                )
                for row in edited
            ]
        except (TypeError, ValueError) as err:
            st.error(f"Invalid value in CO attainment table: {err}")
            return

        config = WeightConfig(
            ma_weight=float(ma_weight),
            ea_weight=float(1 - ma_weight),
            direct_weight=float(direct_weight),
            indirect_weight=float(1 - direct_weight),
            co_target_level=float(target_level),
            po_target_level=float(target_level),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            matrix_path = tmp_path / "matrix.csv"
            matrix_path.write_text(matrix_csv)
            mapping = load_mapping_matrix(str(matrix_path))

            out_dir = tmp_path / "attainment_out"
            paths = run_attainment_analysis_from_objects(
                co_inputs, mapping, config, str(out_dir)
            )

            co_summary = _read_csv_rows(paths["co_summary"])
            po_summary = _read_csv_rows(paths["po_summary"])
            target_summary = _read_csv_rows(paths["target_achievement"])
            course_summary = json.loads(paths["course_summary"].read_text())

        # Deterministic root-cause diagnosis for any missed target.
        co_results = compute_co_attainment(co_inputs, config)
        po_results = compute_po_attainment(co_results, mapping, config)
        diagnosis = diagnose_course(co_results, po_results, mapping, config)
        course_type = str(st.session_state.get("cqi_course_type") or "")
        st.session_state["non_attainment_rows"] = build_non_attainment_report(
            diagnosis, config, {r.co_id: r.direct_attainment for r in co_results}, course_type
        )

        # Context features: Bloom level of each CO (from Step 1 texts) and the
        # mean strength of its mapping row.
        co_texts = {r["co_id"]: r["co_text"] for r in st.session_state.get("pair_rows", [])}
        bloom_by_co = {}
        for r in co_results:
            if r.co_id in co_texts:
                norm = normalize_text(co_texts[r.co_id])
                bloom_by_co[r.co_id] = detect_bloom(token_set(norm), text=norm)
        map_by_co = {}
        for co_id, cells in mapping.items():
            strengths = [int(v) for v in cells.values() if int(v or 0) > 0]
            if strengths:
                map_by_co[co_id] = round(sum(strengths) / len(strengths), 2)
        class_size = int(st.session_state.get("cqi_class_size") or 0) or None
        st.session_state["stage2_run"] = {
            "academic_year": str(st.session_state.get("cqi_year") or "").strip(),
            "semester": str(st.session_state.get("cqi_semester") or "").strip(),
            "course_type": course_type,
            "class_size": class_size,
            "co_results": co_results,
            "po_results": po_results,
            "config": config,
            "bloom_by_co": bloom_by_co,
            "map_by_co": map_by_co,
        }

        # Accumulate CO observations across analysed courses for systemic
        # (cross-course) driver analysis. Keyed by course id so re-running a
        # course replaces its earlier rows instead of double-counting.
        course_label = (
            str(st.session_state.get("cqi_course_id") or st.session_state.get("stage2_course_id") or "course").strip()
            or "course"
        )
        store = dict(st.session_state.get("co_observations_by_course", {}))
        store[course_label] = [
            observation_from_co(r, config, course_id=course_label) for r in co_results
        ]
        st.session_state["co_observations_by_course"] = store

        st.session_state["co_summary"] = co_summary
        st.session_state["po_summary"] = po_summary
        st.session_state["target_summary"] = target_summary
        st.session_state["course_summary"] = course_summary
        st.session_state["diagnosis"] = diagnosis
        st.session_state["diagnosis_course"] = course_label

    if "co_summary" not in st.session_state:
        return

    st.markdown("### CO Attainment Summary")
    st.dataframe(st.session_state["co_summary"], width="stretch")

    st.markdown("### PO Attainment Summary")
    st.dataframe(st.session_state["po_summary"], width="stretch")

    st.markdown("### Target Achievement")
    st.dataframe(st.session_state["target_summary"], width="stretch")

    st.markdown("### Course Summary")
    st.json(st.session_state["course_summary"])

    _render_non_attainment(st.session_state.get("non_attainment_rows", []))

    if "diagnosis" in st.session_state:
        _render_diagnosis(st.session_state["diagnosis"])
        _render_action_plans(
            st.session_state["diagnosis"],
            st.session_state.get("diagnosis_course", "course"),
        )

    _render_save_run()

    _render_systemic_drivers()

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Export CO Summary CSV",
            data=_csv_from_rows(st.session_state["co_summary"]),
            file_name="co_attainment_summary.csv",
            mime="text/csv",
        )
    with d2:
        st.download_button(
            "Export PO Summary CSV",
            data=_csv_from_rows(st.session_state["po_summary"]),
            file_name="po_attainment_summary.csv",
            mime="text/csv",
        )
    with d3:
        st.download_button(
            "Export Target Achievement CSV",
            data=_csv_from_rows(st.session_state["target_summary"]),
            file_name="target_achievement.csv",
            mime="text/csv",
        )

    st.markdown("### Push this course forward to Step 3 (Semester)")
    st.caption(
        "Enter a course id and credits, then add to the semester roll-up. "
        "Course PO values flow through on the 0–3 scale."
    )
    p1, p2, p3 = st.columns([2, 1, 1])
    with p1:
        course_id_input = st.text_input("Course ID", value="Course1", key="stage2_course_id")
    with p2:
        credits_input = st.number_input(
            "Credits", min_value=0.0, value=3.0, step=0.5, key="stage2_course_credits"
        )
    with p3:
        st.write("")
        if st.button("Add course to Step 3"):
            po_row = {
                row["po_id"]: float(row["weighted_attainment"])
                for row in st.session_state["po_summary"]
            }
            new_row: dict = {
                "course_id": course_id_input.strip() or "Course",
                "credits": float(credits_input),
                **po_row,
            }
            existing = [
                r for r in st.session_state.get("semester_courses", [])
                if r.get("course_id") != new_row["course_id"]
            ]
            existing.append(new_row)
            st.session_state["semester_courses"] = existing
            st.session_state["semester_courses_version"] = (
                st.session_state.get("semester_courses_version", 0) + 1
            )
            st.success(f"Added '{new_row['course_id']}' (credits {new_row['credits']}) to Step 3.")


def _rows_to_credit_rows(rows: list[dict]) -> list[CreditRow]:
    credit_rows: list[CreditRow] = []
    for row in rows:
        po_values: dict[str, float] = {}
        id_value = ""
        credits_value = 0.0
        for key, value in row.items():
            if key is None:
                continue
            lower = str(key).strip().lower()
            if lower in {"course_id", "semester_id", "id"}:
                id_value = str(value).strip()
            elif lower in {"credits", "credit"}:
                if value not in (None, ""):
                    credits_value = float(value)
            else:
                if value in (None, ""):
                    continue
                try:
                    po_values[str(key).strip()] = float(value)
                except (TypeError, ValueError):
                    continue
        if not id_value:
            continue
        credit_rows.append(CreditRow(id=id_value, credits=credits_value, po_values=po_values))
    return credit_rows


def _aggregate_results_to_rows(values: dict[str, float], level: str) -> list[dict]:
    return [
        {
            "level": level,
            "po_id": po_id,
            "value": round(value, 4),
            "percentage_on_3_scale": round(value * 100 / 3, 2),
        }
        for po_id, value in values.items()
    ]


def _semester_tab() -> None:
    st.subheader("Step 3 — Semester PO Attainment")
    st.write(
        "Roll up course-level PO values into a semester score, credit-weighted. "
        "Courses pushed forward from Step 2 appear here automatically; you can also "
        "edit rows or upload a `course_id, credits, PO1, PO2, ...` CSV."
    )

    with st.sidebar:
        st.header("Step 3 Inputs")
        courses_upload = st.file_uploader(
            "Optional: Upload courses CSV / JSON",
            type=TABULAR_UPLOAD_TYPES,
            key="courses_upload",
            help="Columns: course_id, credits, PO1, PO2, ...",
        )

    if courses_upload is not None and st.session_state.get("_courses_fid") != courses_upload.file_id:
        try:
            suffix = _upload_suffix(courses_upload)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(courses_upload.getvalue())
                tmp_name = tf.name
            try:
                rows = load_credit_rows(tmp_name)
            finally:
                Path(tmp_name).unlink(missing_ok=True)
        except (ValueError, KeyError) as err:
            st.error(f"Upload failed: {err}")
        else:
            st.session_state["semester_courses"] = [
                {"course_id": r.id, "credits": r.credits, **r.po_values} for r in rows
            ]
            st.session_state["_courses_fid"] = courses_upload.file_id
            st.session_state["semester_courses_version"] = (
                st.session_state.get("semester_courses_version", 0) + 1
            )

    courses = st.session_state.get("semester_courses", [])
    if not courses:
        st.info(
            "No courses yet. Run Step 2 and click 'Add course to Step 3', "
            "or upload a courses CSV in the sidebar."
        )
        return

    st.markdown("### Courses in this semester")
    edited = st.data_editor(
        courses,
        key=f"semester_editor_v{st.session_state.get('semester_courses_version', 0)}",
        num_rows="dynamic",
        width="stretch",
    )
    st.session_state["semester_courses"] = edited

    if st.button("Run Semester Aggregation", type="primary"):
        credit_rows = _rows_to_credit_rows(edited)
        if not credit_rows:
            st.error("Need at least one course row with an id and credits.")
            return
        po_values = compute_semester_po(credit_rows)
        st.session_state["semester_po_values"] = po_values
        st.session_state["semester_summary_rows"] = _aggregate_results_to_rows(po_values, "semester")

    if "semester_summary_rows" not in st.session_state:
        return

    st.markdown("### Semester PO Attainment")
    st.dataframe(st.session_state["semester_summary_rows"], width="stretch")
    st.download_button(
        "Export Semester PO CSV",
        data=_csv_from_rows(st.session_state["semester_summary_rows"]),
        file_name="semester_po_attainment.csv",
        mime="text/csv",
    )

    st.markdown("### Push this semester forward to Step 4 (Program)")
    p1, p2, p3 = st.columns([2, 1, 1])
    with p1:
        sem_id = st.text_input("Semester ID", value="Sem1", key="stage3_semester_id")
    with p2:
        sem_credits = st.number_input(
            "Semester credits", min_value=0.0, value=20.0, step=1.0, key="stage3_semester_credits"
        )
    with p3:
        st.write("")
        if st.button("Add semester to Step 4"):
            new_row: dict = {
                "semester_id": sem_id.strip() or "Sem",
                "credits": float(sem_credits),
                **{k: round(v, 4) for k, v in st.session_state["semester_po_values"].items()},
            }
            existing = [
                r for r in st.session_state.get("program_semesters", [])
                if r.get("semester_id") != new_row["semester_id"]
            ]
            existing.append(new_row)
            st.session_state["program_semesters"] = existing
            st.session_state["program_semesters_version"] = (
                st.session_state.get("program_semesters_version", 0) + 1
            )
            st.success(f"Added '{new_row['semester_id']}' to Step 4.")


def _program_tab() -> None:
    st.subheader("Step 4 — Program / Degree PO Attainment")
    st.write(
        "Aggregate semester-level PO values across the program, credit-weighted. "
        "Semesters pushed forward from Step 3 appear here automatically; or upload a "
        "`semester_id, credits, PO1, PO2, ...` CSV."
    )

    with st.sidebar:
        st.header("Step 4 Inputs")
        semesters_upload = st.file_uploader(
            "Optional: Upload semesters CSV / JSON",
            type=TABULAR_UPLOAD_TYPES,
            key="semesters_upload",
            help="Columns: semester_id, credits, PO1, PO2, ...",
        )

    if semesters_upload is not None and st.session_state.get("_semesters_fid") != semesters_upload.file_id:
        try:
            suffix = _upload_suffix(semesters_upload)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(semesters_upload.getvalue())
                tmp_name = tf.name
            try:
                rows = load_credit_rows(tmp_name)
            finally:
                Path(tmp_name).unlink(missing_ok=True)
        except (ValueError, KeyError) as err:
            st.error(f"Upload failed: {err}")
        else:
            st.session_state["program_semesters"] = [
                {"semester_id": r.id, "credits": r.credits, **r.po_values} for r in rows
            ]
            st.session_state["_semesters_fid"] = semesters_upload.file_id
            st.session_state["program_semesters_version"] = (
                st.session_state.get("program_semesters_version", 0) + 1
            )

    semesters = st.session_state.get("program_semesters", [])
    if not semesters:
        st.info(
            "No semesters yet. Run Step 3 and click 'Add semester to Step 4', "
            "or upload a semesters CSV in the sidebar."
        )
        return

    st.markdown("### Semesters in this program")
    edited = st.data_editor(
        semesters,
        key=f"program_editor_v{st.session_state.get('program_semesters_version', 0)}",
        num_rows="dynamic",
        width="stretch",
    )
    st.session_state["program_semesters"] = edited

    if st.button("Run Program Aggregation", type="primary"):
        credit_rows = _rows_to_credit_rows(edited)
        if not credit_rows:
            st.error("Need at least one semester row with an id and credits.")
            return
        po_values = compute_program_po(credit_rows)
        st.session_state["program_summary_rows"] = _aggregate_results_to_rows(po_values, "program")

    if "program_summary_rows" not in st.session_state:
        return

    st.markdown("### Program PO Attainment")
    st.dataframe(st.session_state["program_summary_rows"], width="stretch")
    st.download_button(
        "Export Program PO CSV",
        data=_csv_from_rows(st.session_state["program_summary_rows"]),
        file_name="program_po_attainment.csv",
        mime="text/csv",
    )


def _calibration_real_texts() -> tuple[list[str], list[str]] | None:
    """Unique CO / PO texts from the Step 1 grid, if a mapping has been run."""
    pair_rows = st.session_state.get("pair_rows")
    if not pair_rows:
        return None
    co_texts: dict[str, str] = {}
    po_texts: dict[str, str] = {}
    for row in pair_rows:
        co_texts.setdefault(str(row["co_id"]), str(row["co_text"]))
        po_texts.setdefault(str(row["po_id"]), str(row["po_text"]))
    return list(co_texts.values()), list(po_texts.values())


def _render_calibration_report(report) -> None:
    st.markdown(f"#### {report.backend} — `{report.model}`")
    st.caption(
        f"thresholds (t3, t2, t1) = {report.thresholds} · "
        f"current anchors (lo, hi) = {report.anchors}"
    )

    matched = len(report.banded_rows) - report.banded_mismatches
    st.markdown(
        f"**Banded pairs** — {matched}/{len(report.banded_rows)} matched the expected label"
    )
    st.dataframe(
        [
            {
                "band": row.band,
                "expected": row.expected,
                "predicted": row.predicted,
                "match": "ok" if row.predicted == row.expected else "MISS",
                "raw sim": round(row.raw, 3),
                "rescaled": round(row.rescaled, 3),
                "composite": round(row.composite, 3),
            }
            for row in report.banded_rows
        ],
        width="stretch",
    )
    st.dataframe(
        [
            {
                "band": s.band,
                "n": s.n,
                "raw min": round(s.raw_min, 3),
                "raw max": round(s.raw_max, 3),
                "raw mean": round(s.raw_mean, 3),
            }
            for s in report.band_summaries
        ],
        width="stretch",
    )

    st.markdown(
        "**Near-paraphrase ceiling probes** (raw cosine of rewordings of the "
        "same outcome): " + "  ".join(f"`{s:.3f}`" for s in report.paraphrase_sims)
    )

    if report.real_grid:
        grid = report.real_grid
        st.markdown(
            f"**Real grid sweep** — {grid['n_cos']} COs × {grid['n_pos']} POs/PSOs = "
            f"{grid['n_pairs']} pairs · raw cosine min {grid['raw_min']:.3f} / "
            f"mean {grid['raw_mean']:.3f} / max {grid['raw_max']:.3f}"
        )
        st.dataframe(
            [
                {
                    "percentile": name,
                    "raw": round(values["raw"], 3),
                    "rescaled": round(values["rescaled"], 3),
                }
                for name, values in grid["percentiles"].items()
            ],
            width="stretch",
        )
        st.markdown(
            "Label distribution through `score_pair`: "
            + "  ".join(
                f"**{lab}**: {grid['label_counts'][lab]} ({grid['label_percent'][lab]}%)"
                for lab in ("0", "1", "2", "3")
            )
        )
        st.caption(
            "Reference tfidf-validated program distribution: 0: 26% · 1: 72% · 2: 1.7% · 3: 0.2%"
        )

    suggestion = report.suggestion
    st.markdown("**Anchor suggestion**")
    st.dataframe(
        [
            {
                "anchor": "lo (unrelated floor)",
                "current": suggestion.lo_current,
                "suggested": suggestion.lo_suggested,
                "drift": suggestion.lo_drift,
            },
            {
                "anchor": "hi (paraphrase ceiling)",
                "current": suggestion.hi_current,
                "suggested": suggestion.hi_suggested,
                "drift": suggestion.hi_drift,
            },
        ],
        width="stretch",
    )
    if suggestion.flagged:
        st.warning(
            f"Drift exceeds {DRIFT_TOLERANCE}: consider updating "
            f"`scoring.SIMILARITY_RESCALE['{report.backend}']` to "
            f"({suggestion.lo_suggested}, {suggestion.hi_suggested}) and re-checking "
            f"`SIMILARITY_FLOOR_FOR_3['{report.backend}']` "
            f"(currently {suggestion.floor3_current:.2f}) against the moderate/strong "
            "band boundary."
        )
    else:
        st.success(f"Drift within tolerance ({DRIFT_TOLERANCE}); current anchors stand.")


def _calibration_tab() -> None:
    st.subheader("Semantic backend calibration")
    st.markdown(
        "Empirically checks the SBERT/BERT similarity-rescale anchors "
        "(`scoring.SIMILARITY_RESCALE`) against this deployment's actual models: "
        "banded pairs of known relatedness, near-paraphrase ceiling probes, and an "
        "optional sweep of the real CO × PO grid loaded in Step 1. "
        "Nothing is modified automatically — apply flagged anchor changes in "
        "`copo_mapper/scoring.py`."
    )

    backend_choice = st.radio(
        "Backend(s)", ("sbert", "bert", "both"), horizontal=True, key="calib_backend"
    )
    with st.expander("Model overrides (optional)"):
        sbert_model = st.text_input(
            "SBERT model", value="", key="calib_sbert_model",
            placeholder="sentence-transformers/all-MiniLM-L6-v2",
        )
        bert_model = st.text_input(
            "BERT model", value="", key="calib_bert_model",
            placeholder="google-bert/bert-base-uncased",
        )
        batch_size = int(
            st.number_input(
                "Real-grid batch size", min_value=16, max_value=1024, value=128, step=16,
                key="calib_batch",
            )
        )

    real_texts = _calibration_real_texts()
    if real_texts:
        include_real = st.checkbox(
            f"Include real-grid sweep from Step 1 data "
            f"({len(real_texts[0])} COs × {len(real_texts[1])} POs/PSOs)",
            value=True,
            key="calib_include_real",
        )
    else:
        include_real = False
        st.info(
            "Run Step 1 mapping first to enable the real-grid sweep "
            "(it reuses the uploaded CO/PO data)."
        )

    if not st.button("Run calibration", type="primary", key="calib_run"):
        for backend in ("sbert", "bert"):
            report = st.session_state.get(f"calib_report_{backend}")
            if report is not None:
                _render_calibration_report(report)
        return

    backends = ("sbert", "bert") if backend_choice == "both" else (backend_choice,)
    for backend in backends:
        model = (sbert_model if backend == "sbert" else bert_model).strip() or None
        progress = st.progress(0.0, text=f"{backend}: loading model / encoding…")

        def _update(fraction: float) -> None:
            progress.progress(fraction, text=f"{backend}: real grid {fraction:.0%}")

        try:
            report = calibrate(
                backend,
                model=model,
                real_co_texts=real_texts[0] if (include_real and real_texts) else None,
                real_po_texts=real_texts[1] if (include_real and real_texts) else None,
                batch_size=batch_size,
                progress_cb=_update,
            )
        except Exception as exc:  # model download/load failures surface here
            progress.empty()
            st.error(f"{backend}: calibration failed — {exc}")
            continue
        progress.empty()
        if report is None:
            st.error(
                f"{backend}: dependencies unavailable in this deployment "
                "(check requirements.txt installed sentence-transformers / transformers / torch)."
            )
            continue
        st.session_state[f"calib_report_{backend}"] = report
        _render_calibration_report(report)

    exportable = [
        st.session_state[f"calib_report_{b}"].to_dict()
        for b in ("sbert", "bert")
        if st.session_state.get(f"calib_report_{b}") is not None
    ]
    if exportable:
        st.download_button(
            "Download calibration report (JSON)",
            data=json.dumps(exportable, indent=2),
            file_name="calibration_report.json",
            mime="application/json",
        )


def _reason_label(reason_id: str) -> str:
    if not reason_id:
        return ""
    reason = REASON_TAXONOMY.get(reason_id)
    return f"{REASON_CODES.get(reason_id, '')} {reason.label}".strip() if reason else reason_id


def _history_tab() -> None:
    st.subheader("CQI History & Learning")
    st.write(
        "Every saved run lands here. Once the same course is saved for a later year, each "
        "earlier reason and action is checked against what happened next, and the app learns "
        "which actions work."
    )

    try:
        conn = cqi_store.connect()
    except Exception as err:  # noqa: BLE001
        st.error(f"CQI database unavailable: {err}")
        return
    try:
        info = cqi_store.counts(conn)
        c1, c2, c3 = st.columns(3)
        c1.metric("Saved runs (course × term)", info["runs"])
        c2.metric("Real records", info["real"])
        c3.metric("Demo records", info["demo"])
        st.caption(f"Database file: `{cqi_store.db_path()}`")

        with st.expander("Demo data, backup and restore"):
            st.write(
                "Demo data is **simulated** (16 courses × 3 years, course ids start with `DEMO-`). "
                "It shows the learning loop working before real history exists; it is not evidence "
                "about real teaching."
            )
            b1, b2 = st.columns(2)
            with b1:
                if st.button("Load demo data", key="demo_load"):
                    n = cqi_store.upsert_rows(conn, generate_demo_rows())
                    st.success(f"Loaded {n} demo records.")
                    st.rerun()
            with b2:
                if st.button("Remove demo data", key="demo_clear"):
                    n = cqi_store.delete_demo(conn)
                    st.success(f"Removed {n} demo records.")
                    st.rerun()
            st.checkbox("Include demo data in the analysis below", value=True, key="cqi_include_demo")
            st.download_button(
                "Download full database backup (CSV)",
                data=cqi_store.export_csv(cqi_store.fetch_rows(conn)),
                file_name="cqi_database_backup.csv",
                mime="text/csv",
                key="db_backup",
            )
            restore = st.file_uploader("Restore from a backup CSV", type=["csv"], key="db_restore")
            if restore is not None and st.session_state.get("_db_restore_fid") != restore.file_id:
                n = cqi_store.import_csv(conn, decode_text_bytes(restore.getvalue(), source=restore.name or "backup"))
                st.session_state["_db_restore_fid"] = restore.file_id
                st.success(f"Restored {n} record(s).")
                st.rerun()

        rows = cqi_store.fetch_rows(conn, include_demo=st.session_state.get("cqi_include_demo", True))
    finally:
        conn.close()

    if not rows:
        st.info("No records yet. Save a run from Step 2, or load the demo data above.")
        st.download_button(
            "Download the reference rule table (128 combinations, CSV)",
            data=rule_table_csv(),
            file_name="cqi_rule_table.csv",
            mime="text/csv",
            key="rule_table_empty",
        )
        return

    followups = cqi_learning.link_outcomes(rows)
    checked = cqi_learning.known(followups)
    pending = [f for f in followups if f.verdict == "pending"]

    # ---- 1. feedback loop
    st.markdown("### 1. Did the assumptions hold? (feedback loop)")
    if not checked:
        st.info(
            f"{len(pending)} missed CO(s) are waiting for the next offering of their course. "
            "Save the same course for a later year to close the loop."
        )
    else:
        supported = sum(1 for f in checked if f.improved)
        m1, m2, m3 = st.columns(3)
        m1.metric("Misses with a known follow-up", len(checked))
        m2.metric("Improved after the action", f"{supported / len(checked):.0%}")
        m3.metric("Waiting for next offering", len(pending))
        st.caption(
            "Supported = attainment of the same CO rose by more than "
            f"{cqi_learning.IMPROVE_EPS:.2f} at the next offering. That is evidence for the "
            "reason, not proof: cohorts change from year to year."
        )
        st.dataframe(
            [
                {**r, "reason": _reason_label(r["reason"])}
                for r in cqi_learning.assumption_scorecard(followups)
            ],
            width="stretch",
        )
        with st.expander("Every checked case"):
            st.dataframe(
                [
                    {
                        "course": f.row["course_id"],
                        "CO": f.row["outcome_id"],
                        "year": f.row["academic_year"],
                        "reason": _reason_label(f.reason),
                        "action": ", ".join(f.actions),
                        "attained": f.row["scaled"],
                        "next": f.next_row["scaled"],
                        "change": f.delta,
                        "verdict": f.verdict,
                        "target met next": "Y" if f.resolved else "N",
                    }
                    for f in checked
                ],
                width="stretch",
            )

    # ---- 2. what works
    st.markdown("### 2. Which actions work? (success rates and Apriori rules)")
    scorecard = cqi_learning.action_scorecard(followups)
    if scorecard:
        st.dataframe(
            [
                {**r, "reason": _reason_label(r["reason"]), "action": action_label(r["action"])}
                for r in scorecard
            ],
            width="stretch",
        )
        rules = cqi_learning.mine_rules(followups)
        if rules:
            st.caption(
                "Association rules (Apriori). Confidence = share of cases matching the left side "
                "that ended as the right side; lift above 1 = better than the overall rate."
            )
            st.dataframe(
                [
                    {
                        "rule": r.text(),
                        "cases": r.cases,
                        "support": r.support,
                        "confidence": r.confidence,
                        "lift": r.lift,
                    }
                    for r in rules[:25]
                ],
                width="stretch",
            )
        else:
            st.info("Not enough repeated cases yet for association rules (needs 3+ per pattern).")
    else:
        st.info("No actions with a known outcome yet.")

    # ---- 3. recommendations for open misses
    st.markdown("### 3. Recommended actions for open misses (k-nearest neighbours)")
    model, model_msg = cqi_learning.train_next_model(followups)
    if pending and checked:
        rec_rows = []
        for f in pending[:40]:
            recs = cqi_learning.recommend_actions(f.row, followups)
            best = recs[0] if recs else None
            planned = list(f.actions) or cqi_learning.default_actions(f.reason)
            rec_rows.append(
                {
                    "course": f.row["course_id"],
                    "CO": f.row["outcome_id"],
                    "year": f.row["academic_year"],
                    "attained": f.row["scaled"],
                    "target": f.row["target"],
                    "reason": _reason_label(f.reason),
                    "planned action": ", ".join(planned),
                    "best in similar cases": action_label(best.action) if best else "",
                    "worked": f"{best.improved}/{best.similar_cases}" if best else "",
                    "predicted next (planned)": (
                        cqi_learning.predict_next(model, f.row, planned) if model else None
                    ),
                    "predicted next (best)": (
                        cqi_learning.predict_next(model, f.row, [best.action]) if model and best else None
                    ),
                }
            )
        st.dataframe(rec_rows, width="stretch")
    else:
        st.info("Needs at least one open miss and one past miss with a known follow-up.")

    # ---- 4. prediction model
    st.markdown("### 4. Next-offering prediction (Random Forest)")
    st.write(model_msg)
    if model is not None:
        st.caption(
            "Most influential inputs: "
            + ", ".join(f"{name} ({weight:.0%})" for name, weight in model.importances[:5])
        )

    # ---- 5. patterns
    st.markdown("### 5. Failure patterns (K-Means)")
    patterns, pattern_msg = cqi_learning.failure_patterns(rows)
    st.write(pattern_msg)
    if patterns:
        st.dataframe(
            [
                {
                    "pattern": p.cluster,
                    "COs": p.size,
                    "internal": p.ma,
                    "external": p.ea,
                    "indirect": p.indirect,
                    "most common reason": _reason_label(p.top_reason),
                    "share": f"{p.top_reason_share:.0%}",
                    "note": p.note,
                }
                for p in patterns
            ],
            width="stretch",
        )

    # ---- 6. report
    st.markdown("### 6. Reason & Action Taken report")
    report = cqi_learning.cqi_report_rows(rows, followups)
    st.dataframe(report, width="stretch")
    r1, r2 = st.columns(2)
    with r1:
        if report:
            st.download_button(
                "Download CQI Action Plan report (CSV)",
                data=_csv_from_rows(report),
                file_name="cqi_action_plan_report.csv",
                mime="text/csv",
                key="cqi_report_dl",
            )
    with r2:
        st.download_button(
            "Download the reference rule table (128 combinations, CSV)",
            data=rule_table_csv(),
            file_name="cqi_rule_table.csv",
            mime="text/csv",
            key="rule_table_dl",
        )


def _research_tools_page() -> None:
    st.title("CO-PO Mapping & Attainment Workbench")
    st.caption(
        "Walk left → right: Mapping → Course attainment → Semester roll-up → Program roll-up. "
        "Each step pushes its outputs into the next."
    )

    tab_map, tab_att, tab_sem, tab_prog, tab_hist, tab_calib = st.tabs(
        [
            "Step 1: Mapping",
            "Step 2: Course Attainment",
            "Step 3: Semester",
            "Step 4: Program",
            "CQI History",
            "Calibration",
        ]
    )
    with tab_map:
        _mapping_tab()
    with tab_att:
        _attainment_tab()
    with tab_sem:
        _semester_tab()
    with tab_prog:
        _program_tab()
    with tab_hist:
        _history_tab()
    with tab_calib:
        _calibration_tab()


def main() -> None:
    st.set_page_config(page_title="OBE Attainment Checker", layout="wide")
    from checker_page import render as _checker_page

    page = st.navigation(
        [
            st.Page(_checker_page, title="Attainment Checker", url_path="checker", default=True),
            st.Page(_research_tools_page, title="Research tools", url_path="research-tools"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
