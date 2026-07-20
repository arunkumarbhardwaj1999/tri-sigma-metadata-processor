"""Write the Milestone 1 Excel deliverable matching client sheet layout."""

import re
from datetime import datetime
from pathlib import Path

import pandas as pd

_ILLEGAL_XML_CHARS_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f\ud800-\udfff\ufeff\ufffe\uffff]"
)


def _sanitize(value):
    if isinstance(value, str):
        return _ILLEGAL_XML_CHARS_RE.sub("", value)
    return value


METADATA_COLUMNS = [
    "Order",
    "Asset Page #",
    "Asset Filename Placeholder",
    "Printed Page #",
    "Page Title",
    "Names Referenced",
    "Name Review",
    "Greek Chapter Referenced",
    "Chapter Review",
    "Subjects",
    "Suggested Subjects",
    "Notes for Review",
]

NAME_AUDIT_COLUMNS = [
    "Order",
    "Observed Text",
    "Final Formatted/Derived Name",
    "Authority ID",
    "Evidence",
    "Match Reason",
    "Confidence",
    "Used Maiden Name Evidence",
    "Used Current/Married Name Evidence",
    "Used Nickname Evidence",
    "Used Initials Evidence",
    "Used Chapter Evidence",
    "Used Date Evidence",
    "Used Role Evidence",
    "Used School Evidence",
    "Competing Candidate Count After Filters",
    "Selected Member Initiation Year",
    "Selected Member Chapter",
    "Selected Member Birth Year",
    "Selected Member Death Year",
    "Publication Year Used",
]

NAME_REVIEW_DETAIL_COLUMNS = [
    "Order",
    "Observed Text",
    "Evidence",
    "Reason for Review",
    "Candidate Count After Filters",
    "Chapter Context",
    "Used Date Filter",
]

CHAPTER_AUDIT_COLUMNS = [
    "Order",
    "Observed Text",
    "Canonical Chapter",
    "Authority Match Source",
    "Evidence",
    "Notes",
]

CHAPTER_REVIEW_DETAIL_COLUMNS = [
    "Order",
    "Observed Text",
    "Reason for Review",
    "Evidence",
]

QA_FLAG_COLUMNS = ["Order", "Asset Page #", "Flag", "Detail"]
RUN_NOTES_COLUMNS = ["Note Type", "Note"]


def _sheet_df(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    return df[columns].map(_sanitize)


def _write(
    metadata_rows: list[dict],
    name_audit_rows: list[dict],
    name_review_detail_rows: list[dict],
    chapter_audit_rows: list[dict],
    chapter_review_detail_rows: list[dict],
    qa_flag_rows: list[dict],
    run_note_rows: list[dict],
    output_path: str,
) -> None:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        _sheet_df(metadata_rows, METADATA_COLUMNS).to_excel(
            writer, sheet_name="Metadata", index=False
        )
        _sheet_df(name_audit_rows, NAME_AUDIT_COLUMNS).to_excel(
            writer, sheet_name="Name_Match_Audit", index=False
        )
        _sheet_df(name_review_detail_rows, NAME_REVIEW_DETAIL_COLUMNS).to_excel(
            writer, sheet_name="Name_Review_Detail", index=False
        )
        _sheet_df(chapter_audit_rows, CHAPTER_AUDIT_COLUMNS).to_excel(
            writer, sheet_name="Chapter_Audit", index=False
        )
        _sheet_df(chapter_review_detail_rows, CHAPTER_REVIEW_DETAIL_COLUMNS).to_excel(
            writer, sheet_name="Chapter_Review_Detail", index=False
        )
        _sheet_df(qa_flag_rows, QA_FLAG_COLUMNS).to_excel(
            writer, sheet_name="QA_Flags", index=False
        )
        _sheet_df(run_note_rows, RUN_NOTES_COLUMNS).to_excel(
            writer, sheet_name="Run_Notes", index=False
        )


def build_workbook(
    metadata_rows: list[dict],
    name_audit_rows: list[dict],
    name_review_detail_rows: list[dict],
    chapter_audit_rows: list[dict],
    chapter_review_detail_rows: list[dict],
    qa_flag_rows: list[dict],
    run_note_rows: list[dict],
    output_path: str,
) -> str:
    try:
        _write(
            metadata_rows,
            name_audit_rows,
            name_review_detail_rows,
            chapter_audit_rows,
            chapter_review_detail_rows,
            qa_flag_rows,
            run_note_rows,
            output_path,
        )
        return output_path
    except PermissionError:
        original = Path(output_path)
        fallback = original.with_stem(f"{original.stem}_{datetime.now():%Y%m%d_%H%M%S}")
        _write(
            metadata_rows,
            name_audit_rows,
            name_review_detail_rows,
            chapter_audit_rows,
            chapter_review_detail_rows,
            qa_flag_rows,
            run_note_rows,
            str(fallback),
        )
        return str(fallback)


def build_metadata_csv(metadata_rows: list[dict], output_path: str) -> str:
    """Standalone Metadata-sheet CSV, per the client prompt's original
    "Create Excel and CSV with a main sheet named Metadata" instruction.
    """
    df = _sheet_df(metadata_rows, METADATA_COLUMNS)
    try:
        df.to_csv(output_path, index=False)
        return output_path
    except PermissionError:
        original = Path(output_path)
        fallback = original.with_stem(f"{original.stem}_{datetime.now():%Y%m%d_%H%M%S}")
        df.to_csv(fallback, index=False)
        return str(fallback)
