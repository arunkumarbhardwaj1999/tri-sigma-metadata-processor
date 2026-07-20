"""Milestone 1 delivery artifacts: page manifest, OCR text dumps, candidate
logs, validation report, and OpenAI usage summary. Pure export/reporting -
does not affect matching, validation, or the Metadata workbook.
"""

from __future__ import annotations

import csv
from pathlib import Path

from src.pdf.manifest import PageEntry


def export_page_manifest(manifest: list[PageEntry], out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Order",
                "Asset Page #",
                "Asset Filename Placeholder",
                "Raw OCR Character Count",
                "Normalized OCR Character Count",
                "Has Page Image",
            ]
        )
        for page in manifest:
            writer.writerow(
                [
                    page.order,
                    page.asset_page,
                    page.asset_filename,
                    len(page.raw_text or ""),
                    len(page.clean_text or ""),
                    "Y" if page.image_png else "N",
                ]
            )
    return out_path


def export_ocr_text_files(manifest: list[PageEntry], raw_dir: str, normalized_dir: str) -> None:
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    Path(normalized_dir).mkdir(parents=True, exist_ok=True)
    for page in manifest:
        stem = Path(page.asset_filename).stem
        (Path(raw_dir) / f"{stem}.txt").write_text(page.raw_text or "", encoding="utf-8")
        (Path(normalized_dir) / f"{stem}.txt").write_text(page.clean_text or "", encoding="utf-8")


def export_name_candidate_log(
    observed_to_candidates_by_page: dict[int, dict[str, list[dict]]], out_path: str
) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Order",
                "Observed Text",
                "Candidate Count",
                "Candidate iMIS Id",
                "Candidate Derived Formatted Name",
                "Candidate Chapter",
                "Candidate Initiation Year",
                "Candidate Deceased Date",
            ]
        )
        for order in sorted(observed_to_candidates_by_page):
            for observed, candidates in observed_to_candidates_by_page[order].items():
                if not candidates:
                    writer.writerow([order, observed, 0, "", "", "", "", ""])
                    continue
                for c in candidates:
                    writer.writerow(
                        [
                            order,
                            observed,
                            len(candidates),
                            c.get("iMIS Id", ""),
                            c.get("Derived Formatted Name", ""),
                            c.get("Chapter", ""),
                            c.get("Initiation Year", ""),
                            c.get("Deceased Date", ""),
                        ]
                    )
    return out_path


def export_chapter_candidate_log(
    observed_to_chapters_by_page: dict[int, dict[str, list[str]]], out_path: str
) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Order", "Observed Text", "Candidate Count", "Candidate Chapter"])
        for order in sorted(observed_to_chapters_by_page):
            for observed, chapters in observed_to_chapters_by_page[order].items():
                if not chapters:
                    writer.writerow([order, observed, 0, ""])
                    continue
                for ch in chapters:
                    writer.writerow([order, observed, len(chapters), ch])
    return out_path


def export_usage_summary(records: list[dict], out_path: str) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    total_calls = len(records)
    total_prompt = sum(r.get("Prompt Tokens") or 0 for r in records)
    total_completion = sum(r.get("Completion Tokens") or 0 for r in records)
    total_tokens = sum(r.get("Total Tokens") or 0 for r in records)
    by_type: dict[str, int] = {}
    for r in records:
        by_type[r.get("Call Type", "")] = by_type.get(r.get("Call Type", ""), 0) + 1

    lines = [
        "# Final-Run OpenAI Usage Summary",
        "",
        f"Total API calls: {total_calls}",
    ]
    for call_type, count in sorted(by_type.items()):
        lines.append(f"  - {call_type}: {count}")
    lines += [
        f"Total prompt tokens: {total_prompt:,}",
        f"Total completion tokens: {total_completion:,}",
        f"Total tokens: {total_tokens:,}",
        "",
        "Token counts are as reported by the OpenAI API for this run. For the",
        "actual dollar cost, check the OpenAI usage dashboard (per-model",
        "pricing changes over time and is not hardcoded here).",
        "",
        "## Per-call detail",
        "",
        "Order,Call Type,Model,Prompt Tokens,Completion Tokens,Total Tokens",
    ]
    for r in sorted(records, key=lambda r: (r.get("Order") or 0, r.get("Call Type") or "")):
        lines.append(
            f"{r.get('Order')},{r.get('Call Type')},{r.get('Model')},"
            f"{r.get('Prompt Tokens')},{r.get('Completion Tokens')},{r.get('Total Tokens')}"
        )

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path


def export_validation_report(
    *,
    metadata_rows: list[dict],
    name_audit_rows: list[dict],
    name_review_detail_rows: list[dict],
    chapter_audit_rows: list[dict],
    chapter_review_detail_rows: list[dict],
    qa_flag_rows: list[dict],
    out_path: str,
) -> str:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    total_pages = len(metadata_rows)
    names_referenced_total = sum(
        len([n for n in str(r.get("Names Referenced", "")).split(";") if n.strip()])
        for r in metadata_rows
    )
    name_review_total = sum(
        len([n for n in str(r.get("Name Review", "")).split(";") if n.strip()])
        for r in metadata_rows
    )
    chapters_referenced_total = sum(
        len([c for c in str(r.get("Greek Chapter Referenced", "")).split(";") if c.strip()])
        for r in metadata_rows
    )
    chapter_review_total = sum(
        len([c for c in str(r.get("Chapter Review", "")).split(";") if c.strip()])
        for r in metadata_rows
    )
    names_denom = names_referenced_total + name_review_total
    chapters_denom = chapters_referenced_total + chapter_review_total
    name_match_rate = (names_referenced_total / names_denom * 100) if names_denom else 0.0
    chapter_match_rate = (
        chapters_referenced_total / chapters_denom * 100 if chapters_denom else 0.0
    )

    qa_flag_counts: dict[str, int] = {}
    for row in qa_flag_rows:
        flag = row.get("Flag", "")
        qa_flag_counts[flag] = qa_flag_counts.get(flag, 0) + 1

    ai_failures = qa_flag_counts.get("AI processing failure", 0)

    lines = [
        "# Milestone 1 Validation Report",
        "",
        "## Row-count integrity",
        f"- Metadata rows: {total_pages} (one per page, no gaps)",
        f"- AI processing failures: {ai_failures}",
        "",
        "## Name matching",
        f"- Names Referenced (accepted, authority-matched): {names_referenced_total}",
        f"- Name Review (unresolved, held for human review): {name_review_total}",
        f"- Match rate: {name_match_rate:.1f}%",
        f"- Name_Match_Audit rows: {len(name_audit_rows)}",
        f"- Name_Review_Detail rows: {len(name_review_detail_rows)}",
        "",
        "## Chapter matching",
        f"- Greek Chapter Referenced (accepted, authority-matched): {chapters_referenced_total}",
        f"- Chapter Review (unresolved, held for human review): {chapter_review_total}",
        f"- Match rate: {chapter_match_rate:.1f}%",
        f"- Chapter_Audit rows: {len(chapter_audit_rows)}",
        f"- Chapter_Review_Detail rows: {len(chapter_review_detail_rows)}",
        "",
        "## QA_Flags breakdown",
    ]
    for flag, count in sorted(qa_flag_counts.items(), key=lambda x: -x[1]):
        lines.append(f"- {flag}: {count}")
    if not qa_flag_counts:
        lines.append("- (none)")

    lines += [
        "",
        "## What these numbers mean",
        "- Every accepted name/chapter in Names Referenced / Greek Chapter",
        "  Referenced passed authority-file validation in Python - the AI",
        "  never has the authority to add a value on its own.",
        "- Everything in Name Review / Chapter Review is a clean observed",
        "  value that could not be resolved with confidence; nothing here",
        "  was invented, and nothing here silently disappears.",
    ]

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    return out_path
