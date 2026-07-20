"""Orchestrates the full Milestone 1 flow.

Workflow (exactly as agreed with the client):
1. Model reads the page (image + OCR) using the client's verbatim prompt.
2. Python generates relevant authority candidates (never the full member list).
3. Model disambiguates against those candidates using the client's prompt.
4. Python validates and enforces client acceptance rules before export.

Speed: AI extract/disambiguate runs in parallel workers. Validation and
continuation-title state stay sequential so client-facing rules do not change.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

from src.ai.interpreter import disambiguate_page, extract_page
from src.ai.prompts import load_prompt_config, resolve_system_prompts
from src.ai.schemas import ChapterDecision, NameDecision, PageExtraction
from src.ai.usage_tracker import UsageTracker
from src.authority.authority_helpers import (
    build_name_to_nicknames,
    load_nicknames,
    load_taxonomy,
)
from src.authority.chapters import canonical_chapter_names, load_chapters
from src.authority.membership import load_membership
from src.export.delivery_package import (
    export_chapter_candidate_log,
    export_name_candidate_log,
    export_ocr_text_files,
    export_page_manifest,
    export_usage_summary,
    export_validation_report,
)
from src.export.workbook import build_metadata_csv, build_workbook
from src.matching.candidate_generator import (
    build_candidate_index,
    build_word_buckets,
    lookup_candidates,
    normalize,
)
from src.matching.chapter_matcher import build_chapter_index, lookup_chapter_candidates
from src.matching.chapter_aliases import is_non_chapter_abbreviation
from src.matching.dense_extract import (
    harvest_dense_page_chapters,
    harvest_dense_page_names,
    harvest_profile_caption_chapters,
    harvest_profile_caption_names,
    is_dense_page,
    merge_observed,
)
from src.matching.postprocess import (
    clean_name_review_value,
    filter_candidates_by_publication_year,
    filter_candidates_by_surname,
    infer_printed_page_numbers,
    is_exact_index_hit,
    is_org_sigma_context,
    normalize_chapter,
    prefer_exact_candidate_ids,
    should_exclude_chapter,
    strip_byline_prefix,
)
from src.matching.qa_flags import add_missing_printed_page_flags, build_page_qa_flags
from src.matching.validator import validate_page
from src.pdf.manifest import PageEntry, build_manifest
from src.utils.logger import get_logger
from src.utils.publication_year import resolve_publication_year

_INTERNAL_WHITESPACE = re.compile(r"\s+")
_MIN_OCR_CHARS = 100


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _candidate_records(candidate_ids: list[int], membership_df) -> list[dict]:
    if not candidate_ids:
        return []
    import pandas as pd

    rows = membership_df[membership_df["iMIS Id"].isin(candidate_ids)]
    # Preserve candidate order
    by_id = {int(r["iMIS Id"]): r for _, r in rows.iterrows()}
    records = []
    for cid in candidate_ids:
        row = by_id.get(int(cid))
        if row is None:
            continue
        init_year = row.get("Initiation Year")
        deceased = row.get("Deceased Date")
        if pd.isna(deceased):
            deceased_val = None
        elif hasattr(deceased, "date"):
            deceased_val = str(deceased.date())
        else:
            deceased_val = str(deceased)
        records.append(
            {
                "iMIS Id": int(row["iMIS Id"]),
                "Derived Formatted Name": row["Derived Formatted Name"],
                "Chapter": row.get("Chapter"),
                "Initiation Year": int(init_year) if pd.notna(init_year) else None,
                "Deceased Date": deceased_val,
            }
        )
    return records


def _clean_observed(values: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        clean = _INTERNAL_WHITESPACE.sub(" ", str(value)).strip()
        if clean and clean.lower() not in seen:
            seen[clean.lower()] = clean
    return list(seen.values())


@dataclass
class PageAIResult:
    page: PageEntry
    extraction: PageExtraction | None = None
    name_decisions: list[NameDecision] = field(default_factory=list)
    chapter_decisions: list[ChapterDecision] = field(default_factory=list)
    observed_to_candidates: dict[str, list[dict]] = field(default_factory=dict)
    observed_to_chapters: dict[str, list[str]] = field(default_factory=dict)
    competing_counts: dict[str, int] = field(default_factory=dict)
    force_review_names: set[str] = field(default_factory=set)
    error: Exception | None = None


def _process_page_ai(
    page: PageEntry,
    *,
    ai_client,
    model: str,
    prompt_config: dict,
    taxonomy: list[str],
    publication_year: int,
    full_page_count: int,
    max_retries: int,
    previous_page_title_hint: str,
    name_index: dict,
    name_word_buckets: dict,
    membership_df,
    chapter_index: dict,
    canonical_chapters: set[str],
    fuzzy_cutoff: int,
    max_candidates: int,
    usage_tracker: UsageTracker | None = None,
) -> PageAIResult:
    """AI extract + candidate build + disambiguate for one page (thread-safe)."""
    result = PageAIResult(page=page)
    try:
        extraction = extract_page(
            ai_client,
            model,
            prompt_config,
            page.clean_text,
            taxonomy,
            publication_year,
            page.order,
            full_page_count,
            page_image_png=page.image_png,
            max_retries=max_retries,
            usage_tracker=usage_tracker,
            previous_page_title=previous_page_title_hint,
        )
        result.extraction = extraction

        observed_names = [
            n
            for n in _clean_observed(extraction.observed_names)
            if clean_name_review_value(n)
        ]
        observed_chapters_list = _clean_observed(extraction.observed_chapters)

        title_for_front = (extraction.page_title or "").strip().lower()
        # Covers/blank: skip chapters only. Contents/masthead/staff MUST keep names
        # (client: page 3 editor names must appear).
        cover_or_blank = title_for_front in {
            "front cover",
            "inside front cover",
            "back cover",
            "blank page",
        }
        if cover_or_blank:
            observed_chapters_list = []

        # Dense directory/list pages: harvest every legible OCR name/chapter.
        if is_dense_page(page.clean_text, extraction.page_title or ""):
            observed_names = merge_observed(
                observed_names, harvest_dense_page_names(page.clean_text)
            )
            observed_chapters_list = merge_observed(
                observed_chapters_list, harvest_dense_page_chapters(page.clean_text)
            )

        # Profile/caption pages: name line immediately followed by a short
        # chapter-abbreviation line (award profiles, "not pictured" lists,
        # photo captions). Not gated behind is_dense_page - this is a prose
        # layout, not a dense list layout (client rule). This harvester is
        # precise enough (name-shape + org/place stoplist filtered) that an
        # unmatched name from it still belongs in Name Review rather than
        # being silently dropped - unlike the AI's own raw extraction and
        # the bulk dense-page sweep above, which are noisy enough that a
        # zero-candidate miss there stays silently dropped (unchanged prior
        # behavior).
        profile_names = harvest_profile_caption_names(page.clean_text)
        result.force_review_names = {normalize(n) for n in profile_names}
        observed_names = merge_observed(observed_names, profile_names)

        # Same caption pattern's chapter-tag half ("Norma Beuter Larson, B A")
        # - harvested deterministically so it doesn't depend on the AI
        # noticing it, then resolved through the normal alias/authority
        # pipeline like any other observed chapter mention (client rule).
        if not cover_or_blank:
            observed_chapters_list = merge_observed(
                observed_chapters_list, harvest_profile_caption_chapters(page.clean_text)
            )

        # Bylines: strip a leading "By " before candidate matching so the
        # real person's name is looked up, not "By Jane Doe" (client rule).
        # An unmatched byline still belongs in Name Review rather than
        # being silently dropped, since it's a precise, intentional source.
        stripped_names = []
        for n in observed_names:
            stripped = strip_byline_prefix(n)
            if stripped != n:
                result.force_review_names.add(normalize(stripped))
            stripped_names.append(stripped)
        observed_names = _clean_observed(stripped_names)
        observed_names = [n for n in observed_names if clean_name_review_value(n)]

        observed_to_candidates: dict[str, list[dict]] = {}
        competing_counts: dict[str, int] = {}
        name_decisions: list[NameDecision] = []
        names_with_candidates: dict[str, list[dict]] = {}

        for observed in observed_names:
            raw_ids = lookup_candidates(
                observed, name_index, name_word_buckets, fuzzy_cutoff
            )
            raw_ids = prefer_exact_candidate_ids(
                observed, raw_ids, membership_df, name_index
            )
            filtered_ids = filter_candidates_by_publication_year(
                raw_ids, membership_df, publication_year, page.clean_text
            )
            filtered_ids = filter_candidates_by_surname(
                observed, filtered_ids, membership_df
            )[:max_candidates]
            records = _candidate_records(filtered_ids, membership_df)
            observed_to_candidates[observed] = records
            competing_counts[observed] = len(records)
            if not records:
                name_decisions.append(
                    NameDecision(
                        observed_text=observed,
                        selected_candidate_id=None,
                        reasoning="No authority candidate after year/surname filters",
                        confidence="Low",
                        used_date_evidence=True,
                    )
                )
            elif len(records) == 1 and is_exact_index_hit(observed, name_index):
                # Unique exact hit: accept without a second AI call (precision-safe).
                row = membership_df[
                    membership_df["iMIS Id"] == records[0]["iMIS Id"]
                ].iloc[0]
                parts = observed.replace(".", " ").split()
                surname = parts[-1].lower() if parts else ""
                last = str(row.get("Last Name") or "").strip().lower()
                maiden = str(row.get("Middle/Maiden Name") or "").strip().lower()
                maiden_toks = maiden.split()
                maiden_surname = maiden_toks[-1] if maiden_toks else maiden
                used_maiden = bool(surname and surname == maiden_surname and surname != last)
                used_current = bool(surname and surname == last)
                name_decisions.append(
                    NameDecision(
                        observed_text=observed,
                        selected_candidate_id=records[0]["iMIS Id"],
                        reasoning="Unique exact authority index hit after filters",
                        match_reason="exact index + unique after year/surname filters",
                        confidence="High",
                        used_date_evidence=True,
                        used_maiden_name_evidence=used_maiden,
                        used_current_married_name_evidence=used_current,
                        # Exact unique hits are safe; chapter context is optional.
                        used_chapter_evidence=True,
                    )
                )
            else:
                names_with_candidates[observed] = records

        observed_to_chapters: dict[str, list[str]] = {}
        chapter_decisions: list[ChapterDecision] = []
        chapters_with_candidates: dict[str, list[str]] = {}

        for observed in observed_chapters_list:
            if is_non_chapter_abbreviation(observed):
                chapter_decisions.append(
                    ChapterDecision(
                        observed_text=observed,
                        selected_chapter=None,
                        is_decorative_or_masthead=True,
                        reasoning="Excluded - non-chapter role/office abbreviation",
                    )
                )
                observed_to_chapters[observed] = []
                continue

            if is_org_sigma_context(page.clean_text, observed):
                chapter_decisions.append(
                    ChapterDecision(
                        observed_text=observed,
                        selected_chapter=None,
                        is_decorative_or_masthead=True,
                        reasoning="Excluded - Sigma refers to Tri Sigma / publication name",
                    )
                )
                observed_to_chapters[observed] = []
                continue

            matches = lookup_chapter_candidates(
                observed, chapter_index, canonical_chapters=canonical_chapters
            )
            matches = [
                m
                for m in matches
                if not should_exclude_chapter(observed, m, page.clean_text)
            ]
            observed_to_chapters[observed] = matches
            if matches:
                chapters_with_candidates[observed] = matches
            else:
                chapter_decisions.append(
                    ChapterDecision(
                        observed_text=observed,
                        selected_chapter=None,
                        is_decorative_or_masthead=normalize_chapter(observed) == "sigma"
                        or should_exclude_chapter(observed, observed, page.clean_text),
                        reasoning="No authority chapter match or weak local chapter phrasing",
                    )
                )

        if names_with_candidates or chapters_with_candidates:
            disambiguation = disambiguate_page(
                ai_client,
                model,
                prompt_config,
                page.clean_text,
                names_with_candidates,
                chapters_with_candidates,
                publication_year,
                page.order,
                full_page_count,
                page_image_png=page.image_png,
                max_retries=max_retries,
                usage_tracker=usage_tracker,
            )
            decided_names = {d.observed_text for d in disambiguation.name_decisions}
            name_decisions.extend(disambiguation.name_decisions)
            for observed in names_with_candidates:
                if observed not in decided_names:
                    name_decisions.append(
                        NameDecision(
                            observed_text=observed,
                            selected_candidate_id=None,
                            reasoning="No disambiguation decision returned",
                            confidence="Low",
                        )
                    )

            decided_chapters = {d.observed_text for d in disambiguation.chapter_decisions}
            chapter_decisions.extend(disambiguation.chapter_decisions)
            for observed in chapters_with_candidates:
                if observed not in decided_chapters:
                    chapter_decisions.append(
                        ChapterDecision(
                            observed_text=observed,
                            selected_chapter=None,
                            reasoning="No disambiguation decision returned",
                        )
                    )

        result.name_decisions = name_decisions
        result.chapter_decisions = chapter_decisions
        result.observed_to_candidates = observed_to_candidates
        result.observed_to_chapters = observed_to_chapters
        result.competing_counts = competing_counts
    except Exception as e:  # noqa: BLE001 - captured per-page so others continue
        result.error = e
    return result


def run_pipeline(
    config_path: str = "config/config.yaml",
    use_ai: bool = True,
    page_limit: int | None = None,
    publication_year_override: int | None = None,
) -> str:
    config = load_config(config_path)
    # pipeline.log accumulates across every run in this project (append
    # mode, useful for ongoing dev history). The delivery package should
    # only contain this run's lines, not the whole session's history, so
    # remember where this run starts before writing anything.
    log_path = Path(config["paths"]["log_file"])
    pre_run_line_count = 0
    if log_path.exists():
        with open(log_path, encoding="utf-8", errors="replace") as f:
            pre_run_line_count = sum(1 for _ in f)

    logger = get_logger("pipeline", config["paths"]["log_file"])

    logger.info("Loading authority files...")
    membership_df = load_membership(config["paths"]["membership_file"])
    chapters_df = load_chapters(config["paths"]["chapter_file"])
    nicknames_df = load_nicknames(config["paths"]["nicknames_file"])
    taxonomy = load_taxonomy(config["paths"]["taxonomy_file"])
    name_to_nicknames = build_name_to_nicknames(nicknames_df)
    canonical_chapters = canonical_chapter_names(chapters_df)

    logger.info("Building candidate indices...")
    name_index = build_candidate_index(membership_df, name_to_nicknames)
    name_word_buckets = build_word_buckets(name_index)
    chapter_index = build_chapter_index(canonical_chapters)

    logger.info("Reading PDF manifest...")
    manifest = build_manifest(config["paths"]["input_pdf"])
    logger.info(f"{len(manifest)} pages found")
    full_page_count = len(manifest)
    if page_limit is not None:
        manifest = manifest[:page_limit]
        logger.info(f"page_limit set: processing first {len(manifest)} of {full_page_count} pages")

    delivery_dir = config.get("paths", {}).get("delivery_package_dir", "data/delivery_package")
    export_page_manifest(manifest, f"{delivery_dir}/page_manifest.csv")
    export_ocr_text_files(
        manifest, f"{delivery_dir}/ocr_text/raw", f"{delivery_dir}/ocr_text/normalized"
    )
    usage_tracker = UsageTracker()

    from src.ai.client import get_client

    ai_client = get_client() if use_ai else None
    prompt_config = load_prompt_config("config/prompts.yaml")
    fuzzy_cutoff = config["matching"]["fuzzy_score_cutoff"]
    max_candidates = config["matching"]["max_candidates_sent_to_model"]
    detect_sample = "\n".join(p.clean_text[:500] for p in manifest[:3])
    publication_year = resolve_publication_year(
        config,
        cli_year=publication_year_override,
        detect_text=detect_sample,
    )
    prompt_config = resolve_system_prompts(
        prompt_config, publication_year=publication_year, total_pages=full_page_count
    )
    max_workers = int(config.get("openai", {}).get("max_workers") or 1)
    max_retries = config["openai"]["max_retries"]
    model = config["openai"]["model"]

    metadata_rows: list[dict] = []
    name_audit_rows: list[dict] = []
    name_review_detail_rows: list[dict] = []
    chapter_audit_rows: list[dict] = []
    chapter_review_detail_rows: list[dict] = []
    qa_flag_rows: list[dict] = []
    derived_name_count = int((membership_df["Derived Formatted Name"].str.len() > 0).sum())
    run_note_rows: list[dict] = [
        {"Note Type": "Run", "Note": f"Run timestamp: {datetime.now().isoformat(timespec='seconds')}"},
        {"Note Type": "Source", "Note": f"Source PDF: {Path(config['paths']['input_pdf']).name} ({full_page_count} pages)"},
        {"Note Type": "Run", "Note": f"Pipeline run over {len(manifest)} pages" + (
            f" (limited from {full_page_count})" if page_limit is not None else ""
        )},
        {"Note Type": "Config", "Note": f"Publication year: {publication_year} (issue-specific, resolved for this run)"},
        {"Note Type": "Authority", "Note": f"Membership: {Path(config['paths']['membership_file']).name} "
         f"({len(membership_df)} rows, {derived_name_count} Derived Formatted Names)"},
        {"Note Type": "Authority", "Note": f"Chapters: {Path(config['paths']['chapter_file']).name} ({len(chapters_df)} chapters)"},
        {"Note Type": "Authority", "Note": f"Nicknames: {Path(config['paths']['nicknames_file']).name} ({len(nicknames_df)} mappings)"},
        {"Note Type": "Authority", "Note": f"Taxonomy: {Path(config['paths']['taxonomy_file']).name} ({len(taxonomy)} terms)"},
        {"Note Type": "Config", "Note": f"OpenAI model: {model}"},
        {"Note Type": "Config", "Note": f"AI max_workers: {max_workers if use_ai else 0}"},
        {"Note Type": "Config", "Note": "Client prompt used verbatim; Python enforces Sigma exclusion, Title Case, year filter"},
        {"Note Type": "Config", "Note": "AI calls " + ("enabled" if use_ai else "skipped (dry run)")},
    ]

    ai_by_order: dict[int, PageAIResult] = {}

    if not use_ai:
        for page in manifest:
            logger.info(f"[dry-run] page {page.order}")
            metadata_rows.append(
                {
                    "Order": page.order,
                    "Asset Page #": page.asset_page,
                    "Asset Filename Placeholder": page.asset_filename,
                    "Page Title": "",
                    "Names Referenced": "",
                    "Name Review": "",
                    "Greek Chapter Referenced": "",
                    "Chapter Review": "",
                    "Notes for Review": "dry-run: AI call skipped",
                }
            )
    else:
        # Phase 1: parallel AI extract + disambiguate (order-independent).
        # Previous-page title hint comes from OCR of the prior page so
        # continuation context is preserved without waiting on prior AI.
        logger.info(f"Starting parallel AI phase with max_workers={max_workers}")
        ai_by_order: dict[int, PageAIResult] = {}

        def _job(page: PageEntry) -> PageAIResult:
            # Do not feed OCR first-line as previous title — those are often
            # captions and poison continuation. Python validate_page rebuilds
            # continued titles from last_major_title in order.
            return _process_page_ai(
                page,
                ai_client=ai_client,
                model=model,
                prompt_config=prompt_config,
                taxonomy=taxonomy,
                publication_year=publication_year,
                full_page_count=full_page_count,
                max_retries=max_retries,
                previous_page_title_hint="(none)",
                name_index=name_index,
                name_word_buckets=name_word_buckets,
                membership_df=membership_df,
                chapter_index=chapter_index,
                canonical_chapters=canonical_chapters,
                fuzzy_cutoff=fuzzy_cutoff,
                max_candidates=max_candidates,
                usage_tracker=usage_tracker,
            )

        workers = max(1, min(max_workers, len(manifest)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_job, page): page.order for page in manifest}
            done = 0
            for fut in as_completed(futures):
                page_result = fut.result()
                ai_by_order[page_result.page.order] = page_result
                done += 1
                if page_result.error:
                    logger.error(
                        f"Page {page_result.page.order}/{len(manifest)} AI failed: {page_result.error}"
                    )
                else:
                    logger.info(f"Page {page_result.page.order}/{len(manifest)} AI done ({done}/{len(manifest)})")

        # Phase 2: sequential validation — continuation titles depend on prior page.
        last_major_title: str | None = None
        continuation_count = 0
        for page in manifest:
            page_result = ai_by_order[page.order]
            if page_result.error or page_result.extraction is None:
                metadata_rows.append(
                    {
                        "Order": page.order,
                        "Asset Page #": page.asset_page,
                        "Asset Filename Placeholder": page.asset_filename,
                        "Page Title": "",
                        "Names Referenced": "",
                        "Name Review": "",
                        "Greek Chapter Referenced": "",
                        "Chapter Review": "",
                        "Notes for Review": f"AI error: {page_result.error}",
                    }
                )
                qa_flag_rows.append(
                    {
                        "Order": page.order,
                        "Asset Page #": page.asset_page,
                        "Flag": "AI processing failure",
                        "Detail": str(page_result.error),
                    }
                )
                continue

            prior_major_title = last_major_title
            validated, last_major_title, continuation_count = validate_page(
                page_result.extraction,
                page_result.name_decisions,
                page_result.chapter_decisions,
                page_result.observed_to_candidates,
                page_result.observed_to_chapters,
                page_result.competing_counts,
                membership_df,
                canonical_chapters,
                taxonomy,
                page_text=page.clean_text,
                last_major_title=last_major_title,
                continuation_count=continuation_count,
                name_index=name_index,
                publication_year=publication_year,
                force_review_names=page_result.force_review_names,
            )

            # The physically last page of the issue is always the back cover,
            # even when its own visible heading is just the cover art/caption
            # text (e.g. "Membership Tradition") rather than the words "Back
            # Cover" (client rule). Label it without discarding that content.
            if page.order == full_page_count and validated.page_title:
                t = validated.page_title.strip()
                if t and not t.lower().startswith("back cover"):
                    validated.page_title = f"Back Cover — {t}"

            for row in validated.name_audit_rows:
                row["Order"] = page.order
            for row in validated.name_review_detail_rows:
                row["Order"] = page.order
            for row in validated.chapter_audit_rows:
                row["Order"] = page.order
            for row in validated.chapter_review_detail_rows:
                row["Order"] = page.order
            name_audit_rows.extend(validated.name_audit_rows)
            name_review_detail_rows.extend(validated.name_review_detail_rows)
            chapter_audit_rows.extend(validated.chapter_audit_rows)
            chapter_review_detail_rows.extend(validated.chapter_review_detail_rows)

            meta_row = {
                "Order": page.order,
                "Asset Page #": page.asset_page,
                "Asset Filename Placeholder": page.asset_filename,
                "Printed Page #": validated.printed_page_number,
                "Page Title": validated.page_title,
                "Names Referenced": "; ".join(validated.names_referenced),
                "Name Review": "; ".join(validated.name_review),
                "Greek Chapter Referenced": "; ".join(validated.chapters_referenced),
                "Chapter Review": "; ".join(validated.chapter_review),
                "Subjects": "; ".join(validated.subjects),
                "Suggested Subjects": "; ".join(validated.suggested_subjects),
                "Notes for Review": validated.notes,
            }
            metadata_rows.append(meta_row)

            name_audit_finals = {
                r["Final Formatted/Derived Name"]
                for r in validated.name_audit_rows
                if r.get("Final Formatted/Derived Name")
            }
            chapter_audit_finals = {
                r["Canonical Chapter"]
                for r in validated.chapter_audit_rows
                if r.get("Canonical Chapter")
            }
            qa_flag_rows.extend(
                build_page_qa_flags(
                    order=page.order,
                    asset_page=page.asset_page,
                    page_text=page.clean_text,
                    page_title=validated.page_title or "",
                    names_referenced=validated.names_referenced,
                    name_review=validated.name_review,
                    chapters_referenced=validated.chapters_referenced,
                    chapter_review=validated.chapter_review,
                    name_audit_finals=name_audit_finals,
                    chapter_audit_finals=chapter_audit_finals,
                    printed_page=validated.printed_page_number,
                    publication_year=publication_year,
                    ocr_chars=len(page.clean_text),
                    min_ocr_chars=_MIN_OCR_CHARS,
                    last_major_title=prior_major_title,
                )
            )
            logger.info(f"Page {page.order}/{len(manifest)} validated")

        if bool(config.get("matching", {}).get("infer_printed_page_numbers", True)):
            for filled in infer_printed_page_numbers(metadata_rows):
                qa_flag_rows.append(
                    {
                        "Order": filled["Order"],
                        "Asset Page #": filled["Asset Page #"],
                        "Flag": "printed page number inferred",
                        "Detail": (
                            f"Inferred as {filled['Inferred Value']} "
                            f"(between printed {filled['Prev Printed']} and {filled['Next Printed']})"
                        ),
                    }
                )
        qa_flag_rows.extend(add_missing_printed_page_flags(metadata_rows))

    if ai_by_order:
        export_name_candidate_log(
            {order: r.observed_to_candidates for order, r in ai_by_order.items()},
            f"{delivery_dir}/name_candidate_log.csv",
        )
        export_chapter_candidate_log(
            {order: r.observed_to_chapters for order, r in ai_by_order.items()},
            f"{delivery_dir}/chapter_candidate_log.csv",
        )
    export_usage_summary(usage_tracker.records, f"{delivery_dir}/usage_summary.md")
    export_validation_report(
        metadata_rows=metadata_rows,
        name_audit_rows=name_audit_rows,
        name_review_detail_rows=name_review_detail_rows,
        chapter_audit_rows=chapter_audit_rows,
        chapter_review_detail_rows=chapter_review_detail_rows,
        qa_flag_rows=qa_flag_rows,
        out_path=f"{delivery_dir}/validation_report.md",
    )
    try:
        all_lines = Path(config["paths"]["log_file"]).read_text(
            encoding="utf-8", errors="replace"
        ).splitlines(keepends=True)
        Path(f"{delivery_dir}/processing_log.txt").write_text(
            "".join(all_lines[pre_run_line_count:]), encoding="utf-8"
        )
    except FileNotFoundError:
        pass

    written_path = build_workbook(
        metadata_rows,
        name_audit_rows,
        name_review_detail_rows,
        chapter_audit_rows,
        chapter_review_detail_rows,
        qa_flag_rows,
        run_note_rows,
        config["paths"]["output_workbook"],
    )
    if written_path != config["paths"]["output_workbook"]:
        logger.info(f"Wrote fallback path: {written_path}")
    logger.info(f"Workbook written to {written_path}")

    csv_path = build_metadata_csv(metadata_rows, config["paths"]["output_metadata_csv"])
    logger.info(f"Metadata CSV written to {csv_path}")

    return written_path
