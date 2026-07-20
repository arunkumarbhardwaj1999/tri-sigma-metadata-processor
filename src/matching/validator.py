"""Final validation pass: model decisions are never trusted directly.

Every selected name/chapter must resolve to authority values. Client rules for
Sigma exclusion, Title Case presentation, and Name Review cleanliness are
enforced here in Python after the model responds.
"""

from dataclasses import dataclass, field
import re

import pandas as pd

from src.ai.schemas import ChapterDecision, NameDecision, PageExtraction
from src.matching.candidate_generator import normalize
from src.matching.postprocess import (
    apply_continuation_title,
    clean_name_review_value,
    dedupe_covered_single_letter_chapters,
    finalize_name_review,
    is_exact_index_hit,
    observed_surname_matches_authority,
    observed_tokens_in_page_text,
    should_exclude_chapter,
    to_title_case,
)
from src.matching.chapter_aliases import (
    is_non_chapter_abbreviation,
    resolve_chapter_alias,
)


@dataclass
class ValidatedPage:
    page_title: str
    printed_page_number: str | None = None
    names_referenced: list[str] = field(default_factory=list)
    name_review: list[str] = field(default_factory=list)
    chapters_referenced: list[str] = field(default_factory=list)
    chapter_review: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    suggested_subjects: list[str] = field(default_factory=list)
    name_audit_rows: list[dict] = field(default_factory=list)
    name_review_detail_rows: list[dict] = field(default_factory=list)
    chapter_audit_rows: list[dict] = field(default_factory=list)
    chapter_review_detail_rows: list[dict] = field(default_factory=list)
    notes: str = ""


def _classify_subjects(
    subject_terms: list[str], taxonomy: list[str]
) -> tuple[list[str], list[str]]:
    taxonomy_by_lower = {t.lower(): t for t in taxonomy}
    approved: list[str] = []
    suggested: list[str] = []
    for term in subject_terms:
        canonical = taxonomy_by_lower.get(term.strip().lower())
        if canonical:
            if canonical not in approved:
                approved.append(canonical)
        elif term.strip() and term.strip() not in suggested:
            suggested.append(term.strip())
    return approved, suggested


def _year_or_none(value) -> int | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _validate_name_decision(
    decision: NameDecision,
    offered_candidates: list[dict],
    membership_by_id: dict[int, str],
    membership_df: pd.DataFrame,
    competing_after_filters: int,
    exact_index_hit: bool,
    page_text: str = "",
    publication_year: int | None = None,
    force_review_when_unmatched: bool = False,
) -> tuple[str | None, dict, dict | None]:
    offered_ids = {c["iMIS Id"] for c in offered_candidates}
    audit_row = {
        "Observed Text": decision.observed_text,
        "Authority ID": decision.selected_candidate_id,
        "Evidence": "caption/list/article text",
        "Match Reason": decision.match_reason or decision.reasoning,
        "Confidence": decision.confidence or "Medium",
        "Used Maiden Name Evidence": decision.used_maiden_name_evidence,
        "Used Current/Married Name Evidence": decision.used_current_married_name_evidence,
        "Used Nickname Evidence": decision.used_nickname_evidence,
        "Used Initials Evidence": decision.used_initials_evidence,
        "Used Chapter Evidence": decision.used_chapter_evidence,
        "Used Date Evidence": decision.used_date_evidence,
        "Used Role Evidence": decision.used_role_evidence,
        "Used School Evidence": decision.used_school_evidence,
        "Competing Candidate Count After Filters": competing_after_filters,
        "Selected Member Initiation Year": None,
        "Selected Member Chapter": None,
        "Selected Member Birth Year": None,
        "Selected Member Death Year": None,
        "Publication Year Used": publication_year,
    }
    review_detail = None

    def _review(reason: str) -> tuple[str | None, dict, dict | None]:
        audit_row["Final Formatted/Derived Name"] = None
        cleaned = clean_name_review_value(decision.observed_text)
        detail = None
        if cleaned:
            detail = {
                "Observed Text": cleaned,
                "Evidence": "caption/list/article text",
                "Reason for Review": reason,
                "Candidate Count After Filters": competing_after_filters,
                "Chapter Context": "",
                "Used Date Filter": decision.used_date_evidence,
            }
        return None, audit_row, detail

    if decision.selected_candidate_id is None:
        if not offered_candidates:
            # Default: a name with zero authority candidates at all is
            # silently dropped (unchanged prior behavior - both the AI's own
            # extraction and the bulk dense-page harvest are noisy enough
            # that treating every miss as reviewable would flood Name
            # Review). Client rule for the profile/caption harvester
            # specifically: those names ARE precise enough that an
            # unmatched one still belongs in Name Review, not dropped.
            if force_review_when_unmatched:
                return _review(decision.reasoning or "No authority candidate found")
            audit_row["Final Formatted/Derived Name"] = None
            return None, audit_row, None
        return _review(decision.reasoning or "No confident authority match")

    if decision.selected_candidate_id not in offered_ids:
        return _review("Selected id not in offered candidates")

    # Observed tokens must be findable on the page (anti-hallucination).
    if page_text and not observed_tokens_in_page_text(decision.observed_text, page_text):
        return _review("Observed name tokens not found in page OCR text")

    rows = membership_df[membership_df["iMIS Id"] == decision.selected_candidate_id]
    if rows.empty:
        return _review("Candidate id not found in authority file")
    row = rows.iloc[0]

    # Client: page surname must equal authority surname/maiden token.
    if not observed_surname_matches_authority(decision.observed_text, row):
        return _review("Observed surname does not equal authority surname/maiden token")

    # Precision over recall: only accept when exactly one candidate remains.
    # Chapter/role context does not uniquely identify among multiple people
    # (client leaves cases like "Janice Smith" in Name Review).
    if competing_after_filters != 1:
        return _review(
            "Multiple or zero authority candidates remain after filters - Name Review"
        )

    if not exact_index_hit:
        contextual_evidence = any(
            [
                decision.used_chapter_evidence,
                decision.used_role_evidence,
                decision.used_school_evidence,
                decision.used_maiden_name_evidence,
            ]
        )
        if not contextual_evidence:
            return _review(
                "Fuzzy-only match requires chapter/role/school/maiden evidence"
            )

    # Maiden-only page forms (surname equals maiden, not current last): keep only
    # when the model cited maiden evidence. Common maiden surnames otherwise go
    # to Name Review (matches client treatment of ambiguous "Janice Smith").
    parts = decision.observed_text.replace(".", " ").split()
    if len(parts) >= 2:
        surname = parts[-1].lower()
        last = str(row.get("Last Name") or "").strip().lower()
        maiden = str(row.get("Middle/Maiden Name") or "").strip().lower()
        maiden_toks = maiden.split()
        maiden_surname = maiden_toks[-1] if maiden_toks else maiden
        if surname and surname != last and surname == maiden_surname:
            if not decision.used_maiden_name_evidence:
                return _review("Maiden-surname-only form without maiden evidence flag")
            if len(surname) <= 5 and not decision.used_chapter_evidence:
                return _review("Short maiden surname without chapter evidence")

    final_name = membership_by_id.get(decision.selected_candidate_id)
    if not final_name:
        return _review("Candidate id not found in authority file")

    audit_row["Final Formatted/Derived Name"] = final_name
    audit_row["Selected Member Initiation Year"] = _year_or_none(row.get("Initiation Year"))
    ch = row.get("Chapter")
    audit_row["Selected Member Chapter"] = (
        None if ch is None or (isinstance(ch, float) and pd.isna(ch)) else str(ch).strip()
    )
    audit_row["Selected Member Birth Year"] = _year_or_none(row.get("Birth Year"))
    audit_row["Selected Member Death Year"] = _year_or_none(row.get("Death Year"))
    audit_row["Publication Year Used"] = publication_year
    return final_name, audit_row, None


def _validate_chapter_decision(
    decision: ChapterDecision,
    offered_chapters: list[str],
    canonical_chapters: set[str],
    page_text: str,
) -> tuple[str | None, bool, dict, dict | None]:
    observed = (decision.observed_text or "").strip()
    selected = decision.selected_chapter

    # Alias normalize before acceptance checks.
    if selected is None and observed:
        alias = resolve_chapter_alias(observed, canonical_chapters)
        if alias:
            selected = alias

    audit_row = {
        "Observed Text": observed,
        "Canonical Chapter": selected,
        "Authority Match Source": "chapter authority file",
        "Evidence": "caption/list/article text",
        "Notes": decision.reasoning,
    }
    review_detail = None

    if is_non_chapter_abbreviation(observed):
        audit_row["Canonical Chapter"] = None
        audit_row["Notes"] = "Excluded - non-chapter role/office abbreviation"
        return None, True, audit_row, None

    if selected is None:
        if decision.is_decorative_or_masthead or should_exclude_chapter(
            observed, None, page_text
        ):
            audit_row["Canonical Chapter"] = None
            audit_row["Notes"] = (
                decision.reasoning or "Excluded - decorative/masthead/org reference"
            )
            return None, True, audit_row, None
        review_detail = {
            "Observed Text": observed,
            "Reason for Review": decision.reasoning or "Ambiguous chapter reference",
            "Evidence": "caption/list/article text",
        }
        return None, False, audit_row, review_detail

    if should_exclude_chapter(observed, selected, page_text):
        audit_row["Canonical Chapter"] = None
        audit_row["Notes"] = "Excluded - Sigma/org masthead or single-letter without chapter context"
        return None, True, audit_row, None

    # After alias resolution, selected may not be in original offered list —
    # allow if it is a known alias of the observed text or was offered.
    if selected not in offered_chapters and selected not in canonical_chapters:
        review_detail = {
            "Observed Text": observed,
            "Reason for Review": "Selected chapter not in offered candidates",
            "Evidence": "caption/list/article text",
        }
        return None, False, audit_row, review_detail

    if selected not in canonical_chapters:
        review_detail = {
            "Observed Text": observed,
            "Reason for Review": "Not an authority-valid chapter",
            "Evidence": "caption/list/article text",
        }
        return None, False, audit_row, review_detail

    audit_row["Canonical Chapter"] = selected
    return selected, False, audit_row, None


def _merge_duplicate_audit_rows(
    rows: list[dict], key_field: str, observed_field: str = "Observed Text"
) -> list[dict]:
    result: list[dict] = []
    index_by_key: dict[str, int] = {}
    for row in rows:
        key = (
            row.get(key_field)
            if row.get("Final Formatted/Derived Name") or row.get("Canonical Chapter")
            else None
        )
        if key and key in index_by_key:
            existing = result[index_by_key[key]]
            variants = existing[observed_field].split("; ")
            if row[observed_field] not in variants:
                existing[observed_field] = f"{existing[observed_field]}; {row[observed_field]}"
            continue
        result.append(dict(row))
        if key:
            index_by_key[key] = len(result) - 1
    return result


def validate_page(
    extraction: PageExtraction,
    name_decisions: list[NameDecision],
    chapter_decisions: list[ChapterDecision],
    observed_to_candidates: dict[str, list[dict]],
    observed_to_chapters: dict[str, list[str]],
    competing_counts: dict[str, int],
    membership_df: pd.DataFrame,
    canonical_chapters: set[str],
    taxonomy: list[str],
    page_text: str = "",
    last_major_title: str | None = None,
    continuation_count: int = 0,
    name_index: dict[str, list[int]] | None = None,
    publication_year: int | None = None,
    force_review_names: set[str] | None = None,
) -> tuple[ValidatedPage, str | None, int]:
    membership_by_id = dict(
        zip(membership_df["iMIS Id"], membership_df["Derived Formatted Name"])
    )
    name_index = name_index or {}
    force_review_names = force_review_names or set()

    display_title, updated_major, updated_cont = apply_continuation_title(
        extraction.page_title, last_major_title, continuation_count
    )
    # Title Case only for non-continuation display strings that still need it.
    # Continuation helper already returns a clean Title-Case base + lowercase "continued".
    if display_title and " continued" not in display_title.lower():
        display_title = to_title_case(display_title)

    result = ValidatedPage(
        page_title=display_title,
        printed_page_number=extraction.printed_page_number,
        notes=extraction.notes,
    )
    result.subjects, result.suggested_subjects = _classify_subjects(
        extraction.subject_terms, taxonomy
    )

    for decision in name_decisions:
        offered = observed_to_candidates.get(decision.observed_text, [])
        competing = competing_counts.get(decision.observed_text, len(offered))
        exact_hit = is_exact_index_hit(decision.observed_text, name_index)
        force_review = normalize(decision.observed_text) in force_review_names
        final_name, audit_row, review_detail = _validate_name_decision(
            decision,
            offered,
            membership_by_id,
            membership_df,
            competing,
            exact_hit,
            page_text=page_text,
            publication_year=publication_year,
            force_review_when_unmatched=force_review,
        )
        # Column feature titles like "With Emily . . ." should not auto-tag the
        # columnist as Names Referenced (client omits them).
        if final_name:
            m = re.search(r"^with\s+([A-Za-z]+)", display_title or "", flags=re.IGNORECASE)
            if m and m.group(1).lower() in normalize(decision.observed_text).split():
                final_name = None
                review_detail = None
                audit_row["Final Formatted/Derived Name"] = None
                audit_row["Match Reason"] = "Excluded - page columnist/byline persona"
        # Only keep accepted matches in Name_Match_Audit for Metadata-linked names;
        # review details go to Name_Review_Detail. Keep rejected attempts for QA.
        if final_name or review_detail is not None or decision.selected_candidate_id is not None:
            result.name_audit_rows.append(audit_row)
        if final_name:
            if final_name not in result.names_referenced:
                result.names_referenced.append(final_name)
        elif review_detail is not None:
            cleaned = clean_name_review_value(decision.observed_text)
            if cleaned and cleaned not in result.name_review:
                result.name_review.append(cleaned)
            result.name_review_detail_rows.append(review_detail)

    for decision in chapter_decisions:
        offered = observed_to_chapters.get(decision.observed_text, [])
        final_chapter, excluded, audit_row, review_detail = _validate_chapter_decision(
            decision, offered, canonical_chapters, page_text
        )
        if final_chapter:
            if final_chapter not in result.chapters_referenced:
                result.chapters_referenced.append(final_chapter)
            result.chapter_audit_rows.append(audit_row)
        elif not excluded:
            observed = (decision.observed_text or "").strip()
            if is_non_chapter_abbreviation(observed):
                continue
            # Alias may still resolve a review item to a real chapter.
            alias = resolve_chapter_alias(observed, canonical_chapters)
            if alias and alias in canonical_chapters:
                if alias not in result.chapters_referenced:
                    result.chapters_referenced.append(alias)
                result.chapter_audit_rows.append(
                    {
                        "Observed Text": observed,
                        "Canonical Chapter": alias,
                        "Authority Match Source": "chapter alias table",
                        "Evidence": "caption/list/article text",
                        "Notes": "Normalized via chapter alias table",
                    }
                )
                continue
            if observed and observed not in result.chapter_review:
                result.chapter_review.append(observed)
            if review_detail:
                result.chapter_review_detail_rows.append(review_detail)

    result.chapters_referenced = dedupe_covered_single_letter_chapters(
        result.chapters_referenced
    )

    # Name_Match_Audit: one row per unique accepted final name only (client format).
    accepted = [r for r in result.name_audit_rows if r.get("Final Formatted/Derived Name")]
    result.name_audit_rows = _merge_duplicate_audit_rows(
        accepted, key_field="Final Formatted/Derived Name"
    )
    # Chapter_Audit must match final Greek Chapter Referenced exactly.
    accepted_set = set(result.chapters_referenced)
    result.chapter_audit_rows = [
        r
        for r in result.chapter_audit_rows
        if r.get("Canonical Chapter") in accepted_set
    ]
    result.chapter_audit_rows = _merge_duplicate_audit_rows(
        result.chapter_audit_rows, key_field="Canonical Chapter"
    )

    # Final deterministic cleanup pass over Name Review (client rule):
    # drop bylines already represented in Names Referenced, and drop
    # non-person text (roles, headings, locations, OCR fragments).
    result.name_review = finalize_name_review(
        result.name_review, result.names_referenced, result.page_title
    )

    return result, updated_major, updated_cont
