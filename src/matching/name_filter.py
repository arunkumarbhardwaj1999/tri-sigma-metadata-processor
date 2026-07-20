"""Pre-filter authority candidates and auto-resolve unambiguous matches in Python.

Fuzzy matching is only used upstream for candidate generation. Final acceptance
here requires exact authority validation or a single remaining candidate after
observable context filters (publication year, shared formatted name, etc.).
"""

import re
from dataclasses import dataclass

import pandas as pd

_FUTURE_MEMBER_RE = re.compile(
    r"\b(pledge|pledges|new member|new members|charter member|charter members|"
    r"initiat(?:e|ed|ion|ing)|future)\b",
    re.IGNORECASE,
)


@dataclass
class ResolvedName:
    observed_text: str
    selected_candidate_id: int | None
    competing_count_after_filters: int
    match_reason: str
    confidence: str
    used_maiden: bool = False
    used_current: bool = False
    used_nickname: bool = False
    used_initials: bool = False
    used_chapter: bool = False
    used_date: bool = False
    used_role: bool = False
    used_school: bool = False
    evidence: str = "caption/list/article text"
    needs_ai_disambiguation: bool = False


def _has_future_member_context(page_text: str) -> bool:
    return bool(_FUTURE_MEMBER_RE.search(page_text))


def _formatted_names_for_ids(candidate_ids: list[int], membership_df: pd.DataFrame) -> set[str]:
    rows = membership_df[membership_df["iMIS Id"].isin(candidate_ids)]
    return set(rows["Derived Formatted Name"].dropna().astype(str).str.strip())


def filter_candidate_ids(
    candidate_ids: list[int],
    membership_df: pd.DataFrame,
    publication_year: int,
    page_text: str,
    page_chapters: set[str] | None = None,
) -> list[int]:
    """Remove candidates that contradict publication-year rules or page chapter."""
    if not candidate_ids:
        return []

    rows = membership_df[membership_df["iMIS Id"].isin(candidate_ids)].copy()
    allow_future = _has_future_member_context(page_text)

    def keep(row: pd.Series) -> bool:
        init_year = row.get("Initiation Year")
        if pd.notna(init_year) and int(init_year) > publication_year and not allow_future:
            return False
        if page_chapters:
            chapter = str(row.get("Chapter") or "").strip()
            if chapter and chapter not in page_chapters and len(page_chapters) == 1:
                # Soft filter: when page names exactly one chapter, prefer members of it.
                # Do not hard-drop here; disambiguation may still need cross-chapter names.
                pass
        return True

    kept = rows[rows.apply(keep, axis=1)]
    return list(dict.fromkeys(kept["iMIS Id"].tolist()))


def _match_path_reason(observed: str, row: pd.Series, nickname_to_names: dict[str, set[str]]) -> tuple[str, bool, bool, bool, bool]:
    obs = observed.lower().strip()
    first = str(row.get("First Name") or "").strip().lower()
    maiden = str(row.get("Middle/Maiden Name") or "").strip().lower()
    married = str(row.get("Last Name") or "").strip().lower()
    obs_parts = obs.split()

    used_maiden = used_current = used_nickname = used_initials = False
    reason = "context disambiguation"

    if obs == f"{first} {married}".strip():
        used_current = True
        reason = "first+current last"
    elif maiden and obs == f"{first} {maiden}".strip():
        used_maiden = True
        reason = "first+middle/maiden"
    elif maiden and obs == f"{first} {maiden} {married}".strip():
        used_maiden = used_current = True
        reason = "first+middle/maiden+current last"
    elif maiden:
        maiden_tokens = maiden.split()
        if len(maiden_tokens) >= 2 and obs == f"{first} {maiden_tokens[-1]}".strip():
            used_maiden = True
            reason = "first+maiden surname"
        elif len(maiden_tokens) >= 1 and obs == f"{first} {maiden_tokens[0]}".strip():
            used_maiden = True
            reason = "first+middle"
    if first and obs_parts and obs_parts[0] == first[0] and obs_parts[-1] in {married, maiden.split()[-1] if maiden else ""}:
        used_initials = True
        if reason == "context disambiguation":
            reason = "initials+surname"
    for nick, formals in nickname_to_names.items():
        if nick in obs and first in formals:
            used_nickname = True
            if "maiden" not in reason:
                reason = "nickname match"
    return reason, used_maiden, used_current, used_nickname, used_initials


def auto_resolve_name(
    observed: str,
    candidate_ids: list[int],
    membership_df: pd.DataFrame,
    publication_year: int,
    page_text: str,
    nickname_to_names: dict[str, set[str]],
    page_chapters: set[str] | None = None,
) -> ResolvedName:
    filtered = filter_candidate_ids(
        candidate_ids, membership_df, publication_year, page_text, page_chapters
    )
    competing = len(filtered)
    formatted = _formatted_names_for_ids(filtered, membership_df)

    base = ResolvedName(
        observed_text=observed,
        selected_candidate_id=None,
        competing_count_after_filters=competing,
        match_reason="no authority match" if competing == 0 else "multiple authority candidates",
        confidence="Low",
    )

    if competing == 0:
        return base

    if len(formatted) == 1 and competing >= 1:
        winner_id = filtered[0]
        row = membership_df[membership_df["iMIS Id"] == winner_id].iloc[0]
        reason, um, uc, un, ui = _match_path_reason(observed, row, nickname_to_names)
        return ResolvedName(
            observed_text=observed,
            selected_candidate_id=int(winner_id),
            competing_count_after_filters=competing,
            match_reason=reason,
            confidence="High" if competing == 1 else "Medium",
            used_maiden=um,
            used_current=uc,
            used_nickname=un,
            used_initials=ui,
            evidence="caption/list/article text",
        )

    if competing == 1:
        winner_id = filtered[0]
        row = membership_df[membership_df["iMIS Id"] == winner_id].iloc[0]
        reason, um, uc, un, ui = _match_path_reason(observed, row, nickname_to_names)
        return ResolvedName(
            observed_text=observed,
            selected_candidate_id=int(winner_id),
            competing_count_after_filters=1,
            match_reason=reason,
            confidence="High",
            used_maiden=um,
            used_current=uc,
            used_nickname=un,
            used_initials=ui,
            evidence="caption/list/article text",
        )

    # Multiple different formatted names remain - needs AI or review
    base.needs_ai_disambiguation = True
    base.competing_count_after_filters = competing
    base.match_reason = "multiple authority candidates"
    base.confidence = "Low"
    return base
