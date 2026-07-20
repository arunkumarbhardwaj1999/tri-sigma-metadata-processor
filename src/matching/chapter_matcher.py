"""Match observed chapter text on a page against the chapter authority list.

Only ever returns candidates from the canonical Chapter List - never an
invented or inferred chapter name.
"""

from src.matching.candidate_generator import normalize
from src.matching.chapter_aliases import (
    is_non_chapter_abbreviation,
    resolve_chapter_alias,
)
from src.matching.fuzzy_matcher import fuzzy_best_matches


def build_chapter_index(canonical_chapters: set[str]) -> dict[str, str]:
    """normalized name -> canonical Chapter value."""
    return {normalize(name): name for name in canonical_chapters}


def _desingularize(query: str) -> str:
    """Strip a colloquial plural 's' from each word (e.g. observed text like
    "Alpha Nus" meaning "members of Alpha Nu"). No canonical Greek-letter
    chapter name ends in 's', so this is safe and never masks a real chapter.
    """
    return " ".join(word[:-1] if word.endswith("s") and len(word) > 1 else word for word in query.split())


def lookup_chapter_candidates(
    observed_text: str,
    chapter_index: dict[str, str],
    fuzzy_cutoff: int = 85,
    fuzzy_limit: int = 3,
    canonical_chapters: set[str] | None = None,
) -> list[str]:
    if is_non_chapter_abbreviation(observed_text):
        return []

    query = normalize(observed_text)
    if not query:
        return []

    if canonical_chapters:
        alias = resolve_chapter_alias(observed_text, canonical_chapters)
        if alias:
            return [alias]

    if query in chapter_index:
        return [chapter_index[query]]

    desingularized = _desingularize(query)
    if desingularized != query and desingularized in chapter_index:
        return [chapter_index[desingularized]]

    # Single-letter / single-token chapters must be exact. Fuzzy matching
    # "Sigma"/"Rho"/OCR noise against the full list creates false candidates.
    if " " not in query:
        return []

    fuzzy_hits = fuzzy_best_matches(
        query, list(chapter_index.keys()), fuzzy_cutoff, fuzzy_limit
    )
    return list(dict.fromkeys(chapter_index[key] for key, _score in fuzzy_hits))
