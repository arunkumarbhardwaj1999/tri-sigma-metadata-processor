"""Generic fuzzy-string matching, isolated behind one function so the
scoring algorithm/library can be swapped later without touching the
candidate-generation logic that calls it.
"""

from rapidfuzz import fuzz, process


def fuzzy_best_matches(
    query: str, choices: list[str], cutoff: int = 85, limit: int = 5
) -> list[tuple[str, float]]:
    """Return up to `limit` choices scoring >= cutoff, best first.

    Only used to narrow down CANDIDATES - never to pick a final answer.
    """
    if not query or not choices:
        return []

    results = process.extract(
        query, choices, scorer=fuzz.token_sort_ratio, score_cutoff=cutoff, limit=limit
    )
    return [(match, score) for match, score, _ in results]
