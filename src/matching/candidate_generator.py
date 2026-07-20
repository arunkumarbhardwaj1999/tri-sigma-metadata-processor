"""Generate name-candidate keys from authority member records, and look up
observed page text against them.

Covers the required candidate forms:
First+Last(current), First+Maiden, First+Maiden+Married, Nickname+Maiden,
Nickname+Middle/Maiden, Nickname+Married, Initials+Surname.

The "Middle/Maiden Name" authority column is ambiguous (sometimes a middle
name, sometimes a maiden surname) so every key is generated both ways -
matching never assumes which one it is.

This index is built once from the full membership file and reused for
every page - we never re-scan 146k rows per page.
"""

import re
from collections import defaultdict

import pandas as pd

from src.matching.fuzzy_matcher import fuzzy_best_matches

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower().replace(".", "").strip()
    return _WHITESPACE.sub(" ", text)


def generate_member_keys(
    row: pd.Series, name_to_nicknames: dict[str, set[str]]
) -> set[str]:
    first = str(row.get("First Name") or "").strip()
    maiden = str(row.get("Middle/Maiden Name") or "").strip()
    married = str(row.get("Last Name") or "").strip()

    keys: set[str] = set()

    def add(*parts: str) -> None:
        parts = [p for p in parts if p]
        if parts:
            keys.add(normalize(" ".join(parts)))

    # First + Last (current/married)
    add(first, married)
    # First + full Middle/Maiden field
    add(first, maiden)
    # First + Maiden + Married
    add(first, maiden, married)

    first_tokens = first.split() if first else []
    maiden_tokens = maiden.split() if maiden else []

    if len(first_tokens) >= 2:
        # Page may show only the leading first name (e.g. "Mary Ross" when
        # authority First Name is "Mary Louise" and Middle/Maiden is "Ross").
        lead_first = first_tokens[0]
        add(lead_first, married)
        add(lead_first, maiden)
        if maiden_tokens:
            add(lead_first, maiden_tokens[-1])
            add(lead_first, maiden_tokens[0])
        if len(first_tokens) >= 2 and maiden_tokens:
            add(lead_first, first_tokens[1], maiden_tokens[-1])

    if len(maiden_tokens) >= 2:
        # First + maiden surname token (e.g. "Mary Ross" -> Middle/Maiden "Louise Ross")
        add(first, maiden_tokens[-1])
        # First + middle name token
        add(first, maiden_tokens[0])
        # First + middle + maiden surname
        add(first, maiden_tokens[0], maiden_tokens[-1])
    elif len(maiden_tokens) == 1:
        add(first, maiden_tokens[0])

    # Initials + Surname
    if first:
        initial = first[0]
        add(initial, married)
        if maiden_tokens:
            add(initial, maiden_tokens[-1])
        elif maiden:
            add(initial, maiden)

    # Nickname variants, looked up from the reverse Nicknames Reference map
    for nickname in name_to_nicknames.get(first.lower(), set()):
        add(nickname, married)
        add(nickname, maiden)
        if maiden_tokens:
            add(nickname, maiden_tokens[-1])
            add(nickname, maiden_tokens[0])
            add(nickname, maiden_tokens[0], maiden_tokens[-1])
    if first_tokens:
        lead = first_tokens[0].lower()
        for nickname in name_to_nicknames.get(lead, set()):
            add(nickname, married)
            if maiden_tokens:
                add(nickname, maiden_tokens[-1])

    keys.discard("")
    return keys


def build_candidate_index(
    membership_df: pd.DataFrame, name_to_nicknames: dict[str, set[str]]
) -> dict[str, list[int]]:
    """normalized key -> list of iMIS Ids that key could refer to."""
    index: dict[str, list[int]] = defaultdict(list)
    for _, row in membership_df.iterrows():
        member_id = row["iMIS Id"]
        for key in generate_member_keys(row, name_to_nicknames):
            index[key].append(member_id)
    return dict(index)


def build_word_buckets(index: dict[str, list[int]]) -> dict[str, list[str]]:
    """first token -> keys starting with that token.

    Fuzzy-matching a query against all ~800k keys is too slow to run per
    observed phrase per page. Every generated key starts with a first name,
    nickname, or initial, so bucketing on the first token narrows the fuzzy
    search space to a few hundred keys without changing what can match.
    """
    buckets: dict[str, list[str]] = defaultdict(list)
    for key in index:
        first_token = key.split(" ", 1)[0]
        buckets[first_token].append(key)
    return dict(buckets)


def lookup_candidates(
    observed_text: str,
    index: dict[str, list[int]],
    word_buckets: dict[str, list[str]],
    fuzzy_cutoff: int = 85,
    fuzzy_limit: int = 5,
    first_token_fuzzy_cutoff: int = 72,
) -> list[int]:
    """Return candidate iMIS Ids for an observed name string.

    Exact normalized match first; fuzzy match only used to widen the
    candidate pool when there's no exact hit - never to finalize a match.
    Fuzzy search is restricted to keys sharing the query's first token (fast
    across a ~800k-key index). If OCR garbled the first name itself (so no
    bucket matches exactly), the first token is fuzzy-matched against the
    small set of distinct first tokens (thousands, not 800k) to find close
    buckets before giving up - otherwise a single garbled letter in the
    first name would silently produce zero candidates.
    """
    query = normalize(observed_text)
    if not query:
        return []

    if query in index:
        return list(dict.fromkeys(index[query]))

    query_first_token = query.split(" ", 1)[0]
    fuzzy_choices = list(word_buckets.get(query_first_token, []))

    if not fuzzy_choices:
        close_tokens = fuzzy_best_matches(
            query_first_token, list(word_buckets.keys()), first_token_fuzzy_cutoff, limit=5
        )
        for token, _score in close_tokens:
            fuzzy_choices.extend(word_buckets[token])

    if not fuzzy_choices:
        return []

    fuzzy_hits = fuzzy_best_matches(query, fuzzy_choices, fuzzy_cutoff, fuzzy_limit)
    candidate_ids: list[int] = []
    for matched_key, _score in fuzzy_hits:
        candidate_ids.extend(index[matched_key])
    return list(dict.fromkeys(candidate_ids))
