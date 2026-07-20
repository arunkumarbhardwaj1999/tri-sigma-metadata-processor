"""Chapter aliases and non-chapter role abbreviations.

Client request: normalize clear chapter abbreviations via an alias table, and
never put role abbreviations (RAD, RCD, NPC, AAB, PH, RPM, etc.) or other-Greek
honorary/professional society names into Chapter Review.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from src.matching.candidate_generator import normalize

# Non-chapter office / program abbreviations that appear near chapter text.
NON_CHAPTER_ABBREVIATIONS = {
    "rad",
    "rcd",
    "npc",
    "aab",
    "ph",
    "rpm",
    "npc delegate",
    "alumne",
    "alumnae",
    "collegiate",
    "pres",
    "president",
    "vp",
    "treas",
    "sec",
    "secretary",
    "treasurer",
}

# Honorary / professional Greek-letter societies that are not Tri Sigma
# chapters. Client request: exclude these from Chapter Review entirely
# rather than leaving them as unresolved review noise.
NON_CHAPTER_HONOR_SOCIETIES = {
    "phi kappa phi",
    "kappa delta pi",
    "pi gamma mu",
    "lambda kappa sigma",
    "sigma epsilon sigma",
    "delta kappa gamma",
}

# Common OCR / print abbreviations -> canonical Chapter List spellings.
# Keys are normalized (lowercase, no periods). Values must match Chapter List.
CHAPTER_ALIASES: dict[str, str] = {
    "a alpha": "Alpha Alpha",
    "a delta": "Alpha Delta",
    "a kappa": "Alpha Kappa",
    "a nu": "Alpha Nu",
    "a phi": "Alpha Phi",
    "a rho": "Alpha Rho",
    "a xi": "Alpha Xi",
    "a gamma": "Alpha Gamma",
    "a epsilon": "Alpha Epsilon",
    "a iota": "Alpha Iota",
    "a sigma": "Alpha Sigma",
    "a theta": "Alpha Theta",
    "a pi": "Alpha Pi",
    "a mu": "Alpha Mu",
    "a chi": "Alpha Chi",
    "a psi": "Alpha Psi",
    "a lambda": "Alpha Lambda",
    "b gamma": "Beta Gamma",
    "b kappa": "Beta Kappa",
    "b psi": "Beta Psi",
    "b nu": "Beta Nu",
    "b iota": "Beta Iota",
    "b phi": "Beta Phi",
    "b xi": "Beta Xi",
    "b upsilon": "Beta Upsilon",
    "b rho": "Beta Rho",
    "b pi": "Beta Pi",
    "b tau": "Beta Tau",
    "b beta": "Beta Beta",
    "b eta": "Beta Eta",
    "b alpha": "Beta Alpha",
    "b zeta": "Beta Zeta",
    "b theta": "Beta Theta",
    "b mu": "Beta Mu",
    "b sigma": "Beta Sigma",
    "g gamma": "Gamma Gamma",
    "g pi": "Gamma Pi",
    "gamma gamma chapter": "Gamma Gamma",
    "pi chapter": "Pi",
    "lambda chapter": "Lambda",
    "kappa chapter": "Kappa",
    "mu chapter": "Mu",
    "omicron chapter": "Omicron",
}


def is_non_chapter_abbreviation(text: str) -> bool:
    q = normalize(text)
    if not q:
        return True
    if q in NON_CHAPTER_ABBREVIATIONS:
        return True
    if q in NON_CHAPTER_HONOR_SOCIETIES:
        return True
    # Bare 2–4 letter all-caps style role tokens after normalize
    if len(q) <= 4 and q.isalpha() and q in NON_CHAPTER_ABBREVIATIONS:
        return True
    return False


@lru_cache(maxsize=8)
def _initials_alias_map(canonical_chapters: frozenset[str]) -> dict[str, str]:
    """Derive single-letter-initials aliases straight from the authority Chapter
    List (e.g. "Beta Alpha" -> initials key "b a"). Only kept when the initials
    are unambiguous (map to exactly one canonical chapter), so this never
    invents a match beyond what the client's own file defines - and it is not
    hand-tuned to any one document, so it generalizes to future PDFs/chapters.
    """
    by_initials: dict[str, set[str]] = defaultdict(set)
    for chapter in canonical_chapters:
        words = chapter.split()
        if len(words) < 2:
            continue
        initials = " ".join(w[0] for w in words if w)
        key = normalize(initials)
        by_initials[key].add(chapter)
    return {k: next(iter(v)) for k, v in by_initials.items() if len(v) == 1}


@lru_cache(maxsize=8)
def _single_letter_prefix_alias_map(canonical_chapters: frozenset[str]) -> dict[str, str]:
    """"X Fullword" abbreviation where only the FIRST word is a single-letter
    initial (e.g. "A. Upsilon" -> "Alpha Upsilon", "B. Lambda" -> "Beta
    Lambda"), derived from the Chapter List itself. This is the same
    directory-abbreviation convention the client's own examples use (A.
    ALPHA, B. THETA, B. MU, B. SIGMA, A. Lambda) generalized to every
    two-word chapter rather than a hand-picked handful, so it also covers
    future issues/rosters without edits here.
    """
    by_key: dict[str, set[str]] = defaultdict(set)
    for chapter in canonical_chapters:
        words = chapter.split()
        if len(words) != 2:
            continue
        key = normalize(f"{words[0][0]} {words[1]}")
        by_key[key].add(chapter)
    return {k: next(iter(v)) for k, v in by_key.items() if len(v) == 1}


def resolve_chapter_alias(observed: str, canonical_chapters: set[str]) -> str | None:
    """Return a canonical chapter if observed text is a known alias."""
    q = normalize(observed)
    if not q:
        return None
    # Strip trailing "chapter"
    q2 = re.sub(r"\s+chapter$", "", q).strip()
    for key in (q, q2):
        alias = CHAPTER_ALIASES.get(key)
        if alias and alias in canonical_chapters:
            return alias
    initials_map = _initials_alias_map(frozenset(canonical_chapters))
    prefix_map = _single_letter_prefix_alias_map(frozenset(canonical_chapters))
    for key in (q, q2):
        alias = initials_map.get(key) or prefix_map.get(key)
        if alias:
            return alias
    return None
