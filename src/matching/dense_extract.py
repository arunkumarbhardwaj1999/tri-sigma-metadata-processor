"""Dense directory / list-page helpers: line-by-line OCR name harvesting."""

from __future__ import annotations

import re

from src.matching.postprocess import clean_name_review_value
from src.matching.qa_flags import detect_dense_directory_page

_GREEK = (
    "Alpha|Beta|Gamma|Delta|Epsilon|Zeta|Eta|Theta|Iota|Kappa|Lambda|Mu|Nu|Xi|"
    "Omicron|Pi|Rho|Sigma|Tau|Upsilon|Phi|Chi|Psi|Omega"
)

_MRS_PAREN = re.compile(
    r"(Mrs?\.|Miss|Ms\.|Mkrs\.?,?|Mnkrs\.?|Mzrs\.?|Mps\.?|Mgs\.?)\s+"
    r"([A-Z][A-Za-z'\-\.]*(?:\s+[A-Z][A-Za-z'\-\.]*){0,3})\s+"
    r"([A-Z][A-Za-z'\-]{1,30})"
    r"(?:\s*\(([A-Za-z'\-]+(?:\s+[A-Za-z'\-]+)?)\))?",
    re.IGNORECASE,
)
_LAST_COMMA_FIRST = re.compile(
    r"\b([A-Z][A-Za-z'\-]+),\s+([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?)\b"
)
_FIRST_LAST = re.compile(
    r"\b([A-Z][a-z'\-]{1,20}\s+[A-Z][a-z'\-]{1,20}(?:\s+[A-Z][a-z'\-]{1,20})?)\b"
)
_CHAPTER_DIR_RE = re.compile(
    rf"\b((?:A\.\s*)?(?:{_GREEK})(?:\s+(?:{_GREEK}))?)\s*[—\-–:]",
    re.IGNORECASE,
)
_CHAPTER_TOKEN_RE = re.compile(
    rf"\b((?:{_GREEK})(?:\s+(?:{_GREEK}))?)\b",
    re.IGNORECASE,
)
_OCR_PREFIX = re.compile(r"^(?:rs\.|mrs?\.|miss|ms\.|mzrs\.|mps\.|mgs\.)\s*", re.IGNORECASE)


def _title_greek(text: str) -> str:
    parts = [p[:1].upper() + p[1:].lower() for p in text.split() if p]
    return " ".join(parts)


def _add(found: dict[str, str], raw: str) -> None:
    cleaned = clean_name_review_value(raw)
    if cleaned:
        found.setdefault(cleaned.lower(), cleaned)


def harvest_dense_page_names(page_text: str) -> list[str]:
    """Pull every legible likely-member name from dense OCR text."""
    found: dict[str, str] = {}
    text = page_text or ""
    flat = re.sub(r"\s+", " ", text)

    for m in _MRS_PAREN.finditer(flat):
        prefix = (m.group(1) or "").strip().lower()
        given = m.group(2).strip(" .")
        last = m.group(3).strip(" .")
        paren = (m.group(4) or "").strip()
        paren_words = [w for w in paren.split() if len(w) >= 2]
        is_mrs_like = not prefix.startswith("mis") and not prefix.startswith("ms")

        if paren_words:
            # "Mrs. [Husband Name] (Her First [Her Maiden])" - the printed
            # given name is the husband's, never hers; her real first name
            # (and maiden surname, when present) comes from the parenthetical.
            first_tok = paren_words[0]
            if len(paren_words) >= 2:
                maiden_tok = paren_words[-1]
                _add(found, f"{first_tok} {maiden_tok}")
            _add(found, f"{first_tok} {last}")
        elif not is_mrs_like:
            # Miss/Ms with no parenthetical: the printed name is her own.
            parts = given.replace(".", " ").split()
            if parts and last:
                _add(found, f"{parts[0]} {last}")
        # Mrs./variant with no parenthetical at all: only the husband's name
        # is printed, so we cannot safely guess her first name - skip rather
        # than emit a wrong candidate.

    for m in _LAST_COMMA_FIRST.finditer(flat):
        _add(found, f"{m.group(2)} {m.group(1)}")

    for line in text.splitlines():
        line = _OCR_PREFIX.sub("", line.strip())
        if len(line) < 5:
            continue
        for m in _FIRST_LAST.finditer(line):
            _add(found, m.group(1))

    return list(found.values())


def harvest_dense_page_chapters(page_text: str) -> list[str]:
    found: dict[str, str] = {}
    text = page_text or ""

    # Prefer directory headings like "ALPHA—" / "A. EPSILON—"
    for m in _CHAPTER_DIR_RE.finditer(text):
        raw = m.group(1)
        raw = re.sub(r"^A\.\s+", "Alpha ", raw, flags=re.IGNORECASE)
        canon = _title_greek(raw)
        if canon:
            found.setdefault(canon.lower(), canon)

    # Multi-word chapter mentions in region lists (Alpha Kappa, Beta Upsilon)
    for m in _CHAPTER_TOKEN_RE.finditer(text):
        canon = _title_greek(m.group(1))
        if " " not in canon:
            continue  # bare single-letter only from directory form above
        found.setdefault(canon.lower(), canon)

    return list(found.values())


_GREEK_WORDS = {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
    "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
    "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
}
# Trailing/whole-phrase words that mark an organization, honorary, place, or
# institution rather than a person - this profile-caption layout sits amid
# dense prose naming clubs, honor societies, and colleges, which are the
# same name-line shape ("Two Capitalized Words") as a real person name.
_NON_NAME_WORDS = {
    "club", "association", "society", "college", "university", "committee",
    "council", "board", "school", "department", "fraternity", "sorority",
    "government", "senate", "team", "league", "conference", "office",
    "nations", "colleges", "universities", "chapter", "chairman",
}


def _looks_like_org_or_place(words: list[str]) -> bool:
    lowered = [re.sub(r"[^A-Za-z]", "", w).lower() for w in words]
    if lowered and all(w in _GREEK_WORDS for w in lowered if w):
        return True
    return bool(lowered) and lowered[-1] in _NON_NAME_WORDS


def _looks_like_name_line(line: str) -> bool:
    """2-4 capitalized words, name-shaped (Title Case or ALL CAPS). Middle
    tokens may be bare initials ("Sue R. Hill"); first/last must be real
    name-length words. Excludes Greek-letter chapter/honorary names and
    common organization/institution phrases.
    """
    line = (line or "").strip().rstrip(",")
    if not line or len(line) > 40:
        return False
    words = line.split()
    if not (2 <= len(words) <= 4):
        return False
    cores = [re.sub(r"[^A-Za-z'\-]", "", w) for w in words]
    if not all(c and c[0].isupper() for c in cores):
        return False
    if len(cores[0]) < 2 or len(cores[-1]) < 2:
        return False
    if _looks_like_org_or_place(words):
        return False
    return True


def _looks_like_chapter_tag(text: str) -> bool:
    """Short Greek-letter/chapter abbreviation caption tag (e.g. "AX", "BH",
    "X", OCR-garbled forms like "B#O"). Any run of 2+ lowercase letters
    means it's ordinary prose, not a tag.
    """
    text = (text or "").strip().rstrip(",.")
    if not text or len(text) > 10:
        return False
    if re.search(r"[a-z]{2,}", text):
        return False
    return bool(re.search(r"[A-Za-z]", text))


_NAME_COMMA_TAG_RE = re.compile(
    r"^([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,3}),\s*(.{1,10})$"
)


def harvest_profile_caption_names(page_text: str) -> list[str]:
    """Standalone name-then-chapter-tag captions: biographical profile
    blocks, award/"not pictured" lists, and photo captions where a name
    line (or "NAME, TAG" on one line) is immediately followed by a short
    chapter-abbreviation line - a different layout from dense directory
    pages, so it is not gated behind is_dense_page().
    """
    found: dict[str, str] = {}
    lines = (page_text or "").splitlines()
    n = len(lines)
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        m = _NAME_COMMA_TAG_RE.match(line)
        if (
            m
            and _looks_like_chapter_tag(m.group(2))
            and not _looks_like_org_or_place(m.group(1).split())
        ):
            _add(found, m.group(1))
            continue
        if _looks_like_name_line(line) and i + 1 < n:
            nxt = lines[i + 1].strip()
            if _looks_like_chapter_tag(nxt):
                _add(found, line.rstrip(","))
    return list(found.values())


def _looks_like_real_chapter_tag(tag: str) -> bool:
    """At least 2 real letters - excludes bare single-initial or
    punctuation-only OCR noise ("a", "§S") that _looks_like_chapter_tag
    alone is too permissive to reject.
    """
    letters = re.sub(r"[^A-Za-z]", "", tag)
    return len(letters) >= 2


def harvest_profile_caption_chapters(page_text: str) -> list[str]:
    """The chapter-tag half of the same name-then-tag caption pattern
    harvest_profile_caption_names() finds (e.g. "Norma Beuter Larson, B A"
    or "Nora Langreder,\\nA N"). Returned tags still go through the normal
    alias-resolution/authority-validation pipeline like any other observed
    chapter mention - this only makes sure they are offered as candidates
    in the first place, instead of depending on the AI noticing them.
    """
    found: dict[str, str] = {}
    lines = (page_text or "").splitlines()
    n = len(lines)
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        m = _NAME_COMMA_TAG_RE.match(line)
        if (
            m
            and _looks_like_chapter_tag(m.group(2))
            and not _looks_like_org_or_place(m.group(1).split())
        ):
            tag = m.group(2).strip().rstrip(",.")
            if _looks_like_real_chapter_tag(tag):
                found.setdefault(tag.lower(), tag)
            continue
        if _looks_like_name_line(line) and i + 1 < n:
            nxt = lines[i + 1].strip()
            if _looks_like_chapter_tag(nxt):
                tag = nxt.rstrip(",.")
                if _looks_like_real_chapter_tag(tag):
                    found.setdefault(tag.lower(), tag)
    return list(found.values())


def merge_observed(primary: list[str], extras: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in primary + extras:
        clean = (value or "").strip()
        if clean and clean.lower() not in seen:
            seen[clean.lower()] = clean
    return list(seen.values())


def is_dense_page(page_text: str, page_title: str = "") -> bool:
    return detect_dense_directory_page(page_text, page_title)
