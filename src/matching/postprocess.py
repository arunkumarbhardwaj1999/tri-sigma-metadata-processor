"""Post-processing that enforces client acceptance rules in Python.

Client prompt stays verbatim. These helpers only reject unsafe model output
(Title Case, continuation, Sigma/single-letter chapter rules, exact-surname
name acceptance, Name Review cleanliness, publication-year filter).
"""

from __future__ import annotations

import re

import pandas as pd

from src.matching.candidate_generator import normalize

_WHITESPACE = re.compile(r"\s+")
_CONTINUED_RE = re.compile(r"\s+continued(?:\s+\d+)?\s*$", re.IGNORECASE)
_SMALL_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
    "nor", "of", "on", "or", "the", "to", "with", "vs", "via",
}
_STANDARD_TITLES = {
    "Front Cover",
    "Inside Front Cover",
    "Table of Contents",
    "Directory",
    "Back Cover",
    "Blank Page",
}
_TITLE_ALIASES = {
    "contents": "Table of Contents",
    "table of contents": "Table of Contents",
    "cover": "Front Cover",
    "front": "Front Cover",
}
_SINGLE_LETTER_CHAPTERS = {
    "Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta",
    "Iota", "Kappa", "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho",
    "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega",
}
_STRONG_SINGLE_LETTER_RE = re.compile(
    r"(?:chapter\s*[:\-]?\s*{name}\b|{name}\s+chapter\b|"
    r"\b{name}\b\s*[–—\-,]\s*(?:chapter|pres|president|delegate|college|university))",
    re.IGNORECASE,
)
_FUTURE_MEMBER_RE = re.compile(
    r"\b(pledge|pledges|new member|new members|charter member|charter members|"
    r"initiat(?:e|ed|ion|ing)|future)\b",
    re.IGNORECASE,
)
_NON_MEMBER_NAME_RE = re.compile(
    r"^(?:mrs?\.|mr\.|dr\.|miss|ms\.|inspector|editor|dean|professor|rev\.)\s+",
    re.IGNORECASE,
)
_OCR_HYPHEN_RE = re.compile(r"(\w)-\s+(\w)")
_ROLE_ONLY_RE = re.compile(
    r"^(?:inspector|editor|president|delegate|advisor|secretary|treasurer)\b",
    re.IGNORECASE,
)
_STRONG_SIGMA_CHAPTER_RE = re.compile(
    r"(?:chapter\s*[:\-]?\s*sigma\b|\bsigma\s+chapter\b|"
    r"\bSigma\b\s*[–—\-]\s*(?:chapter|pres|delegate)|"
    r"(?:pres\.?|president|delegate|member)\s+(?:of\s+)?Sigma\b)",
    re.IGNORECASE,
)
# "Sigma Sigma" / "Sigma Sigma Sigma" is never itself a chapter name - it is
# always the sorority's own name or masthead/decorative text (client rule).
_REPEATED_SIGMA_RE = re.compile(r"^(?:sigma\s*){2,3}$", re.IGNORECASE)

_BYLINE_PREFIX_RE = re.compile(r"^by\s+", re.IGNORECASE)


def strip_byline_prefix(text: str) -> str:
    """Client rule: strip a leading "By " from a byline before candidate
    matching, so the real person's name (not "By Jane Doe") is looked up.
    """
    return _BYLINE_PREFIX_RE.sub("", (text or "").strip()).strip()


# Roles/offices, not person names, when they make up part of a Name Review
# candidate's words - "National Editor", "Alumnae Advisory Boards".
_ROLE_WORDS = {
    "editor", "president", "vice", "secretary", "treasurer", "chairman",
    "chairwoman", "chair", "advisor", "adviser", "delegate", "director",
    "national", "regional", "collegiate", "alumnae", "alumna", "board",
    "boards", "council", "committee", "advisory", "inspector", "dean",
}
_PLACE_SUFFIX_WORDS = {"city", "county", "state", "town", "village", "heights", "park"}
# Small residual set of common English words seen leaking into Name Review
# from OCR fragments/product labels ("Te Tie", "AWARD RING") - a real
# person name never consists solely of common dictionary words like these.
_NON_NAME_COMMON_WORDS = {"are", "is", "the", "tie", "ring", "award", "rush"}


def looks_like_non_person_text(text: str, page_title: str = "") -> bool:
    """Client rule: Name Review must contain likely-member names only -
    never roles, headings, page titles, product labels, locations, or OCR
    fragments.
    """
    t = (text or "").strip()
    if not t:
        return True
    stripped = t.rstrip(",.!?")
    if page_title and stripped.lower() == page_title.strip().rstrip(",.!?").lower():
        return True
    if t.rstrip().endswith(("?", "!")):
        return True
    words = [w.strip(",.!?\"'()") for w in stripped.split()]
    lowered = [w.lower() for w in words if w]
    if not lowered:
        return True
    if any(w in _ROLE_WORDS for w in lowered):
        return True
    if lowered[-1] in _PLACE_SUFFIX_WORDS:
        return True
    if any(w in _NON_NAME_COMMON_WORDS for w in lowered):
        return True
    return False


def to_title_case(text: str) -> str:
    """Client request: present titles in Title Caps, not OCR mixed case."""
    if not text:
        return ""
    title = _WHITESPACE.sub(" ", text).strip()
    # Normalize ellipsis spacing to match client presentation.
    title = re.sub(r"\.{3,}", ". . .", title)
    title = re.sub(r"\s*\. \. \.\s*", " . . .", title).strip()
    title = re.sub(r"^(\. \. \.)", r". . .", title)
    # "Dear Inspector..." -> "Dear Inspector . . ."
    if title.endswith(" . . ."):
        pass
    elif title.endswith("..."):
        title = title[:-3].rstrip() + " . . ."

    alias = _TITLE_ALIASES.get(title.lower().strip(" ."))
    if alias:
        return alias
    # Also map exact alias keys including contents
    alias = _TITLE_ALIASES.get(title.lower())
    if alias:
        return alias
    if title in _STANDARD_TITLES:
        return title

    lower = title.lower()
    if lower == "continuation":
        return "Continuation"

    # Keep continued suffix lowercase if present.
    continued_suffix = ""
    m = _CONTINUED_RE.search(title)
    if m:
        continued_suffix = title[m.start():]
        title = title[: m.start()].rstrip()

    parts = re.split(r"(\s+|;|\. \. \.)", title)
    out: list[str] = []
    word_index = 0
    for part in parts:
        if not part or part.isspace() or part in {";", ". . ."}:
            out.append(part)
            continue
        word = part.lower()
        # Capitalize first alphabetic character (handles "E" / 'E' / "e").
        chars = list(word)
        for i, ch in enumerate(chars):
            if ch.isalpha():
                if word_index == 0 or word not in _SMALL_WORDS:
                    chars[i] = ch.upper()
                break
        out.append("".join(chars))
        word_index += 1
    result = "".join(out)
    result = result.replace("ΣΣΣ", "Sigma Sigma Sigma").replace("Σ", "Sigma")
    # Strip residual non-ASCII junk after Sigma (OCR Greek letter debris).
    result = re.sub(r"Sigma[^\x00-\x7F].*$", "Sigma Sigma Sigma", result)
    result = re.sub(r"(\. \. \.)(\S)", r"\1 \2", result)
    result = _WHITESPACE.sub(" ", result).strip()
    # Capitalize the first word after a comma (e.g. "Gamma Pi Chi, The Local").
    result = re.sub(
        r"(,\s*)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        result,
    )
    if continued_suffix:
        # Normalize to: " continued" or " continued N"
        tail = continued_suffix.strip().lower()
        result = f"{result} {tail}".rstrip()
    return result


def strip_continued_suffix(title: str) -> str:
    if not title:
        return ""
    return _CONTINUED_RE.sub("", title).strip(" ;")


_REAL_NEW_ARTICLE_RE = re.compile(
    r"^(with|presenting|dear|tribute|in memoriam|new in|what price|happy|"
    r"front cover|inside front|table of|directory|back cover|blank page|"
    r"alumnae|hazel|another)\b",
    re.IGNORECASE,
)


_CAPTIONISH_TITLE_RE = re.compile(
    r"(pose with|poses with|l\.?\s*to\s*r\.?|left to right|excited |smiling faces|"
    r"time out for|get-together|morning get|campus coffee)",
    re.IGNORECASE,
)

# Forms, ads, dues/renewal notices: these are their own page but must never
# seed a continuation chain for the following, unrelated pages (client rule).
_FORM_AD_NOTICE_RE = re.compile(
    r"\b(dues notice|please (?:send|remit|renew)|order (?:form|blank)|"
    r"subscription (?:form|notice)|renewal notice|membership dues)\b",
    re.IGNORECASE,
)


def _looks_like_caption_not_heading(title: str, last_major_title: str | None) -> bool:
    """Mid-article photo captions must not replace a continuing major title.

    Note: a short title is not, by itself, evidence of a caption - real
    section headings ("The Directory", "Back Cover") are often short too.
    Client rule: a new visible major heading always overrides any prior
    continuation, so this only flags literal caption phrasing / fragments,
    never a length comparison against the previous title.
    """
    if not title:
        return False
    t = title.strip()
    if t in _STANDARD_TITLES or t.lower() == "continuation":
        return False
    if _CONTINUED_RE.search(t):
        return False
    if _REAL_NEW_ARTICLE_RE.match(t):
        return False
    if _CAPTIONISH_TITLE_RE.search(t):
        return True
    # Very long single-clause photo captions without semicolon joins
    if len(t) > 85 and ";" not in t and not t.rstrip().endswith("?"):
        return True
    return False


def prefer_major_page_title(raw_title: str) -> str:
    """Drop tiny/caption segments; keep major headings joined by semicolons."""
    if not raw_title:
        return ""
    parts = [p.strip() for p in raw_title.split(";") if p.strip()]
    if not parts:
        return ""
    kept: list[str] = []
    for part in parts:
        if _CAPTIONISH_TITLE_RE.search(part):
            continue
        if len(part) > 90 and not part.rstrip().endswith("?"):
            continue
        kept.append(part)
    if not kept:
        # Fall back to the longest non-empty segment
        kept = [max(parts, key=len)]
    return "; ".join(kept)


def apply_continuation_title(
    page_title: str,
    last_major_title: str | None,
    continuation_count: int,
) -> tuple[str, str | None, int]:
    """Return (display_title, updated_last_major_title, updated_continuation_count)."""
    raw = prefer_major_page_title((page_title or "").strip())
    title = to_title_case(raw)

    # Model sometimes returns blank title on caption-only pages. Keep the
    # active article going instead of emitting an empty Metadata title.
    if not title and last_major_title:
        title = "Continuation"

    if not title:
        return title, last_major_title, continuation_count

    if title in _STANDARD_TITLES:
        return title, last_major_title, 0

    # Ellipsis / fragment openings are mid-article markers, not new major titles.
    looks_like_fragment = bool(
        re.match(r"^(\.\.\.|…|\. \. \.)", title)
        or title.startswith(". . .")
    )
    caption_like = _looks_like_caption_not_heading(title, last_major_title)
    # Caption-like titles continue an active article when one exists.
    caption_continuation = bool(last_major_title) and caption_like
    is_continuation = (
        title.lower() == "continuation"
        or bool(_CONTINUED_RE.search(title))
        or (looks_like_fragment and bool(last_major_title))
        or caption_continuation
    )
    if is_continuation and last_major_title:
        continuation_count += 1
        if continuation_count == 1:
            display = f"{last_major_title} continued"
        else:
            display = f"{last_major_title} continued {continuation_count - 1}"
        return display, last_major_title, continuation_count

    primary = title.split(";")[0].strip()
    primary = strip_continued_suffix(primary) or primary
    # Forms/ads/notices are real pages in their own right but must not become
    # the anchor a later, unrelated page's title gets folded into.
    if _FORM_AD_NOTICE_RE.search(title):
        return title, None, 0
    return title, primary, 0


def normalize_chapter(text: str) -> str:
    return _WHITESPACE.sub(" ", (text or "").strip().lower())


def is_org_sigma_context(page_text: str, observed: str) -> bool:
    """True when 'Sigma' is likely Tri Sigma / publication masthead, not a chapter."""
    if normalize_chapter(observed) != "sigma":
        return False
    return not _STRONG_SIGMA_CHAPTER_RE.search(page_text or "")


_STRONG_CHAPTER_NEAR_RE = re.compile(
    r"(?:"
    r"chapter\s*[:\-]?\s*{name}s?\b|{name}s?\s+chapter\b|"
    r"(?:members?|alumnae|alumni|sisters?)\s+of\s+{name}s?\b|"
    r"\b(?:of|at|from|for)\s+{name}s?\b|"
    r"\b{name}s?\b\s*[–—\-,:]\s*(?:chapter|pres|president|delegate|college|university|inspector)|"
    r"\b{name}s?\b\s*[—\-–]"  # directory form: SIGMA— / LAMBDA—
    r"|"
    r"\b{name}'s\b|"
    r"(?:pres\.?|president|delegate|member|inspector)\s+(?:of\s+)?{name}s?\b|"
    r"\b{name}s?\b\s+(?:pres\.?|president|delegate|inspection)|"
    r"\b{name}'?s?\s+inspection\b|"
    r"inspection\s+(?:of|by|at)\s+{name}s?\b"
    r")",
    re.IGNORECASE,
)


def chapter_appears_in_page_text(canonical: str, page_text: str) -> bool:
    """Require the chapter name to be findable in OCR (flexible whitespace/newlines)."""
    if not canonical or not page_text:
        return False
    # Allow OCR line breaks between Greek letters: "ALPHA\\nNU" / "Beta  Rho"
    parts = [re.escape(p) for p in canonical.split() if p]
    if not parts:
        return False
    pattern = r"\b" + r"[\s\-]*".join(parts) + r"s?\b"
    return bool(re.search(pattern, page_text, flags=re.IGNORECASE))


def should_exclude_chapter(observed: str, selected: str | None, page_text: str) -> bool:
    """Apply Sigma exclusion + strict single-letter chapter rule."""
    canonical = (selected or observed or "").strip()
    if not canonical or canonical.lower() == "nan":
        return True

    if canonical == "Sigma" or normalize_chapter(observed) == "sigma":
        return is_org_sigma_context(page_text, "Sigma")

    # "Sigma Sigma" / "Sigma Sigma Sigma" is always the sorority's own name
    # or masthead/decorative text, never a real chapter (client rule).
    if _REPEATED_SIGMA_RE.match(normalize_chapter(canonical)) or _REPEATED_SIGMA_RE.match(
        normalize_chapter(observed)
    ):
        return True

    text = page_text or ""

    # Never accept a chapter the OCR cannot support (stops model hallucinations).
    if not chapter_appears_in_page_text(canonical, text):
        # Observed form may still appear even if canonical spelling differs slightly.
        bare_obs = re.sub(
            r"\s+chapters?$", "", (observed or "").strip(), flags=re.IGNORECASE
        ).strip()
        if not bare_obs or not chapter_appears_in_page_text(bare_obs, text):
            return True

    # Single-letter chapters: only with strong local chapter phrasing for THAT letter.
    if canonical in _SINGLE_LETTER_CHAPTERS:
        names = [canonical]
        bare_obs = re.sub(
            r"\s+chapters?$", "", (observed or "").strip(), flags=re.IGNORECASE
        ).strip()
        if bare_obs:
            names.append(bare_obs)
        for name in dict.fromkeys(names):
            pattern = _STRONG_CHAPTER_NEAR_RE.pattern.format(name=re.escape(name))
            if re.search(pattern, text, flags=re.IGNORECASE):
                return False
        return True
    return False


def observed_tokens_in_page_text(observed: str, page_text: str) -> bool:
    """Reject name accepts when the observed surname is not findable on-page.

    Given-name matching is soft: OCR often garbles first names / accents, so we
    only hard-require the surname token (which surname-authority filter already
    validated against membership).
    """
    if not observed or not page_text:
        return False
    parts = [re.sub(r"[^A-Za-z\-']", "", p) for p in observed.replace(".", " ").split()]
    parts = [p for p in parts if len(p) >= 2]
    if len(parts) < 2:
        return False
    surname = parts[-1]
    # Accent-insensitive-ish: also try without combining marks by folding common forms
    variants = {surname, surname.replace("é", "e").replace("è", "e").replace("á", "a")}
    return any(
        re.search(rf"\b{re.escape(v)}\b", page_text, flags=re.IGNORECASE) for v in variants
    )


def filter_candidates_by_publication_year(
    candidate_ids: list[int],
    membership_df: pd.DataFrame,
    publication_year: int,
    page_text: str,
) -> list[int]:
    if not candidate_ids:
        return []
    allow_future = bool(_FUTURE_MEMBER_RE.search(page_text or ""))
    rows = membership_df[membership_df["iMIS Id"].isin(candidate_ids)]
    kept: list[int] = []
    for _, row in rows.iterrows():
        init_year = row.get("Initiation Year")
        if pd.notna(init_year) and int(init_year) > publication_year and not allow_future:
            continue
        kept.append(int(row["iMIS Id"]))
    order = {cid: i for i, cid in enumerate(candidate_ids)}
    kept.sort(key=lambda cid: order.get(cid, 10**9))
    return kept


def observed_surname_matches_authority(observed: str, row: pd.Series) -> bool:
    """Page surname must equal authority surname/maiden token (client rule)."""
    parts = normalize(observed).split()
    if len(parts) < 2:
        return False
    surname = parts[-1]
    last = normalize(str(row.get("Last Name") or ""))
    maiden = normalize(str(row.get("Middle/Maiden Name") or ""))
    maiden_tokens = maiden.split() if maiden else []
    if surname and surname == last:
        return True
    if surname and maiden and surname == maiden:
        return True
    if surname and maiden_tokens and surname == maiden_tokens[-1]:
        return True
    # Initials + surname form: "M. Larson" / "M Larson"
    if len(parts) == 2 and len(parts[0].rstrip(".")) == 1 and surname == last:
        return True
    return False


def filter_candidates_by_surname(
    observed: str, candidate_ids: list[int], membership_df: pd.DataFrame
) -> list[int]:
    if not candidate_ids:
        return []
    rows = membership_df[membership_df["iMIS Id"].isin(candidate_ids)]
    kept = [
        int(row["iMIS Id"])
        for _, row in rows.iterrows()
        if observed_surname_matches_authority(observed, row)
    ]
    order = {cid: i for i, cid in enumerate(candidate_ids)}
    kept.sort(key=lambda cid: order.get(cid, 10**9))
    return kept


def dedupe_covered_single_letter_chapters(chapters: list[str]) -> list[str]:
    """Drop bare 'Psi' when 'Beta Psi' is already accepted on the same page."""
    multi_suffixes = {
        c.split()[-1] for c in chapters if " " in c and c.split()[-1] in _SINGLE_LETTER_CHAPTERS
    }
    if not multi_suffixes:
        return chapters
    return [c for c in chapters if " " in c or c not in multi_suffixes]


def is_exact_index_hit(observed: str, name_index: dict[str, list[int]]) -> bool:
    query = normalize(observed)
    return bool(query and query in name_index)


def clean_name_review_value(name: str) -> str | None:
    """Keep only clean likely-member observed names for Name Review."""
    if not name:
        return None
    clean = _OCR_HYPHEN_RE.sub(r"\1\2", name)
    clean = _WHITESPACE.sub(" ", clean).strip(" ,;-")
    if not clean:
        return None
    if _NON_MEMBER_NAME_RE.match(clean) or _ROLE_ONLY_RE.match(clean):
        return None
    # Drop parenthetical nicknames-only noise like "Hennie"
    words = [w for w in re.split(r"\s+", clean.replace("(", " ").replace(")", " ")) if w]
    alpha_words = [re.sub(r"[^A-Za-z\-']", "", w) for w in words]
    alpha_words = [w for w in alpha_words if len(w) >= 2]
    if len(alpha_words) < 2:
        return None
    # Require a real surname-length final token
    if len(alpha_words[-1]) < 3:
        return None
    return clean


def prefer_exact_candidate_ids(
    observed: str,
    candidate_ids: list[int],
    membership_df: pd.DataFrame,
    name_index: dict[str, list[int]],
) -> list[int]:
    """If an exact index key exists, prefer those IDs over fuzzy-only hits."""
    query = normalize(observed)
    if query and query in name_index:
        exact = list(dict.fromkeys(name_index[query]))
        offered = set(candidate_ids)
        intersect = [i for i in exact if i in offered]
        return intersect or exact
    return candidate_ids


def _printed_page_int(value) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    m = re.search(r"\d+", text)
    return int(m.group(0)) if m else None


def infer_printed_page_numbers(metadata_rows: list[dict]) -> list[dict]:
    """Fill blank Printed Page # values bracketed by a consistent sequential run.

    Client rule: if page 5 is printed 51 and page 13 is printed 59, pages
    6-12 can be safely inferred as 52-58. Only fills when the numeric gap
    between two known printed numbers exactly matches the count of blank
    pages between them (i.e. exactly one printed page per physical page) -
    never guesses across an inconsistent or ambiguous run.

    Returns a list of {"Order", "Asset Page #", "Inferred Value", "Prev
    Printed", "Next Printed"} for every row that was filled in, so callers
    can surface an audit-trail QA flag.
    """
    numbers = [_printed_page_int(r.get("Printed Page #")) for r in metadata_rows]
    n = len(numbers)
    filled: list[dict] = []
    i = 0
    while i < n:
        if numbers[i] is not None:
            i += 1
            continue
        j = i
        while j < n and numbers[j] is None:
            j += 1
        prev_val = numbers[i - 1] if i > 0 else None
        next_val = numbers[j] if j < n else None
        blank_count = j - i
        if (
            prev_val is not None
            and next_val is not None
            and next_val - prev_val == blank_count + 1
        ):
            for k in range(blank_count):
                inferred = prev_val + 1 + k
                row = metadata_rows[i + k]
                row["Printed Page #"] = inferred
                filled.append(
                    {
                        "Order": row["Order"],
                        "Asset Page #": row.get("Asset Page #", row["Order"]),
                        "Inferred Value": inferred,
                        "Prev Printed": prev_val,
                        "Next Printed": next_val,
                    }
                )
        i = j
    return filled


def _tokens(text: str) -> set[str]:
    return set(normalize(text.replace(",", " ")).split())


def finalize_name_review(
    name_review: list[str],
    names_referenced: list[str],
    page_title: str = "",
) -> list[str]:
    """Deterministic final cleanup pass over a page's Name Review list
    (client rule): drop a byline already represented in Names Referenced,
    and drop non-person text (roles, headings, locations, OCR fragments).
    """
    referenced_tokens = [_tokens(final) for final in names_referenced]
    kept: list[str] = []
    for observed in name_review:
        cleaned = strip_byline_prefix(observed)
        if looks_like_non_person_text(cleaned, page_title):
            continue
        obs_tokens = _tokens(cleaned)
        if obs_tokens and any(obs_tokens.issubset(ref) for ref in referenced_tokens):
            continue
        kept.append(cleaned)
    return kept
