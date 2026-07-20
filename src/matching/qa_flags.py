"""Rule-based QA flag generation for Milestone 1 deliverable."""

from __future__ import annotations

import re
from collections import Counter

from src.matching.postprocess import _STANDARD_TITLES


def _nset(value) -> set[str]:
    if value is None:
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {x.strip() for x in text.split(";") if x.strip()}


def detect_dense_directory_page(page_text: str, page_title: str = "") -> bool:
    """Heuristic: corresponding-secretary / directory / dense list pages."""
    text = (page_text or "").lower()
    title = (page_title or "").lower()
    keywords = (
        "corresponding secretary",
        "chapter alumnae correspondent",
        "chapter alumna correspondent",
        "alumnae correspondent",
        "alumna correspondent",
        "directory",
        "officer list",
        "honor roll",
        "is sent four times",
        "collegiate regions",
        "chapter alumnae correspondents",
        "chapter alumna correspondents",
    )
    if any(k in title for k in keywords) or any(k in text for k in keywords):
        return True
    lines = [ln.strip() for ln in (page_text or "").splitlines() if ln.strip()]
    # Very dense comma directory only (avoid flagging normal articles)
    comma_lines = sum(1 for ln in lines if "," in ln and 8 <= len(ln) <= 90)
    return comma_lines >= 45 and len(page_text or "") >= 2000


def looks_like_title_policy_issue(title: str, last_major: str | None = None) -> bool:
    """Tiny captions / photo captions used as page titles."""
    t = (title or "").strip()
    if not t:
        return True
    lower = t.lower()
    if lower in {"continuation", "blank page"}:
        return False
    if " continued" in lower:
        return False
    # Very long photo-caption style titles without semicolon major join
    if len(t) > 90 and ";" not in t and not t.endswith("?"):
        return True
    captionish = (
        "pose with",
        "poses with",
        "l. to r.",
        "l to r",
        "left to right",
        "excited ",
        "smiling faces",
        "time out for",
    )
    if any(c in lower for c in captionish):
        return True
    # A short, non-continuation title right after a real prior article is a
    # plausible caption-slipped-in-as-title case worth a human glance, even
    # when the prior title itself is a normal (not extra-long) headline.
    if (
        last_major
        and len(last_major) >= 10
        and t not in _STANDARD_TITLES
        and len(t) < 25
        and " continued" not in lower
    ):
        return True
    return False


def build_page_qa_flags(
    *,
    order: int,
    asset_page: int,
    page_text: str,
    page_title: str,
    names_referenced: list[str],
    name_review: list[str],
    chapters_referenced: list[str],
    chapter_review: list[str],
    name_audit_finals: set[str],
    chapter_audit_finals: set[str],
    printed_page: str | None,
    publication_year: int | None,
    ocr_chars: int,
    min_ocr_chars: int = 100,
    last_major_title: str | None = None,
) -> list[dict]:
    flags: list[dict] = []

    def add(flag: str, detail: str) -> None:
        flags.append(
            {
                "Order": order,
                "Asset Page #": asset_page,
                "Flag": flag,
                "Detail": detail,
            }
        )

    dense = detect_dense_directory_page(page_text, page_title)
    if dense:
        add("dense directory/list page", "Directory/list density heuristics matched")
        if len(names_referenced) + len(name_review) < 8:
            add(
                "dense page with low name extraction",
                f"Only {len(names_referenced)} matched + {len(name_review)} review names",
            )

    if len(name_review) >= 6:
        add("high Name Review count", f"{len(name_review)} names in Name Review")

    if len(chapter_review) >= 3:
        add("high Chapter Review count", f"{len(chapter_review)} items in Chapter Review")

    if ocr_chars < min_ocr_chars:
        add("low OCR text volume", f"Only {ocr_chars} characters extracted")

    if publication_year is None:
        add("publication year missing or inconsistent", "No publication year supplied for filtering")

    meta_names = set(names_referenced)
    if name_audit_finals != meta_names:
        missing = sorted(meta_names - name_audit_finals)
        extra = sorted(name_audit_finals - meta_names)
        add(
            "name audit/final metadata mismatch",
            f"missing_in_audit={missing[:5]}; extra_in_audit={extra[:5]}",
        )

    meta_ch = set(chapters_referenced)
    if chapter_audit_finals != meta_ch:
        missing = sorted(meta_ch - chapter_audit_finals)
        extra = sorted(chapter_audit_finals - meta_ch)
        add(
            "chapter audit/final metadata mismatch",
            f"missing_in_audit={missing[:5]}; extra_in_audit={extra[:5]}",
        )

    if looks_like_title_policy_issue(page_title, last_major_title):
        add("possible title-policy issue", f"Title may be caption/minor: {page_title[:80]}")

    return flags


def add_missing_printed_page_flags(metadata_rows: list[dict]) -> list[dict]:
    """Flag every blank printed page bracketed by two known printed numbers.

    Looks past immediate neighbors to the nearest known number on each side,
    so a run of two or more consecutive blank pages between known numbers is
    fully flagged (not just single-page gaps) - client-reported gap in the
    previous version of this check.
    """
    flags: list[dict] = []

    def _printed_int(pp) -> int | None:
        if pp is None or not str(pp).strip():
            return None
        m = re.search(r"\d+", str(pp))
        return int(m.group(0)) if m else None

    numbers = [_printed_int(row.get("Printed Page #")) for row in metadata_rows]
    n = len(numbers)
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
        if prev_val is not None and next_val is not None and next_val > prev_val:
            for k in range(i, j):
                row = metadata_rows[k]
                flags.append(
                    {
                        "Order": row["Order"],
                        "Asset Page #": row.get("Asset Page #", row["Order"]),
                        "Flag": "missing printed page number inside a sequential printed-page run",
                        "Detail": f"Neighbors printed {prev_val} and {next_val}; this page blank",
                    }
                )
        i = j
    return flags
