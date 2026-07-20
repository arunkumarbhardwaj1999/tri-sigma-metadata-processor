"""Normalize raw OCR text before it's used for name/chapter extraction.

Only fixes mechanical OCR artifacts (hyphenation breaks, ligatures, stray
whitespace). Never rewrites words or guesses at garbled content - that's
left visible so downstream matching can fail safely into review.
"""

import re
import unicodedata

_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_SPACES = re.compile(r"[ \t]+\n")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_ocr_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _TRAILING_SPACES.sub("\n", text)
    text = _MULTI_BLANK_LINES.sub("\n\n", text)
    return text.strip()
