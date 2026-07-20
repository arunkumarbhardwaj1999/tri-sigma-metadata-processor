"""Resolve publication year from CLI, config, batch control, or PDF text."""

from __future__ import annotations

import re
from pathlib import Path

import yaml


_YEAR_IN_TEXT = re.compile(
    r"\b(?:winter|spring|summer|fall|autumn)\s+(?:of\s+)?(19\d{2}|20\d{2})\b|"
    r"\b(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)


def load_batch_control_year(config: dict) -> int | None:
    path = config.get("paths", {}).get("batch_control_file")
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    year = data.get("publication_year")
    return int(year) if year is not None else None


def detect_year_from_text(text: str) -> int | None:
    if not text:
        return None
    # Prefer season + year phrases first
    for m in re.finditer(
        r"\b(?:winter|spring|summer|fall|autumn)\s+(?:of\s+)?(19\d{2}|20\d{2})\b",
        text,
        flags=re.IGNORECASE,
    ):
        return int(m.group(1))
    # Fall back to first plausible mid-century year in masthead-ish range
    for m in re.finditer(r"\b(19[4-9]\d)\b", text):
        return int(m.group(1))
    return None


def resolve_publication_year(
    config: dict,
    *,
    cli_year: int | None = None,
    detect_text: str = "",
) -> int:
    """CLI > batch control > config > OCR detect. Raise if required and missing."""
    if cli_year is not None:
        return int(cli_year)

    batch_year = load_batch_control_year(config)
    if batch_year is not None:
        return batch_year

    cfg_year = (config.get("publication") or {}).get("publication_year")
    if cfg_year is not None and str(cfg_year).strip() != "":
        return int(cfg_year)

    detected = detect_year_from_text(detect_text)
    if detected is not None:
        return detected

    require = bool((config.get("publication") or {}).get("require_publication_year", True))
    if require:
        raise RuntimeError(
            "Publication year is required and could not be resolved. "
            "Pass --year YYYY, set publication.publication_year in config, "
            "or provide paths.batch_control_file with publication_year."
        )
    raise RuntimeError("Publication year missing")
