"""Nickname lookup and subject taxonomy loading.

Nicknames source columns (confirmed from the real file, note the header
cells have leading spaces): id, " name", " nickname" - one row per
formal-name/nickname pair, many-to-many (e.g. Aaron -> Erin, Ron, Ronnie).

Taxonomy source columns: subject_id, preferred_term, source, scope_note.
"""

from collections import defaultdict

import pandas as pd


def load_nicknames(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["name"] = df["name"].astype(str).str.strip()
    df["nickname"] = df["nickname"].astype(str).str.strip()
    return df


def build_nickname_to_names(nicknames_df: pd.DataFrame) -> dict[str, set[str]]:
    """nickname (lowercase) -> set of formal names (lowercase) it can stand for."""
    lookup: dict[str, set[str]] = defaultdict(set)
    for _, row in nicknames_df.iterrows():
        lookup[row["nickname"].lower()].add(row["name"].lower())
    return dict(lookup)


def build_name_to_nicknames(nicknames_df: pd.DataFrame) -> dict[str, set[str]]:
    """formal name (lowercase) -> set of nicknames (lowercase) for it."""
    lookup: dict[str, set[str]] = defaultdict(set)
    for _, row in nicknames_df.iterrows():
        lookup[row["name"].lower()].add(row["nickname"].lower())
    return dict(lookup)


def load_taxonomy(path: str) -> list[str]:
    df = pd.read_csv(path)
    return sorted(df["preferred_term"].dropna().astype(str).str.strip().unique())
