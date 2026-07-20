"""Load the chapter authority file.

Source columns (confirmed from the real file):
iMIS Id, Chapter, Institution Name, Install Date, Close Date,
Chapter Comment, Housing Type
"""

import pandas as pd

REQUIRED_COLUMNS = [
    "iMIS Id",
    "Chapter",
    "Institution Name",
    "Install Date",
    "Close Date",
    "Chapter Comment",
    "Housing Type",
]


def load_chapters(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Chapter file missing expected columns: {missing}")

    df["Chapter"] = df["Chapter"].astype(str).str.strip()
    return df


def canonical_chapter_names(chapters_df: pd.DataFrame) -> set[str]:
    return set(chapters_df["Chapter"].dropna().unique())
