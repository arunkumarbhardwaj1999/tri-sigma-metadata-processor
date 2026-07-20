"""Load the member authority file and derive a formatted-name column.

Source columns (confirmed from the real file):
iMIS Id, Chapter, Initiation Number, First Name, Middle/Maiden Name,
Last Name, Member Type, Status, Birthdate, Initiation Date,
Deceased Date, University

There is no existing formatted/display-name column, so one is derived here
per the client's rule: "Last, Prefix First Middle/Maiden Suffix" (blanks
omitted, nothing invented).
"""

import pandas as pd

REQUIRED_COLUMNS = [
    "iMIS Id",
    "Chapter",
    "Initiation Number",
    "First Name",
    "Middle/Maiden Name",
    "Last Name",
    "Member Type",
    "Status",
    "Birthdate",
    "Initiation Date",
    "Deceased Date",
    "University",
]


def _clean_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def derive_formatted_name(row: pd.Series) -> str:
    last = _clean_str(row["Last Name"])
    first = _clean_str(row["First Name"])
    middle_maiden = _clean_str(row["Middle/Maiden Name"])

    given_parts = " ".join(p for p in [first, middle_maiden] if p)
    if not last and not given_parts:
        return ""
    if not last:
        return given_parts
    if not given_parts:
        return last
    return f"{last}, {given_parts}"


def load_membership(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Membership file missing expected columns: {missing}")

    df["Derived Formatted Name"] = df.apply(derive_formatted_name, axis=1)
    df["Initiation Year"] = pd.to_datetime(
        df["Initiation Date"], errors="coerce"
    ).dt.year
    df["Birth Year"] = pd.to_datetime(df["Birthdate"], errors="coerce").dt.year
    df["Death Year"] = pd.to_datetime(df["Deceased Date"], errors="coerce").dt.year
    return df
