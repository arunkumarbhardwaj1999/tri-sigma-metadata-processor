import pandas as pd
from pathlib import Path

ref_path = Path("Input data files/tri_sigma_vol61_no2_metadata.xlsx")
out_candidates = sorted(Path("data/output").glob("Metadata_Output*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
out_path = out_candidates[0]
print("OUT:", out_path)

ref = pd.read_excel(ref_path, sheet_name="Metadata")
out = pd.read_excel(out_path, sheet_name="Metadata")
print("Sheets out:", pd.ExcelFile(out_path).sheet_names)
print(f"Rows ref={len(ref)} out={len(out)}")


def nonempty(df, col):
    return df[col].fillna("").astype(str).str.strip().ne("").sum()


def name_count(df, col):
    return df[col].fillna("").astype(str).apply(
        lambda x: len([n for n in x.split(";") if n.strip()]) if x.strip() else 0
    ).sum()


for col in [
    "Printed Page #",
    "Page Title",
    "Names Referenced",
    "Name Review",
    "Greek Chapter Referenced",
    "Chapter Review",
    "Subjects",
]:
    print(f"{col}: ref={nonempty(ref, col)}/{len(ref)} out={nonempty(out, col)}/{len(out)}")

print(f"Total names: ref={name_count(ref, 'Names Referenced')} out={name_count(out, 'Names Referenced')}")
print(f"Total review: ref={name_count(ref, 'Name Review')} out={name_count(out, 'Name Review')}")
print(f"Total chapters: ref={name_count(ref, 'Greek Chapter Referenced')} out={name_count(out, 'Greek Chapter Referenced')}")

merged = ref.merge(out, on="Order", suffixes=("_ref", "_out"))


def norm(s):
    if pd.isna(s):
        return ""
    return str(s).strip()


def name_set(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}


title_m = sum(
    norm(r["Page Title_ref"]).lower() != norm(r["Page Title_out"]).lower()
    for _, r in merged.iterrows()
)
name_m = sum(
    name_set(r["Names Referenced_ref"]) != name_set(r["Names Referenced_out"])
    for _, r in merged.iterrows()
)
pp_m = sum(
    norm(r["Printed Page #_ref"]) != norm(r["Printed Page #_out"])
    for _, r in merged.iterrows()
)
print(f"Page Title mismatches: {title_m}/68")
print(f"Printed Page # mismatches: {pp_m}/68")
print(f"Names Referenced mismatches: {name_m}/68")
