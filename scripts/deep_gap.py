import pandas as pd
from pathlib import Path
from collections import Counter

outs = sorted(Path("data/output").glob("Metadata_Output*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
out_path = outs[0]
ref = pd.read_excel("Input data files/tri_sigma_vol61_no2_metadata.xlsx", sheet_name="Metadata")
out = pd.read_excel(out_path, sheet_name="Metadata")
print("OUT", out_path)

def nset(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}

def norm(s):
    return "" if pd.isna(s) else str(s).strip()

m = ref.merge(out, on="Order", suffixes=("_r", "_o"))

# Title similarity
title_exact = 0
title_diff = []
for _, r in m.iterrows():
    a, b = norm(r["Page Title_r"]).lower(), norm(r["Page Title_o"]).lower()
    if a == b:
        title_exact += 1
    else:
        title_diff.append((int(r.Order), norm(r["Page Title_r"])[:70], norm(r["Page Title_o"])[:70]))
print(f"Titles exact: {title_exact}/68")
print("Title diffs sample:")
for row in title_diff[:10]:
    print(" ", row)

# Names
extra_c = Counter(); miss_c = Counter()
extra_pages = 0
for _, r in m.iterrows():
    g, o = nset(r["Names Referenced_r"]), nset(r["Names Referenced_o"])
    if o - g:
        extra_pages += 1
    for x in o - g:
        extra_c[x] += 1
    for x in g - o:
        miss_c[x] += 1
print(f"\nName pages with extras: {extra_pages}")
print("Top EXTRA names:", extra_c.most_common(15))
print("Top MISSED names:", miss_c.most_common(10))

# Chapters
ce = Counter(); cm = Counter()
single = Counter()
for _, r in m.iterrows():
    g, o = nset(r["Greek Chapter Referenced_r"]), nset(r["Greek Chapter Referenced_o"])
    for x in o - g:
        ce[x] += 1
        if " " not in x:
            single[x] += 1
    for x in g - o:
        cm[x] += 1
print("\nTop EXTRA chapters:", ce.most_common(20))
print("EXTRA single-letter chapters:", single.most_common(20))
print("Top MISSED chapters:", cm.most_common(10))

# Name review
rev_items = []
for _, r in out.iterrows():
    rev_items.extend(list(nset(r["Name Review"])))
print("\nName Review count:", len(rev_items))
print("Sample review:", rev_items[:25])

# How many review items appear as names in ref somewhere?
ref_names = set()
for _, r in ref.iterrows():
    ref_names |= nset(r["Names Referenced"]) | nset(r["Name Review"])
print("Review items that look like they appear in ref metadata somewhere:", sum(1 for x in rev_items if x in ref_names))
