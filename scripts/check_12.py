import pandas as pd
from pathlib import Path

outs = sorted(Path("data/output").glob("Metadata_Output*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
p = outs[0]
print("OUT", p)
ref = pd.read_excel("Input data files/tri_sigma_vol61_no2_metadata.xlsx", sheet_name="Metadata")
out = pd.read_excel(p, sheet_name="Metadata")
m = ref.merge(out, on="Order", suffixes=("_r", "_o"))
m = m[m.Order <= 12]


def norm(s):
    return "" if pd.isna(s) else str(s).strip()


def nset(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}


title_ok = sum(norm(r["Page Title_r"]).lower() == norm(r["Page Title_o"]).lower() for _, r in m.iterrows())
print("title exact match", title_ok, "/", len(m))
sigma_pages = 0
extra_names = missed_names = 0
for _, r in m.iterrows():
    print(f"p{int(r.Order)}")
    print("  REF:", norm(r["Page Title_r"])[:80])
    print("  OUT:", norm(r["Page Title_o"])[:80])
    ch = nset(r["Greek Chapter Referenced_o"])
    if "Sigma" in ch:
        sigma_pages += 1
    print("  chapters:", sorted(ch)[:10], "| Sigma?", "Sigma" in ch)
    g, o = nset(r["Names Referenced_r"]), nset(r["Names Referenced_o"])
    extra_names += len(o - g)
    missed_names += len(g - o)
    print("  names extra:", list(o - g)[:3], "missed:", list(g - o)[:3], "review:", len(nset(r["Name Review_o"])))
print("Sigma pages:", sigma_pages)
print("Extra names total:", extra_names, "Missed:", missed_names)
