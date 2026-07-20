import pandas as pd

ref = pd.read_excel("Input data files/tri_sigma_vol61_no2_metadata.xlsx", sheet_name="Metadata")
out = pd.read_excel("data/output/Metadata_Output_20260717_024525.xlsx", sheet_name="Metadata")


def norm(s):
    if pd.isna(s):
        return ""
    return str(s).strip()


def nset(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}


m = ref.merge(out, on="Order", suffixes=("_r", "_o"))

print("Title mismatches:", sum(norm(r["Page Title_r"]).lower() != norm(r["Page Title_o"]).lower() for _, r in m.iterrows()), "/68")
print("Printed # mismatches:", sum(norm(r["Printed Page #_r"]) != norm(r["Printed Page #_o"]) for _, r in m.iterrows()), "/68")
print("Names mismatches:", sum(nset(r["Names Referenced_r"]) != nset(r["Names Referenced_o"]) for _, r in m.iterrows()), "/68")
print("Chapter mismatches:", sum(nset(r["Greek Chapter Referenced_r"]) != nset(r["Greek Chapter Referenced_o"]) for _, r in m.iterrows()), "/68")

both = only_ref = only_out = 0
for _, r in m.iterrows():
    a, b = nset(r["Names Referenced_r"]), nset(r["Names Referenced_o"])
    both += len(a & b)
    only_ref += len(a - b)
    only_out += len(b - a)
print(f"Names shared={both} missed={only_ref} EXTRA={only_out}")

both_c = only_ref_c = only_out_c = 0
for _, r in m.iterrows():
    a, b = nset(r["Greek Chapter Referenced_r"]), nset(r["Greek Chapter Referenced_o"])
    both_c += len(a & b)
    only_ref_c += len(a - b)
    only_out_c += len(b - a)
print(f"Chapters shared={both_c} missed={only_ref_c} EXTRA={only_out_c}")

print("\nEXTRA names samples:")
shown = 0
for _, r in m.iterrows():
    extra = nset(r["Names Referenced_o"]) - nset(r["Names Referenced_r"])
    if extra and shown < 8:
        print(f"  p{int(r.Order)}: {list(extra)[:4]}")
        shown += 1

print("\nEXTRA chapter samples:")
shown = 0
for _, r in m.iterrows():
    extra = nset(r["Greek Chapter Referenced_o"]) - nset(r["Greek Chapter Referenced_r"])
    if extra and shown < 10:
        print(f"  p{int(r.Order)}: {list(extra)[:5]}")
        shown += 1

print("\nTitle diffs:")
shown = 0
for _, r in m.iterrows():
    if norm(r["Page Title_r"]).lower() != norm(r["Page Title_o"]).lower() and shown < 8:
        print(f"  p{int(r.Order)}")
        print("   REF:", norm(r["Page Title_r"])[:90])
        print("   OUT:", norm(r["Page Title_o"])[:90])
        shown += 1

print("\nName Review pages with content: ref", (ref["Name Review"].fillna("").astype(str).str.strip() != "").sum(), "out", (out["Name Review"].fillna("").astype(str).str.strip() != "").sum())

# check how many Name Review items look non-person
review_all = []
for _, r in out.iterrows():
    review_all.extend(list(nset(r["Name Review"])))
print("Total Name Review items:", len(review_all))
print("Sample Name Review items:", review_all[:20])

# audit accepted count
audit = pd.read_excel("data/output/Metadata_Output_20260717_024525.xlsx", sheet_name="Name_Match_Audit")
print("\nAudit rows:", len(audit))
print("Audit cols:", list(audit.columns)[:8])
