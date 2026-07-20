import pandas as pd

p = "Metadata_Output_20260717_012538 - title and name compare.xlsx"
df = pd.read_excel(p, sheet_name="Metadata")

def norm(s):
    if pd.isna(s):
        return ""
    return str(s).strip()

def nset(s):
    if pd.isna(s) or not str(s).strip():
        return set()
    return {x.strip() for x in str(s).split(";") if x.strip()}

print("Title match True:", (df["Match check"] == True).sum(), "/", len(df))
print("Name match True:", (df["Match check.1"] == True).sum(), "/", len(df))

print("\nTitle mismatches sample:")
bad = df[df["Match check"] != True]
for _, r in bad.head(12).iterrows():
    print(f"p{int(r.Order)}")
    print("  GPT:", norm(r["Page Title - GPT"])[:90])
    print("  OUT:", norm(r["Page Title"])[:90])

print("\nName mismatches sample:")
badn = df[df["Match check.1"] != True]
for _, r in badn.head(8).iterrows():
    g = nset(r["Names Referenced - GPT"])
    o = nset(r["Names Referenced"])
    print(f"p{int(r.Order)} extra={list(o-g)[:3]} missed={list(g-o)[:3]}")

print("\nSigma chapter pages:")
for _, r in df.iterrows():
    ch = norm(r["Greek Chapter Referenced"])
    if "Sigma" in ch.split("; ") or ch == "Sigma" or "; Sigma" in ch or ch.startswith("Sigma;"):
        # check if Sigma alone appears
        parts = [x.strip() for x in ch.split(";") if x.strip()]
        if "Sigma" in parts:
            print(f"p{int(r.Order)}: {ch[:100]}")
