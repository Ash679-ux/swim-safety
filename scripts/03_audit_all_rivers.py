"""Audit, part 2: how much data is there across ALL river bathing waters?

Run from the project root (after 01_audit_bathing_samples.py):
    python scripts/03_audit_all_rivers.py

1. Picks out river bathing waters using the register's own type labels.
2. Downloads every in-season sample for each (raw JSON cached in data/raw/bwq/).
3. Counts samples and failures under three candidate labels:
     ecoli  : E. coli > 1000 cfu/100 ml
     ie     : intestinal enterococci > 400 cfu/100 ml
     either : either of the above
   (1000 and 400 are the inland "good" boundaries; record the final choice
   in the README's Data decisions section.)
"""
import pandas as pd
from tqdm import tqdm

from common import load_register, load_samples, river_sites, text

ECOLI_LIMIT, IE_LIMIT = 1000, 400
SINCE = 2020  # spill (EDM) monitoring is patchy before about 2020

# 1. River bathing waters (register cached in data/raw/bwq/)
rivers, info = [], {}
for s in river_sites(load_register()):
    name, sid = text(s.get("name")), text(s.get("eubwidNotation"))
    rivers.append((name, sid))
    info[name] = {"undertaker": text(s.get("appointedSewerageUndertaker"))}

print(f"{len(rivers)} river bathing waters:")
for name, sid in rivers:
    print(f"  {sid}  {name:45s} {info[name]['undertaker'][:30]}")

# 2. Samples (cached)
rows = []
for name, sid in tqdm(rivers, desc="Downloading samples", unit="site"):
    for it in load_samples(sid):
        rows.append({
            "site": name, "id": sid,
            "date": text(it.get("sampleDateTime")),
            "ecoli": it.get("escherichiaColiCount"),
            "ie": it.get("intestinalEnterococciCount"),
        })

df = pd.DataFrame(rows)
df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
df["year"] = df["date"].dt.year
for c in ["ecoli", "ie"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df[df["year"] >= SINCE].dropna(subset=["ecoli", "ie"], how="all")
df["fail_ecoli"] = df["ecoli"] > ECOLI_LIMIT
df["fail_ie"] = df["ie"] > IE_LIMIT
df["fail_either"] = df["fail_ecoli"] | df["fail_ie"]

# 3. Summary
df["undertaker"] = df["site"].map(lambda n: info[n]["undertaker"])
df["thames"] = df["undertaker"].str.contains("thames", case=False)
by_site = df.groupby(["site", "undertaker"]).agg(
    first_year=("year", "min"), n=("year", "size"),
    fail_ecoli=("fail_ecoli", "sum"), fail_ie=("fail_ie", "sum"), fail_either=("fail_either", "sum"),
).sort_values("n", ascending=False)
print(f"\nSamples from {SINCE} onwards, per site:")
print(by_site.to_string())

by_year = df.groupby("year")[["fail_ecoli", "fail_ie", "fail_either"]].agg(["sum"])
by_year.columns = ["fail_ecoli", "fail_ie", "fail_either"]
by_year.insert(0, "n", df.groupby("year").size())
print("\nPer year (all river sites):")
print(by_year.to_string())

print(f"\nTOTAL: {len(df)} samples at {df['site'].nunique()} river sites since {SINCE}")
for c in ["fail_ecoli", "fail_ie", "fail_either"]:
    print(f"  {c:12s} {int(df[c].sum()):4d}  ({df[c].mean():.1%})")

th = df[df["thames"]]
print(f"\nThames Water sites only (the only company with spill history): "
      f"{len(th)} samples, {int(th['fail_either'].sum())} fail_either")
df.to_csv("data/audit_rivers.csv", index=False)
print("\nSaved data/audit_rivers.csv")
