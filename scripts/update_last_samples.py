"""Write last_samples.csv: the newest published sample at each of the 20 river sites.

The Streamlit page reads this file instead of asking the EA live, because the EA's
bathing-water API returns HTTP 429 to Streamlit Cloud's shared address even for a
single request. Run from the project root, then commit the file (weekly in the season):
    python scripts/update_last_samples.py
"""
import pandas as pd

from common import BASE, get_json

sites = pd.read_csv("sites.csv")
items = get_json(f"{BASE}/doc/bathing-water.json", {
    "_view": "basic", "_pageSize": 1000, "_properties": (
        "eubwidNotation,latestSampleAssessment.sampleDateTime,"
        "latestSampleAssessment.escherichiaColiCount,latestSampleAssessment.intestinalEnterococciCount")})["result"]["items"]

rows = []
for it in items:
    s = it.get("latestSampleAssessment")
    if it.get("eubwidNotation") not in set(sites.id) or not isinstance(s, dict) or not s.get("sampleDateTime"):
        continue
    # Same pass/fail test as the model's previous-result feature: E. coli over 1000 or enterococci over 400
    failed = max(float(s.get("escherichiaColiCount") or 0) / 1000,
                 float(s.get("intestinalEnterococciCount") or 0) / 400) > 1
    # sampleDateTime is a URI ending in the local time; an hour out at most, fine for a 14-day cut-off
    rows.append({"id": it["eubwidNotation"], "sample_time": str(s["sampleDateTime"]).rsplit("/", 1)[-1],
                 "failed": failed})

out = pd.DataFrame(rows).sort_values("id")
out.to_csv("last_samples.csv", index=False)
print(f"{len(out)} of {len(sites)} sites; newest sample {out.sample_time.max()}; {out.failed.sum()} failed")
