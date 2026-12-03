"""Is the river safe to swim in today? One Streamlit page applying the two-part rule.

Run from the project root (reads sites.csv and last_samples.csv, both committed):
    streamlit run app.py

A site is flagged if it rained more than RAIN_MM in the last 48 h (live EA rain
gauges within 15 km) OR its most recent published sample failed. On the 2026
test season this caught 48 of 62 failures, with 33% of alerts being real failures.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

sys.path.insert(0, "scripts")
from funcs import build_series, rain_total  # noqa: E402

RAIN_MM = 2.7        # balanced rain-rule threshold, set on 2021-2025 data in 09_models.py
RAIN_KM, N_RAIN = 15, 3
MAX_RESULT_AGE_D = 14  # the evaluated rule used any same-season result at least 2 days old
DEADLINE_S = 60  # whatever isn't back by then shows as unknown, so the page always loads
RAIN_WORKERS = 8      # 20 sites at once (80 requests) hung on Streamlit Cloud
FM = "https://environment.data.gov.uk/flood-monitoring"


def rain_48h(lat, lon, now_ns):
    """Mean 48 h rain over the nearest gauges, using the same 80%-coverage rule as the pipeline.
    A gauge that doesn't answer within 30 s is skipped, like one with too many gaps.
    These are real-time flood-monitoring gauges, which can differ from the hydrology
    gauges the models were trained on."""
    try:
        r = requests.get(f"{FM}/id/stations", timeout=(5, 20), params={
            "parameter": "rainfall", "lat": lat, "long": lon, "dist": RAIN_KM})
        r.raise_for_status()
        stations = r.json()["items"]
    except requests.RequestException as e:
        print(f"rain stations request failed: {e!r}", flush=True)
        return np.nan
    stations = [s for s in stations if isinstance(s.get("lat"), float)]  # a few list several positions
    stations.sort(key=lambda s: (s["lat"] - lat) ** 2 + ((s["long"] - lon) * np.cos(np.radians(lat))) ** 2)
    since = (datetime.now(timezone.utc) - timedelta(hours=50)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def gauge_total(notation):  # each call takes 5-10 s, so the gauges run at the same time
        try:
            r = requests.get(f"{FM}/id/stations/{notation}/readings", timeout=(5, 20),
                             params={"parameter": "rainfall", "since": since, "_limit": 1000})
            r.raise_for_status()
            items = r.json()["items"]
        except requests.RequestException:
            return np.nan
        if not items:
            return np.nan
        df = pd.DataFrame({"station": notation, "mm": [i.get("value") for i in items],
                           "t": pd.to_datetime([i["dateTime"] for i in items], utc=True).as_unit("ns").asi8})
        return rain_total(build_series(df, "mm")[notation], now_ns, 48)

    with ThreadPoolExecutor(N_RAIN) as pool:
        totals = [x for x in pool.map(gauge_total, [s["notation"] for s in stations[:N_RAIN]]) if not np.isnan(x)]
    return float(np.mean(totals)) if totals else np.nan


st.title("Is the river safe to swim in today?")
st.write(f"Rain washes sewage and farm runoff into rivers, and a site that failed its last water test "
         "often fails the next one. So this page flags a river bathing site in England if more than "
         f"{RAIN_MM} mm of rain fell nearby in the last 48 hours, or if its latest Environment Agency "
         f"water test failed (counted only if under {MAX_RESULT_AGE_D} days old).")
now = pd.Timestamp.now(tz="UTC")
st.caption(f"Checked {now.tz_convert('Europe/London'):%d %B %Y, %H:%M}. Data refreshes every hour.")
st.warning("Not official advice. For the Environment Agency's own pollution warnings, check "
           "[Swimfo](https://environment.data.gov.uk/bwq/profiles/) before you swim.")
# The EA's bathing-water API returns HTTP 429 to Streamlit Cloud, so results come from a committed
# file (scripts/update_last_samples.py), refreshed by hand; a stale file just ages results out.
_ls = pd.read_csv("last_samples.csv", parse_dates=["sample_time"])
LATEST = {r.id: (r.sample_time.tz_localize("UTC"), bool(r.failed)) for r in _ls.itertuples()}
newest = _ls.sample_time.max()
if 5 <= now.month <= 9:
    st.caption(f"Water test results last updated by hand; newest test {newest:%d %B %Y}.")
else:
    st.info(f"The Environment Agency only tests the water from May to September. The latest results "
            f"are from {newest:%d %B %Y}, too old to count, so until May a site is flagged only "
            "if it has rained.")

def site_row(s, now, rain, latest):
    when, failed = latest.get(s.id, (pd.NaT, False))
    recent = pd.notna(when) and (now - when).days <= MAX_RESULT_AGE_D
    reasons = (["rain"] if rain > RAIN_MM else []) + (["last result failed"] if recent and failed else [])
    risk = "Higher: " + " and ".join(reasons) if reasons else ("Unknown: no rain data" if np.isnan(rain) else "Lower")
    return {"Site": s.site, "lat": s.lat, "lon": s.long, "Risk": risk, "Rain, last 48 h (mm)": round(rain, 1),
            "Last sample": f"{when:%d %b %Y}, {'fail' if failed else 'pass'}" if pd.notna(when) else "none"}


@st.cache_data(ttl=3600, show_spinner=False)  # hourly: the EA rate-limited us at 15 min
def build_rows(now_ns, latest):
    """All sites at once: rain for one site took 20-35 s one by one, so 20 sites took minutes."""
    now = pd.Timestamp(now_ns, tz="UTC")
    sites = pd.read_csv("sites.csv")
    t0 = time.time()
    pool = ThreadPoolExecutor(RAIN_WORKERS)
    futures = {pool.submit(rain_48h, s.lat, s.long, now.value): s for s in sites.itertuples()}
    done, _ = wait(futures, timeout=DEADLINE_S)
    pool.shutdown(wait=False, cancel_futures=True)  # don't let a stuck request hold up the page
    for f in done:
        if f.exception():  # e.g. an EA reply without "items": that site shows as unknown, not a crashed page
            print(f"rain failed for {futures[f].site}: {f.exception()!r}", flush=True)
    rain = {f: f.result() if f in done and not f.exception() else np.nan for f in futures}
    rain_ok = sum(not np.isnan(x) for x in rain.values())
    print(f"samples: {len(latest)} sites; rain data: {rain_ok}/{len(sites)} sites; "
          f"{time.time() - t0:.0f} s", flush=True)
    return [site_row(s, now, rain[f], latest) for f, s in futures.items()]


with st.spinner("Fetching rain data (about 30 seconds on the first load)..."):
    rows = build_rows(now.floor("1h").value, LATEST)

COLOURS = {"Higher": ("#d62728", "#fbebeb"), "Lower": ("#2ca02c", "#e5f4e4"), "Unknown": ("#888888", "#f0efec")}
table = pd.DataFrame(rows).sort_values(["Risk", "Site"])
level = table["Risk"].str.split(":").str[0]
flagged, unknown = (level == "Higher").sum(), (level == "Unknown").sum()
st.subheader(f"{flagged} of {len(table)} sites flagged today"
             + (f", {unknown} without rain data" if unknown else ""))

# pydeck (comes with Streamlit) rather than st.map, which can't stop zooming out to the whole world
pts = table.assign(rgb=level.map(lambda k: [int(COLOURS[k][0][i:i + 2], 16) for i in (1, 3, 5)]),
                   rain=table["Rain, last 48 h (mm)"].map(lambda x: "no data" if np.isnan(x) else f"{x:.1f} mm"))
st.pydeck_chart(pdk.Deck(
    map_style=None,  # None = Streamlit's own basemap, matching the light/dark theme
    layers=[pdk.Layer("ScatterplotLayer", pts[["lat", "lon", "rgb", "Site", "Risk", "rain"]],
                      get_position=["lon", "lat"], get_fill_color="rgb",
                      get_radius=3000, radius_min_pixels=5, pickable=True)],
    initial_view_state=pdk.ViewState(latitude=pts.lat.mean(), longitude=pts.lon.mean(), zoom=5.3, min_zoom=5),
    tooltip={"text": "{Site}\n{Risk}\nRain, last 48 h: {rain}"}))
st.caption("Red: higher risk. Green: lower risk. Grey: no rain data.")

st.dataframe(table.drop(columns=["lat", "lon"]).style.map(
    lambda r: f"background-color: {COLOURS[r.split(':')[0]][1]}", subset=["Risk"])
    .format("{:.1f}", subset=["Rain, last 48 h (mm)"], na_rep="-"),  # the Styler otherwise shows 9.000000
    hide_index=True, width="stretch")

st.subheader("Why rain and the last result")
st.markdown(
    f"Rain washes sewage overflows and farm runoff into rivers, so the simplest warning is "
    f"rain: more than {RAIN_MM} mm in the last 48 hours at the nearest gauges. On the 2026 "
    "season, which the rule never saw while it was being set, that alone caught 40 of 62 failed samples. "
    "No machine-learning model I trained did significantly better.\n\n"
    "Most of the failures it missed came after dry weather. Those are hard to predict from "
    "weather, but a site that had just failed was far more likely to fail again: on dry days, "
    "31% of samples failed after a failed result against 5% otherwise. Adding 'or the last result failed' (counting a result only if it is "
    f"under {MAX_RESULT_AGE_D} days old) raised the catch to 48 of 62, at the cost of slightly "
    "more false alarms: about a third of alerts were real failures. It still misses 11 of the "
    "17 failures that followed a dry spell, so lower risk is not a guarantee.\n\n"
    "Data: Environment Agency [bathing-water samples](https://environment.data.gov.uk/bwq/) and "
    "[real-time rain gauges](https://environment.data.gov.uk/flood-monitoring/doc/rainfall). "
    "Code and full results: [github.com/Ash679-ux/swim-safety](https://github.com/Ash679-ux/swim-safety).")
