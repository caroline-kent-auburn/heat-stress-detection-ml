"""Weather for each COROS watch run, from the NOAA ASOS station nearest the run's GPS start.

- Station list: Iowa Environmental Mesonet ASOS networks for AL, GA, FL, TN, PA.
- Per run: nearest station by great-circle distance; hourly obs interpolated to 1-min and
  averaged over the run (UTC timing from the FIT file, so time zones do not matter).
- Cross-check: Open-Meteo reanalysis at the run's start coordinates.
- Runs without GPS (e.g. the indoor 11/17 session) are skipped.

Output: data/weather/watch_runs_weather.csv and data/weather/watch_minute_weather.csv
(per-minute temp/RH for each run, used to compute heat acclimatization).
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import heat_index_f  # noqa: E402
from fetch_weather import get  # noqa: E402  (polite GET with retry)
from load_coros import read_all  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "weather"
NETWORKS = ["AL_ASOS", "GA_ASOS", "FL_ASOS", "TN_ASOS", "PA_ASOS"]


def stations() -> pd.DataFrame:
    rows = []
    for n in NETWORKS:
        g = json.loads(get(f"https://mesonet.agron.iastate.edu/geojson/network/{n}.geojson", {}))
        for f in g["features"]:
            lon, lat = f["geometry"]["coordinates"]
            rows.append({"station": f["properties"]["sid"], "name": f["properties"]["sname"],
                         "lat": lat, "lon": lon, "network": n})
        time.sleep(1)
    return pd.DataFrame(rows)


def km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def asos(station, t0, t1) -> pd.DataFrame:
    d0, d1 = (t0 - pd.Timedelta(days=1)).date(), (t1 + pd.Timedelta(days=2)).date()
    params = [("station", station), ("data", "tmpf"), ("data", "dwpf"), ("data", "relh"),
              ("data", "sknt"), ("data", "p01i"), ("tz", "Etc/UTC"), ("format", "onlycomma"),
              ("missing", "empty"), ("trace", "0.0001"), ("report_type", "3"), ("report_type", "4"),
              ("year1", d0.year), ("month1", d0.month), ("day1", d0.day),
              ("year2", d1.year), ("month2", d1.month), ("day2", d1.day)]
    df = pd.read_csv(io.StringIO(get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params)))
    df["time"] = pd.to_datetime(df["valid"], utc=True)
    return df.rename(columns={"tmpf": "temp_f", "dwpf": "dewpt_f", "relh": "rh", "sknt": "wind_kt",
                              "p01i": "precip_in"})


def openmeteo(lat, lon, t0, t1) -> pd.DataFrame:
    txt = get("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": round(lat, 2), "longitude": round(lon, 2),
        "start_date": str(t0.date()), "end_date": str(t1.date()),
        "hourly": "temperature_2m,relative_humidity_2m,precipitation",
        "temperature_unit": "fahrenheit", "timezone": "UTC"})
    h = json.loads(txt)["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.rename(columns={"temperature_2m": "temp_f", "relative_humidity_2m": "rh"})


def per_minute(obs, t0, t1, cols):
    s = obs.dropna(subset=["temp_f"]).set_index("time")[cols].astype(float).sort_index()
    s = s[~s.index.duplicated()]
    grid = pd.date_range(t0.floor("min"), t1.ceil("min"), freq="1min")
    return s.reindex(s.index.union(grid)).interpolate(method="time").reindex(grid)


def main():
    S, _ = read_all()
    S = S.dropna(subset=["lat"]).reset_index(drop=True)
    st = stations()
    st.to_csv(OUT / "asos_stations.csv", index=False)

    out, minutes, cache = [], [], {}
    for _, r in S.iterrows():
        t0 = r["start_utc"]
        t1 = t0 + pd.Timedelta(minutes=r["elapsed_min"])
        d = km(r["lat"], r["lon"], st["lat"], st["lon"])
        cand = st.assign(km=d).sort_values("km").head(3)
        row = {"fit_file": r["fit_file"], "start_utc": t0, "lat": r["lat"], "lon": r["lon"]}
        for _, c in cand.iterrows():  # nearest station that actually reported
            key = (c["station"], t0.date())
            if key not in cache:
                cache[key] = asos(c["station"], t0, t1)
                time.sleep(3)
            obs = cache[key]
            gap = (obs.dropna(subset=["temp_f"])["time"] - t0).abs().min() if len(obs) else pd.Timedelta("9d")
            if gap <= pd.Timedelta("90min"):
                pm = per_minute(obs, t0, t1, ["temp_f", "rh", "dewpt_f", "wind_kt"])
                rain = obs[(obs["time"] > t0 - pd.Timedelta("12h")) & (obs["time"] <= t0)]["precip_in"]
                hi = heat_index_f(pm["temp_f"], pm["rh"])
                row.update(station=c["station"], station_name=c["name"], station_km=round(c["km"], 1),
                           temp_f=pm["temp_f"].mean(), rh=pm["rh"].mean(), dewpt_f=pm["dewpt_f"].mean(),
                           wind_kt=pm["wind_kt"].mean(), heat_index_f=float(np.mean(hi)),
                           heat_index_max=float(np.max(hi)), rain_prev12h_in=float(rain.fillna(0).sum()),
                           obs_gap_min=gap.total_seconds() / 60)
                minutes.append(pm.assign(fit_file=r["fit_file"], heat_index_f=hi).rename_axis("time").reset_index())
                break
        try:
            om = per_minute(openmeteo(r["lat"], r["lon"], t0, t1), t0, t1, ["temp_f", "rh"])
            row.update(om_temp_f=om["temp_f"].mean(), om_rh=om["rh"].mean())
        except Exception as e:  # noqa: BLE001
            print(f"Open-Meteo skipped for {r['fit_file']}: {e}")
        out.append(row)
        time.sleep(1)

    res = pd.DataFrame(out)
    res.to_csv(OUT / "watch_runs_weather.csv", index=False, float_format="%.2f")
    pd.concat(minutes).to_csv(OUT / "watch_minute_weather.csv", index=False, float_format="%.2f")
    show = ["start_utc", "station", "station_km", "temp_f", "rh", "dewpt_f", "heat_index_f",
            "rain_prev12h_in", "om_temp_f", "om_rh"]
    pd.set_option("display.width", 220)
    print(res[show].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
