"""Pull ambient temperature / RH for each workout window.

Sources
-------
1. NOAA ASOS hourly METARs via the Iowa Environmental Mesonet archive (no API key):
     KEUF  Eufaula Weedon Field  <- primary (nearest station to the home sessions)
     KTOI  Troy Municipal        <- secondary
2. Open-Meteo historical reanalysis (ERA5-based) at approximate home-town coordinates
   -- gridded cross-check. Coordinates come from the HOME_LATLON environment variable
   ("lat,lon", town-level only) and are kept out of the repository; without it the
   cross-check is skipped.

Workout windows come from the Nix export summaries (start/end, local time).
Values are linearly interpolated to 1-minute resolution over the window and averaged;
start/end/max values are kept too. Heat index uses the NWS Rothfusz regression.

Outputs (data/weather/):
  raw_asos_<STATION>.csv, raw_openmeteo_home.csv, workout_weather.csv
"""
from __future__ import annotations

import glob
import io
import os
import time
from pathlib import Path

import sys

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import SESSION_WINDOWS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NIX_DIR = ROOT / "Workout Data" / "Nix (Sweat)"
OUT = ROOT / "data" / "weather"
TZ = "America/Chicago"
HOME_LATLON = os.environ.get("HOME_LATLON")  # "lat,lon" of the home town centroid; not committed
STATIONS = ["EUF", "TOI"]
PRIMARY = "EUF"


def heat_index_f(t_f: float, rh: float) -> float:
    """NWS heat index (Rothfusz regression with Steadman simple form + adjustments)."""
    simple = 0.5 * (t_f + 61.0 + (t_f - 68.0) * 1.2 + rh * 0.094)
    if (simple + t_f) / 2 < 80:
        return simple
    hi = (-42.379 + 2.04901523 * t_f + 10.14333127 * rh - 0.22475541 * t_f * rh
          - 6.83783e-3 * t_f**2 - 5.481717e-2 * rh**2 + 1.22874e-3 * t_f**2 * rh
          + 8.5282e-4 * t_f * rh**2 - 1.99e-6 * t_f**2 * rh**2)
    if rh < 13 and 80 <= t_f <= 112:
        hi -= ((13 - rh) / 4) * ((17 - abs(t_f - 95)) / 17) ** 0.5
    elif rh > 85 and 80 <= t_f <= 87:
        hi += ((rh - 85) / 10) * ((87 - t_f) / 5)
    return hi


def workout_windows() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(NIX_DIR / "*.xlsx"))):
        s = pd.read_excel(f, sheet_name="Workout Summary", header=None).iloc[:, 1:3].dropna()
        kv = dict(zip(s.iloc[:, 0], s.iloc[:, 1]))
        start = pd.to_datetime(kv["Start Time"], format="%b %d, %Y at %I:%M %p").tz_localize(TZ)
        end = pd.to_datetime(kv["End Time"], format="%b %d, %Y at %I:%M %p").tz_localize(TZ)
        sid = start.strftime("%Y-%m-%d")
        if sid in SESSION_WINDOWS:  # true workout window when sensors ran long
            start, end = (pd.Timestamp(x).tz_localize(TZ) for x in SESSION_WINDOWS[sid])
        rows.append({"nix_file": Path(f).name, "date": start.date(), "start": start, "end": end})
    return pd.DataFrame(rows)


def get(url: str, params: dict, tries: int = 4) -> str:
    for i in range(tries):
        r = requests.get(url, params=params, timeout=90)
        if r.status_code == 200 and "Too many requests" not in r.text:
            return r.text
        time.sleep(10 * (i + 1))
    r.raise_for_status()
    raise RuntimeError(f"Rate-limited fetching {url}")


def fetch_asos(station: str, d0, d1) -> pd.DataFrame:
    d1e = d1 + pd.Timedelta(days=1)  # IEM end date is exclusive
    params = [("station", station), ("data", "tmpf"), ("data", "dwpf"), ("data", "relh"),
              ("data", "sknt"), ("data", "skyc1"), ("tz", "Etc/UTC"), ("format", "onlycomma"),
              ("latlon", "yes"), ("missing", "empty"), ("trace", "empty"),
              ("report_type", "3"), ("report_type", "4"),
              ("year1", d0.year), ("month1", d0.month), ("day1", d0.day),
              ("year2", d1e.year), ("month2", d1e.month), ("day2", d1e.day)]
    txt = get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params)
    df = pd.read_csv(io.StringIO(txt))
    df["time"] = pd.to_datetime(df["valid"], utc=True).dt.tz_convert(TZ)
    df = df.rename(columns={"tmpf": "temp_f", "dwpf": "dewpt_f", "relh": "rh", "sknt": "wind_kt"})
    return df[["station", "time", "lat", "lon", "temp_f", "dewpt_f", "rh", "wind_kt", "skyc1"]]


def fetch_openmeteo(d0, d1) -> pd.DataFrame:
    if not HOME_LATLON:
        raise RuntimeError("set HOME_LATLON=lat,lon to run the Open-Meteo cross-check")
    lat, lon = (float(x) for x in HOME_LATLON.split(","))
    txt = get("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": lat, "longitude": lon,
        "start_date": str(d0), "end_date": str(min(d1, (pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=6)).date())),
        "hourly": "temperature_2m,relative_humidity_2m,dew_point_2m,wind_speed_10m,shortwave_radiation",
        "temperature_unit": "fahrenheit", "wind_speed_unit": "kn", "timezone": "UTC"})
    import json
    h = json.loads(txt)["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(TZ)
    df["station"] = "OPENMETEO_HOME"
    return df.rename(columns={"temperature_2m": "temp_f", "relative_humidity_2m": "rh",
                              "dew_point_2m": "dewpt_f", "wind_speed_10m": "wind_kt",
                              "shortwave_radiation": "solar_wm2"})


def window_stats(obs: pd.DataFrame, start, end, cols) -> dict:
    """Interpolate hourly obs to 1-min over [start, end] and summarize."""
    s = obs.dropna(subset=["temp_f"]).set_index("time")[cols].astype(float).sort_index()
    s = s[~s.index.duplicated()]
    grid = pd.date_range(start, end, freq="1min")
    full = s.reindex(s.index.union(grid)).interpolate(method="time").reindex(grid)
    out = {}
    for c in cols:
        out[f"{c}_mean"] = round(full[c].mean(), 1)
        out[f"{c}_start"] = round(full[c].iloc[0], 1)
        out[f"{c}_end"] = round(full[c].iloc[-1], 1)
    hi = [heat_index_f(t, r) for t, r in zip(full["temp_f"], full["rh"])]
    out["heat_index_f_mean"] = round(sum(hi) / len(hi), 1)
    out["heat_index_f_max"] = round(max(hi), 1)
    # nearest obs gap sanity check (minutes)
    gaps = [abs((s.index - t).total_seconds()).min() / 60 for t in (start, end)]
    out["max_gap_to_obs_min"] = round(max(gaps), 0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    win = workout_windows()
    d0 = (win["start"].min() - pd.Timedelta(days=1)).date()
    d1 = (win["end"].max() + pd.Timedelta(days=1)).date()

    sources = {}
    for st in STATIONS:
        df = fetch_asos(st, d0, d1)
        df.to_csv(OUT / f"raw_asos_{st}.csv", index=False)
        sources[st] = df
        time.sleep(5)
    try:  # reanalysis archive lags real time by a few days
        om = fetch_openmeteo(d0, d1)
        om.to_csv(OUT / "raw_openmeteo_home.csv", index=False)
        sources["OPENMETEO_HOME"] = om.dropna(subset=["temp_f"])
    except Exception as e:  # noqa: BLE001
        print(f"Open-Meteo cross-check skipped: {e}")

    rows = []
    for _, w in win.iterrows():
        for name, df in sources.items():
            if df["time"].max() < w["end"]:
                continue  # source has no data for this window yet
            cols = ["temp_f", "rh", "dewpt_f", "wind_kt"] + (["solar_wm2"] if "solar_wm2" in df else [])
            r = {"date": w["date"], "start": w["start"], "end": w["end"], "source": name,
                 "is_primary": name == PRIMARY}
            r.update(window_stats(df, w["start"], w["end"], cols))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "workout_weather.csv", index=False)
    show = ["date", "source", "temp_f_mean", "rh_mean", "dewpt_f_mean", "wind_kt_mean",
            "heat_index_f_mean", "max_gap_to_obs_min"]
    print(res[show].to_string(index=False))


if __name__ == "__main__":
    main()
