"""Clean, align and encode the workout data.

Inputs
------
Workout Data/dirt_bike_workout_log.xlsx      manual log (one row per session)
Workout Data/Nix (Sweat)/*.xlsx               per-minute sweat data + summary
Workout Data/Polar (HR)/*.CSV                 1 Hz heart rate (+ speed) + summary
Workout Data/Coros Watch Run Data/*.fit       COROS watch runs (wrist-optical HR, GPS speed)
data/weather/raw_asos_EUF.csv                 from scripts/fetch_weather.py
data/weather/watch_minute_weather.csv         from scripts/fetch_watch_weather.py

Outputs (data/processed/)
-------------------------
sessions.csv     one row per session: log + sensor summaries + weather, categoricals encoded
timeseries.csv   one row per session-minute: HR, sweat, weather, rolling/interaction
                 features and the composite heat-stress label from the proposal

sensor_comparison.csv   per-minute strap vs watch HR for sessions recorded on both

Three kinds of real session end up in the outputs (column hr_source, per minute):
  polar_strap   Polar chest strap + Nix sweat patch + manual log (session_id = date)
  coros_patch   a strap minute replaced by the watch value (strap dropout; see PATCH_HR_FROM_WATCH)
  coros_wrist   COROS watch-only GPS runs (session_id = W-<local date>): wrist-optical HR,
                no sweat data, no log (clothing / gear / airflow unknown -> NaN)

Heat acclimatization (heat_accl_min_14d) is computed here from all real sessions.

Run fetch_weather.py and fetch_watch_weather.py first whenever a workout is added.
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Workout Data"
WEATHER = ROOT / "data" / "weather"
OUT = ROOT / "data" / "processed"
TZ = "America/Chicago"
PRIMARY_STATION = "EUF"

# Subject's maximum heart rate. Drives every %HRmax feature and the phys-tier label cutoffs.
# 193 = highest HR the subject has recorded (COROS runs 2025-10-19 and 2026-11-19); the Polar
# profile default was 190. Imported by synthesize_sessions.py and train_models.py.
HR_MAX = 193

# --- watch (COROS) data ------------------------------------------------------------------
# A FIT whose start is within this many minutes of a strap session's start is the same workout
# recorded on both sensors: it is used for the sensor comparison (and patching), never as its
# own session.
WATCH_OVERLAP_TOL_MIN = 15
# Strap sessions where chest-strap dropouts are patched with the watch. 11/19: the strap was
# dry and reads 60-70 bpm low for minutes at a steady ~11 km/h while the watch stays ~180.
PATCH_HR_FROM_WATCH = {"2026-11-19"}
PATCH_HR_GAP_BPM = 30      # patch when strap minute mean < watch minute mean - this ...
PATCH_MIN_SPEED_KMH = 7.0  # ... and the watch says the subject is running
# Only GPS runs become sessions (wrist HR is unreliable for strength work; see the report).
WATCH_SPORTS = {"running"}

# --- heat acclimatization ----------------------------------------------------------------
ACCL_WINDOW_DAYS = 14
ACCL_HI_F = 80.0           # a minute counts when heat index >= this (label's Moderate tier)
# Flag cutoff. Acclimatization protocols use roughly 60-90 min/day of heat exposure for
# 5-14 days (>= 300 min at the very low end), so 300 min in 14 days is a lenient threshold.
ACCL_MIN_MINUTES = 300

# Indoor sessions: outdoor weather does not describe the room. Until a logger reading
# exists, use these estimates and flag them (env_source = "indoor_estimate").
# 11/17 basement: log says "probably slightly warmer and more humid than outdoor".
INDOOR_ESTIMATES = {
    "2026-11-17": {"temp_f": 66.0, "rh": 60.0},  # ASSUMED -- replace with a measurement
}

# Sessions whose Polar file could not be exported (app sync failure). Their per-minute HR is
# SYNTHESIZED to match the summary the log recorded, and flagged hr_is_synthetic = 1.
IMPUTE_HR = {
    "2026-11-17": {"hr_avg": 159, "hr_max": 181, "pattern": "circuit"},
}

# True session windows (local time) when the sensors ran longer than the workout. Polar, Nix
# and the Coros watch are started separately, so the sensor files include extra minutes.
SESSION_WINDOWS = {
    "2026-11-19": ("2026-11-19 12:16:00", "2026-11-19 12:44:34"),  # Coros: 28:34 from 12:16 PM
}

# Fixed category lists so one-hot columns stay identical as sessions are added.
ACTIVITY_MAP = [  # (keyword in 'Activity Type', category)
    ("sprint lap", "riding"),
    ("riding", "riding"),
    ("ground exercise", "bike_ground_work"),
    ("circuit", "circuit_training"),
    ("run", "running"),
]
ACTIVITY_CATS = ["riding", "bike_ground_work", "circuit_training", "running", "other"]
GEAR_ITEMS = ["undershirt", "chest protector", "jersey", "goggles", "helmet", "knee guards",
              "pants", "boots", "leggings", "sweatshirt"]
CLOTHING_HEAT = {"low": 0, "moderate": 1, "high": 2}


# ----------------------------------------------------------------------------- helpers
def heat_index_f(t, rh):
    """Vectorised NWS heat index (Rothfusz + Steadman simple form + adjustments)."""
    t, rh = np.asarray(t, float), np.asarray(rh, float)
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
          - 6.83783e-3 * t**2 - 5.481717e-2 * rh**2 + 1.22874e-3 * t**2 * rh
          + 8.5282e-4 * t * rh**2 - 1.99e-6 * t**2 * rh**2)
    low_rh = (rh < 13) & (t >= 80) & (t <= 112)
    hi = np.where(low_rh, hi - ((13 - rh) / 4) * np.sqrt(np.clip(17 - abs(t - 95), 0, None) / 17), hi)
    hi_rh = (rh > 85) & (t >= 80) & (t <= 87)
    hi = np.where(hi_rh, hi + ((rh - 85) / 10) * ((87 - t) / 5), hi)
    return np.where((simple + t) / 2 < 80, simple, hi)


def env_tier(hi):
    """Proposal: Low < 80 F | Moderate 80-104 F | High > 104 F  ->  0/1/2"""
    return np.select([hi < 80, hi <= 104], [0, 1], 2)


def phys_tier(pct_hrmax):
    """Proposal: Low < 75% HRmax | Mod 75-90% | High > 90%  ->  0/1/2 (NaN if no HR)"""
    t = np.select([pct_hrmax < 75, pct_hrmax <= 90], [0, 1], 2).astype(float)
    return np.where(np.isnan(pct_hrmax), np.nan, t)


RISK_LABELS = ["Low", "Moderate", "High", "Critical"]


def combined_risk(env, phys):
    """Composite label. Proposal leaves the combination rule open; this one sums the two
    0-2 tiers (0-4) and maps 0-1 Low, 2 Moderate, 3 High, 4 Critical.
    So high HR in cool air tops out at Moderate, and only high HR in high heat is Critical."""
    s = env + phys
    return np.select([s <= 1, s == 2, s == 3, s >= 4], [0, 1, 2, 3], np.nan)


def yes_no(v):
    return {"yes": 1, "no": 0}.get(str(v).strip().lower(), np.nan)


def slope(x):
    """Least-squares slope per step (bpm/min for per-minute HR)."""
    x = np.asarray(x, float)
    m = ~np.isnan(x)
    if m.sum() < 3:
        return np.nan
    return np.polyfit(np.arange(len(x))[m], x[m], 1)[0]


# ----------------------------------------------------------------------------- loaders
def load_log() -> pd.DataFrame:
    log = pd.read_excel(RAW / "dirt_bike_workout_log.xlsx", sheet_name="Workout Log")
    log.columns = [c.strip() for c in log.columns]
    log["session_id"] = pd.to_datetime(log["Date"]).dt.strftime("%Y-%m-%d")
    return log


def load_nix():
    summaries, series = [], []
    for f in sorted(glob.glob(str(RAW / "Nix (Sweat)" / "*.xlsx"))):
        s = pd.read_excel(f, sheet_name="Workout Summary", header=None).iloc[:, 1:3].dropna()
        kv = dict(zip(s.iloc[:, 0], s.iloc[:, 1]))
        start = pd.to_datetime(kv["Start Time"], format="%b %d, %Y at %I:%M %p").tz_localize(TZ)
        end = pd.to_datetime(kv["End Time"], format="%b %d, %Y at %I:%M %p").tz_localize(TZ)
        sid = start.strftime("%Y-%m-%d")
        summaries.append({"session_id": sid, "nix_start": start, "nix_end": end,
                          "nix_index": float(kv["Nix Index"])})
        ts = pd.read_excel(f, sheet_name="Timeseries Data", header=1).iloc[:, 1:]
        ts = ts.rename(columns={
            "Minutes": "nix_minute", "Sweat Rate (oz/hr)": "sweat_rate_oz_hr",
            "Respiration Loss Rate (oz/hr)": "resp_loss_oz_hr",
            "Total Fluid Loss (oz)": "fluid_loss_cum_oz",
            "Electrolyte Loss Rate (mg/hr)": "electrolyte_rate_mg_hr",
            "Total Electrolyte Loss (mg)": "electrolyte_loss_cum_mg",
            "Sodium Loss Rate (mg/hr)": "sodium_rate_mg_hr",
            "Total Sodium Loss (mg)": "sodium_loss_cum_mg"})
        ts = ts.dropna(subset=["nix_minute"]).astype(float)
        # Nix minute k covers [start + k-1, start + k)
        ts["time"] = start + pd.to_timedelta(ts["nix_minute"] - 1, unit="min")
        ts["session_id"] = sid
        series.append(ts)
    return pd.DataFrame(summaries), pd.concat(series, ignore_index=True)


def load_polar():
    summaries, series = [], []
    for f in sorted(glob.glob(str(RAW / "Polar (HR)" / "*.CSV"))):
        head = pd.read_csv(f, nrows=1)
        start = pd.Timestamp(f"{head.loc[0, 'Date']} {head.loc[0, 'Start time']}").tz_localize(TZ)
        sid = start.strftime("%Y-%m-%d")
        summaries.append({
            "session_id": sid, "polar_start": start,
            "polar_duration_min": pd.to_timedelta(head.loc[0, "Duration"]).total_seconds() / 60,
            "polar_hr_avg": head.loc[0, "Average heart rate (bpm)"],
            "polar_calories": head.loc[0, "Calories"],
            "polar_distance_km": head.loc[0, "Total distance (km)"],
            "polar_max_speed_kmh": head.loc[0, "Max speed (km/h)"]})
        d = pd.read_csv(f, skiprows=2)
        d["time"] = start + pd.to_timedelta(d["Time"])
        d = d.rename(columns={"HR (bpm)": "hr", "Speed (km/h)": "speed_kmh"})
        d["hr"] = pd.to_numeric(d["hr"], errors="coerce")
        d.loc[(d["hr"] < 30) | (d["hr"] > 230), "hr"] = np.nan  # strap dropouts / spikes
        d["speed_kmh"] = pd.to_numeric(d["speed_kmh"], errors="coerce")
        d["dist_m"] = pd.to_numeric(d.get("Distances (m)"), errors="coerce")
        m = d.set_index("time")[["hr", "speed_kmh", "dist_m"]].resample("1min").agg(
            {"hr": ["mean", "max", "min", "count"], "speed_kmh": "mean", "dist_m": "max"})
        m.columns = ["hr_mean", "hr_max", "hr_min", "hr_n_samples", "speed_kmh_mean",
                     "strap_distance_m"]
        m.loc[m["hr_n_samples"] < 20, ["hr_mean", "hr_max", "hr_min"]] = np.nan  # <1/3 coverage
        m = m.reset_index()
        m["session_id"] = sid
        series.append(m)
    return pd.DataFrame(summaries), pd.concat(series, ignore_index=True)


def load_weather_minutes(t0, t1) -> pd.DataFrame:
    w = pd.read_csv(WEATHER / f"raw_asos_{PRIMARY_STATION}.csv")
    w["time"] = pd.to_datetime(w["time"], utc=True).dt.tz_convert(TZ)
    w = (w.dropna(subset=["temp_f"]).set_index("time")[["temp_f", "rh", "dewpt_f", "wind_kt"]]
         .astype(float).sort_index())
    w = w[~w.index.duplicated()]
    grid = pd.date_range(t0.floor("h"), t1.ceil("h"), freq="1min")
    w = w.reindex(w.index.union(grid)).interpolate(method="time").reindex(grid)
    return w.rename_axis("time").reset_index()


# ----------------------------------------------------------------------------- watch
def watch_minutes(rec: pd.DataFrame) -> pd.DataFrame:
    """1 Hz FIT records -> one row per clock minute on a gap-free grid (auto-pause leaves
    holes in the records). Same HR cleaning and coverage rule as the Polar loader."""
    d = rec.copy()
    d["time"] = d["time"].dt.tz_convert(TZ)
    d["hr"] = pd.to_numeric(d["hr"], errors="coerce")
    d.loc[(d["hr"] < 30) | (d["hr"] > 230), "hr"] = np.nan
    d["speed_kmh"] = pd.to_numeric(d["speed_ms"], errors="coerce") * 3.6 if "speed_ms" in d else np.nan
    d["steps_min"] = 2 * pd.to_numeric(d["cadence"], errors="coerce") if "cadence" in d else np.nan
    m = d.set_index("time")[["hr", "speed_kmh", "steps_min"]].resample("1min").agg(
        {"hr": ["mean", "max", "min", "count"], "speed_kmh": "mean", "steps_min": "mean"})
    m.columns = ["hr_mean", "hr_max", "hr_min", "hr_n_samples", "speed_kmh_mean", "steps_min"]
    m.loc[m["hr_n_samples"] < 20, ["hr_mean", "hr_max", "hr_min"]] = np.nan
    return m.reset_index()


def cadence_lock_frac(m: pd.DataFrame) -> float:
    """Share of running minutes where wrist HR is within 5 bpm of the step rate. Wrist-optical
    sensors can lock onto cadence; a high share is a warning sign, not proof (a real HR of
    ~160 at ~160 steps/min looks the same)."""
    run = m[(m["steps_min"] > 140) & m["hr_mean"].notna()]
    return float(((run["hr_mean"] - run["steps_min"]).abs() < 5).mean()) if len(run) else np.nan


def load_watch(strap_starts: pd.Series):
    """Split the COROS FITs into (a) recordings of a strap session (-> comparison / patching)
    and (b) stand-alone GPS runs (-> REAL watch sessions).
    Returns (overlap: {strap session_id: minute frame}, runs: minute frame, run summaries)."""
    from load_coros import read_all  # needs garmin-fit-sdk; imported here so the helpers
    summ, recs = read_all()          # above stay importable without it
    overlap, runs, rows = {}, [], []
    for _, r in summ.iterrows():
        start = r["start_utc"].tz_convert(TZ)
        near = (strap_starts - start).abs()
        if len(near) and near.min() <= pd.Timedelta(minutes=WATCH_OVERLAP_TOL_MIN):
            overlap[near.idxmin()] = watch_minutes(recs[r["fit_file"]]).drop(columns="steps_min")
            continue
        if r["sport"] not in WATCH_SPORTS or pd.isna(r["lat"]):
            print(f"watch: skipped {r['fit_file']} (sport={r['sport']}, no strap session, no GPS run)")
            continue
        m = watch_minutes(recs[r["fit_file"]])
        sid = f"W-{start.strftime('%Y-%m-%d')}"
        k = sum(x["session_id"].startswith(sid) for x in rows)  # 2nd run that day -> W-<date>-2
        sid = sid if k == 0 else f"{sid}-{k + 1}"
        m["session_id"], m["fit_file"] = sid, r["fit_file"]
        lock = cadence_lock_frac(m)
        runs.append(m.drop(columns="steps_min"))
        rows.append({"session_id": sid, "watch_fit_file": r["fit_file"], "session_start": start,
                     "duration_min": r["elapsed_min"], "watch_distance_km": r["distance_mi"] * 1.60934,
                     "hr_avg": r["avg_hr"], "watch_lat": r["lat"], "watch_lon": r["lon"],
                     "watch_hr_near_cadence_frac": lock})
    runs = pd.concat(runs, ignore_index=True)
    rows = pd.DataFrame(rows)
    assert rows["session_id"].is_unique

    wx = pd.read_csv(WEATHER / "watch_minute_weather.csv")
    wx["time"] = pd.to_datetime(wx["time"], utc=True).dt.tz_convert(TZ)
    runs = runs.merge(wx[["fit_file", "time", "temp_f", "rh", "dewpt_f", "wind_kt"]],
                      on=["fit_file", "time"], how="left")
    assert runs["temp_f"].notna().all(), "watch run minute without weather: rerun fetch_watch_weather.py"
    st = pd.read_csv(WEATHER / "watch_runs_weather.csv").set_index("fit_file")["station"]
    runs["env_source"] = "asos_" + runs["fit_file"].map(st)
    runs["is_indoor"] = 0
    runs["outdoor_temp_f"], runs["outdoor_rh"] = runs["temp_f"], runs["rh"]
    runs["hr_is_synthetic"] = 0
    runs["hr_source"] = "coros_wrist"
    runs["elapsed_min"] = (runs["time"] - runs.groupby("session_id")["time"].transform("min")
                           ).dt.total_seconds() / 60
    return overlap, runs.drop(columns="fit_file"), rows


def patch_hr_from_watch(ts: pd.DataFrame, overlap: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the watch reading to dual-sensor sessions, write the comparison table, and
    replace strap dropouts with the watch value for sessions in PATCH_HR_FROM_WATCH."""
    ts = ts.copy()
    ts["hr_source"] = "polar_strap"
    comp = []
    for sid, w in overlap.items():
        m = ts["session_id"] == sid
        j = ts.loc[m, ["time"]].merge(w, on="time", how="left").set_index(ts.index[m])
        c = pd.DataFrame({
            "session_id": sid, "time": ts.loc[m, "time"],
            "strap_hr_mean": ts.loc[m, "hr_mean"], "strap_hr_max": ts.loc[m, "hr_max"],
            "strap_hr_min": ts.loc[m, "hr_min"], "strap_speed_kmh": ts.loc[m, "speed_kmh_mean"],
            "strap_distance_m": ts.loc[m, "strap_distance_m"],
            "watch_hr_mean": j["hr_mean"], "watch_hr_max": j["hr_max"], "watch_hr_min": j["hr_min"],
            "watch_speed_kmh": j["speed_kmh_mean"], "patched": 0})
        if sid in PATCH_HR_FROM_WATCH:
            bad = ((c["strap_hr_mean"] < c["watch_hr_mean"] - PATCH_HR_GAP_BPM)
                   & (c["watch_speed_kmh"] > PATCH_MIN_SPEED_KMH))
            idx = bad.index[bad]
            ts.loc[idx, ["hr_mean", "hr_max", "hr_min"]] = j.loc[idx, ["hr_mean", "hr_max", "hr_min"]].to_numpy()
            ts.loc[idx, "hr_source"] = "coros_patch"
            c.loc[idx, "patched"] = 1
        comp.append(c)
    comp = pd.concat(comp, ignore_index=True) if comp else pd.DataFrame()
    return ts, comp


def add_heat_acclimatization(ts: pd.DataFrame, starts: pd.Series) -> pd.DataFrame:
    """heat_accl_min_14d = minutes exercised at heat index >= ACCL_HI_F in the ACCL_WINDOW_DAYS
    days before the session started, counted over every REAL session (strap + watch).
    Undercounts if workouts are missing from the exports."""
    hot = ts.loc[ts["heat_index_f"] >= ACCL_HI_F, "time"]
    val = {}
    for sid, t0 in starts.items():
        t0 = t0.floor("min")  # minute stamps are floored, so the session's own minutes are excluded
        val[sid] = int(((hot >= t0 - pd.Timedelta(days=ACCL_WINDOW_DAYS)) & (hot < t0)).sum())
    ts["heat_accl_min_14d"] = ts["session_id"].map(val)
    ts["heat_acclimatized"] = (ts["heat_accl_min_14d"] >= ACCL_MIN_MINUTES).astype(int)
    return ts


# ----------------------------------------------------------------------------- encoding
def encode_session_fields(log: pd.DataFrame) -> pd.DataFrame:
    e = pd.DataFrame({"session_id": log["session_id"]})

    act = log["Activity Type"].str.lower().fillna("")
    cat = act.map(lambda a: next((c for k, c in ACTIVITY_MAP if k in a), "other"))
    e["activity"] = cat
    for c in ACTIVITY_CATS:
        e[f"activity_{c}"] = (cat == c).astype(int)

    e["is_indoor"] = log["Location"].str.lower().str.startswith("indoor").astype(int)

    heat = log["Clothing Heat Factor"].fillna("").str.lower()
    e["clothing_heat_ord"] = heat.str.extract(r"^(low|moderate|high)")[0].map(CLOTHING_HEAT)
    # "airflow from riding" -> 1, "no airflow" -> 0
    e["airflow"] = np.select([heat.str.contains("no airflow"), heat.str.contains("airflow")], [0, 1], np.nan)

    # Multi-hot gear. Remove "(no chest protector ...)"-style negations before matching.
    gear = log["Gear / Clothing"].fillna("").str.lower().str.replace(r"\(no [^)]*\)", "", regex=True)
    for g in GEAR_ITEMS:
        e[f"gear_{g.replace(' ', '_')}"] = gear.str.contains(g).astype(int)
    e["gear_item_count"] = e.filter(like="gear_").sum(axis=1)

    e["tunnel_vision"] = log["Tunnel Vision?"].map(yes_no)
    e["dizziness"] = log["Dizziness?"].map(yes_no)
    e["gi_distress"] = log["GI Distress (1-5)"]
    e["thirst"] = log["Thirst Level (1-5)"]
    e["rpe"] = log["Perceived Exertion (1-10)"]

    pre = log["Pre-Hydration Notes"].fillna("").str.lower()
    e["pre_ate_recently"] = pre.str.contains(r"just ate|post-dinner|post-meal|after (?:dinner|lunch)").astype(int)
    e["pre_caffeine"] = pre.str.contains(r"coffee|caffeine|energy drink").astype(int)
    e["pre_fluid_none_during"] = pre.str.contains(r"none during").astype(int)

    notes = log["Notes"].fillna("").str.lower()
    e["cycle_day"] = pd.to_numeric(notes.str.extract(r"cycle day (\d+)")[0])

    start = pd.to_datetime(log["Date"] + " " + log["Start Time"])
    e["start_hour"] = start.dt.hour + start.dt.minute / 60
    return e


# ----------------------------------------------------------------------------- build
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = load_log()
    nix_sum, nix_ts = load_nix()
    pol_sum, pol_ts = load_polar()
    enc = encode_session_fields(log)

    # ---------- per-minute series
    starts = nix_sum.set_index("session_id")["nix_start"].combine(
        pol_sum.set_index("session_id")["polar_start"], min, fill_value=pd.NaT)
    ts = pd.merge(nix_ts, pol_ts, on=["session_id", "time"], how="outer")
    ts["time"] = ts["time"].dt.floor("min")
    ts = ts.groupby(["session_id", "time"], as_index=False).first().sort_values(["session_id", "time"])
    for sid, (a, b) in SESSION_WINDOWS.items():  # trim to the true workout window
        a, b = pd.Timestamp(a).tz_localize(TZ), pd.Timestamp(b).tz_localize(TZ)
        ts = ts[(ts["session_id"] != sid) | ((ts["time"] >= a) & (ts["time"] < b))]
        starts[sid] = a
    ts["hr_is_synthetic"] = 0
    ts = impute_missing_hr(ts)

    # ---------- watch: dual-sensor comparison, strap-dropout patch, stand-alone runs
    overlap, watch_ts, watch_rows = load_watch(pol_sum.set_index("session_id")["polar_start"])
    ts, comp = patch_hr_from_watch(ts, overlap)
    ts.loc[ts["hr_is_synthetic"] == 1, "hr_source"] = "synthetic"
    ts = ts.drop(columns="strap_distance_m")

    wx = load_weather_minutes(ts["time"].min(), ts["time"].max())
    ts = ts.merge(wx, on="time", how="left")
    ts["env_source"] = f"asos_{PRIMARY_STATION}"
    ts = ts.merge(enc[["session_id", "is_indoor"]], on="session_id", how="left")
    ts["outdoor_temp_f"], ts["outdoor_rh"] = ts["temp_f"], ts["rh"]
    for sid, v in INDOOR_ESTIMATES.items():
        m = (ts["session_id"] == sid) & (ts["is_indoor"] == 1)
        ts.loc[m, ["temp_f", "rh"]] = v["temp_f"], v["rh"]
        ts.loc[m, ["wind_kt", "dewpt_f"]] = 0.0, np.nan
        ts.loc[m, "env_source"] = "indoor_estimate"
    ts["elapsed_min"] = (ts["time"] - ts["session_id"].map(starts)).dt.total_seconds() / 60
    if len(comp):
        comp["elapsed_min"] = (comp["time"] - comp["session_id"].map(starts)).dt.total_seconds() / 60
        comp["time"] = comp["time"].dt.strftime("%Y-%m-%d %H:%M")
        comp.to_csv(OUT / "sensor_comparison.csv", index=False, float_format="%.3f")

    ts = pd.concat([ts, watch_ts], ignore_index=True).sort_values(["session_id", "time"])
    ts = add_features(ts.reset_index(drop=True))
    all_starts = pd.concat([starts, watch_rows.set_index("session_id")["session_start"]])
    ts = add_heat_acclimatization(ts, all_starts)

    patched = ts[ts["hr_source"] == "coros_patch"]
    print("strap minutes patched with watch HR:",
          {sid: g["elapsed_min"].astype(int).tolist() for sid, g in patched.groupby("session_id")} or "none")

    ts["time"] = ts["time"].dt.strftime("%Y-%m-%d %H:%M")
    lead = ["session_id", "time", "elapsed_min", "has_hr", "has_sweat", "env_source", "hr_source"]
    ts = ts[lead + [c for c in ts.columns if c not in lead]]
    ts.to_csv(OUT / "timeseries.csv", index=False, float_format="%.3f")
    build_session_table(log, enc, nix_sum, pol_sum, watch_rows, all_starts)


def impute_missing_hr(ts: pd.DataFrame, seed: int = 1117) -> pd.DataFrame:
    """SYNTHETIC HR for sessions in IMPUTE_HR that have no Polar data.
    Shape: exponential rise to a plateau + circuit rest dips + AR(1) noise, then an affine
    rescale so the session mean and max equal the values recorded in the log."""
    rng = np.random.default_rng(seed)
    for sid, spec in IMPUTE_HR.items():
        m = (ts["session_id"] == sid)
        if not m.any() or ts.loc[m, "hr_mean"].notna().any():
            continue  # real HR exists -> never overwrite
        n = int(m.sum())
        t = np.arange(n, dtype=float)
        shape = 1 - np.exp(-t / 4.0) + 0.004 * t
        if spec.get("pattern") == "circuit":
            shape -= np.where((t > 5) & (t % 5 == 4), 0.12, 0)
        noise = np.zeros(n)
        for i in range(1, n):
            noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.02)
        shape += noise
        a = (spec["hr_max"] - spec["hr_avg"]) / (shape.max() - shape.mean())
        hr = spec["hr_avg"] + a * (shape - shape.mean())
        ts.loc[m, "hr_mean"] = hr
        ts.loc[m, "hr_max"] = np.minimum(hr + np.abs(rng.normal(3, 1.5, n)), spec["hr_max"])
        ts.loc[m, "hr_min"] = hr - np.abs(rng.normal(3, 1.5, n))
        ts.loc[m, "hr_n_samples"] = 0
        ts.loc[m, "hr_is_synthetic"] = 1
    return ts


def add_features(ts: pd.DataFrame) -> pd.DataFrame:
    """Rolling, interaction and label columns. Shared by real and synthetic data.
    Needs: session_id, elapsed_min, hr_mean, sweat_rate_oz_hr, fluid_loss_cum_oz,
    electrolyte_loss_cum_mg, temp_f, rh -- sorted by session then time."""
    ts = ts.copy()
    ts["heat_index_f"] = heat_index_f(ts["temp_f"], ts["rh"])
    g = ts.groupby("session_id")
    ts["hr_pct_max"] = 100 * ts["hr_mean"] / HR_MAX
    ts["hr_roll5_mean"] = g["hr_mean"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    ts["hr_roll5_std"] = g["hr_mean"].transform(lambda s: s.rolling(5, min_periods=3).std())
    ts["hr_slope5"] = g["hr_mean"].transform(lambda s: s.rolling(5, min_periods=3).apply(slope, raw=True))
    ts["sweat_roll5_mean"] = g["sweat_rate_oz_hr"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    ts["sweat_rate_diff"] = g["sweat_rate_oz_hr"].diff()
    ts["sweat_comp_mg_oz"] = np.where(ts["fluid_loss_cum_oz"] > 0,
                                      ts["electrolyte_loss_cum_mg"] / ts["fluid_loss_cum_oz"], np.nan)
    # Interaction features (proposal slide 7)
    ts["hr_x_hi"] = ts["hr_roll5_mean"] * ts["heat_index_f"]
    ts["sweat_x_temp"] = ts["sweat_roll5_mean"] * ts["temp_f"]
    ts["elapsed_x_hi"] = ts["elapsed_min"] * ts["heat_index_f"]
    ts["cum_heat_exposure"] = g["heat_index_f"].cumsum()  # degree-F-minutes

    # Labels (proposal slide 6). Phys tier uses 3-min rolling HR to avoid single-minute spikes.
    hr3 = g["hr_mean"].transform(lambda s: s.rolling(3, min_periods=2).mean())
    ts["env_tier"] = env_tier(ts["heat_index_f"])
    ts["phys_tier"] = phys_tier((100 * hr3 / HR_MAX).to_numpy())
    ts["hr_slope_x_env_tier"] = ts["hr_slope5"] * ts["env_tier"]
    ts["risk_label"] = combined_risk(ts["env_tier"], ts["phys_tier"])
    ts["risk_label_name"] = ts["risk_label"].map(dict(enumerate(RISK_LABELS)))
    ts["has_hr"] = ts["hr_mean"].notna().astype(int)
    ts["has_sweat"] = ts["sweat_rate_oz_hr"].notna().astype(int)
    return ts


def build_session_table(log, enc, nix_sum, pol_sum, watch_rows, all_starts):
    tsn = pd.read_csv(OUT / "timeseries.csv")
    agg = tsn.groupby("session_id").agg(
        minutes=("time", "size"), hr_minutes=("has_hr", "sum"),
        hr_mean_series=("hr_mean", "mean"), hr_max_series=("hr_max", "max"),
        pct_time_hr_over_90=("phys_tier", lambda s: (s == 2).mean()),
        temp_f_mean=("temp_f", "mean"), rh_mean=("rh", "mean"),
        heat_index_f_mean=("heat_index_f", "mean"), heat_index_f_max=("heat_index_f", "max"),
        outdoor_temp_f_mean=("outdoor_temp_f", "mean"), outdoor_rh_mean=("outdoor_rh", "mean"),
        wind_kt_mean=("wind_kt", "mean"), env_source=("env_source", "first"),
        max_risk_label=("risk_label", "max"),
        hr_source=("hr_source", lambda s: "polar_strap" if (s == "coros_patch").any() else s.iloc[0]),
        hr_patched_minutes=("hr_source", lambda s: int((s == "coros_patch").sum())),
        heat_accl_min_14d=("heat_accl_min_14d", "first"),
        heat_acclimatized=("heat_acclimatized", "first")).reset_index()
    agg["max_risk_label_name"] = agg["max_risk_label"].map(dict(enumerate(RISK_LABELS)))

    s = log[["session_id", "Duration (min)", "HR Avg (bpm)", "HR Max (bpm)", "Calories",
             "Fluid Loss (oz)", "Fluid Loss Rate (oz/hr)", "Electrolyte Loss (mg)",
             "Electrolyte Rate (mg/hr)", "Sodium Loss (mg)", "Sodium Rate (mg/hr)",
             "Sweat Comp (mg/oz)"]].copy()
    s.columns = ["session_id", "duration_min", "log_hr_avg", "log_hr_max", "log_calories",
                 "fluid_loss_oz", "fluid_loss_rate_oz_hr", "electrolyte_loss_mg",
                 "electrolyte_rate_mg_hr", "sodium_loss_mg", "sodium_rate_mg_hr", "sweat_comp_mg_oz"]
    sess = (s.merge(enc, on="session_id").merge(nix_sum, on="session_id", how="left")
             .merge(pol_sum, on="session_id", how="left").merge(agg, on="session_id", how="left"))
    # Fill log gaps from sensor exports (log value wins when present)
    # Polar/Nix summaries cover the untrimmed recording, so trimmed sessions use the series.
    trimmed = sess["session_id"].isin(SESSION_WINDOWS)
    sess["hr_avg"] = sess["log_hr_avg"].fillna(sess["polar_hr_avg"].where(~trimmed, sess["hr_mean_series"]))
    sess["hr_max"] = sess["log_hr_max"].fillna(sess["hr_max_series"])
    sess["calories"] = sess["log_calories"].fillna(sess["polar_calories"].where(~trimmed))
    # Sweat totals left blank in the log -> take them from the (trimmed) Nix series.
    hrs = sess["duration_min"] / 60
    for tot, rate, col in [("fluid_loss_oz", "fluid_loss_rate_oz_hr", "fluid_loss_cum_oz"),
                           ("electrolyte_loss_mg", "electrolyte_rate_mg_hr", "electrolyte_loss_cum_mg"),
                           ("sodium_loss_mg", "sodium_rate_mg_hr", "sodium_loss_cum_mg")]:
        sess[tot] = sess[tot].fillna(sess["session_id"].map(tsn.groupby("session_id")[col].max()))
        sess[rate] = sess[rate].fillna(sess[tot] / hrs)
    sess["sweat_comp_mg_oz"] = sess["sweat_comp_mg_oz"].fillna(
        sess["electrolyte_loss_mg"] / sess["fluid_loss_oz"])
    sess["has_polar"] = sess["polar_start"].notna().astype(int)
    sess["hr_is_synthetic"] = ((sess["has_polar"] == 0) & sess["session_id"].isin(IMPUTE_HR)).astype(int)
    sess = sess.drop(columns=["log_hr_avg", "log_hr_max", "log_calories"])
    for c in ["nix_start", "nix_end", "polar_start"]:
        sess[c] = pd.to_datetime(sess[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
    # Keep raw free text at the end for reference (not model features)
    txt = log[["session_id", "Activity Type", "Description", "Gear / Clothing", "Weather Notes",
               "Pre-Hydration Notes", "Notes"]]
    txt.columns = ["session_id"] + ["txt_" + re.sub(r"\W+", "_", c.lower()).strip("_") for c in txt.columns[1:]]
    sess = sess.merge(txt, on="session_id")

    # Watch-only runs: no log row. Unknown fields (clothing, gear, airflow, symptoms) stay NaN.
    w = watch_rows.drop(columns="session_start").merge(agg, on="session_id", how="left")
    w["hr_avg"] = w["hr_mean_series"].fillna(w["hr_avg"])
    w["hr_max"] = w["hr_max_series"]
    w["activity"] = "running"
    for c in ACTIVITY_CATS:
        w[f"activity_{c}"] = int(c == "running")
    w["is_indoor"], w["has_polar"], w["hr_is_synthetic"] = 0, 0, 0
    sess = pd.concat([sess, w], ignore_index=True)
    st = sess["session_id"].map(all_starts)
    sess["session_start"] = st.map(lambda t: t.strftime("%Y-%m-%d %H:%M:%S"))
    sess["start_hour"] = sess["start_hour"].fillna(st.map(lambda t: t.hour + t.minute / 60))
    sess.to_csv(OUT / "sessions.csv", index=False, float_format="%.3f")

    # ---------- report
    print(f"sessions.csv   {sess.shape}")
    print(f"timeseries.csv {tsn.shape}\n")
    print(sess[["session_id", "activity", "hr_source", "env_source", "temp_f_mean", "rh_mean",
                "heat_index_f_mean", "hr_avg", "hr_max", "minutes", "hr_minutes",
                "heat_accl_min_14d", "max_risk_label_name"]].to_string(index=False))
    print("\nrisk label counts (minutes):")
    print(tsn.groupby(["session_id", "risk_label_name"], dropna=False).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
