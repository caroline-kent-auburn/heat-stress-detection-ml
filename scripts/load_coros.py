"""Read COROS watch FIT exports (Workout Data/Coros Watch Run Data/*.fit).

Uses Garmin's official FIT SDK (pip install garmin-fit-sdk); fitparse fails on these files.
HR here is WRIST OPTICAL, not chest strap -- keep it flagged (hr_source = "coros_wrist").
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from garmin_fit_sdk import Decoder, Stream

ROOT = Path(__file__).resolve().parents[1]
COROS_DIR = ROOT / "Workout Data" / "Coros Watch Run Data"
SEMI = 180 / 2**31  # FIT semicircles -> degrees


def read_fit(path) -> tuple[dict, pd.DataFrame]:
    msgs, errs = Decoder(Stream.from_file(str(path))).read()
    if errs:
        raise ValueError(f"{path}: {errs}")
    s = (msgs.get("session_mesgs") or [{}])[0]
    rec = pd.DataFrame(msgs.get("record_mesgs", []))
    rec["time"] = pd.to_datetime(rec["timestamp"], utc=True)
    for c in ["position_lat", "position_long"]:
        rec[c] = rec[c] * SEMI if c in rec else np.nan
    keep = {"heart_rate": "hr", "enhanced_speed": "speed_ms", "distance": "distance_m",
            "position_lat": "lat", "position_long": "lon", "cadence": "cadence",
            "enhanced_altitude": "alt_m"}
    rec = rec.rename(columns=keep)[["time"] + [v for k, v in keep.items() if v in rec.rename(columns=keep)]]
    first = rec.dropna(subset=["lat"]).head(1)
    summary = {
        "fit_file": Path(path).name,
        "start_utc": pd.Timestamp(s.get("start_time")).tz_convert("UTC"),
        "sport": str(s.get("sport")), "timer_min": (s.get("total_timer_time") or 0) / 60,
        "elapsed_min": (s.get("total_elapsed_time") or 0) / 60,
        "distance_mi": (s.get("total_distance") or 0) / 1609.34,
        "avg_hr": s.get("avg_heart_rate"), "max_hr": s.get("max_heart_rate"),
        "lat": float(first["lat"].iloc[0]) if len(first) else np.nan,
        "lon": float(first["lon"].iloc[0]) if len(first) else np.nan,
    }
    return summary, rec


def read_all() -> tuple[pd.DataFrame, dict]:
    sums, recs = [], {}
    for f in sorted(glob.glob(str(COROS_DIR / "*.fit"))):
        s, r = read_fit(f)
        sums.append(s)
        recs[s["fit_file"]] = r
    return pd.DataFrame(sums).sort_values("start_utc").reset_index(drop=True), recs
