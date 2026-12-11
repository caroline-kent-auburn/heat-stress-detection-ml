"""Pace drop-offs while still moving ("I held a pace, then had to slow down").

Exploratory analysis on COROS watch runs. Manual pauses (traffic, stretching, end of run) are
NOT treated as limits: they are excluded, along with PAUSE_BUFFER_S seconds either side.

A drop-off at time t:
  - the runner had a steady pace: 3-min median speed before t >= MIN_REF_MS (actually running)
  - 15-s median speed stays below DROP_FRAC x that reference for >= DROP_HOLD_S seconds
  - not within PAUSE_BUFFER_S of a manual pause, not in the first WARMUP_S or last END_S seconds
  - not on a climb (grade > 3% over the drop window), not in the interval-workout run
After a drop-off the scan resumes once pace is back to >= 90% of the reference (or 3 min later).

For each drop-off we record HR before it (level, % of max, minutes above 85%), the size of the
drop, how long it lasted, and HR recovery 60 s into the slower pace (HR is recorded while moving).

Outputs: data/processed/slowdowns.csv, data/processed/slowdown_runs.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import HR_MAX  # noqa: E402
from load_coros import read_all  # noqa: E402
from self_correction_feasibility import interval_score, per_second  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
DROP_FRAC, DROP_HOLD_S, REF_S = 0.80, 30, 180
MIN_REF_MS = 2.2          # ~13.2 min/mile; below this she isn't running steadily
PAUSE_BUFFER_S, WARMUP_S, END_S = 60, 180, 120


def detect(s: pd.DataFrame) -> tuple[list[dict], dict]:
    spd = s["speed_raw"].interpolate(limit=5, limit_area="inside")
    spd_s = spd.rolling(15, min_periods=8).median()
    ref = spd_s.shift(1).rolling(REF_S, min_periods=REF_S // 2).median()
    near_pause = s["paused"].astype(int).rolling(2 * PAUSE_BUFFER_S + 1, center=True, min_periods=1).max() == 1
    t0, t_end = s.index[0] + pd.Timedelta(seconds=WARMUP_S), s.index[-1] - pd.Timedelta(seconds=END_S)
    below = (spd_s < DROP_FRAC * ref) & ~near_pause & (ref >= MIN_REF_MS)
    held = below.astype(int).rolling(DROP_HOLD_S).min() == 1
    hr85 = 0.85 * HR_MAX
    first85 = s.index[s["hr_s"] >= hr85]
    out, t = [], t0
    while True:
        c = held[(held.index > t) & (held.index <= t_end + pd.Timedelta(seconds=DROP_HOLD_S))]
        c = c[c]
        if c.empty:
            break
        td = c.index[0] - pd.Timedelta(seconds=DROP_HOLD_S - 1)
        r = ref.asof(td)
        win = s.loc[td - pd.Timedelta(seconds=30): td + pd.Timedelta(seconds=30)]
        dd = win["distance_m"].iloc[-1] - win["distance_m"].iloc[0] if len(win) else 0
        grade = (win["alt_m"].iloc[-1] - win["alt_m"].iloc[0]) / dd if ("alt_m" in win and dd > 20) else np.nan
        back = spd_s[(spd_s.index > td) & (spd_s >= 0.9 * r)]
        t_back = back.index[0] if len(back) else s.index[-1]
        t_back = min(t_back, td + pd.Timedelta(minutes=3))
        pre = s.loc[td - pd.Timedelta(minutes=2): td, "hr_s"]
        pre5 = s.loc[td - pd.Timedelta(minutes=5): td, "hr_s"]
        hr_t = s["hr_s"].asof(td)
        hr_60 = s.loc[td + pd.Timedelta(seconds=55): td + pd.Timedelta(seconds=65), "hr_s"].mean()
        out.append({
            "t": td, "elapsed_min": (td - s.index[0]).total_seconds() / 60,
            "ref_speed_ms": r, "drop_frac": 1 - spd_s.loc[td: t_back].mean() / r,
            "drop_duration_s": (t_back - td).total_seconds(), "grade": grade,
            "hill": bool(grade > 0.03) if pd.notna(grade) else False,
            "hr_at_drop": hr_t, "pct_hrmax_at_drop": 100 * hr_t / HR_MAX,
            "hr_mean_prev2min": pre.mean(), "hr_slope_prev2min": (pre.iloc[-1] - pre.iloc[0]) / 2 if len(pre) > 60 else np.nan,
            "min_above85_prev5": float((pre5 >= hr85).sum()) / 60,
            "min_since_first85": (td - first85[0]).total_seconds() / 60 if len(first85) and first85[0] < td else np.nan,
            "hr_drop_60s": hr_t - hr_60,
        })
        t = t_back
    moving = (~s["paused"]).sum() / 60
    info = {"moving_min": moving,
            "n_pauses": int((s["paused"] & ~s["paused"].shift(fill_value=False)).sum()),
            "pct_time_above85": float((s["hr_s"] >= hr85).mean()),
            "first85_min": (first85[0] - s.index[0]).total_seconds() / 60 if len(first85) else np.nan}
    return out, info


def main():
    S, R = read_all()
    S = S[(S["sport"].str.contains("running")) & S["lat"].notna()].reset_index(drop=True)
    wx = pd.read_csv(ROOT / "data" / "weather" / "watch_runs_weather.csv")
    S = S.merge(wx[["fit_file", "temp_f", "rh", "dewpt_f", "heat_index_f"]], on="fit_file", how="left")
    runs, drops = [], []
    for _, r in S.iterrows():
        s = per_second(R[r["fit_file"]])
        date = r["start_utc"].tz_convert("America/Chicago").date()
        ev, info = detect(s)
        isint = interval_score(s) > 0.6
        runs.append({"fit_file": r["fit_file"], "date": date, "heat_index_f": r["heat_index_f"],
                     "temp_f": r["temp_f"], "rh": r["rh"], "dewpt_f": r["dewpt_f"],
                     "is_interval": isint, "n_dropoffs": sum(not e["hill"] for e in ev), **info})
        for e in ev:
            drops.append({"fit_file": r["fit_file"], "date": date, "heat_index_f": r["heat_index_f"],
                          "temp_f": r["temp_f"], "rh": r["rh"], "dewpt_f": r["dewpt_f"],
                          "is_interval": isint, **e})
    runs = pd.DataFrame(runs).sort_values("date")
    drops = pd.DataFrame(drops)
    runs.to_csv(OUT / "slowdown_runs.csv", index=False, float_format="%.3f")
    drops.to_csv(OUT / "slowdowns.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 220)
    print(runs[["date", "heat_index_f", "rh", "moving_min", "n_pauses", "n_dropoffs", "pct_time_above85",
                "first85_min", "is_interval"]].round(2).to_string(index=False))
    d = drops[~drops["is_interval"] & ~drops["hill"]].copy()
    ru = runs[~runs["is_interval"]].copy()
    print(f"\npauses: {ru.n_pauses.sum()} across {len(ru)} runs (median {ru.n_pauses.median():.0f}/run)")
    print(f"drop-offs (moving, not hill, not interval): {len(d)} in {d.fit_file.nunique()} runs; "
          f"hill drop-offs excluded: {int(drops['hill'].sum())}")
    if d.empty:
        return
    print(d[["date", "heat_index_f", "rh", "elapsed_min", "ref_speed_ms", "drop_frac", "drop_duration_s",
             "pct_hrmax_at_drop", "hr_slope_prev2min", "min_above85_prev5", "hr_drop_60s"]].round(2).to_string(index=False))
    ru["hot"] = np.where(ru["heat_index_f"] >= 80, "HI>=80", "HI<80")
    ru["dropoffs_per_hr"] = ru["n_dropoffs"] / (ru["moving_min"] / 60)
    d["hot"] = np.where(d["heat_index_f"] >= 80, "HI>=80", "HI<80")
    print("\nper run:")
    print(ru.groupby("hot")[["n_dropoffs", "dropoffs_per_hr", "pct_time_above85", "first85_min"]].median().round(2))
    print("per drop-off (medians):")
    print(d.groupby("hot")[["elapsed_min", "pct_hrmax_at_drop", "min_above85_prev5", "hr_drop_60s", "drop_frac"]]
          .median().round(2).assign(n=d.groupby("hot").size()))
    print("\nSpearman, per run (dropoffs_per_hr) and per drop-off:")
    for c in ["heat_index_f", "temp_f", "rh", "dewpt_f"]:
        print(f"  {c:13s} dropoffs/hr {ru['dropoffs_per_hr'].corr(ru[c], method='spearman'):+.2f} | "
              f"%HRmax at drop {d['pct_hrmax_at_drop'].corr(d[c], method='spearman'):+.2f} | "
              f"elapsed at drop {d['elapsed_min'].corr(d[c], method='spearman'):+.2f} | "
              f"HR drop 60s {d['hr_drop_60s'].corr(d[c], method='spearman'):+.2f}")


if __name__ == "__main__":
    main()
