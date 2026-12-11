"""Run-level heat effects on pacing (exploratory): fade, HR-pace drift, efficiency vs heat.

Per COROS run (interval workout excluded), on moving time after a 3-min warm-up:
  fade_pct        : % slower in the last third than the first third
  decoupling_pct  : % change in HR/speed, second half vs first half (cardiac drift)
  efficiency      : median metres per heartbeat
Then OLS of each on heat index, controlling for duration, date (fitness trend) and, as a
check, starting pace or average %HRmax.

Output: data/processed/run_level_heat_measures.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import numpy.linalg as la
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import HR_MAX  # noqa: E402
from load_coros import read_all  # noqa: E402
from self_correction_feasibility import interval_score, per_second  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def measures() -> pd.DataFrame:
    S, R = read_all()
    S = S[S["sport"].str.contains("running") & S["lat"].notna()]
    wx = pd.read_csv(ROOT / "data" / "weather" / "watch_runs_weather.csv").set_index("fit_file")
    rows = []
    for _, r in S.iterrows():
        s = per_second(R[r["fit_file"]])
        if interval_score(s) > 0.6:
            continue
        m = s[~s["paused"]].copy()
        m["spd"] = m["speed_raw"].interpolate(limit=5)
        m = m.iloc[180:]
        m = m[(m["spd"] > 1.8) & m["hr_s"].notna()]
        if len(m) < 600:
            continue
        n = len(m)
        a, c = m.iloc[: n // 3], m.iloc[2 * n // 3:]
        h1, h2 = m.iloc[: n // 2], m.iloc[n // 2:]
        d = r["start_utc"].tz_convert("America/Chicago")
        w = wx.loc[r["fit_file"]]
        rows.append(dict(
            date=d.date(), hour=d.hour + d.minute / 60, moving_min=n / 60 + 3, dist_mi=r["distance_mi"],
            hi=w["heat_index_f"], temp=w["temp_f"], rh=w["rh"], dew=w["dewpt_f"],
            pct_hrmax=100 * m["hr_s"].mean() / HR_MAX, pace_first=a["spd"].mean(),
            fade_pct=100 * (1 - c["spd"].mean() / a["spd"].mean()),
            decoupling_pct=100 * ((h2["hr_s"] / h2["spd"]).mean() / (h1["hr_s"] / h1["spd"]).mean() - 1),
            hr_rise=c["hr_s"].mean() - a["hr_s"].mean(),
            efficiency=(m["spd"] * 60 / m["hr_s"]).median()))
    return pd.DataFrame(rows).sort_values("date")


def ols_heat(D: pd.DataFrame, y: str, controls: list[str]) -> tuple[float, float]:
    X = np.column_stack([np.ones(len(D)), D["hi"]] + [D[c] for c in controls])
    b, *_ = la.lstsq(X, D[y], rcond=None)
    res = D[y] - X @ b
    se = np.sqrt(np.diag(la.inv(X.T @ X)) * res.var(ddof=X.shape[1]))
    return 10 * b[1], 10 * se[1]


def main():
    D = measures()
    D.to_csv(ROOT / "data" / "processed" / "run_level_heat_measures.csv", index=False, float_format="%.3f")
    D["t"] = (pd.to_datetime(D["date"]) - pd.Timestamp("2025-10-01")).dt.days
    print(f"runs: {len(D)}")
    print("Spearman with heat index / temp / RH / dew point:")
    for y in ["fade_pct", "decoupling_pct", "efficiency", "pct_hrmax", "pace_first"]:
        print(f"  {y:15s}", "  ".join(f"{D[y].corr(D[x], method='spearman'):+.2f}" for x in ["hi", "temp", "rh", "dew"]))
    for y in ["fade_pct", "decoupling_pct"]:
        for ctl in (["moving_min", "t"], ["moving_min", "t", "pace_first"], ["moving_min", "t", "pct_hrmax"]):
            b, se = ols_heat(D, y, ctl)
            print(f"{y:15s} controls {ctl}: {b:+.2f} per +10F heat index (SE {se:.2f})")


if __name__ == "__main__":
    main()
