"""'Hitting the wall' drop-offs, defined from the athlete's own description (exploratory).

Rules (all variants are reported, not just the best-looking one):
  - 30-s blocks of moving time; manual pauses split the run (a pause counts only via CRIT stop)
  - reference pace = median of the previous 4 blocks (2 min), so a surge to the mile mark does
    not inflate the drop
  - DROP-OFF: this block AND the next one are >= DROP slower than the reference (sustained 1 min),
    reference is real running (> 1.8 m/s), past a 3-min warm-up, not uphill (> 2% grade)
  - WALL: a drop-off where HR in the block before was >= WALL_PCT of HR max
  - MILE MARK: drop-off starts within 0.1 mi after a whole-mile mark
Rates are per eligible block; hot = heat index >= 80 F. Interval workout excluded.

Output: data/processed/wall_events.csv (one row per eligible block, best-guess definition)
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
BLOCK_S, WARMUP_S, UPHILL, HOT_HI = 30, 180, 0.02, 80
MILE = 1609.34
USE_GAP = True       # grade-adjusted pace (Minetti et al. 2002 energy cost of running on slopes)
STEEP = 0.15         # |grade| above this is walking terrain; blocks there are not eligible


def minetti_cost(i):
    """Energy cost of running (J/kg/m) at gradient i (rise/run), Minetti et al. 2002."""
    i = np.clip(i, -0.45, 0.45)
    return 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6


GRADE_HALF_S = 15


def add_gap(s: pd.DataFrame) -> pd.DataFrame:
    """Per-second grade from smoothed altitude over a 30-s window, and grade-adjusted speed."""
    s = s.copy()
    alt = s["alt_m"].interpolate(limit=10).rolling(15, center=True, min_periods=5).mean()
    dist = s["distance_m"].interpolate(limit=10)
    dalt = alt.shift(-GRADE_HALF_S) - alt.shift(GRADE_HALF_S)
    ddist = dist.shift(-GRADE_HALF_S) - dist.shift(GRADE_HALF_S)
    s["grade_s"] = (dalt / ddist).where(ddist > 15).clip(-0.4, 0.4)
    spd = s["speed_raw"].interpolate(limit=5)
    s["gap_speed"] = spd * minetti_cost(s["grade_s"].fillna(0)) / minetti_cost(0.0)
    return s


def blocks(s: pd.DataFrame) -> pd.DataFrame:
    s = add_gap(s)
    s["seg"] = s["paused"].ne(s["paused"].shift()).cumsum()
    rows = []
    for seg_id, g in s[~s["paused"]].groupby("seg"):
        spd = g["gap_speed"] if USE_GAP else g["speed_raw"].interpolate(limit=5)
        for k in range(len(g) // BLOCK_S):
            b = g.iloc[k * BLOCK_S:(k + 1) * BLOCK_S]
            dd = b["distance_m"].iloc[-1] - b["distance_m"].iloc[0]
            grade = (b["alt_m"].iloc[-1] - b["alt_m"].iloc[0]) / dd if ("alt_m" in b and dd > 20) else np.nan
            rows.append({"seg": seg_id, "t": b.index[0], "spd": spd.iloc[k * BLOCK_S:(k + 1) * BLOCK_S].mean(),
                         "raw_spd": b["speed_raw"].mean(), "max_abs_grade": b["grade_s"].abs().max(),
                         "hr": b["hr_s"].mean(), "hr_max_blk": b["hr_s"].max(), "grade": grade,
                         "dist_start": b["distance_m"].iloc[0]})
    B = pd.DataFrame(rows)
    B["elapsed_min"] = (B["t"] - s.index[0]).dt.total_seconds() / 60
    # a pause comes right after the last block of each segment except the final one
    last = B.groupby("seg")["t"].transform("max") == B["t"]
    B["pause_after"] = last & (B["seg"] != B["seg"].max())
    return B


def label(B: pd.DataFrame, drop: float, wall_pct: float) -> pd.DataFrame:
    B = B.copy()
    g = B.groupby("seg")
    ref = g["spd"].transform(lambda x: x.shift(1).rolling(4, min_periods=4).median())
    nxt = g["spd"].shift(-1)
    B["ref"] = ref
    B["hr_prev"] = g["hr"].shift(1)
    B["hrmax_prev"] = g["hr_max_blk"].shift(1)
    steep = g["max_abs_grade"].transform(lambda x: x.rolling(6, min_periods=1).max().shift(-1)) > STEEP
    terrain_ok = ~steep if USE_GAP else ~(B["grade"] > UPHILL)
    B["eligible"] = (ref > 1.8) & (B["elapsed_min"] * 60 >= WARMUP_S) & terrain_ok & nxt.notna()
    B["dropoff"] = B["eligible"] & (B["spd"] <= (1 - drop) * ref) & (nxt <= (1 - drop) * ref)
    B["high_hr_prev"] = B["hrmax_prev"] >= wall_pct * HR_MAX
    B["wall"] = B["dropoff"] & B["high_hr_prev"]
    # stop with HR already at the wall level
    B["wall_stop"] = B["pause_after"] & (B["hr_max_blk"] >= wall_pct * HR_MAX)
    m = (B["dist_start"] % MILE)
    B["after_mile_mark"] = (m <= 0.1 * MILE) & (B["dist_start"] > 0.9 * MILE)
    B["pct_slower"] = 100 * (1 - B["spd"] / ref)
    return B


def main(use_gap: bool = True):
    global USE_GAP
    USE_GAP = use_gap
    S, R = read_all()
    S = S[S["sport"].str.contains("running") & S["lat"].notna()]
    wx = pd.read_csv(ROOT / "data" / "weather" / "watch_runs_weather.csv").set_index("fit_file")
    base = []
    for _, r in S.iterrows():
        s = per_second(R[r["fit_file"]])
        if interval_score(s) > 0.6:
            continue
        B = blocks(s)
        B["fit_file"] = r["fit_file"]
        B["date"] = r["start_utc"].tz_convert("America/Chicago").date()
        B["heat_index_f"] = wx.loc[r["fit_file"], "heat_index_f"]
        B["rh"] = wx.loc[r["fit_file"], "rh"]
        base.append(B)
    base = pd.concat(base, ignore_index=True)

    print("variant              eligible  drop-offs  rate_all  | at HR>=wall: blocks  drop-offs  rate  || cool rate@wall  hot rate@wall | wall stops | drop-offs at mile marks")
    keep = None
    for drop in (0.08, 0.10):
        for wall in (0.90, 0.95):
            B = label(base, drop, wall)
            E = B[B["eligible"]]
            W = E[E["high_hr_prev"]]
            hot = W["heat_index_f"] >= HOT_HI
            nd = int(E["dropoff"].sum())
            print(f"drop>={int(drop*100)}% wall>={int(wall*100)}%   {len(E):8d} {nd:10d} {100*E['dropoff'].mean():8.1f}%  |"
                  f" {len(W):19d} {int(W['dropoff'].sum()):10d} {100*W['dropoff'].mean():5.1f}%  ||"
                  f" {100*W.loc[~hot,'dropoff'].mean():8.1f}% (n={int((~hot).sum())}) {100*W.loc[hot,'dropoff'].mean():6.1f}% (n={int(hot.sum())})"
                  f" | {int(B['wall_stop'].sum()):10d} | {int(E.loc[E['dropoff'],'after_mile_mark'].sum())} of {nd}")
            if drop == 0.10 and wall == 0.95:
                keep = B
    keep.to_csv(ROOT / "data" / "processed" / "wall_events.csv", index=False, float_format="%.3f")

    # HR rate of slow-down vs HR level, best-guess definition, hot vs cool
    E = keep[keep["eligible"]].copy()
    E["hot"] = np.where(E["heat_index_f"] >= HOT_HI, "hot", "cool")
    E["hr_bin"] = pd.cut(100 * E["hrmax_prev"] / HR_MAX, [0, 85, 90, 95, 120], labels=["<85", "85-90", "90-95", "95+"])
    t = E.groupby(["hr_bin", "hot"], observed=False)["dropoff"].agg(["mean", "size"]).unstack()
    t[("mean", "cool")] *= 100
    t[("mean", "hot")] *= 100
    print("\n>=10% sustained drop-off rate by peak HR in the previous 30 s (% of max):")
    print(t.round(1).to_string())
    W = E[E["dropoff"]]
    print("\nwall drop-offs (>=10%, HR>=95%):")
    print(W[W["high_hr_prev"]][["date", "heat_index_f", "rh", "elapsed_min", "pct_slower", "hrmax_prev", "after_mile_mark"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main(use_gap="--raw" not in sys.argv)
