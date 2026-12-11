"""Feasibility check: forced slowdowns, time to limit and recovery vs heat/humidity.

Exploratory only (not part of the model pipeline). Uses COROS watch runs (wrist HR, 1 Hz).

Definitions (first pass, all tunable at the top):
  high strain   : 10-s mean HR >= STRAIN_PCT x HR_MAX, held for >= STRAIN_HOLD_S seconds
  forced slowdown: after high-strain onset, 15-s median speed stays below SLOW_FRAC x the
                   median speed of the previous REF_S seconds for >= SLOW_HOLD_S seconds,
                   and not within END_EXCLUDE_S of the end of the run
  time to limit : slowdown start - strain onset (censored if no slowdown before the end window)
  hill          : grade > 3% around the slowdown (elevation from the FIT file)
  recovery      : drop in 10-s mean HR 60 s and 120 s after the slowdown starts
  interval run  : strong periodic pace pattern (autocorrelation of detrended speed, 30-300 s lags)
  fitness       : runs / minutes in the previous 28 days, and running efficiency
                  (m/min per bpm, minutes 5-15) averaged over cool runs in the previous 42 days

Outputs: data/processed/self_correction_runs.csv, data/processed/self_correction_episodes.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import HR_MAX  # noqa: E402
from load_coros import read_all  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
STRAIN_PCT, STRAIN_HOLD_S = 0.90, 30
SLOW_FRAC, SLOW_HOLD_S, REF_S, END_EXCLUDE_S = 0.75, 30, 120, 120
COOL_HI = 75


def per_second(rec: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["hr", "speed_ms", "alt_m", "distance_m"] if c in rec]
    s = rec.set_index("time")[cols].astype(float)
    s = s[~s.index.duplicated()].resample("1s").mean()
    s["speed_raw"] = s["speed_ms"]
    # Auto-pause: the watch stops recording when you stop moving. Gaps > 5 s = standing still.
    gap = s["speed_ms"].isna()
    run_id = (gap != gap.shift()).cumsum()
    long_gap = gap & (gap.groupby(run_id).transform("size") > 5)
    s["paused"] = long_gap
    s = s.interpolate(limit=5, limit_area="inside")
    s.loc[long_gap, "speed_ms"] = 0.0
    s.loc[long_gap, "hr"] = np.nan
    s["hr_s"] = s["hr"].rolling(10, min_periods=5).mean()
    s["spd_s"] = s["speed_ms"].rolling(15, min_periods=8).median()
    s["ref"] = s["spd_s"].shift(1).rolling(REF_S, min_periods=REF_S // 2).median()
    return s


def interval_score(s: pd.DataFrame) -> float:
    v = s.loc[~s["paused"], "speed_raw"].dropna()
    if len(v) < 900:
        return 0.0
    d = (v - v.rolling(300, center=True, min_periods=60).mean()).dropna().to_numpy()
    d = d - d.mean()
    if d.std() == 0:
        return 0.0
    ac = [np.corrcoef(d[:-k], d[k:])[0, 1] for k in range(30, 301, 5)]
    return float(np.nanmax(ac))


def episodes(s: pd.DataFrame) -> list[dict]:
    thr = STRAIN_PCT * HR_MAX
    above = (s["hr_s"] >= thr).astype(int)
    held = above.rolling(STRAIN_HOLD_S).min() == 1
    end = s.index[-1] - pd.Timedelta(seconds=END_EXCLUDE_S)
    out, t = [], s.index[0]
    while True:
        cand = held[held.index > t]
        cand = cand[cand]
        if cand.empty or cand.index[0] >= end:
            break
        onset = cand.index[0] - pd.Timedelta(seconds=STRAIN_HOLD_S - 1)
        w = s[s.index >= onset]
        slow = (w["spd_s"] < SLOW_FRAC * w["ref"]).astype(int)
        slow_held = slow.rolling(SLOW_HOLD_S).min() == 1
        hit = slow_held[slow_held & (slow_held.index <= end + pd.Timedelta(seconds=SLOW_HOLD_S))]
        ep = {"onset": onset, "hr_at_onset": s.at[onset, "hr_s"] if onset in s.index else np.nan}
        if hit.empty:
            ep.update(event=0, time_to_limit_s=(end - onset).total_seconds())
            out.append(ep)
            break
        t_slow = hit.index[0] - pd.Timedelta(seconds=SLOW_HOLD_S - 1)
        seg = s.loc[t_slow - pd.Timedelta(seconds=30): t_slow + pd.Timedelta(seconds=30)]
        grade = np.nan
        if "alt_m" in seg and seg["distance_m"].notna().sum() > 2:
            dd = seg["distance_m"].iloc[-1] - seg["distance_m"].iloc[0]
            grade = (seg["alt_m"].iloc[-1] - seg["alt_m"].iloc[0]) / dd if dd > 20 else np.nan

        def hr_at(sec):  # first valid HR at or after t_slow+sec (handles auto-pause gaps)
            k = t_slow + pd.Timedelta(seconds=sec)
            v = s.loc[k: k + pd.Timedelta(seconds=60), "hr_s"].dropna()
            return v.iloc[0] if len(v) else np.nan

        ref = s.at[t_slow, "ref"]
        after = s.loc[t_slow: t_slow + pd.Timedelta(seconds=60), "spd_s"].mean()
        stopped = bool(s.loc[t_slow: t_slow + pd.Timedelta(seconds=60), "paused"].any())
        # Recovery across an auto-pause: HR just before the stop vs first HR after resuming.
        pause_s = hr_pre = hr_post = np.nan
        if stopped:
            p = s.loc[t_slow: t_slow + pd.Timedelta(minutes=10), "paused"]
            p_start = p[p].index[0]
            p_end = p[(p.index > p_start) & ~p].index
            if len(p_end):
                pause_s = (p_end[0] - p_start).total_seconds()
                pre = s.loc[p_start - pd.Timedelta(seconds=20): p_start, "hr"].dropna()
                post = s.loc[p_end[0]: p_end[0] + pd.Timedelta(seconds=10), "hr"].dropna()
                hr_pre = pre.mean() if len(pre) else np.nan
                hr_post = post.iloc[0] if len(post) else np.nan
        ep.update(event=1, time_to_limit_s=(t_slow - onset).total_seconds(), slowdown=t_slow, stopped=stopped, pause_s=pause_s, hr_pre_stop=hr_pre, hr_resume=hr_post,
                  pause_drop_bpm=hr_pre - hr_post,
                  pause_drop_per_min=(hr_pre - hr_post) / pause_s * 60 if pause_s and pause_s > 0 else np.nan,
                  peak_hr=s.loc[onset:t_slow, "hr_s"].max(), hr_at_slow=hr_at(0),
                  recov_60=hr_at(0) - hr_at(60), recov_120=hr_at(0) - hr_at(120),
                  speed_drop_frac=1 - after / ref if ref else np.nan, grade=grade,
                  hill=bool(grade > 0.03) if pd.notna(grade) else False)
        out.append(ep)
        # next episode only after HR falls back below threshold
        below = s.index[(s.index > t_slow) & (s["hr_s"] < thr)]
        if len(below) == 0:
            break
        t = below[0]
    return out


def main():
    S, R = read_all()
    S = S[(S["sport"].str.contains("running")) & S["lat"].notna()].reset_index(drop=True)
    wx = pd.read_csv(ROOT / "data" / "weather" / "watch_runs_weather.csv")
    S = S.merge(wx[["fit_file", "temp_f", "rh", "dewpt_f", "heat_index_f", "rain_prev12h_in"]],
                on="fit_file", how="left")

    runs, eps = [], []
    for _, r in S.iterrows():
        s = per_second(R[r["fit_file"]])
        mins = (s.index - s.index[0]).total_seconds() / 60
        mid = s[(mins >= 5) & (mins <= 15) & s["hr_s"].between(120, 185)]
        eff = (mid["speed_ms"] * 60 / mid["hr_s"]).median() if len(mid) > 120 else np.nan
        run = {"fit_file": r["fit_file"], "date": r["start_utc"].tz_convert("America/Chicago").date(),
               "minutes": len(s) / 60, "heat_index_f": r["heat_index_f"], "temp_f": r["temp_f"],
               "rh": r["rh"], "dewpt_f": r["dewpt_f"], "rain_prev12h_in": r["rain_prev12h_in"],
               "pct_time_high_strain": float((s["hr_s"] >= STRAIN_PCT * HR_MAX).mean()),
               "interval_score": interval_score(s), "efficiency_m_per_beat": eff}
        runs.append(run)
        for e in episodes(s):
            eps.append({"fit_file": r["fit_file"], "date": run["date"], "heat_index_f": r["heat_index_f"],
                        "temp_f": r["temp_f"], "rh": r["rh"], "dewpt_f": r["dewpt_f"], **e})

    runs = pd.DataFrame(runs).sort_values("date").reset_index(drop=True)
    runs["is_interval"] = runs["interval_score"] > 0.6
    d = pd.to_datetime(runs["date"])
    runs["runs_prev28d"] = [((d < x) & (d >= x - pd.Timedelta(days=28))).sum() for x in d]
    runs["min_prev28d"] = [runs.loc[(d < x) & (d >= x - pd.Timedelta(days=28)), "minutes"].sum() for x in d]
    cool = runs["heat_index_f"] < COOL_HI
    runs["fitness_eff_42d"] = [runs.loc[cool & (d < x) & (d >= x - pd.Timedelta(days=42)),
                                        "efficiency_m_per_beat"].mean() for x in d]
    eps = pd.DataFrame(eps).merge(runs[["fit_file", "is_interval", "runs_prev28d", "fitness_eff_42d"]],
                                  on="fit_file", how="left")
    runs.to_csv(OUT / "self_correction_runs.csv", index=False, float_format="%.3f")
    eps.to_csv(OUT / "self_correction_episodes.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 220)
    print(f"runs: {len(runs)}; interval-flagged: {runs.loc[runs.is_interval, 'date'].tolist()}")
    print(runs[["date", "minutes", "heat_index_f", "rh", "pct_time_high_strain", "interval_score",
                "efficiency_m_per_beat", "runs_prev28d"]].round(2).to_string(index=False))
    if eps.empty:
        print("no high-strain episodes")
        return
    e = eps[~eps["is_interval"]].copy()
    e["hi_bin"] = pd.cut(e["heat_index_f"], [-99, 70, 80, 200], labels=["<70", "70-80", ">=80"])
    print(f"\nhigh-strain episodes (non-interval runs): {len(e)} in {e.fit_file.nunique()} runs; "
          f"forced slowdowns: {int(e.event.sum())} ({int(e.loc[e.event == 1, 'hill'].sum())} on hills); "
          f"censored: {int((e.event == 0).sum())}; full stops: {int(e.get('stopped', pd.Series(dtype=bool)).fillna(False).sum())}")
    print(e[["date", "heat_index_f", "rh", "event", "time_to_limit_s", "peak_hr", "recov_60", "recov_120",
             "speed_drop_frac", "stopped", "hill"]].round(1).to_string(index=False))
    g = e.groupby("hi_bin", observed=False)
    print(pd.DataFrame({
        "runs": g["fit_file"].nunique(), "episodes": g.size(), "slowdowns": g["event"].sum(),
        "median_ttl_min_events": g.apply(lambda x: x.loc[x.event == 1, "time_to_limit_s"].median() / 60),
        "median_recov60": g["recov_60"].median(), "median_recov120": g["recov_120"].median(),
    }).round(2).to_string())
    ev = e[(e.event == 1) & ~e["hill"].fillna(False).astype(bool)]
    if len(ev) >= 5:
        print("\nSpearman (non-hill slowdowns, n=%d):" % len(ev))
        for c in ["heat_index_f", "temp_f", "rh", "dewpt_f"]:
            print(f"  time_to_limit vs {c}: {ev['time_to_limit_s'].corr(ev[c], method='spearman'):+.2f}   "
                  f"recov_60 vs {c}: {ev['recov_60'].corr(ev[c], method='spearman'):+.2f}")


if __name__ == "__main__":
    main()
