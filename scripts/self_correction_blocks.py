"""Self-correction in 30-second blocks: when does the runner back off, and does heat change it?

Definitions (from the athlete's own description of how she runs):
  - Every run is cut into 30-s blocks of MOVING time (manual pauses split the run).
  - A block is ELIGIBLE when the two blocks before it were a consistent pace (within CONSIST of
    each other), we are past the first WARMUP_S seconds, the block is not uphill (> UPHILL grade)
    and the run is not the interval workout.
  - SELF-CORRECTION (slowdown): an eligible block at least DROP slower than the mean of the two
    blocks before it. (8:30/mi -> 9:00/mi is about 5.6% slower.)
  - A manual pause counts as a self-correction ONLY if HR was >= CRIT x HR_MAX in the 20 s before
    it (otherwise it is traffic, stretching, phone...).
  - The predictor of interest is HR in the block before: % of max, and its 1-minute slope.

Outputs: data/processed/self_correction_blocks.csv (one row per eligible block)
         reports/figures/self_correction_vs_hr.png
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
FIG = ROOT / "reports" / "figures"
BLOCK_S, WARMUP_S = 30, 180
CONSIST, DROP, UPHILL, CRIT = 0.04, 0.05, 0.02, 0.90
HOT_HI = 80


def blocks_for_run(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["seg"] = s["paused"].ne(s["paused"].shift()).cumsum()
    rows = []
    for _, g in s[~s["paused"]].groupby("seg"):
        g = g.copy()
        g["spd"] = g["speed_raw"].interpolate(limit=5)
        n = len(g) // BLOCK_S
        for k in range(n):
            b = g.iloc[k * BLOCK_S:(k + 1) * BLOCK_S]
            dd = b["distance_m"].iloc[-1] - b["distance_m"].iloc[0] if "distance_m" in b else np.nan
            grade = (b["alt_m"].iloc[-1] - b["alt_m"].iloc[0]) / dd if ("alt_m" in b and dd and dd > 20) else np.nan
            rows.append({"t": b.index[0], "seg_end": k == n - 1, "spd": b["spd"].mean(),
                         "hr": b["hr_s"].mean(), "hr_end": b["hr_s"].iloc[-1], "grade": grade})
        # a pause follows this segment unless it is the last one
        if rows:
            rows[-1]["pause_after"] = True
    B = pd.DataFrame(rows)
    if B.empty:
        return B
    B["pause_after"] = B.get("pause_after", False)
    B["pause_after"] = B["pause_after"].fillna(False).astype(bool)
    B.loc[B.index[-1], "pause_after"] = False  # end of run is not a stop
    B["elapsed_min"] = (B["t"] - s.index[0]).dt.total_seconds() / 60
    return B


def label(B: pd.DataFrame) -> pd.DataFrame:
    p1, p2 = B["spd"].shift(1), B["spd"].shift(2)
    same_seg = (B["t"] - B["t"].shift(2)).dt.total_seconds() <= 2 * BLOCK_S + 2
    consistent = (abs(p1 - p2) / ((p1 + p2) / 2) <= CONSIST) & same_seg
    ref = (p1 + p2) / 2
    B["eligible"] = consistent & (B["elapsed_min"] * 60 >= WARMUP_S) & ~(B["grade"] > UPHILL) & (ref > 1.8)
    B["slowdown"] = B["eligible"] & (B["spd"] <= (1 - DROP) * ref)
    B["pct_slower"] = 100 * (1 - B["spd"] / ref)
    # previous block's HR is what the runner "felt" before deciding
    B["pct_hrmax_prev"] = 100 * B["hr"].shift(1) / HR_MAX
    B["hr_slope_prev"] = (B["hr"].shift(1) - B["hr"].shift(3)) / 1.0  # bpm per minute
    # critical-HR stop: the block right before a manual pause, HR at its end >= CRIT
    B["crit_stop"] = B["pause_after"] & (B["hr_end"] >= CRIT * HR_MAX)
    return B


def main():
    S, R = read_all()
    S = S[(S["sport"].str.contains("running")) & S["lat"].notna()]
    wx = pd.read_csv(ROOT / "data" / "weather" / "watch_runs_weather.csv").set_index("fit_file")
    allb = []
    for _, r in S.iterrows():
        s = per_second(R[r["fit_file"]])
        if interval_score(s) > 0.6:
            continue
        B = blocks_for_run(s)
        if B.empty:
            continue
        B = label(B)
        B["fit_file"] = r["fit_file"]
        B["date"] = r["start_utc"].tz_convert("America/Chicago").date()
        for c in ["heat_index_f", "temp_f", "rh", "dewpt_f"]:
            B[c] = wx.loc[r["fit_file"], c]
        allb.append(B)
    B = pd.concat(allb, ignore_index=True)
    B["self_correct"] = B["slowdown"] | B["crit_stop"]
    B.to_csv(OUT / "self_correction_blocks.csv", index=False, float_format="%.3f")

    E = B[B["eligible"]].copy()
    E["hot"] = np.where(E["heat_index_f"] >= HOT_HI, "hot", "cool")
    E["hr_bin"] = pd.cut(E["pct_hrmax_prev"], [0, 75, 80, 85, 90, 95, 120],
                         labels=["<75", "75-80", "80-85", "85-90", "90-95", "95+"])
    print(f"runs {B.fit_file.nunique()}; blocks {len(B)}; eligible {len(E)}; "
          f"slowdowns {int(E.slowdown.sum())} ({100 * E.slowdown.mean():.1f}% of eligible); "
          f"critical-HR stops {int(B.crit_stop.sum())} of {int(B.pause_after.sum())} pauses")
    tab = E.groupby(["hr_bin", "hot"], observed=False)["slowdown"].agg(["mean", "size"]).unstack()
    tab[("mean", "cool")] *= 100
    tab[("mean", "hot")] *= 100
    print("\n% of eligible blocks that are a >=5% slowdown, by HR in the previous block:")
    print(tab.round(1).to_string())
    print("\nmedian %HRmax just before a slowdown:",
          E[E.slowdown].groupby("hot")["pct_hrmax_prev"].median().round(1).to_dict())

    # logistic regression with run-clustered bootstrap
    from sklearn.linear_model import LogisticRegression
    E2 = E.dropna(subset=["pct_hrmax_prev", "hr_slope_prev"]).copy()
    E2["hiz"] = (E2["heat_index_f"] - 75) / 10
    E2["hrz"] = (E2["pct_hrmax_prev"] - 85) / 5
    E2["hr_x_hi"] = E2["hrz"] * E2["hiz"]
    X_cols = ["hrz", "hr_slope_prev", "elapsed_min", "hiz", "hr_x_hi"]

    def fit(d):
        m = LogisticRegression(C=1e6, max_iter=2000).fit(d[X_cols], d["slowdown"].astype(int))
        return dict(zip(X_cols, m.coef_[0]))

    base = fit(E2)
    rng = np.random.default_rng(6630)
    runs = E2["fit_file"].unique()
    boots = []
    for _ in range(500):
        pick = rng.choice(runs, len(runs), replace=True)
        d = pd.concat([E2[E2.fit_file == f] for f in pick])
        if d["slowdown"].nunique() == 2:
            boots.append(fit(d))
    bt = pd.DataFrame(boots)
    print("\nlogistic regression, odds ratios (95% CI, bootstrap by run):")
    for c, lab in zip(X_cols, ["per +5% HRmax", "per +1 bpm/min HR slope", "per minute elapsed",
                                "per +10F heat index", "HR x heat interaction"]):
        lo, hi_ = np.percentile(bt[c], [2.5, 97.5])
        print(f"  {lab:26s} OR {np.exp(base[c]):.2f}  [{np.exp(lo):.2f}, {np.exp(hi_):.2f}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for h, col in [("cool", "#2B6CB0"), ("hot", "#DD550C")]:
        t = E[E.hot == h].groupby("hr_bin", observed=False)["slowdown"].agg(["mean", "size"])
        x = np.arange(len(t))
        ax.plot(x, 100 * t["mean"], marker="o", lw=3, color=col,
                label=f"{'Heat index ≥ 80°F' if h == 'hot' else 'Heat index < 80°F'}")
        for xi, (m, n) in enumerate(zip(t["mean"], t["size"])):
            if n:
                ax.annotate(f"n={n}", (xi, 100 * m), textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=11, color=col)
    ax.set_xticks(np.arange(6), ["<75", "75–80", "80–85", "85–90", "90–95", "95+"], fontsize=13)
    ax.set_xlabel("Heart rate in the previous 30 s (% of max)", fontsize=14)
    ax.set_ylabel("Chance the next 30 s is ≥5% slower (%)", fontsize=14)
    ax.tick_params(labelsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=13, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "self_correction_vs_hr.png", dpi=200)


if __name__ == "__main__":
    main()
