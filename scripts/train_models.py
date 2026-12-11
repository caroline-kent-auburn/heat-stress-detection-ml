"""Train, ablate, evaluate and explain the heat-stress classifier -- on REAL data only.

Rebuild order (each step reads the previous step's output):
    python scripts/fetch_weather.py          # ASOS weather for the strap sessions
    python scripts/fetch_watch_weather.py    # nearest-station weather for the watch runs
    python scripts/build_dataset.py          # real sessions: strap + watch, features, labels
    python scripts/train_models.py           # this file: metrics, figures, summary

Inputs   data/processed/timeseries.csv, sessions.csv, sensor_comparison.csv   (real sessions only)
Outputs  reports/results/metrics.csv              tidy: target, eval, feature_set, metric, value
         reports/results/paired_comparisons.csv   paired differences with session-bootstrap CIs
         reports/results/shap_importance.csv      mean |SHAP| per feature (best model)
         reports/results/training_summary.md      plain-language summary for slides
         reports/figures/*.png                    listed at the bottom of the summary

No simulated session is read, trained on, scored or plotted by the default run. The earlier
synthetic stopgap is retired from everything presented; `--with-synthetic` (needs
synthesize_sessions.py to have been run) only writes two extra evals to
reports/results/metrics_synthetic_variants.csv and touches nothing else.

Design notes
------------
* The label is a deterministic rule of heat_index_f and 3-min rolling hr_mean, so
  - Target A (label at minute t) only recovers a known rule -> sanity check;
  - Target B (label at t + HORIZON minutes, features use data up to t) is the headline.
* risk_label / phys_tier / env_tier, ids, time and provenance flags are never features.
* Splits are always by session:
    cv_real_only    shuffled GroupKFold(5), repeated N_REPEATS times and averaged for the
                    headline target (one split can put most High minutes into one test fold)
    loso_real_only  leave-one-session-out, a deterministic cross-check
  Each is also scored per data_origin ("<eval>__REAL" strap sessions, "<eval>__REAL_WATCH").
* Feature sets are limited to what the real data supports. Sweat, clothing, gear and airflow
  exist for the 4 strap sessions only, so no set uses them.
* Uncertainty: sessions, not minutes, are the independent unit, so intervals come from a
  bootstrap that resamples whole sessions (paired when two models are compared).
* Hyperparameters are fixed everywhere; nothing is tuned.
* The summary text is generated from the results: every number, session name, class count and
  comparative word is computed at run time.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import lightgbm as lgb
import shap
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import (ACCL_HI_F, ACCL_MIN_MINUTES, ACCL_WINDOW_DAYS, HR_MAX,  # noqa: E402
                           PATCH_HR_GAP_BPM, PATCH_MIN_SPEED_KMH)

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 6630
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"

HORIZON = 5            # headline early-warning horizon (minutes)
ALT_HORIZON = 10       # sensitivity check only
N_BOOT = 2000          # session-bootstrap replicates
N_REPEATS = 5          # shuffled GroupKFold repeats for the headline target (1 for the others)
CLASSES = [0, 1, 2, 3]
CLASS_NAMES = ["Low", "Moderate", "High", "Critical"]

LGB_PARAMS = dict(
    n_estimators=250, learning_rate=0.05, max_depth=4, num_leaves=15,
    min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    class_weight="balanced", random_state=SEED, n_jobs=1, deterministic=True,
    force_row_wise=True, verbose=-1,
)

# Self-reported symptoms, used only to annotate the timeline figure (not labels, not features).
# ("distance_mi", x, text) is placed at the minute the strap GPS distance first reaches x miles;
# ("end", None, text) at the last minute of the session.
SYMPTOM_NOTES = {
    "2026-11-19": [
        ("distance_mi", 1.0, "near-vomiting"),
        ("distance_mi", 1.3, "near-vomiting again;\nlight-headed from here on"),
        ("distance_mi", 2.2, "stopped to stretch\na chest cramp"),
        ("end", None, "vomited"),
    ],
}

# ----------------------------------------------------------------------------- features
WITH_SYNTHETIC = "--with-synthetic" in sys.argv

HR_FEATS = ["hr_mean", "hr_max", "hr_min", "hr_pct_max", "hr_roll5_mean", "hr_roll5_std", "hr_slope5"]
HR_ONLY = HR_FEATS + ["speed_kmh_mean", "elapsed_min"]
WEATHER = ["temp_f", "rh", "heat_index_f", "wind_kt"]
ACCL = "heat_accl_min_14d"
ENV = WEATHER + ["elapsed_min", "cum_heat_exposure", ACCL]
# Hand-built interaction terms that need no sweat data (sweat_x_temp is not usable: no sweat).
INTERACTIONS = ["hr_x_hi", "hr_slope_x_env_tier", "elapsed_x_hi"]
HR_TEMPORAL = [f"hr_mean_lag{k}" for k in (1, 3, 5)] + ["hr_roll10_mean", "hr_roll10_slope"]
# Columns that exist for the strap sessions only: listed so the summary can say why they are unused.
STRAP_ONLY = ["sweat_rate_oz_hr", "fluid_loss_cum_oz", "electrolyte_rate_mg_hr", "sodium_rate_mg_hr",
              "clothing_heat_ord", "airflow"]
FORBIDDEN = {
    "risk_label", "risk_label_name", "phys_tier", "env_tier", "time", "session_id",
    "is_synthetic", "data_origin", "hr_is_synthetic", "hr_source", "outdoor_temp_f", "outdoor_rh",
    "dewpt_f", "env_source", "has_hr", "has_sweat", "hr_n_samples", "nix_minute",
}
S_HR, S_ENV, S_HRHI = "HR-only", "Environment-only", "HR x heat index only"
S_NOINT, S_WATCH, S_WATCHT = "Watch-only, no interactions", "Watch-only", "Watch-only + temporal"
S_WATCH_NOACCL = "Watch-only, no acclimatization"
SET_ORDER = [S_HR, S_ENV, S_HRHI, S_NOINT, S_WATCH, S_WATCHT, S_WATCH_NOACCL]
SET_NOTE = {
    S_HR: "heart rate, speed and elapsed time; no weather (the physiology-only analogue)",
    S_ENV: "weather, elapsed time, cumulative heat exposure and acclimatization; no heart rate",
    S_HRHI: "the single column `hr_x_hi` (5-min mean HR x heat index)",
    S_NOINT: "HR-only + Environment-only, no hand-built interaction terms",
    S_WATCH: "the previous set + " + ", ".join(f"`{c}`" for c in INTERACTIONS),
    S_WATCHT: "Watch-only + HR lags (1, 3, 5 min) and the 10-min rolling mean and slope",
    S_WATCH_NOACCL: f"Watch-only without `{ACCL}`",
}
B_MAJ, B_PERSIST = "Baseline: majority class", "Baseline: persist current label"
BASELINES = [B_MAJ, B_PERSIST]
ROW_ORDER = BASELINES + SET_ORDER
CV, LOSO = "cv_real_only", "loso_real_only"
ORIGIN_LABEL = {"REAL": "strap sessions (Polar chest strap + Nix sweat patch)",
                "REAL_WATCH": "watch-only runs (COROS wrist HR)",
                "REAL_WITH_SYNTHETIC_HR": "real session with imputed HR"}
METRICS3 = [("macro_f1", "Macro F1"), ("hc_recall", "High+Critical recall"), ("hc_onset_recall", "Onset recall")]


def _slope(a: np.ndarray) -> float:
    ok = ~np.isnan(a)
    if ok.sum() < 3:
        return np.nan
    x = np.arange(len(a))[ok]
    return float(np.polyfit(x, a[ok], 1)[0])


def load_data(with_synthetic: bool = False) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Real sessions only by default. `with_synthetic` reads the combined files instead (only
    used by the optional synthetic variants; never by anything presented)."""
    if with_synthetic:
        ts = pd.read_csv(DATA / "combined_timeseries.csv")
        sess = pd.read_csv(DATA / "combined_sessions.csv")
    else:
        ts = pd.read_csv(DATA / "timeseries.csv")
        sess = pd.read_csv(DATA / "sessions.csv")
        for d in (ts, sess):
            d["is_synthetic"] = 0
            d["data_origin"] = np.select(
                [d["session_id"].astype(str).str.startswith("W-"), d["hr_is_synthetic"] == 1],
                ["REAL_WATCH", "REAL_WITH_SYNTHETIC_HR"], "REAL")
        assert not ts["session_id"].astype(str).str.startswith("SYN").any()
    ts = ts.sort_values(["session_id", "elapsed_min"]).reset_index(drop=True)

    # Positional shifts are only valid on a gap-free 1-minute grid: check it.
    step = ts.groupby("session_id")["elapsed_min"].diff().dropna()
    assert (step == 1).all(), "sessions are not on a contiguous 1-minute grid"

    # Past-only temporal features (computed before any row is dropped).
    g = ts.groupby("session_id")
    for k in (1, 3, 5):
        ts[f"hr_mean_lag{k}"] = g["hr_mean"].shift(k)
    ts["hr_roll10_mean"] = g["hr_mean"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    ts["hr_roll10_slope"] = g["hr_mean"].transform(
        lambda s: s.rolling(10, min_periods=5).apply(_slope, raw=True))

    # Targets. y_A = label now; y_B = label HORIZON minutes later in the same session.
    ts["y_A"] = ts["risk_label"]
    for h in (HORIZON, ALT_HORIZON):
        ts[f"y_B{h}"] = g["risk_label"].shift(-h)
    ts["is_real"] = (ts["is_synthetic"] == 0)

    dedup = lambda xs: list(dict.fromkeys(xs))
    noint = dedup(HR_ONLY + ENV)
    watch = noint + INTERACTIONS
    sets = {
        S_HR: list(HR_ONLY),
        S_ENV: list(ENV),
        S_HRHI: ["hr_x_hi"],
        S_NOINT: noint,
        S_WATCH: watch,
        S_WATCHT: watch + HR_TEMPORAL,
        S_WATCH_NOACCL: [c for c in watch if c != ACCL],
    }
    for name, cols in sets.items():
        bad = (FORBIDDEN | set(STRAP_ONLY)) & set(cols)
        assert not bad, f"{name} contains forbidden or strap-only columns {bad}"
        missing = [c for c in cols if c not in ts.columns]
        assert not missing, f"{name} missing columns {missing}"
        if not with_synthetic:  # every feature must exist for every kind of real session
            cover = ts.groupby("data_origin")[cols].agg(lambda x: x.notna().any())
            assert cover.all().all(), f"{name}: a feature is entirely missing for one data origin"
    return ts, sets, sess


def feature_group(f: str) -> str:
    if f in HR_TEMPORAL:
        return "HR history (lags / 10-min)"
    if f in INTERACTIONS:
        return "Interaction (hand-built)"
    if f == ACCL:
        return "Heat acclimatization"
    if f in WEATHER or f == "cum_heat_exposure":
        return "Environment"
    return "HR / speed / time"


# ----------------------------------------------------------------------------- metrics
def evaluate(y, p, cur=None) -> tuple[dict[str, float], np.ndarray]:
    """Scalar metrics + 4x4 confusion matrix. Macro F1 averages over the classes that have
    support in y, so an absent class (e.g. Critical in the real data) is not scored as 0."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(int)
    present = [c for c in CLASSES if (y == c).any()]
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    m: dict[str, float] = {
        "n": len(y),
        "macro_f1": f1_score(y, p, labels=present, average="macro", zero_division=0),
        "accuracy": float((y == p).mean()),
    }
    hc_t, hc_p = y >= 2, p >= 2
    m["hc_support"] = int(hc_t.sum())
    m["hc_recall"] = float((hc_t & hc_p).sum() / hc_t.sum()) if hc_t.any() else np.nan
    m["hc_precision"] = float((hc_t & hc_p).sum() / hc_p.sum()) if hc_p.any() else np.nan
    m["hc_false_alarm_rate"] = float((~hc_t & hc_p).sum() / (~hc_t).sum()) if (~hc_t).any() else np.nan
    if cur is not None:  # early warning proper: not High/Critical now, High/Critical at t+h
        onset = (np.asarray(cur) < 2) & hc_t
        m["hc_onset_support"] = int(onset.sum())
        m["hc_onset_recall"] = float((onset & hc_p).sum() / onset.sum()) if onset.any() else np.nan
        changed = np.asarray(cur).astype(int) != y
        m["label_change_support"] = int(changed.sum())
        m["label_change_accuracy"] = float((y == p)[changed].mean()) if changed.any() else np.nan
    for i, name in enumerate(CLASS_NAMES):
        m[f"precision_{name}"] = prec[i] if sup[i] or (p == i).any() else np.nan
        m[f"recall_{name}"] = rec[i] if sup[i] else np.nan
        m[f"f1_{name}"] = f1[i] if sup[i] else np.nan
        m[f"support_{name}"] = int(sup[i])
    cm = confusion_matrix(y, p, labels=CLASSES)
    for i, a in enumerate(CLASS_NAMES):
        for j, b in enumerate(CLASS_NAMES):
            m[f"cm_true{a}_pred{b}"] = int(cm[i, j])
    return m, cm


def _boot_stats(y, p, cur, codes, idx):
    """Bootstrap replicates of (macro F1, High+Critical recall, onset recall): per-session
    confusion matrices are summed over the resampled sessions in `idx` (reps x sessions)."""
    n_sess = idx.shape[1]
    cm = np.zeros((n_sess, 4, 4))
    np.add.at(cm, (codes, y, p), 1)
    CM = cm[idx].sum(axis=1)                                   # reps x 4 x 4
    tp = np.einsum("rii->ri", CM)
    row, col = CM.sum(axis=2), CM.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(row > 0, 2 * tp / (row + col), np.nan)
        macro = np.nanmean(f1, axis=1)
        hc = CM[:, 2:, 2:].sum(axis=(1, 2)) / CM[:, 2:, :].sum(axis=(1, 2))
        if cur is None:
            onset = np.full(len(idx), np.nan)
        else:
            on = (cur < 2) & (y >= 2)
            n_on = np.bincount(codes, on, n_sess)[idx].sum(axis=1)
            hit = np.bincount(codes, on & (p >= 2), n_sess)[idx].sum(axis=1)
            onset = hit / n_on
    return {"macro_f1": macro, "hc_recall": hc, "hc_onset_recall": onset}


def session_bootstrap(y, p, cur, sess, ref=None) -> dict[str, tuple[float, float]]:
    """95% intervals from resampling whole sessions. `p` may hold several CV repeats
    (repeats x rows); replicates are then averaged over repeats, matching the reported mean.
    With `ref` (another prediction for the same rows) also returns the paired interval of
    (p - ref) under key 'd_<metric>'."""
    y = np.asarray(y).astype(int)
    cur = None if cur is None else np.asarray(cur).astype(int)
    codes, uniq = pd.factorize(np.asarray(sess))
    idx = np.random.default_rng(SEED).integers(0, len(uniq), (N_BOOT, len(uniq)))

    def stats(P):
        reps = [_boot_stats(y, r, cur, codes, idx) for r in np.atleast_2d(np.asarray(P).astype(int))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {k: np.nanmean([r[k] for r in reps], axis=0) for k in reps[0]}

    a = stats(p)
    q = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5])) if np.isfinite(v).any() else (np.nan, np.nan)
    out = {k: q(v) for k, v in a.items()}
    if ref is not None:
        b = stats(ref)
        out.update({f"d_{k}": q(a[k] - b[k]) for k in a})
    return out


def mean_eval(y, P, cur=None):
    """evaluate() averaged over CV repeats. Returns (mean metrics, SD across repeats, mean confusion matrix)."""
    res = [evaluate(y, r, cur) for r in np.atleast_2d(P)]
    keys = res[0][0].keys()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = {k: float(np.nanmean([m[k] for m, _ in res])) for k in keys}
        sd = {k: float(np.nanstd([m[k] for m, _ in res])) for k in ("macro_f1", "hc_recall", "hc_onset_recall")
              if k in keys}
    return mean, sd, np.mean([c for _, c in res], axis=0)


def fit(X, y):
    return lgb.LGBMClassifier(**LGB_PARAMS).fit(X, np.asarray(y).astype(int))


def p_at_least(model, X, level: int) -> np.ndarray:
    """P(label >= level), robust to classes that were absent from the training rows."""
    proba = model.predict_proba(X)
    return proba[:, [i for i, c in enumerate(model.classes_) if c >= level]].sum(axis=1)


# ----------------------------------------------------------------------------- experiments
class Scheme:
    """Predictions of every feature set for one (target, training variant)."""

    def __init__(self, name, d, ycol, is_future):
        self.name, self.d = name, d.reset_index(drop=True)
        self.y = self.d[ycol].astype(int).to_numpy()
        self.cur = self.d["risk_label"].astype(int).to_numpy() if is_future else None
        self.sess = self.d["session_id"].to_numpy()
        self.origin = self.d["data_origin"].to_numpy()
        self.pred: dict[str, np.ndarray] = {}   # feature set -> (repeats x rows)
        self.n_repeats = 1

    def subsets(self) -> dict[str, np.ndarray]:
        out = {self.name: np.ones(len(self.d), bool)}
        origins = pd.unique(self.origin)
        if "SYNTHETIC" in origins and len(origins) > 1:
            out[f"{self.name}__real_rows"] = self.origin != "SYNTHETIC"
        if len(origins) > 1:
            for o in origins:
                out[f"{self.name}__{o}"] = self.origin == o
        return out

    def add_cv(self, sets, splitters):
        """Out-of-fold predictions for every feature set, one row per splitter (CV repeat)."""
        self.n_repeats = len(splitters)
        all_folds = [list(sp.split(self.d, self.y, self.sess)) for sp in splitters]
        maj = np.empty((len(splitters), len(self.d)), int)
        for r, folds in enumerate(all_folds):
            for tr, te in folds:
                maj[r, te] = np.bincount(self.y[tr]).argmax()
        self.pred[B_MAJ] = maj
        if self.cur is not None:
            self.pred[B_PERSIST] = self.cur[None, :]
        for fs, cols in sets.items():
            X = self.d[cols]
            oof = np.empty((len(splitters), len(self.d)), int)
            for r, folds in enumerate(all_folds):
                for tr, te in folds:
                    oof[r, te] = fit(X.iloc[tr], self.y[tr]).predict(X.iloc[te])
            self.pred[fs] = oof


def kfolds(n_repeats):
    return [GroupKFold(n_splits=5, shuffle=True, random_state=SEED + r) for r in range(n_repeats)]


def run_target(df, sets, ycol, target, is_future, headline):
    """Real-only evaluation of every feature set for one target."""
    d = df[df["risk_label"].notna() & df[ycol].notna() & df["is_real"]]
    schemes = []
    s = Scheme(CV, d, ycol, is_future)
    s.add_cv(sets, kfolds(N_REPEATS if headline else 1))
    schemes.append(s)
    if headline:
        s = Scheme(LOSO, d, ycol, is_future)
        s.add_cv(sets, [LeaveOneGroupOut()])
        schemes.append(s)
    rows, cms = score(schemes, target, is_future)
    return rows, cms, {s.name: s for s in schemes}


def score(schemes, target, is_future):
    rows, cms = [], {}
    for s in schemes:
        for ev, mask in s.subsets().items():
            cur = None if s.cur is None else s.cur[mask]
            for fs, p in s.pred.items():
                m, sd, cm = mean_eval(s.y[mask], p[:, mask], cur)
                m["n_sessions"] = len(np.unique(s.sess[mask]))
                m["n_cv_repeats"] = s.n_repeats
                if s.n_repeats > 1:
                    m.update({f"{k}_repeat_sd": v for k, v in sd.items()})
                if is_future:
                    ref = s.pred[B_PERSIST][:, mask] if fs != B_PERSIST else None
                    ci = session_bootstrap(s.y[mask], p[:, mask], cur, s.sess[mask], ref)
                    for k, (lo, hi) in ci.items():
                        k = k.replace("d_", "") + "_minus_persist" if k.startswith("d_") else k
                        m[f"{k}_ci_lo"], m[f"{k}_ci_hi"] = lo, hi
                cms[(ev, fs)] = np.rint(cm).astype(int)
                rows.extend(dict(target=target, eval=ev, feature_set=fs, metric=k, value=v)
                            for k, v in m.items())
    return rows, cms


def synthetic_variants(sets):
    """OPTIONAL (--with-synthetic), never presented: the same feature sets with simulated
    sessions added to training (cv_all) or used as the only training data (sim2real)."""
    df, _, _ = load_data(with_synthetic=True)
    ycol, tgt = f"y_B{HORIZON}", f"B_ahead{HORIZON}"
    d = df[df["risk_label"].notna() & df[ycol].notna()]
    real, syn = d[d["is_real"]], d[~d["is_real"]]
    a = Scheme("cv_all", d, ycol, True)
    a.add_cv(sets, kfolds(N_REPEATS))
    b = Scheme("sim2real", real, ycol, True)
    ys = syn[ycol].astype(int).to_numpy()
    b.pred[B_MAJ] = np.full((1, len(real)), np.bincount(ys).argmax())
    b.pred[B_PERSIST] = b.cur[None, :]
    for fs, cols in sets.items():
        b.pred[fs] = fit(syn[cols], ys).predict(b.d[cols])[None, :]
    rows, _ = score([a, b], tgt, True)
    pd.DataFrame(rows).to_csv(RES / "metrics_synthetic_variants.csv", index=False, float_format="%.4f")
    print("wrote metrics_synthetic_variants.csv (not used by the summary or any figure)")


# ----------------------------------------------------------------------------- figures
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
GROUP_COLORS = {
    "HR / speed / time": "#2a78d6", "Environment": "#eb6834", "Interaction (hand-built)": "#1baf7a",
    "Heat acclimatization": "#eda100", "HR history (lags / 10-min)": "#6250d6",
}


def style():
    plt.rcParams.update({
        "font.size": 15, "axes.titlesize": 18, "axes.labelsize": 15, "xtick.labelsize": 14,
        "ytick.labelsize": 14, "legend.fontsize": 14, "figure.dpi": 100, "savefig.dpi": 200,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ablation(R, tgt, path, n_sess, n_min, n_rep):
    """One panel per measure (shared 0-1 axis); one bar per feature set; persistence dashed."""
    labels = SET_ORDER
    fig, axes = plt.subplots(1, len(METRICS3), figsize=(19, 8.2), sharey=True)
    y = np.arange(len(labels))[::-1]
    for ax, (metric, title) in zip(axes, METRICS3):
        v = np.array([R.get(tgt, CV, f, metric) for f in labels])
        lo = np.array([R.get(tgt, CV, f, f"{metric}_ci_lo") for f in labels])
        hi = np.array([R.get(tgt, CV, f, f"{metric}_ci_hi") for f in labels])
        ax.barh(y, v, 0.62, color=C1)
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1.6, capsize=4)
        for a, b, c in zip(v, hi, y):
            ax.text(min(max(a, b) + 0.02, 1.02), c, f"{a:.2f}", va="center", fontsize=15, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
        base = R.get(tgt, CV, B_PERSIST, metric)
        ax.axvline(base, color=C2, ls="--", lw=2.5, zorder=0)
        ax.set_title(f"{title}\n(persistence {base:.2f})", loc="left", fontweight="bold")
        ax.set_yticks(y, labels)
        ax.set_xlim(0, 1.15)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelcolor=INK, length=0, labelsize=16)
    fig.legend([Patch(color=C1), plt.Line2D([0], [0], color=INK, lw=1.6),
                plt.Line2D([0], [0], color=C2, ls="--", lw=2.5)],
               [f"Model, 5-fold CV by session (mean of {n_rep} shuffled splits)",
                "95% interval (bootstrap over sessions)", "Baseline: persist the current label"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=15)
    fig.suptitle(f"Ablation on real data: risk level {HORIZON} minutes ahead "
                 f"({n_sess} sessions, {n_min} minutes)", x=0.01, ha="left", fontsize=22, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    _save(fig, path)


def fig_shap(imp, model_name, path):
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12.5, 8.5))
    bars = ax.barh(top["feature"], top["mean_abs_shap"],
                   color=[GROUP_COLORS[g] for g in top["group"]], height=0.72)
    for b, v in zip(bars, top["mean_abs_shap"]):
        ax.text(v + top["mean_abs_shap"].max() * 0.01, b.get_y() + b.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=12, color=MUTED)
    groups = [g for g in GROUP_COLORS if g in set(top["group"])]
    ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in groups],
              loc="lower right", frameon=False, title="Feature group")
    ax.set_xlabel("mean |SHAP| (averaged over classes, log-odds units)")
    ax.set_title(f"What drives the {HORIZON}-min-ahead prediction? Top 15 features\n"
                 f"({model_name} model, real sessions only)", loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelcolor=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_confusion(cm, title, sub, path):
    """Single confusion matrix. Classes with no actual and no predicted minutes are dropped."""
    keep = [i for i in range(4) if cm[i].sum() or cm[:, i].sum()]
    cm = cm[np.ix_(keep, keep)]
    names = [CLASS_NAMES[i] for i in keep]
    rs = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, rs, out=np.zeros(cm.shape), where=rs > 0)
    fig, ax = plt.subplots(figsize=(9.5, 8.6))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(keep)):
        for j in range(len(keep)):
            ax.text(j, i, f"{cm[i, j]}\n{frac[i, j]:.0%}", ha="center", va="center", fontsize=20,
                    color="white" if frac[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(keep)), names, fontsize=17)
    ax.set_yticks(range(len(keep)), [f"{n}\n(n={int(rs[i, 0])})" for i, n in enumerate(names)], fontsize=17)
    ax.set_xlabel("Predicted", fontsize=18)
    ax.set_ylabel("Actual", fontsize=18)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelcolor=INK)
    ax.set_title(sub, loc="left", fontsize=15, color=MUTED)
    fig.suptitle(title, x=0.02, ha="left", fontsize=20, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def sensor_table(comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in comp.groupby("session_id"):
        both = g.dropna(subset=["strap_hr_mean", "watch_hr_mean"])
        d = both["watch_hr_mean"] - both["strap_hr_mean"]
        rows.append({"session_id": sid, "minutes_both": len(both), "bias": d.mean(),
                     "mae": d.abs().mean(), "corr": both["strap_hr_mean"].corr(both["watch_hr_mean"]),
                     "max_gap": d.abs().max(), "patched": int(g["patched"].sum()),
                     "patched_minutes": g.loc[g["patched"] == 1, "elapsed_min"].astype(int).tolist()})
    return pd.DataFrame(rows)


def fig_sensors(comp, st, activity, path):
    sids = list(st["session_id"])
    fig, axes = plt.subplots(1, len(sids), figsize=(9 * len(sids), 6.4), sharey=True)
    for ax, sid in zip(np.atleast_1d(axes), sids):
        g = comp[comp["session_id"] == sid]
        r = st.set_index("session_id").loc[sid]
        ax.plot(g["elapsed_min"], g["strap_hr_mean"], color=C1, lw=2.5, marker="o", ms=5, label="Chest strap (Polar)")
        ax.plot(g["elapsed_min"], g["watch_hr_mean"], color=C2, lw=2.5, marker="s", ms=5, label="Wrist optical (COROS)")
        pm = g[g["patched"] == 1]
        if len(pm):
            ax.scatter(pm["elapsed_min"], pm["strap_hr_mean"], s=170, facecolors="none", edgecolors=INK,
                       linewidths=2, zorder=5, label="Strap minute replaced by watch value")
        ax.set_title(f"{sid}  {activity.get(sid, '').replace('_', ' ')}\n"
                     f"watch - strap: bias {r['bias']:+.0f} bpm, MAE {r['mae']:.0f}, r = {r['corr']:.2f} "
                     f"({int(r['minutes_both'])} min)", loc="left", fontweight="bold", fontsize=15)
        ax.set_xlabel("Minute of session")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
    np.atleast_1d(axes)[0].set_ylabel("Heart rate, per-minute mean (bpm)")
    h, l = max((a.get_legend_handles_labels() for a in np.atleast_1d(axes)), key=lambda t: len(t[0]))
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Sensor reliability: chest strap vs wrist HR on the sessions recorded with both",
                 x=0.01, ha="left", fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    _save(fig, path)


def symptom_marks(sid, g):
    """Resolve SYMPTOM_NOTES to minutes using the strap GPS distance."""
    out = []
    for kind, val, text in SYMPTOM_NOTES.get(sid, []):
        if kind == "distance_mi":
            hit = g.loc[g["strap_distance_m"] >= val * 1609.344, "elapsed_min"]
            if len(hit):
                out.append((float(hit.iloc[0]), f"{val:g} mi: {text}"))
        elif kind == "end":
            out.append((float(g["elapsed_min"].max()), f"end: {text}"))
    return out


def fig_timeline(sid, comp, df, sets, tl_models, ycol, path):
    """HR, symptoms and leave-this-session-out predictions for one session."""
    g = comp[comp["session_id"] == sid].sort_values("elapsed_min")
    s = df[df["session_id"] == sid].sort_values("elapsed_min")
    marks = symptom_marks(sid, g)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 10.5), sharex=True, height_ratios=[1.5, 1])
    a1.plot(g["elapsed_min"], g["strap_hr_mean"], color=C1, lw=1.5, ls=":", label="Chest strap, raw")
    a1.plot(s["elapsed_min"], s["hr_mean"], color=C1, lw=3, label="HR used by the model (strap, dropouts patched)")
    a1.plot(g["elapsed_min"], g["watch_hr_mean"], color=C2, lw=2, label="Wrist optical (COROS)")
    pm = s[s["hr_source"] == "coros_patch"]
    a1.scatter(pm["elapsed_min"], pm["hr_mean"], s=150, facecolors="none", edgecolors=INK, linewidths=2,
               zorder=5, label="Patched minute")
    for pct, name in ((75, "75% HRmax"), (90, "90% HRmax")):
        a1.axhline(HR_MAX * pct / 100, color=MUTED, lw=1, ls="--")
        a1.text(1.005, HR_MAX * pct / 100, name, va="center", fontsize=12, color=MUTED,
                transform=a1.get_yaxis_transform(), clip_on=False)
    lo = np.nanmin([g["strap_hr_mean"].min(), s["hr_mean"].min()])
    a1.set_ylim(lo - 5, HR_MAX + 45)
    xmax = s["elapsed_min"].max()
    for k, (m, text) in enumerate(marks):
        for ax in (a1, a2):
            ax.axvline(m, color="#e34948", lw=1.5, zorder=0)
        late = m > 0.85 * xmax
        a1.text(m - 0.25 if late else m + 0.25, HR_MAX + 42 - (k % 2) * 16, text, fontsize=12, va="top",
                ha="right" if late else "left", color=INK)
    a1.set_ylabel("Heart rate (bpm)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=12, ncol=4)
    a1.grid(axis="y", color=GRID, lw=1)

    for (name, model, cols), col in zip(tl_models, (C3, C1)):
        X = s[cols]
        a2.plot(s["elapsed_min"], p_at_least(model, X, 2), color=col, lw=3,
                label=f"P(High or Critical in {HORIZON} min), {name}")
        a2.plot(s["elapsed_min"], p_at_least(model, X, 1), color=col, lw=2, ls="--",
                label=f"P(Moderate or worse in {HORIZON} min), {name}")
    fut = s[ycol]
    a2.fill_between(s["elapsed_min"], 0, (fut >= 1).astype(float), step="mid", color=GRID, zorder=0,
                    label=f"Rule label {HORIZON} min later is Moderate or worse")
    a2.set_ylim(-0.03, 1.05)
    a2.set_ylabel("Predicted probability")
    a2.set_xlabel("Minute of session (prediction issued at this minute)")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=12, ncol=1)
    a2.grid(axis="y", color=GRID, lw=1)
    hi = s["heat_index_f"]
    hi_txt = f"about {hi.mean():.0f} F" if round(hi.min()) == round(hi.max()) else f"{hi.min():.0f}-{hi.max():.0f} F"
    fig.suptitle(f"{sid}: heart rate, self-reported symptoms and the model early warning\n"
                 f"(heat index {hi_txt}; models never trained on this session; symptoms are not labels)",
                 x=0.01, ha="left", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)
    return marks


# ----------------------------------------------------------------------------- summary helpers
class Results:
    def __init__(self, metrics: pd.DataFrame):
        self.m = {(t, e, f, k): v for t, e, f, k, v in metrics.itertuples(index=False)}
        self.evals = {(t, e) for t, e, _, _ in self.m}

    def get(self, tgt, ev, fs, metric):
        return self.m.get((tgt, ev, fs, metric), np.nan)

    def has(self, tgt, ev, fs=None):
        return (tgt, ev) in self.evals if fs is None else (tgt, ev, fs, "n") in self.m


def f2(v, nd=2):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def ci(R, t, e, f, metric, nd=2):
    v, lo, hi = R.get(t, e, f, metric), R.get(t, e, f, f"{metric}_ci_lo"), R.get(t, e, f, f"{metric}_ci_hi")
    return f2(v, nd) if not np.isfinite(lo) else f"{f2(v, nd)} [{f2(lo, nd)}, {f2(hi, nd)}]"


def verdict(lo, hi) -> str:
    """Words for a paired difference interval (a - b)."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "cannot be compared with"
    return "better than" if lo > 0 else "worse than" if hi < 0 else "not distinguishable from"


def support_line(R, t, e, f=B_MAJ):
    sup = "/".join(str(int(R.get(t, e, f, f"support_{c}"))) for c in CLASS_NAMES)
    return (f"n = {int(R.get(t, e, f, 'n'))} minutes from {int(R.get(t, e, f, 'n_sessions'))} sessions; "
            f"support Low/Moderate/High/Critical = {sup}")


def table(R, t, e, rows=None, future=True, extra=()):
    rows = [r for r in (rows or ROW_ORDER) if R.has(t, e, r)]
    cols = [("Macro F1 [95% CI]", lambda f: ci(R, t, e, f, "macro_f1")),
            ("High+Critical recall [95% CI]", lambda f: ci(R, t, e, f, "hc_recall")),
            ("High+Critical precision", lambda f: f2(R.get(t, e, f, "hc_precision")))]
    if future:
        cols += [("Onset recall*", lambda f: f2(R.get(t, e, f, "hc_onset_recall"))),
                 ("Macro F1 minus persistence [95% CI]", lambda f: "" if f == B_PERSIST else
                  f"{R.get(t, e, f, 'macro_f1') - R.get(t, e, B_PERSIST, 'macro_f1'):+.2f} "
                  f"[{f2(R.get(t, e, f, 'macro_f1_minus_persist_ci_lo'))}, "
                  f"{f2(R.get(t, e, f, 'macro_f1_minus_persist_ci_hi'))}]")]
    cols += list(extra)
    out = ["| Feature set | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    out += [f"| {f} | " + " | ".join(fn(f) for _, fn in cols) + " |" for f in rows]
    note = f"_{support_line(R, t, e)}" + (
        f"; onset support = {int(R.get(t, e, B_MAJ, 'hc_onset_support'))} minutes._" if future else "._")
    return "\n".join(out) + "\n\n" + note


def cm_md(cm):
    out = ["| actual \\ predicted | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---:|" * 4]
    for i, n in enumerate(CLASS_NAMES):
        out.append(f"| **{n}** | " + " | ".join(str(int(v)) for v in cm[i]) + " |")
    return "\n".join(out)


def paired(S, a, b, mask=None):
    """Paired session-bootstrap of feature set a minus b on one Scheme: metric -> (diff, lo, hi)."""
    mask = np.ones(len(S.y), bool) if mask is None else mask
    cur = None if S.cur is None else S.cur[mask]
    pa, pb = S.pred[a][:, mask], S.pred[b][:, mask]
    c = session_bootstrap(S.y[mask], pa, cur, S.sess[mask], pb)
    ma, mb = mean_eval(S.y[mask], pa, cur)[0], mean_eval(S.y[mask], pb, cur)[0]
    return {k: (ma[k] - mb[k], *c[f"d_{k}"]) for k in ("macro_f1", "hc_recall", "hc_onset_recall")}


def cmp_sentence(S, a, b, label=None, mask=None):
    """'<a> vs <b>': one data-driven sentence on macro F1, recall and onset recall."""
    d = paired(S, a, b, mask)
    part = lambda k, name: (f"{name} {d[k][0]:+.2f} [{f2(d[k][1])}, {f2(d[k][2])}]"
                            if np.isfinite(d[k][0]) else f"{name} n/a")
    v = verdict(d["macro_f1"][1], d["macro_f1"][2])
    return (f"{label or S.name}: **{a}** is {v} **{b}** on macro F1 "
            f"({part('macro_f1', 'difference')}; {part('hc_recall', 'High+Critical recall')}; "
            f"{part('hc_onset_recall', 'onset recall')}).")


# ----------------------------------------------------------------------------- summary
def comparisons(best):
    return [("Does weather help? (heart rate + weather vs heart rate alone)", S_WATCH, S_HR),
            ("Does heart rate help? (heart rate + weather vs weather alone)", S_WATCH, S_ENV),
            ("Do the hand-built interaction terms help?", S_WATCH, S_NOINT),
            ("Does the acclimatization feature help?", S_WATCH, S_WATCH_NOACCL),
            ("Do HR-history (temporal) features help?", S_WATCHT, S_WATCH),
            ("Best model vs persistence baseline", best, B_PERSIST)]


def paired_table(SC, best) -> pd.DataFrame:
    rows = []
    for ev, S in SC.items():
        for q, a, b in comparisons(best):
            d = paired(S, a, b)
            for k, name in METRICS3:
                rows.append({"eval": ev, "question": q, "a": a, "b": b, "metric": k, "a_minus_b": d[k][0],
                             "ci_lo": d[k][1], "ci_hi": d[k][2], "verdict": f"a {verdict(d[k][1], d[k][2])} b"})
    return pd.DataFrame(rows)


def paired_md(pt, ev):
    out = ["| Question | Comparison (A minus B) | Macro F1 | High+Critical recall | Onset recall |", "|---|---|---:|---:|---:|"]
    for (q, a, b), g in pt[pt["eval"] == ev].groupby(["question", "a", "b"], sort=False):
        g = g.set_index("metric")
        cell = lambda k: (f"{g.loc[k, 'a_minus_b']:+.2f} [{f2(g.loc[k, 'ci_lo'])}, {f2(g.loc[k, 'ci_hi'])}]"
                          + (" **" + ("A better" if g.loc[k, 'ci_lo'] > 0 else "B better") + "**"
                             if g.loc[k, 'ci_lo'] > 0 or g.loc[k, 'ci_hi'] < 0 else ""))
        out.append(f"| {q} | {a} minus {b} | " + " | ".join(cell(k) for k, _ in METRICS3) + " |")
    return "\n".join(out)


def write_summary(R, cms, sets, SC, ctx):
    tB, tA, tB2 = f"B_ahead{HORIZON}", "A_current", f"B_ahead{ALT_HORIZON}"
    df, sess, imp, st, pt, best = ctx["df"], ctx["sess"], ctx["imp"], ctx["sensor"], ctx["paired"], ctx["best"]
    lab = df[df["risk_label"].notna()]
    origins = [o for o in ORIGIN_LABEL if (sess["data_origin"] == o).any()]
    n_sess = sess.groupby("data_origin")["session_id"].nunique()
    n_real = int(n_sess.sum())
    hi_all = df["heat_index_f"]
    hc_sessions = lab[lab["risk_label"] >= 2].groupby("session_id").size()
    n_crit = int((lab["risk_label"] == 3).sum())
    S_cv = SC[CV]
    g = lambda e, f, m, t=tB: R.get(t, e, f, m)
    sd3 = lambda e, f: " / ".join(f2(g(e, f, f"{m}_repeat_sd")) for m, _ in METRICS3)
    n_rep = int(g(CV, B_MAJ, "n_cv_repeats"))
    rank = lambda f: int(imp.index[imp["feature"] == f][0]) + 1 if (imp["feature"] == f).any() else None
    rk = lambda f: f"`{f}` rank {rank(f)}" if rank(f) else f"`{f}` not in this model"
    share = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    grp_share = imp.assign(share=share).groupby("group")["share"].sum()
    P = lambda q: pt[(pt["eval"] == CV) & (pt["question"].str.startswith(q))].set_index("metric")
    strap_cov = {c: int(df.loc[df[c].notna(), "session_id"].nunique()) for c in STRAP_ONLY if c in df}
    strap_cov.update({c: int(sess.loc[sess[c].notna(), "session_id"].nunique()) for c in STRAP_ONLY
                      if c not in df and c in sess})

    L = []
    A = L.append
    A("# Training summary: environment-aware heat-stress classifier (real data only)\n")
    A(f"_Generated by `scripts/train_models.py` (seed {SEED}). LightGBM, {LGB_PARAMS['n_estimators']} trees, "
      f"max depth {LGB_PARAMS['max_depth']}, learning rate {LGB_PARAMS['learning_rate']}, balanced class weights; "
      f"identical fixed hyperparameters for every model, no tuning. HRmax = {HR_MAX}._\n")

    A("## Read this first\n")
    A(f"- **Every number and figure here comes from the {n_real} real sessions** "
      f"({', '.join(f'{int(n_sess[o])} {ORIGIN_LABEL[o]}' for o in origins)}), all one person. No simulated data is "
      "used for training, scoring or plotting. (An earlier simulated-data stopgap was retired.)")
    A("- **Labels are a rule**, not a measured outcome: heat-index tier + heart-rate tier. Predicting the current "
      "label (Target A) is a sanity check only.")
    A(f"- **Headline task = Target B:** predict the rule's risk label **{HORIZON} minutes ahead** from data available now.")
    A(f"- **Conditions covered:** heat index {hi_all.min():.0f} to {hi_all.max():.0f} F. High minutes occur in "
      f"{len(hc_sessions)} sessions ({int(hc_sessions.sum())} minutes). "
      + ("**No minute is Critical**, so this is a three-class problem (Low / Moderate / High) and nothing here says "
         "how a model would behave in Critical conditions." if n_crit == 0 else f"{n_crit} minutes are Critical."))
    A(f"- **Sweat features could not be evaluated.** Sweat rate, clothing and airflow exist for only "
      f"{max(strap_cov.values()) if strap_cov else 0} of the {n_real} sessions (the strap sessions), so no feature set "
      "uses them. The feature sets below are what a wrist watch plus a weather feed could supply.")
    A(f"- **Method:** 5-fold cross-validation grouped by session, averaged over {n_rep} shuffled splits; brackets are 95% "
      "intervals from a bootstrap that resamples whole sessions; leave-one-session-out is the cross-check.\n")

    A("## Data used\n")
    A("| Origin | Sessions | Labeled minutes | Low | Moderate | High | Critical | Heat index range (F) | HR source |")
    A("|---|---:|---:|---:|---:|---:|---:|---|---|")
    for o in origins:
        d_o, l_o = df[df["data_origin"] == o], lab[lab["data_origin"] == o]
        cnt = [int((l_o["risk_label"] == c).sum()) for c in CLASSES]
        A(f"| {o}: {ORIGIN_LABEL[o]} | {int(n_sess[o])} | {len(l_o)} | " + " | ".join(map(str, cnt))
          + f" | {d_o['heat_index_f'].min():.0f} to {d_o['heat_index_f'].max():.0f} | "
          + ", ".join(sorted(d_o["hr_source"].unique())) + " |")
    A(f"\nTarget B needs a label {HORIZON} minutes later, so each session loses its last {HORIZON} minutes. "
      f"Scored rows: {support_line(R, tB, CV)}; onset support {int(g(CV, B_MAJ, 'hc_onset_support'))} minutes.\n")

    # ---- headline
    A(f"## Headline table: Target B ({HORIZON} minutes ahead), real sessions only\n")
    A(f"5-fold CV by session, mean of {n_rep} shuffled splits, with 95% session-bootstrap intervals.\n")
    A("| Feature set | Macro F1 | High+Critical recall | High+Critical precision | Onset recall* | Macro F1 minus persistence |")
    A("|---|---:|---:|---:|---:|---:|")
    for f in ROW_ORDER:
        dm = "" if f == B_PERSIST else (f"{g(CV, f, 'macro_f1') - g(CV, B_PERSIST, 'macro_f1'):+.2f} "
                                        f"[{f2(g(CV, f, 'macro_f1_minus_persist_ci_lo'))}, {f2(g(CV, f, 'macro_f1_minus_persist_ci_hi'))}]")
        A(f"| {f} | {ci(R, tB, CV, f, 'macro_f1')} | {ci(R, tB, CV, f, 'hc_recall')} | {f2(g(CV, f, 'hc_precision'))} | "
          f"{ci(R, tB, CV, f, 'hc_onset_recall')} | {dm} |")
    A(f"\n_{support_line(R, tB, CV)}; onset support = {int(g(CV, B_MAJ, 'hc_onset_support'))} minutes._\n")
    A(f"\\* *Onset recall* = of the minutes that are not High/Critical now but are {HORIZON} minutes later, the share the "
      "model flags as High/Critical. This is the real early-warning case; persistence scores 0 on it by construction. "
      "Macro F1 averages over the classes that occur.\n")
    A("**Feature sets**\n")
    for f in SET_ORDER:
        A(f"- **{f}** ({len(sets[f])} feature{'s' if len(sets[f]) != 1 else ''}): {SET_NOTE[f]}.")
    A("")
    A("**Cross-check: leave-one-session-out** (each session predicted by a model trained on all the others)\n")
    A("| Feature set | Macro F1 | High+Critical recall | Onset recall | 5-fold SD across splits (macro F1 / recall / onset) |")
    A("|---|---:|---:|---:|---:|")
    for f in ROW_ORDER:
        A(f"| {f} | {ci(R, tB, LOSO, f, 'macro_f1')} | {ci(R, tB, LOSO, f, 'hc_recall')} | "
          f"{ci(R, tB, LOSO, f, 'hc_onset_recall')} | {sd3(CV, f)} |")
    worst = max(SET_ORDER, key=lambda f: abs(g(LOSO, f, "macro_f1") - g(CV, f, "macro_f1")))
    dw = g(LOSO, worst, "macro_f1") - g(CV, worst, "macro_f1")
    A(f"\nThe largest gap between the two schemes on macro F1 is {dw:+.2f} ({worst}). "
      + ("The two schemes agree, so the ranking does not depend on how sessions were split.\n" if abs(dw) <= 0.03 else
         "Where the two schemes differ by more than a few hundredths, treat that feature set's numbers as unsettled.\n"))

    # ---- paired
    A("## Paired comparisons (quote these)\n")
    A("Difference A minus B on the same test minutes, with a 95% paired session-bootstrap interval. A difference is "
      "marked only when its interval excludes zero.\n")
    A(f"**5-fold CV, mean of {n_rep} splits**\n")
    A(paired_md(pt, CV))
    A("\n**Leave-one-session-out cross-check**\n")
    A(paired_md(pt, LOSO))
    A("")

    # ---- what it shows
    A("## What the ablation shows\n")
    w, h = P("Does weather help"), P("Does heart rate help")
    A(f"- **Weather.** Adding weather to heart rate changes macro F1 by {w.loc['macro_f1', 'a_minus_b']:+.2f} "
      f"[{f2(w.loc['macro_f1', 'ci_lo'])}, {f2(w.loc['macro_f1', 'ci_hi'])}], High+Critical recall by "
      f"{w.loc['hc_recall', 'a_minus_b']:+.2f} and onset recall by {w.loc['hc_onset_recall', 'a_minus_b']:+.2f}: "
      f"{S_WATCH} is **{verdict(w.loc['macro_f1', 'ci_lo'], w.loc['macro_f1', 'ci_hi'])}** {S_HR} on macro F1. "
      "Read this with the label in mind: the label is HR tier + heat-index tier, so a model without heat index "
      "cannot know half of the rule. This shows the pipeline is consistent with the rule. It is **not** evidence "
      "that weather improves detection of real heat stress; these data cannot test that.")
    A(f"- **Heart rate.** Adding heart rate to weather changes macro F1 by {h.loc['macro_f1', 'a_minus_b']:+.2f} "
      f"[{f2(h.loc['macro_f1', 'ci_lo'])}, {f2(h.loc['macro_f1', 'ci_hi'])}], for the same reason in reverse.")
    it = P("Do the hand-built")
    A(f"- **Interaction terms (the proposal's key contribution).** {S_WATCH} is "
      f"**{verdict(it.loc['macro_f1', 'ci_lo'], it.loc['macro_f1', 'ci_hi'])}** {S_NOINT} on macro F1 "
      f"({it.loc['macro_f1', 'a_minus_b']:+.2f} [{f2(it.loc['macro_f1', 'ci_lo'])}, {f2(it.loc['macro_f1', 'ci_hi'])}]); "
      f"High+Critical recall {it.loc['hc_recall', 'a_minus_b']:+.2f} [{f2(it.loc['hc_recall', 'ci_lo'])}, {f2(it.loc['hc_recall', 'ci_hi'])}], "
      f"onset recall {it.loc['hc_onset_recall', 'a_minus_b']:+.2f} [{f2(it.loc['hc_onset_recall', 'ci_lo'])}, {f2(it.loc['hc_onset_recall', 'ci_hi'])}]. "
      "A tree model can combine heart rate and heat index from the raw columns by itself, so hand-built products "
      "are not guaranteed to add information.")
    A(f"- **One number.** `{S_HRHI}`: macro F1 {ci(R, tB, CV, S_HRHI, 'macro_f1')}, High+Critical recall "
      f"{ci(R, tB, CV, S_HRHI, 'hc_recall')}, onset recall {ci(R, tB, CV, S_HRHI, 'hc_onset_recall')}, precision "
      f"{f2(g(CV, S_HRHI, 'hc_precision'))}; {S_WATCH}: {f2(g(CV, S_WATCH, 'macro_f1'))} / {f2(g(CV, S_WATCH, 'hc_recall'))} / "
      f"{f2(g(CV, S_WATCH, 'hc_onset_recall'))}, precision {f2(g(CV, S_WATCH, 'hc_precision'))}.")
    tp = P("Do HR-history")
    A(f"- **HR history.** {S_WATCHT} is **{verdict(tp.loc['macro_f1', 'ci_lo'], tp.loc['macro_f1', 'ci_hi'])}** {S_WATCH} "
      f"on macro F1 ({tp.loc['macro_f1', 'a_minus_b']:+.2f} [{f2(tp.loc['macro_f1', 'ci_lo'])}, {f2(tp.loc['macro_f1', 'ci_hi'])}]).")
    bp = P("Best model vs")
    beat = [f for f in SET_ORDER if g(CV, f, "macro_f1_minus_persist_ci_lo") > 0]
    A(f"- **Against persistence.** Best model by macro F1: **{best}**, {ci(R, tB, CV, best, 'macro_f1')} vs persistence "
      f"{ci(R, tB, CV, B_PERSIST, 'macro_f1')}; on macro F1 it is "
      f"**{verdict(bp.loc['macro_f1', 'ci_lo'], bp.loc['macro_f1', 'ci_hi'])}** persistence "
      f"({bp.loc['macro_f1', 'a_minus_b']:+.2f} [{f2(bp.loc['macro_f1', 'ci_lo'])}, {f2(bp.loc['macro_f1', 'ci_hi'])}]). "
      f"On High+Critical recall it is **{verdict(bp.loc['hc_recall', 'ci_lo'], bp.loc['hc_recall', 'ci_hi'])}** persistence "
      f"({g(CV, best, 'hc_recall'):.2f} vs {g(CV, B_PERSIST, 'hc_recall'):.2f}; difference {bp.loc['hc_recall', 'a_minus_b']:+.2f} "
      f"[{f2(bp.loc['hc_recall', 'ci_lo'])}, {f2(bp.loc['hc_recall', 'ci_hi'])}]), at lower precision "
      f"({f2(g(CV, best, 'hc_precision'))} vs {f2(g(CV, B_PERSIST, 'hc_precision'))}). It catches "
      f"{g(CV, best, 'hc_onset_recall'):.0%} of onsets [{f2(g(CV, best, 'hc_onset_recall_ci_lo'))}, "
      f"{f2(g(CV, best, 'hc_onset_recall_ci_hi'))}]; persistence catches none by construction.")
    A("- Feature sets whose macro F1 beats persistence with the interval excluding zero: "
      + (", ".join(beat) if beat else "**none**") + ". Persistence is strong because labels change slowly, and the "
      "models are not given the current label (it is label-derived).\n")

    A("**By sensor type** (same models, scored separately)\n")
    for o in origins:
        e = f"{CV}__{o}"
        if R.has(tB, e):
            A(f"*{o}: {ORIGIN_LABEL[o]}*\n")
            A(table(R, tB, e))
            A("")
    small = [o for o in origins if R.has(tB, f"{CV}__{o}") and g(f"{CV}__{o}", B_MAJ, "n_sessions") < 10]
    if small:
        A("Subsets with fewer than 10 sessions (" + ", ".join(
            f"{o}: {int(g(f'{CV}__{o}', B_MAJ, 'n_sessions'))} sessions, "
            f"{int(g(f'{CV}__{o}', B_MAJ, 'hc_support'))} High+Critical minutes" for o in small)
          + ") are too small to interpret; their intervals are not trustworthy either.\n")

    # ---- acclimatization
    A("## Heat acclimatization feature\n")
    nz = sess[sess[ACCL] > 0]
    ac = P("Does the acclimatization")
    A(f"- **Definition:** `{ACCL}` = minutes of exercise at heat index >= {ACCL_HI_F:.0f} F in the {ACCL_WINDOW_DAYS} days "
      "before the session start, counted over every real session. `heat_acclimatized` = 1 when that is >= "
      f"{ACCL_MIN_MINUTES} minutes (acclimatization protocols use roughly 60 to 90 minutes of heat exposure a day for 5 to "
      f"14 days, so {ACCL_MIN_MINUTES} minutes in {ACCL_WINDOW_DAYS} days is a lenient cutoff). Models use the minutes, not the flag.")
    A(f"- **Values:** {len(nz)} of {len(sess)} sessions are non-zero; median {sess[ACCL].median():.0f}, max {int(sess[ACCL].max())} "
      f"minutes. {int(sess['heat_acclimatized'].sum())} sessions reach the {ACCL_MIN_MINUTES}-minute cutoff. Workouts missing "
      "from the exports would make these undercounts.")
    A(f"- **Does it help?** {S_WATCH} minus {S_WATCH_NOACCL}: macro F1 {ac.loc['macro_f1', 'a_minus_b']:+.2f} "
      f"[{f2(ac.loc['macro_f1', 'ci_lo'])}, {f2(ac.loc['macro_f1', 'ci_hi'])}], High+Critical recall "
      f"{ac.loc['hc_recall', 'a_minus_b']:+.2f} [{f2(ac.loc['hc_recall', 'ci_lo'])}, {f2(ac.loc['hc_recall', 'ci_hi'])}], onset recall "
      f"{ac.loc['hc_onset_recall', 'a_minus_b']:+.2f} [{f2(ac.loc['hc_onset_recall', 'ci_lo'])}, {f2(ac.loc['hc_onset_recall', 'ci_hi'])}]: "
      f"with it the model is **{verdict(ac.loc['macro_f1', 'ci_lo'], ac.loc['macro_f1', 'ci_hi'])}** the model without it.")
    A(f"- **SHAP:** {rk(ACCL)} of {len(imp)} ({grp_share.get('Heat acclimatization', 0):.1%} of total).")
    A("- The label has no acclimatization term, and the subject never comes close to the cutoff, so these data "
      "cannot show an acclimatization effect either way.\n")

    # ---- sensors
    if len(st):
        A("## Sensor reliability (strap vs wrist)\n")
        A("Per-minute comparison on the sessions recorded with both sensors (`data/processed/sensor_comparison.csv`, "
          "figure `sensor_comparison.png`). Strap values are raw, before patching.\n")
        A("| Session | Activity | Minutes with both | Watch minus strap bias (bpm) | MAE (bpm) | Correlation | Largest gap (bpm) | Strap minutes patched |")
        A("|---|---|---:|---:|---:|---:|---:|---|")
        act = sess.set_index("session_id")["activity"].to_dict()
        for _, r in st.iterrows():
            A(f"| {r['session_id']} | {str(act.get(r['session_id'], '')).replace('_', ' ')} | {int(r['minutes_both'])} | "
              f"{r['bias']:+.1f} | {r['mae']:.1f} | {r['corr']:.2f} | {r['max_gap']:.0f} | "
              f"{', '.join(map(str, r['patched_minutes'])) if r['patched'] else 'none'} |")
        A("")
        A(f"- **Patch rule** (`build_dataset.py`): a strap minute is replaced by the watch minute when the strap mean is "
          f"more than {PATCH_HR_GAP_BPM} bpm below the watch mean while the watch speed is above {PATCH_MIN_SPEED_KMH:g} km/h, "
          "only for sessions listed in `PATCH_HR_FROM_WATCH`. Minutes by `hr_source`: "
          + ", ".join(f"`{k}` {v}" for k, v in df["hr_source"].value_counts().items()) + ".")
        wl = sess[sess["watch_hr_near_cadence_frac"].notna()] if "watch_hr_near_cadence_frac" in sess else sess.iloc[:0]
        if len(wl):
            hi_lock = wl[wl["watch_hr_near_cadence_frac"] >= 0.25]
            A(f"- **Cadence check:** wrist sensors can lock onto step rate. In {len(hi_lock)} of {len(wl)} watch runs at least "
              "a quarter of the running minutes have wrist HR within 5 bpm of the step rate (median share "
              f"{wl['watch_hr_near_cadence_frac'].median():.0%}). A true HR near 160 at about 160 steps a minute looks the "
              "same, so this is a warning sign, not proof.")
        A(f"- **What this means:** {int(n_sess.get('REAL_WATCH', 0))} of the {n_real} sessions have wrist HR only, and both "
          "their features and their labels come from it. Neither sensor was validated against a known-good reference; "
          "where they disagree the data cannot say which is right.\n")

    # ---- symptoms
    for sid, marks in ctx["timelines"].items():
        s1 = df[df["session_id"] == sid]
        name, model, cols = ctx["tl_models"][sid][0]
        A(f"## Symptom timeline: {sid}\n")
        A(f"Figure `symptom_timeline_{sid}.png`: heart rate (raw strap, patched strap, wrist), the self-reported "
          f"symptoms, and predictions from the {name} ({int(ctx['tl_train_sessions'][sid])} sessions; this session held out).\n")
        for m, text in marks:
            A(f"- minute {m:.0f}: {text.replace(chr(10), ' ')}")
        A(f"\n- Heat index was {s1['heat_index_f'].min():.1f} to {s1['heat_index_f'].max():.1f} F, so the rule label never goes "
          f"above **{CLASS_NAMES[int(s1['risk_label'].max())]}** here "
          f"({', '.join(f'{CLASS_NAMES[int(k)]} {int(v)} min' for k, v in s1['risk_label'].value_counts().sort_index().items())}).")
        A(f"- Highest predicted P(High or Critical in {HORIZON} min): {p_at_least(model, s1[cols], 2).max():.2f}; "
          f"highest P(Moderate or worse): {p_at_least(model, s1[cols], 1).max():.2f}.")
        A("- **Caption for the slide:** these symptoms reflect total exertional strain, not heat (heat index about "
          f"{s1['heat_index_f'].mean():.0f} F). They are qualitative self-reports, not ground truth, and are not used as "
          "labels or features. The rule, and so the model, is blind to distress that happens in cool air.\n")

    # ---- SHAP
    A("## SHAP takeaways\n")
    A(f"Model explained: **{best}** (best real-only model by CV macro F1), refit on all {n_real} real sessions. "
      "Mean |SHAP| averaged over classes.\n")
    A("| Rank | Feature | Group | Mean abs SHAP | Share of total |\n|---:|---|---|---:|---:|")
    for i, r in imp.head(15).iterrows():
        A(f"| {i + 1} | `{r['feature']}` | {r['group']} | {r['mean_abs_shap']:.3f} | {share[i]:.1%} |")
    A("\nShare of total mean |SHAP| by feature group: " + ", ".join(
        f"{k} {v:.0%}" for k, v in grp_share.sort_values(ascending=False).items()) + ".\n")
    A("- **Hand-built interactions:** " + ", ".join(rk(f) for f in INTERACTIONS) + ".")
    A("- **Environment:** " + ", ".join(rk(f) for f in WEATHER + ["cum_heat_exposure"]) + ".")
    A(f"- **Heat acclimatization:** {rk(ACCL)}.")
    top = imp.iloc[0]
    A(f"- The top feature is `{top['feature']}` ({top['group']}, {share[0]:.0%} of the total). The label is the sum of an "
      "HR tier and a heat-index tier, so features that carry HR and heat index sit close to the label's own formula; "
      "their high rank is expected and is not evidence about physiology. A high SHAP rank for `hr_x_hi` also does "
      "not contradict the ablation: when the column is removed the model rebuilds the same information from the raw ones.\n")

    # ---- sanity + sensitivity
    A("## Sanity check: Target A (label at the current minute)\n")
    A(table(R, tA, CV, future=False))
    fa = R.get(tA, CV, S_WATCH, "macro_f1")
    A(f"\n{S_WATCH} recovers the rule with macro F1 {f2(fa)}; {S_HR} ({f2(R.get(tA, CV, S_HR, 'macro_f1'))}) and {S_ENV} "
      f"({f2(R.get(tA, CV, S_ENV, 'macro_f1'))}) cannot, because each sees half of it. "
      + ("It is not 1.00 because heat index is nearly constant within a session, so the model sees only a few dozen "
         "distinct heat-index values and cannot place the 80 F cut-off exactly. " if fa < 0.98 else "")
      + "This confirms the pipeline; it is not evidence of predictive skill. (Single shuffled 5-fold split.)\n")
    A(f"## Sensitivity: {ALT_HORIZON}-minute horizon\n")
    A(table(R, tB2, CV))
    b10 = max(SET_ORDER, key=lambda f: R.get(tB2, CV, f, "macro_f1"))
    A(f"\nSingle shuffled 5-fold split. The {HORIZON}-minute horizon is not degenerate, so it stays the headline. At "
      f"{ALT_HORIZON} minutes persistence drops to macro F1 {f2(R.get(tB2, CV, B_PERSIST, 'macro_f1'))} / recall "
      f"{f2(R.get(tB2, CV, B_PERSIST, 'hc_recall'))}; the best set ({b10}) reaches {f2(R.get(tB2, CV, b10, 'macro_f1'))} / "
      f"{f2(R.get(tB2, CV, b10, 'hc_recall'))} with onset recall {f2(R.get(tB2, CV, b10, 'hc_onset_recall'))}, and is "
      f"**{verdict(R.get(tB2, CV, b10, 'macro_f1_minus_persist_ci_lo'), R.get(tB2, CV, b10, 'macro_f1_minus_persist_ci_hi'))}** "
      "persistence on macro F1.\n")

    A(f"## Per-class detail: {best}, Target B, 5-fold CV\n")
    A("| Class | Precision | Recall | F1 | Support (minutes) |\n|---|---:|---:|---:|---:|")
    for n in CLASS_NAMES:
        A(f"| {n} | {f2(g(CV, best, f'precision_{n}'))} | {f2(g(CV, best, f'recall_{n}'))} | {f2(g(CV, best, f'f1_{n}'))} | "
          f"{int(g(CV, best, f'support_{n}'))} |")
    A(f"\nConfusion matrix (minutes, mean of the {n_rep} splits, rounded):\n")
    A(cm_md(cms[tB][(CV, best)]) + "\n")

    A("## Caveats (say these out loud)\n")
    A("1. **Labels are rule-based, not outcomes.** Risk = heat-index tier + HR tier. No core temperature, no clinical "
      "events. The model predicts where a heuristic will be in a few minutes, not whether anyone is in danger; the "
      "symptom timeline shows the rule staying low through a session that ended in vomiting, because the air was cool.")
    A(f"2. **One subject.** HRmax is fixed at {HR_MAX}; nothing here generalizes to other people.")
    A(f"3. **Limited conditions.** Heat index tops out at {hi_all.max():.0f} F"
      + (", no minute is Critical" if n_crit == 0 else "")
      + f", and the High minutes come from {len(hc_sessions)} sessions.")
    A(f"4. **Mostly wrist heart rate.** {int(n_sess.get('REAL_WATCH', 0))} of {n_real} sessions use an unvalidated wrist "
      "sensor for both features and labels"
      + (f"; on the {len(st)} dual-sensor sessions its mean absolute difference from the chest strap is "
         f"{st['mae'].min():.0f} to {st['mae'].max():.0f} bpm." if len(st) else "."))
    A("5. **Nearly all sessions are runs**, so results say little about riding or strength work.")
    A("6. **Sweat, clothing and airflow were not evaluated** (strap sessions only).")
    A("7. **Weather is from the nearest airport station**, interpolated to the minute, not measured at the athlete.")
    A("8. **Minutes are not independent.** The effective sample size is closer to the number of sessions than the "
      "number of minutes; use the session-bootstrap intervals.")
    A("9. **Persistence is a strong baseline.** Judge the models on onset recall and on the paired differences, not "
      "on macro F1 alone.")
    A("10. **No hyperparameter tuning and no probability calibration.** Probabilities in the timeline are uncalibrated scores.")
    A("11. `hr_slope_x_env_tier` uses the label's environment tier; it adds nothing beyond `heat_index_f` but is "
      "label-adjacent by construction.\n")

    A("## Feature lists used\n")
    for name in SET_ORDER:
        A(f"**{name}** ({len(sets[name])}): " + ", ".join(f"`{c}`" for c in sets[name]) + "\n")
    A("**Never used as features:** " + ", ".join(f"`{c}`" for c in sorted(FORBIDDEN)) + ", `heat_acclimatized`, and every "
      "sweat, clothing, gear, airflow, activity and indoor column.\n")
    A("LightGBM handles missing values natively; nothing is imputed.\n")
    A("## How to rebuild everything\n")
    A("```\npython scripts/fetch_weather.py\npython scripts/fetch_watch_weather.py\npython scripts/build_dataset.py\n"
      "python scripts/train_models.py\n```\n")
    A("The two fetch scripts call external weather services and only need rerunning when a workout is added.\n")
    A("## Files\n")
    A("- `reports/results/metrics.csv`: every metric, tidy (target, eval, feature_set, metric, value). `eval` is "
      f"`{CV}` or `{LOSO}`, optionally followed by `__<data_origin>`.")
    A("- `reports/results/paired_comparisons.csv`: the paired differences above.")
    A("- `reports/results/shap_importance.csv`: mean |SHAP| and share for every feature.")
    A("- Figures in `reports/figures/`: " + ", ".join(f"`{f}`" for f in ctx["figures"]) + ".")
    (RES / "training_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    np.random.seed(SEED)
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    df, sets, sess = load_data()
    assert df["is_real"].all()

    tB = f"B_ahead{HORIZON}"
    targets = [("A_current", "y_A", False), (tB, f"y_B{HORIZON}", True),
               (f"B_ahead{ALT_HORIZON}", f"y_B{ALT_HORIZON}", True)]
    rows, cms, SC = [], {}, {}
    for tgt, ycol, fut in targets:
        r, c, s = run_target(df, sets, ycol, tgt, fut, headline=(tgt == tB))
        rows += r
        cms[tgt], SC[tgt] = c, s
        print(f"done {tgt}")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RES / "metrics.csv", index=False, float_format="%.4f")
    R = Results(metrics)

    best = max([s for s in SET_ORDER if s != S_WATCH_NOACCL], key=lambda f: R.get(tB, CV, f, "macro_f1"))
    pt = paired_table(SC[tB], best)
    pt.to_csv(RES / "paired_comparisons.csv", index=False, float_format="%.4f")

    # --- SHAP on the best real-only model, refit on all real sessions
    S = SC[tB][CV]
    X = S.d[sets[best]]
    sv = shap.TreeExplainer(fit(X, S.y)).shap_values(X)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)   # (n, features, classes)
    imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=(0, 2))})
    imp["group"] = imp["feature"].map(feature_group)
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp.insert(0, "rank", imp.index + 1)
    imp["share"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum()
    imp.to_csv(RES / "shap_importance.csv", index=False, float_format="%.5f")

    n_sess, n_rep = len(np.unique(S.sess)), S.n_repeats
    figures = ["ablation_targetB.png", "shap_top15_targetB.png", "confusion_matrix_best_targetB.png"]
    fig_ablation(R, tB, FIG / figures[0], n_sess, len(S.y), n_rep)
    fig_shap(imp, best, FIG / figures[1])
    fig_confusion(cms[tB][(CV, best)], f"{best}: predicted vs actual risk {HORIZON} minutes ahead",
                  f"Real sessions only ({n_sess} sessions, {len(S.y)} minutes). 5-fold CV by session, mean of {n_rep} "
                  "splits.\nCount and % of actual row.", FIG / figures[2])
    stale = FIG / "training_variants_targetB.png"   # figure from the retired synthetic comparison
    if stale.exists():
        stale.unlink()

    # --- sensor comparison + symptom timelines
    comp_path = DATA / "sensor_comparison.csv"
    comp = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    st = sensor_table(comp) if len(comp) else pd.DataFrame()
    if len(st):
        fig_sensors(comp, st, sess.set_index("session_id")["activity"].to_dict(), FIG / "sensor_comparison.png")
        figures.append("sensor_comparison.png")
    timelines, tl_models, tl_n = {}, {}, {}
    ycol = f"y_B{HORIZON}"
    for sid in SYMPTOM_NOTES:
        if not len(comp) or sid not in set(comp["session_id"]):
            continue
        tr = S.d[S.d["session_id"] != sid]               # leave this session out; real sessions only
        tl_models[sid] = [(f"{best} model trained on the other real sessions", fit(tr[sets[best]], tr[ycol]), sets[best])]
        tl_n[sid] = tr["session_id"].nunique()
        name = f"symptom_timeline_{sid}.png"
        timelines[sid] = fig_timeline(sid, comp, df, sets, tl_models[sid], ycol, FIG / name)
        figures.append(name)

    ctx = dict(df=df, sess=sess, imp=imp, sensor=st, best=best, paired=pt, timelines=timelines,
               tl_models=tl_models, tl_train_sessions=tl_n, figures=figures)
    write_summary(R, cms, sets, SC[tB], ctx)

    # --- console recap
    pd.set_option("display.width", 220)
    show = ["macro_f1", "hc_recall", "hc_precision", "hc_onset_recall", "n", "n_sessions"]
    wide = metrics[metrics["metric"].isin(show)].pivot_table(
        index=["target", "eval", "feature_set"], columns="metric", values="value", dropna=False)
    for ev in (CV, LOSO):
        print(f"\n=== {tB} | {ev}")
        print(wide.loc[(tB, ev)].reindex(ROW_ORDER)[show].round(3).to_string())
    print(f"\nbest real-only model: {best}")
    print(pt[pt["eval"] == CV][["question", "metric", "a_minus_b", "ci_lo", "ci_hi", "verdict"]].round(3).to_string(index=False))
    print(imp.head(10).round(3).to_string(index=False))
    if WITH_SYNTHETIC:
        synthetic_variants(sets)


if __name__ == "__main__":
    main()
