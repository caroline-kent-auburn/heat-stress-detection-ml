"""*** SYNTHETIC DATA GENERATOR -- OUTPUT IS SIMULATED, NOT MEASURED ***

Few real sessions exist and none is hotter than a heat index in the low 90s F, so the
"hot afternoon" half of the protocol is thin. This script simulates extra
sessions with a simple physiological model loosely calibrated to the real sessions, then
runs them through the SAME feature/label code as the real data (build_dataset.add_features).

Every synthetic row is marked:
    is_synthetic = 1,  data_origin = "SYNTHETIC",  session_id = "SYN-###",  hr_source = "synthetic"
Real rows get is_synthetic = 0 and data_origin =
    "REAL"                    chest strap + sweat patch + log
    "REAL_WATCH"              COROS watch-only run (session_id "W-...", hr_source = "coros_wrist")
    "REAL_WITH_SYNTHETIC_HR"  real session whose HR trace was synthesized (build_dataset.IMPUTE_HR)

HR_MAX comes from build_dataset (never hard-coded here).

Heat acclimatization (ASSUMED, not simulated physiology)
--------------------------------------------------------
Real sessions get heat_accl_min_14d from the exercise history. Synthetic sessions have no
history, so a value is drawn from the session regime (ACCL_BY_REGIME): someone training in
hot afternoons has usually been out in the heat recently. The draw uses its own random stream,
so it does not change any other simulated value, and it has NO effect on simulated HR or
sweat. In synthetic data the feature is therefore only a noisy marker of the regime; a model
cannot learn a physiological acclimatization effect from it.

Model (per minute)
------------------
HR   = rest + (target - rest)(1 - e^{-t/tau}) + heat bump + cardiac drift * t
       + activity pattern (sprint intervals / circuit rest dips) + AR(1) noise
       target = intensity %HRmax; heat bump ~0.4 bpm per F of heat index over 70;
       drift grows with heat index, clothing and lack of airflow.
Sweat rate = 0 until an onset delay (shorter when hot), then ramps to a plateau that
       scales with intensity, heat index, clothing and (inversely) airflow.
Sweat composition (mg/oz) rises with sweat rate (as observed in the real sessions).
Weather drifts slightly through the session. Indoor sessions use room conditions.

Calibration anchors (real): 10/31 riding, HI~80, hard -> HR plateau ~180-185,
sweat ~25-35 oz/hr after ~15 min; 11/03 ground work, HI~73 -> HR to ~180, sweat 20-40;
11/17 indoor circuit, ~66 F -> session sweat rate ~11 oz/hr.

Outputs
-------
data/synthetic/synthetic_sessions.csv, synthetic_timeseries.csv   (fake only)
data/processed/combined_sessions.csv, combined_timeseries.csv     (real + fake, flagged)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import (ACCL_MIN_MINUTES, ACTIVITY_CATS, HR_MAX, OUT, ROOT,  # noqa: E402
                           add_features, heat_index_f)

N_SESSIONS = 40
SEED = 6630
SYN_DIR = ROOT / "data" / "synthetic"
MAX_HI = 115  # protocol: no sessions with heat index > 115 F

# heat_accl_min_14d for synthetic sessions: (probability the 14 days before were "hot
# training" days, minutes range if so, minutes range if not). ASSUMED -- see module docstring.
ACCL_BY_REGIME = {
    "hot": (0.70, (300, 700), (0, 300)),
    "mild": (0.30, (300, 500), (0, 200)),
    "cool": (0.05, (300, 400), (0, 60)),
    "indoor": (0.10, (300, 400), (0, 60)),
}

INTENSITY_PCT = {"easy": (65, 73), "moderate": (75, 85), "hard": (86, 94)}
ACTIVITIES = ["riding", "bike_ground_work", "circuit_training"]
GEAR = {  # matches the gear_* columns in build_dataset
    "riding": ["undershirt", "chest_protector", "jersey", "goggles", "helmet", "pants", "boots"],
    "bike_ground_work": ["jersey", "goggles", "helmet", "knee_guards", "pants", "boots"],
    "circuit_training": ["leggings"],
}
GEAR_COLS = ["undershirt", "chest_protector", "jersey", "goggles", "helmet", "knee_guards",
             "pants", "boots", "leggings", "sweatshirt"]


def sample_conditions(rng):
    """Stratify across the protocol's cool vs hot conditions (+ some indoor/mild)."""
    regime = rng.choice(["cool", "mild", "hot", "indoor"], p=[0.27, 0.18, 0.40, 0.15])
    activity = "circuit_training" if regime == "indoor" else rng.choice(ACTIVITIES, p=[0.5, 0.25, 0.25])
    while True:
        if regime == "cool":
            t = rng.uniform(58, 75); rh = rng.uniform(30, 95)
        elif regime == "mild":
            t = rng.uniform(75, 85); rh = rng.uniform(30, 85)
        elif regime == "hot":
            t = rng.uniform(85, 100); rh = rng.uniform(25, 75)
        else:
            t = rng.uniform(62, 74); rh = rng.uniform(40, 65)
        if heat_index_f(t, rh) <= MAX_HI:
            break
    hour = {"cool": rng.uniform(6.5, 9.5), "mild": rng.uniform(9, 18),
            "hot": rng.uniform(12.5, 17.5), "indoor": rng.uniform(17, 21.5)}[regime]
    intensity = rng.choice(list(INTENSITY_PCT), p=[0.25, 0.4, 0.35])
    if activity == "circuit_training":
        clothing = int(rng.choice([0, 1], p=[0.5, 0.5]))
    else:
        clothing = 2 if activity == "riding" and rng.random() < 0.7 else 1
    return dict(regime=regime, activity=activity, temp_f=t, rh=rh, start_hour=hour,
                intensity=intensity, clothing_heat_ord=clothing,
                airflow=int(activity == "riding"), is_indoor=int(regime == "indoor"),
                duration_min=int(rng.integers(30, 76)))


def simulate(c, rng):
    n = c["duration_min"]
    t = np.arange(n, dtype=float)
    # weather: small drift through session (warming midday, cooling evening)
    tdrift = rng.normal(0, 2.0) / 60 if not c["is_indoor"] else 0.0
    temp = c["temp_f"] + tdrift * t + rng.normal(0, 0.15, n)
    rh = np.clip(c["rh"] - 1.5 * tdrift * t + rng.normal(0, 0.4, n), 5, 100)
    hi = heat_index_f(temp, rh)
    hi0 = float(heat_index_f(c["temp_f"], c["rh"]))

    # --- heart rate
    lo, hi_pct = INTENSITY_PCT[c["intensity"]]
    target = HR_MAX * rng.uniform(lo, hi_pct) / 100
    rest = rng.uniform(88, 102)
    tau = rng.uniform(3, 7)
    strain = max(hi0 - 70, 0)
    heat_bump = 0.4 * strain
    drift = (0.03 + 0.012 * strain) * (1 + 0.15 * c["clothing_heat_ord"]) * (0.75 if c["airflow"] else 1.0)
    hr = rest + (target + heat_bump - rest) * (1 - np.exp(-t / tau)) + drift * t
    if c["activity"] == "riding":  # sprint laps: ~2-3 min cycles
        hr += 6 * np.sin(2 * np.pi * t / rng.uniform(2, 3.5) + rng.uniform(0, 6))
    elif c["activity"] == "circuit_training":  # ~1 min rest after every 3 exercises
        period = int(rng.integers(4, 6))
        hr -= np.where((t > 5) & (t % period == period - 1), rng.uniform(10, 18), 0)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 2.0)
    hr = np.clip(hr + noise, 60, HR_MAX + 6)
    hr_max_min = np.minimum(hr + np.abs(rng.normal(4, 2, n)), HR_MAX + 8)
    hr_min_min = hr - np.abs(rng.normal(4, 2, n))
    if rng.random() < 0.15:  # occasional strap dropout, as on 11/03
        a = int(rng.integers(5, max(n - 10, 6))); b = a + int(rng.integers(3, 9))
        hr[a:b] = hr_max_min[a:b] = hr_min_min[a:b] = np.nan

    # --- sweat
    load = (target - 60) / (HR_MAX - 60)  # 0..1 effort
    plateau = (6 + 30 * load) * (1 + 0.025 * (hi0 - 70)) * (1 + 0.15 * c["clothing_heat_ord"])
    plateau *= 0.85 if c["airflow"] else 1.0
    plateau = float(np.clip(plateau * rng.uniform(0.85, 1.15), 3, 45))
    onset = max(3.0, rng.normal(16 - 0.25 * (hi0 - 70), 2.5))
    ramp = np.clip((t - onset) / 6, 0, 1)
    sweat = np.clip(plateau * ramp * (1 + 0.004 * drift * t) + rng.normal(0, 3.5, n) * (ramp > 0), 0, None)
    comp = np.clip(12 + 1.0 * sweat + rng.normal(0, 3, n), 15, 65) * (sweat > 0)  # mg/oz
    fluid_cum = np.cumsum(sweat / 60)
    elec_rate = sweat * comp
    elec_cum = np.cumsum(elec_rate / 60)
    sodium_frac = rng.uniform(0.45, 0.50)
    speed = (rng.uniform(7, 13) + rng.normal(0, 2, n)).clip(0) if c["activity"] == "riding" else \
        np.abs(rng.normal(0.2, 0.2, n))

    return pd.DataFrame({
        "elapsed_min": t, "hr_mean": hr, "hr_max": hr_max_min, "hr_min": hr_min_min,
        "hr_n_samples": np.where(np.isnan(hr), 0, 60), "speed_kmh_mean": speed,
        "sweat_rate_oz_hr": sweat.round(1), "resp_loss_oz_hr": 0.0,
        "fluid_loss_cum_oz": fluid_cum.round(1), "electrolyte_rate_mg_hr": elec_rate.round(0),
        "electrolyte_loss_cum_mg": elec_cum.round(0),
        "sodium_rate_mg_hr": (elec_rate * sodium_frac).round(0),
        "sodium_loss_cum_mg": (elec_cum * sodium_frac).round(0),
        "temp_f": temp, "rh": rh, "dewpt_f": np.nan,
        "wind_kt": 0.0 if c["is_indoor"] else rng.uniform(1, 12),
        "outdoor_temp_f": np.nan if c["is_indoor"] else temp,
        "outdoor_rh": np.nan if c["is_indoor"] else rh,
    })


def main():
    rng = np.random.default_rng(SEED)
    rng_accl = np.random.default_rng(SEED + 1)  # separate stream: leaves everything else unchanged
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    base = pd.Timestamp("2026-09-01", tz="America/Chicago")
    series, sessions = [], []
    for k in range(1, N_SESSIONS + 1):
        sid = f"SYN-{k:03d}"
        c = sample_conditions(rng)
        start = base + pd.Timedelta(days=int(rng.integers(0, 75))) + pd.Timedelta(hours=c["start_hour"])
        ts = simulate(c, rng)
        ts.insert(0, "session_id", sid)
        ts.insert(1, "time", start.floor("min") + pd.to_timedelta(ts["elapsed_min"], unit="min"))
        ts["is_indoor"] = c["is_indoor"]
        ts["env_source"] = "SYNTHETIC"
        ts["hr_source"] = "synthetic"
        p_hot, hi_rng, lo_rng = ACCL_BY_REGIME[c["regime"]]
        accl = int(rng_accl.uniform(*(hi_rng if rng_accl.random() < p_hot else lo_rng)))
        ts["heat_accl_min_14d"] = accl
        ts["heat_acclimatized"] = int(accl >= ACCL_MIN_MINUTES)
        series.append(ts)
        row = {"session_id": sid, "activity": c["activity"], "synthetic_regime": c["regime"],
               "synthetic_intensity": c["intensity"], "duration_min": c["duration_min"],
               "is_indoor": c["is_indoor"], "clothing_heat_ord": c["clothing_heat_ord"],
               "airflow": c["airflow"], "start_hour": round(c["start_hour"], 3),
               "hr_source": "synthetic", "heat_accl_min_14d": accl,
               "heat_acclimatized": int(accl >= ACCL_MIN_MINUTES)}
        for a in ACTIVITY_CATS:
            row[f"activity_{a}"] = int(c["activity"] == a)
        gear = set(GEAR[c["activity"]])
        if c["activity"] == "circuit_training" and c["clothing_heat_ord"] == 1:
            gear.add("sweatshirt")
        for g in GEAR_COLS:
            row[f"gear_{g}"] = int(g in gear)
        row["gear_item_count"] = len(gear)
        sessions.append(row)

    ts = add_features(pd.concat(series, ignore_index=True))
    ts["time"] = ts["time"].dt.strftime("%Y-%m-%d %H:%M")

    agg = ts.groupby("session_id").agg(
        minutes=("time", "size"), hr_minutes=("has_hr", "sum"), hr_avg=("hr_mean", "mean"),
        hr_max=("hr_max", "max"), pct_time_hr_over_90=("phys_tier", lambda s: (s == 2).mean()),
        temp_f_mean=("temp_f", "mean"), rh_mean=("rh", "mean"),
        heat_index_f_mean=("heat_index_f", "mean"), heat_index_f_max=("heat_index_f", "max"),
        wind_kt_mean=("wind_kt", "mean"), fluid_loss_oz=("fluid_loss_cum_oz", "max"),
        electrolyte_loss_mg=("electrolyte_loss_cum_mg", "max"),
        sodium_loss_mg=("sodium_loss_cum_mg", "max"), max_risk_label=("risk_label", "max"),
    ).reset_index()
    sess = pd.DataFrame(sessions).merge(agg, on="session_id")
    hrs = sess["duration_min"] / 60
    sess["fluid_loss_rate_oz_hr"] = sess["fluid_loss_oz"] / hrs
    sess["electrolyte_rate_mg_hr"] = sess["electrolyte_loss_mg"] / hrs
    sess["sodium_rate_mg_hr"] = sess["sodium_loss_mg"] / hrs
    sess["sweat_comp_mg_oz"] = sess["electrolyte_loss_mg"] / sess["fluid_loss_oz"]
    sess["max_risk_label_name"] = sess["max_risk_label"].map(
        dict(enumerate(["Low", "Moderate", "High", "Critical"])))
    sess["env_source"] = "SYNTHETIC"
    sess["has_polar"] = 1

    def flag(df, synthetic):
        df = df.copy()
        if synthetic:
            df["hr_is_synthetic"] = 1
            origin = "SYNTHETIC"
        else:  # real session: watch-only run, strap session, or strap session with imputed HR
            origin = np.select([df["session_id"].astype(str).str.startswith("W-"),
                                df["hr_is_synthetic"] == 1],
                               ["REAL_WATCH", "REAL_WITH_SYNTHETIC_HR"], "REAL")
        df.insert(0, "data_origin", origin)
        df.insert(0, "is_synthetic", int(synthetic))
        return df

    ts, sess = flag(ts, True), flag(sess, True)
    ts.to_csv(SYN_DIR / "synthetic_timeseries.csv", index=False, float_format="%.3f")
    sess.to_csv(SYN_DIR / "synthetic_sessions.csv", index=False, float_format="%.3f")

    real_ts = flag(pd.read_csv(OUT / "timeseries.csv"), False)
    real_s = flag(pd.read_csv(OUT / "sessions.csv"), False)
    pd.concat([real_ts, ts], ignore_index=True).to_csv(
        OUT / "combined_timeseries.csv", index=False, float_format="%.3f")
    pd.concat([real_s, sess], ignore_index=True).to_csv(
        OUT / "combined_sessions.csv", index=False, float_format="%.3f")

    print(f"synthetic: {len(sess)} sessions, {len(ts)} minutes")
    pd.set_option("display.width", 200)
    print(sess.groupby("synthetic_regime")[["heat_index_f_mean", "hr_avg", "fluid_loss_rate_oz_hr",
                                             "sweat_comp_mg_oz"]].mean().round(1))
    print("\nminute-level label counts (synthetic):")
    print(ts["risk_label_name"].value_counts(dropna=False))
    print("\nsession max label (synthetic):")
    print(sess["max_risk_label_name"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
