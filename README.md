# Environment-Aware Heat Stress Detection from Consumer Wearable Data

Code for my COMP 6630 (Machine Learning, Auburn University, Fall 2026) course project.
The model predicts a heat-illness risk tier five minutes ahead from wearable heart rate
combined with NOAA weather data, using a LightGBM gradient-boosted decision tree.
The report is in [`report/latex/Heat Stress Detection_Final Project Report_Caroline Kent.pdf`](report/latex/Heat%20Stress%20Detection_Final%20Project%20Report_Caroline%20Kent.pdf).

## Data availability

The raw data is **not included**. It is one person's health data (heart rate, symptoms)
and GPS tracks, which would reveal where the subject lives and runs. The scripts expect
the following layout, which is ignored by git:

```
Workout Data/
  Polar (HR)/*.CSV                 Polar H10 chest strap exports (1 Hz heart rate)
  Nix (Sweat)/*.xlsx               Nix sweat biosensor exports
  Coros Watch Run Data/*.fit       COROS watch runs (FIT files)
  dirt_bike_workout_log.xlsx       manual session log (activity, clothing, symptoms)
data/                              generated: weather pulls and processed tables
```

## Pipeline

```
pip install -r requirements.txt

python scripts/fetch_weather.py        # NOAA ASOS (Iowa Environmental Mesonet) for the strap sessions
python scripts/fetch_watch_weather.py  # nearest ASOS station for each watch run
python scripts/build_dataset.py        # clean, align to 1-minute grid, features, rule-based labels
python scripts/train_models.py         # cross-validation, ablation, SHAP; writes reports/
```

`load_coros.py` is a helper for decoding FIT files with Garmin's FIT SDK.
`fetch_weather.py` reads an optional `HOME_LATLON` environment variable ("lat,lon",
town-level) for an Open-Meteo cross-check; it is skipped if unset.

Exploratory "back-off" analysis (Section 4.7 of the report): `self_correction_feasibility.py`,
`slowdown_analysis.py`, `self_correction_blocks.py`, `run_level_heat.py`, `wall_events.py`.

`synthesize_sessions.py` generated clearly-flagged simulated sessions as a stopgap while
data collection was delayed. It was retired; **no reported result uses simulated data.**

## Outputs

- `reports/results/`: metrics, paired comparisons, SHAP importance, and a training summary
- `reports/figures/`: figures used in the report and presentation
- `report/latex/`: report source (course template, NeurIPS style)
