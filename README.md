# NYC Taxi Trip Duration

Predicts how long a New York yellow-taxi trip will take, from the pickup zone,
the drop-off zone and the departure time.

- **80.4 million** cleaned trips (January 2025 – September 2026), plus 2024 as history
- **PySpark** pipeline with Bronze, Silver and Gold layers
- **Five approaches** compared on the same trips and features
- **FastAPI app** with an interactive map

## About this research

This research project was carried out at **TICLab**, the Information and
Communication Technologies research laboratory of the **International University
of Rabat (UIR)**, Morocco, under the supervision of **Dr. Youness Moukafih**.

## Try the app

No taxi data and no Spark needed: the trained model is in `app/artifacts/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app
```

Open <http://127.0.0.1:8000>. The API documentation is at `/docs`.

It answers two questions: how long a trip will take, and when to leave to arrive
on time. On 60,000 random trips of the final test, the "8 in 10" range contained
the real duration 80.2% of the time, and the suggested safety margin would have
been enough for 91.8% of trips.

```json
POST /api/predict
{"pickup_zone": 132, "dropoff_zone": 161, "pickup_time": "2026-09-15T08:30:00"}

POST /api/leave-by
{"pickup_zone": 161, "dropoff_zone": 132, "arrive_time": "2026-09-15T17:00:00"}
```

## Results

Final test: all 7,047,020 trips of August–September 2026, scored once after
every choice was made. All models learned from the same 2,856,399 trips of 2025.

| Model | MAE | RMSE | R² | Within 5 min |
|---|---|---|---|---|
| Ridge regression | 256.2 s | 391.0 s | 0.750 | 71.5% |
| CatBoost | 235.9 s | 374.6 s | 0.770 | 75.7% |
| XGBoost | 234.9 s | 371.8 s | 0.774 | 75.7% |
| **LightGBM (used in the app)** | **234.7 s** | **372.7 s** | **0.773** | **75.8%** |
| LightGBM + CatBoost | 234.5 s | 372.4 s | 0.773 | 75.9% |

Each boosting model is the average of an absolute-error and a squared-error
version. The boosting models are practically tied. LightGBM was chosen before
the test was opened.

## How it was evaluated

| Step | Training | Evaluation | Purpose |
|---|---|---|---|
| Time-series cross-validation | Expanding window in 2025 | Jul–Aug, Sep–Oct, Nov–Dec 2025 | Choose features and settings |
| Validation | 2025 | January–July 2026 | Confirm the choices |
| Test | 2025 | August–September 2026 | Final score |

Trips are never shuffled across time. History used as a feature always comes
from trips completed earlier, and is frozen at 1 January 2026 for all 2026 trips.
An earlier Ridge and an earlier XGBoost version were scored on the test months
before this final comparison; those scores were not used to choose anything.

## Data pipeline

| Layer | Content |
|---|---|
| **Bronze** | Monthly files from the [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), unchanged |
| **Silver** | Valid trips from 1 minute to 3 hours, with zone names |
| **Gold** | Model features: time, distance and traffic (`trips_features_v5`) |

The TLC publishes taxi zones, not addresses. Past trips make up for part of
that: the usual duration of each route by hour and day type, the distance taxis
usually drive, and how slow the city was at the same time last year.

## Rebuild everything

Python 3.14, Java 17 and about 25 GB of disk space.
Install `requirements-train.txt`, then place the 21 monthly yellow-taxi files
(January 2025 – September 2026) in `data/bronze/`.
Run these from the project root, in order:

```text
src/data/ingest_v4.py                       check the source files
src/data/clean_v4.py
src/data/clean_stage2_v4.py
src/data/enrich_v4.py
src/data/clean_strict_v4.py                 -> Silver
src/data/features_v4_base.py
src/data/historical_distance_monthly_v4.py
src/data/join_historical_distance_v4.py
src/data/historical_duration_monthly_v4.py
src/data/join_historical_duration_v4.py     -> Gold v4
src/data/download_warmup_2024.py
src/data/clean_warmup_2024.py               -> 2024 history
src/data/historical_traffic_features_v5.py
src/data/historical_routes_warmup_v5.py
src/data/build_hourly_duration_v6.py
src/data/historical_traffic_ratio_v8.py
src/data/join_traffic_ratio_v8.py           -> Gold v5
```

Final model and app files:

```text
src/ml/xgboost/validate_lightgbm_v8_2026.py  train and validate LightGBM
src/ml/xgboost/train_catboost_v8.py          tune CatBoost, test the ensemble
src/ml/xgboost/benchmark_v8.py --final-test  compare all models
app/build_bundle.py                          update app/artifacts
```

`train_catboost_v8.py` needs the earlier fold experiments, in this order:
`compare_hourly_v6_cv.py`, `train_lightgbm_v6_cv.py`, `tune_lightgbm_v6_cv.py`,
`compare_traffic_drift_v8_cv.py`. `train_lightgbm_v6_cv.py` names the run it
continues in `PREVIOUS_RUN`: set it to your own run folder.

The LightGBM, CatBoost and Ridge code also lives in `src/ml/xgboost/`, because
all experiments share the same helper modules.

## Limits

- Zones, not addresses: two trips between the same zones can be very different.
- No live traffic, weather, road works or events.
- Trips over 40 minutes are the hardest: the average error is about 12 minutes.
- The model runs 56 s short on average. On January–July data, 2026 trips were
  4–11% slower than in the same months of 2025, which a model trained on 2025
  cannot see.
- The app accepts dates from 2022 to 2030, but only January–September 2026 was
  tested. For other dates it assumes traffic like in 2025, and says so.
