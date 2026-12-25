"""Collect what the app needs from the trained project into app/artifacts/.

Run once from the project root, in the training environment:

    python app/build_bundle.py

Before saving, 3,000 validation trips are rebuilt with the app's own code.
Their features and predictions must match those of the Spark pipeline.
"""
import csv
import json
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.predictor import ARTIFACTS, FEATURES, FeatureBuilder  # noqa: E402

REFERENCE = ROOT / "data" / "reference"
MODELS = ROOT / "models" / "lightgbm" / "v8_validation_2026"
CACHE = ROOT / "data" / "ml_cache" / "v8_validation_2026"
PREDICTIONS = ROOT / "reports" / "lightgbm" / "v8_validation_2026"
MONTH = "target_month=2026-01"
SIZE = 266


def parquet(name, month=True):
    path = REFERENCE / name
    return pd.read_parquet(path / MONTH if month else path)


def read_zones():
    centres = pd.read_csv(REFERENCE / "taxi_zone_centroids.csv")
    centres = {
        int(r.LocationID): (float(r.latitude), float(r.longitude))
        for r in centres.itertuples()
    }
    zones = {}
    with open(
        REFERENCE / "taxi_zone_lookup.csv", encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            number = int(row["LocationID"])
            if number > 263:  # "Unknown" and "Outside of NYC"
                continue
            lat, lon = centres.get(number, (None, None))
            zones[number] = {
                "name": row["Zone"], "borough": row["Borough"],
                "lat": lat, "lon": lon,
            }
    return zones


def read_labels():
    table = pd.read_parquet(MODELS / "category_indexer" / "data")
    columns = [
        "pickup_day_of_week", "PULocationID", "DOLocationID",
        "pickup_borough", "dropoff_borough",
    ]
    labels = table["labelsArray"].iloc[0]
    if len(labels) != len(columns):
        raise SystemExit("Unexpected category indexer format.")
    return {c: [str(v) for v in values] for c, values in zip(columns, labels)}


def read_tables():
    def empty(*shape):
        return np.full((SIZE, SIZE, *shape), np.nan)

    pairs = pd.read_csv(REFERENCE / "zone_pair_distances_v4_2.csv")
    pu, do = pairs.PULocationID.to_numpy(), pairs.DOLocationID.to_numpy()
    tables = {}
    for name in ("manhattan", "effective"):
        tables[name] = np.zeros((SIZE, SIZE))
        tables[name][pu, do] = pairs[f"{name}_distance_km"].fillna(0)

    d = parquet("historical_distance_rolling_v5")
    d = d[d.historical_trip_count >= 30]
    tables["distance"] = empty()
    tables["distance"][
        d.PULocationID.astype(int), d.DOLocationID.astype(int)
    ] = d.historical_distance_km

    d = parquet("historical_duration_rolling_v5")
    d = d[d.historical_duration_count >= 30]
    tables["duration_4h"] = empty(6)
    tables["duration_4h"][
        d.PULocationID.astype(int), d.DOLocationID.astype(int),
        d.time_bin.astype(int),
    ] = d.historical_duration_by_route_time

    d = parquet("historical_duration_hourly_v6")
    d = d[d.hourly_trip_count >= 30]
    tables["duration_1h"] = empty(24, 2)
    tables["duration_1h"][
        d.PULocationID.astype(int), d.DOLocationID.astype(int),
        d.pickup_hour.astype(int), (d.day_type == "Weekend").astype(int),
    ] = d.hourly_historical_duration

    d = parquet("historical_traffic_monthly_v5")
    tables["traffic"] = np.full((8, 96, 3), np.nan)
    tables["traffic"][
        d.day_of_week.astype(int), d.time_interval.astype(int)
    ] = d[[
        "daily_traffic_index", "day_type_traffic_index",
        "weekly_traffic_index",
    ]].to_numpy()

    d = parquet("historical_traffic_ratio_v8", month=False)
    d = d[d.target_date.astype(str).str.startswith("2026")]
    day = pd.to_datetime(d.target_date.astype(str)).dt.dayofyear - 1
    tables["seasonal"] = np.full((365, 6), np.nan)
    tables["seasonal"][day, d.time_block.astype(int)] = (
        d.seasonal_traffic_ratio
    )
    if np.isnan(tables["seasonal"]).any():
        raise SystemExit("The seasonal ratio is incomplete for 2026.")
    return tables


def decode(row, columns, labels):
    """Recover the original request behind one exported validation trip."""
    def label(name):
        code = int(row[columns.index(name)])
        known = labels[name]
        return known[code] if code < len(known) else None

    hour = float(row[columns.index("pickup_hour_precise")])
    when = datetime(2026, 1, 1) + timedelta(
        days=int(row[columns.index("day_of_2026")]),
        seconds=round(hour * 3600),
    )
    pickup, dropoff = label("PULocationID"), label("DOLocationID")
    if pickup is None or dropoff is None:
        return None
    return int(float(pickup)), int(float(dropoff)), when


def verify(meta, tables, models, sample=3000):
    columns = json.loads(
        (CACHE / "manifest.json").read_text(encoding="utf-8")
    )["columns"]
    X = np.load(CACHE / "validation_X.npy")
    pick = np.random.default_rng(42).choice(len(X), sample, replace=False)
    builder = FeatureBuilder(meta, tables)
    expected, built, kept = [], [], []
    for i in pick:
        request = decode(X[i], columns, meta["labels"])
        if request is None or max(request[:2]) > 263:
            continue
        ratio = X[i, columns.index("seasonal_traffic_ratio")]
        usual = X[i, columns.index("hourly_historical_duration")]
        expected.append(np.append(X[i, :-1], ratio * usual))
        built.append(builder.row(*request))
        kept.append(i)
    expected, built = np.array(expected), np.array(built)
    bad = [
        f for j, f in enumerate(FEATURES)
        if not np.allclose(
            expected[:, j], built[:, j], rtol=1e-4, atol=1e-3
        )
    ]
    if bad:
        for f in bad:
            j = FEATURES.index(f)
            worst = int(np.argmax(np.abs(expected[:, j] - built[:, j])))
            print(
                f"  {f}: pipeline {expected[worst, j]}, "
                f"app {built[worst, j]}"
            )
        raise SystemExit(f"The app does not reproduce: {bad}")

    saved = sum(
        np.load(PREDICTIONS / f"seasonal_{m}.npy").astype(float)
        for m in ("l1", "l2")
    ) / 2
    predicted = np.mean([m.predict(built) for m in models], axis=0)
    gap = np.abs(predicted - saved[kept])
    print(
        f"Checked {len(kept):,} trips: all {len(FEATURES)} features match, "
        f"median prediction gap {np.median(gap):.3f} s, "
        f"mean {gap.mean():.3f} s"
    )
    if np.median(gap) > 0.5 or gap.mean() > 3:
        raise SystemExit("The app's predictions differ from the pipeline.")
    return saved


def spread(predicted, actual, bands=12):
    """10th-90th percentile of actual / predicted, by predicted duration."""
    edges = np.quantile(predicted, np.linspace(0, 1, bands + 1)[1:-1])
    band = np.searchsorted(edges, predicted)
    ratio = actual / np.maximum(predicted, 60)
    return {
        "edges": edges.tolist(),
        "low": [float(np.quantile(ratio[band == b], 0.1))
                for b in range(bands)],
        "high": [float(np.quantile(ratio[band == b], 0.9))
                 for b in range(bands)],
    }


def main():
    meta = {
        "model": "LightGBM (average of an L1 and an L2 model)",
        "zones": read_zones(), "labels": read_labels(),
    }
    tables = read_tables()
    models = [
        lgb.Booster(model_file=str(MODELS / f"seasonal_{m}.txt"))
        for m in ("l1", "l2")
    ]
    predicted = verify(meta, tables, models)
    meta["spread"] = spread(predicted, np.load(CACHE / "validation_y.npy"))

    test = json.loads((
        ROOT / "reports" / "benchmark_v8" / "final_test.json"
    ).read_text(encoding="utf-8"))["all"]
    meta["test"] = {
        name: {k: s[k] for k in ("rows", "mae", "rmse", "r2", "within_5m")}
        for name, s in test.items()
    }

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez_compressed(ARTIFACTS / "tables.npz", **{
        k: v if k in ("traffic", "seasonal", "distance", "manhattan",
                      "effective") else v.astype(np.float32)
        for k, v in tables.items()
    })
    for m in ("l1", "l2"):
        shutil.copyfile(
            MODELS / f"seasonal_{m}.txt", ARTIFACTS / f"lightgbm_{m}.txt"
        )
    (ARTIFACTS / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    size = sum(f.stat().st_size for f in ARTIFACTS.iterdir()) / 2**20
    print(f"Saved app/artifacts ({size:.1f} MB). Start the app with:")
    print("  python -m uvicorn app.main:app")


if __name__ == "__main__":
    main()
