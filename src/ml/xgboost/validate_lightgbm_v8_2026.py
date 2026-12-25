"""Confirm the V8 seasonal feature on January-July 2026.

Place in src/ml/xgboost/ and run from the project root:

    python .\\src\\ml\\xgboost\\validate_lightgbm_v8_2026.py

Trains on the 6% sample of 2025 from Gold v5 and scores the same 0.3% sample
of January-July 2026 used for XGBoost. Route history stays frozen at January
2026. Settings and tree counts were fixed on the 2025 folds; nothing is tuned
here. The August-September 2026 test is never read.
"""
import argparse
import gc
import os
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

import compare_hourly_v6_cv as cv
import tune_lightgbm_v6_cv as tune

GOLD = "data/gold/trips_features_v5"
RATIO = "seasonal_traffic_ratio"
ADJUSTED = "seasonal_adjusted_duration"
DAY = "day_of_2026"
ROWS = {"train": 2_856_399, "validation": 77_452}
MODELS = {"l1": ("native_127_reg", 800), "l2": ("native_127_l2", 400)}
VARIANTS = {"baseline": [], "seasonal": [RATIO, ADJUSTED]}

# Recorded earlier on the same validation sample.
XGBOOST = {
    "xgboost_rmse (recorded)": (259.694402, 408.250687, 0.763086),
    "xgboost_mae (recorded)": (253.046777, 418.423700, 0.751132),
}


def read_rows(folder, width):
    parts = [
        np.loadtxt(
            path, delimiter=",", dtype=np.float32, ndmin=2, encoding="utf-8"
        )
        for path in sorted(folder.glob("part-*")) if path.stat().st_size > 0
    ]
    if not parts:
        raise ValueError("Spark wrote no rows.")
    data = np.concatenate(parts)
    if data.shape[1] != width or not np.all(np.isfinite(data)):
        raise ValueError("Unexpected columns or missing values in export.")
    return data


def prepare(root, cache, models):
    from pyspark.ml.feature import StringIndexer
    from pyspark.sql import SparkSession, functions as F

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("LightGBM-V8-2026")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        refs, indices = cv.load_references(spark, root)
        numeric = list(cv.common.NUMERIC)
        categories = list(cv.CATEGORIES)
        t = F.col("tpep_pickup_datetime")
        bucket = F.pmod(
            F.xxhash64("tpep_pickup_datetime", "PULocationID", "DOLocationID"),
            F.lit(10000),
        )
        gold = (
            spark.read.parquet(str(root / GOLD))
            .select(
                "tpep_pickup_datetime", "duration_seconds", *categories,
                *[c for c in numeric if c not in cv.common.DERIVED], RATIO,
            )
            .withColumn(DAY, F.datediff(t, F.lit("2026-01-01")))
        )
        raw = {
            "train": gold.filter(
                (t >= "2025-01-01") & (t < "2026-01-01") & (bucket < 600)
            ),
            "validation": gold.filter(
                (t >= "2026-01-01") & (t < "2026-08-01") & (bucket < 30)
            ),
        }
        # Category codes are learned from the training trips only.
        indexer = StringIndexer(
            inputCols=categories, outputCols=[c + "_idx" for c in categories],
            handleInvalid="keep",
        ).fit(raw["train"])
        indexer.write().overwrite().save(
            (models / "category_indexer").as_uri()
        )
        columns = numeric + list(cv.EXTRA) + categories + [RATIO, DAY]
        exported = (
            numeric + list(cv.EXTRA) + [c + "_idx" for c in categories]
            + [RATIO, DAY, "duration_seconds"]
        )
        with tempfile.TemporaryDirectory(prefix="v8_2026_", dir=cache) as temp:
            for name, frame in raw.items():
                print(f"Writing {name} rows...", flush=True)
                output = Path(temp) / name
                enriched = cv.enrich(
                    frame, refs, indices,
                    "2026-01" if name == "validation" else None,
                    extra_columns=[RATIO, DAY],
                )
                indexer.transform(enriched).select(
                    *[F.col(c).cast("double").alias(c) for c in exported]
                ).write.csv(str(output))
                data = read_rows(output, len(exported))
                if len(data) != ROWS[name]:
                    raise ValueError(
                        f"{name}: {len(data):,} rows, "
                        f"expected {ROWS[name]:,}."
                    )
                coverage = data[
                    :, columns.index("hourly_duration_available")
                ].mean()
                print(
                    f"  {len(data):,} rows, "
                    f"hourly history for {100 * coverage:.1f}%", flush=True,
                )
                if coverage < 0.5:
                    raise ValueError(f"{name}: route history is missing.")
                np.save(cache / f"{name}_X.npy", data[:, :-1])
                np.save(cache / f"{name}_y.npy", data[:, -1])
                del data
                gc.collect()
    finally:
        spark.stop()
    tune.write_json(cache / "manifest.json", {"columns": columns, "rows": ROWS})


def matrix(X, columns, features):
    base = X[:, :-2]
    ratio = X[:, columns.index(RATIO)]
    extra = {
        RATIO: ratio,
        ADJUSTED: ratio * X[:, columns.index("hourly_historical_duration")],
    }
    return np.column_stack([base] + [extra[f] for f in features])


def change_interval(day, before, after, draws=2000):
    """95% interval of the MAE change, resampling whole days."""
    difference = after - before
    days = np.unique(day)
    totals = np.array([difference[day == d].sum() for d in days])
    counts = np.array([(day == d).sum() for d in days])
    pick = np.random.default_rng(42).integers(
        0, len(days), (draws, len(days))
    )
    means = totals[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return difference.mean(), *np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    root = Path.cwd().resolve()
    if not (root / GOLD).exists():
        raise SystemExit(f"Missing input: {GOLD}")
    cache = root / "data" / "ml_cache" / "v8_validation_2026"
    reports = root / "reports" / "lightgbm" / "v8_validation_2026"
    models = root / "models" / "lightgbm" / "v8_validation_2026"
    for path in (cache, reports, models):
        path.mkdir(parents=True, exist_ok=True)

    if not (cache / "manifest.json").exists():
        prepare(root, cache, models)
    columns = tune.read_json(cache / "manifest.json")["columns"]
    X, y, V, target = (
        np.load(cache / f"{n}.npy")
        for n in ("train_X", "train_y", "validation_X", "validation_y")
    )
    day = V[:, columns.index(DAY)].astype(int)
    first = len(cv.common.NUMERIC) + len(cv.EXTRA)
    categorical = list(range(first, first + len(cv.CATEGORIES)))

    predictions = {}
    for variant, features in VARIANTS.items():
        names = columns[:-2] + features
        for model, (experiment, rounds) in MODELS.items():
            key = f"{variant}_{model}"
            path = reports / f"{key}.npy"
            if path.exists():
                predictions[key] = np.load(path)
                continue
            started = time.time()
            parameters = {
                **tune.BASE, **tune.EXPERIMENTS[experiment],
                "num_threads": args.threads,
            }
            booster = lgb.train(
                parameters,
                lgb.Dataset(
                    matrix(X, columns, features), label=y,
                    feature_name=names, categorical_feature=categorical,
                    params=parameters, free_raw_data=True,
                ),
                num_boost_round=rounds,
            )
            booster.save_model(str(models / f"{key}.txt"))
            predictions[key] = booster.predict(
                matrix(V, columns, features)
            ).astype(np.float32)
            partial = reports / f"{key}.partial"
            with open(partial, "wb") as stream:
                np.save(stream, predictions[key])
            os.replace(partial, path)
            del booster
            gc.collect()
            print(
                f"Trained {key} ({(time.time() - started) / 60:.1f} min)",
                flush=True,
            )
        predictions[f"{variant}_blend"] = (
            predictions[f"{variant}_l1"].astype(np.float64)
            + predictions[f"{variant}_l2"]
        ) / 2

    scores = {k: tune.score(target, p) for k, p in predictions.items()}
    print("\nVALIDATION JANUARY-JULY 2026 (seconds)")
    print(f"{'model':26s}{'MAE':>9s}{'RMSE':>9s}{'R2':>9s}{'bias':>8s}")
    lines = [
        (s["mae"], s["rmse"], s["r2"], f"{s['bias']:8.1f}", k)
        for k, s in scores.items()
    ] + [(m, r, d, f"{'-':>8s}", k) for k, (m, r, d) in XGBOOST.items()]
    for mae, rmse, r2, bias, name in sorted(lines):
        print(f"{name:26s}{mae:9.2f}{rmse:9.2f}{r2:9.5f}{bias}")

    print("\nBY MONTH (l1)")
    print(
        f"{'month':8s}{'trips':>8s}{'base MAE':>10s}{'seas. MAE':>11s}"
        f"{'base bias':>11s}{'seas. bias':>12s}"
    )
    month = np.array([
        (date(2026, 1, 1) + timedelta(days=int(d))).month
        for d in range(day.max() + 1)
    ])[day]
    monthly = {}
    for m in np.unique(month):
        mask = month == m
        a, b = (
            tune.score(target[mask], predictions[f"{v}_l1"][mask])
            for v in VARIANTS
        )
        monthly[int(m)] = {"baseline_l1": a, "seasonal_l1": b}
        print(
            f"{m:02d}      {mask.sum():8,d}{a['mae']:10.2f}{b['mae']:11.2f}"
            f"{a['bias']:11.1f}{b['bias']:12.1f}"
        )

    print("\nEFFECT OF THE SEASONAL FEATURE ON MAE (95% interval)")
    effects = {}
    for model in ("l1", "l2", "blend"):
        before, after = (
            np.abs(predictions[f"{v}_{model}"].astype(np.float64) - target)
            for v in VARIANTS
        )
        mean, low, high = change_interval(day, before, after)
        effects[model] = {
            "change": float(mean), "low": float(low), "high": float(high)
        }
        print(f"  {model:6s}{mean:+7.2f} s   [{low:+.2f}, {high:+.2f}]")

    tune.write_json(reports / "summary.json", {
        "scores": scores, "monthly": monthly, "effects": effects,
        "models": MODELS, "gold": GOLD, "test_evaluated": False,
    })
    print("\nReports:", reports)
    print("The August-September 2026 test was not read.")


if __name__ == "__main__":
    main()
