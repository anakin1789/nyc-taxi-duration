"""V8: do seasonal and recent traffic levels reduce the time drift?

Place in src/ml/xgboost/ and run from the project root:

    python .\\src\\ml\\xgboost\\compare_traffic_drift_v8_cv.py

For every trip in the history we compute
    actual duration / usual duration of that route, hour and day type
and average it over the whole city. Above 1 means slower than usual.

  seasonal_index  level around the same date one year earlier (2024 only)
  recent_index    level over 7 days, ending 2 days before the pickup day

Each index is also multiplied by the route's usual duration. All trips used
finished before the predicted trip starts. "recent" is only realistic if a
data feed about two days old exists when predicting; "seasonal" needs none.

Tree counts are fixed in advance (L1: 800, L2: 400), so nothing is selected
on the validation trips. No 2026 data is read. Finished steps are skipped.
"""
import argparse
import gc
import inspect
import os
import shutil
import sys
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np

import compare_hourly_v6_cv as cv
import tune_lightgbm_v6_cv as tune

FIRST_DAY = date(2024, 1, 1)
DAYS = (date(2026, 1, 1) - FIRST_DAY).days
DAYS_2024 = 366
BINS = 6  # four-hour blocks
DAY = "pickup_day_number"

SOURCES = [
    "data/warmup/silver/trips_2024",
    "data/silver/trips_stage3_strict_v4",
]
MODELS = {"l1": ("native_127_reg", 800), "l2": ("native_127_l2", 400)}
SEASONAL = ["seasonal_index", "seasonal_adjusted_duration"]
RECENT = ["recent_index", "recent_adjusted_duration"]
VARIANTS = {
    "baseline": [],
    "seasonal": SEASONAL,
    "recent": RECENT,
    "both": SEASONAL + RECENT,
}


# ---------------------------------------------------------------- Spark part
def open_spark():
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Traffic-Drift-V8")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    heap = spark._jvm.java.lang.Runtime.getRuntime().maxMemory() / 2**30
    print(f"Spark driver heap: {heap:.1f} GiB", flush=True)
    if heap < 3:
        raise SystemExit("Spark did not receive its 4 GB driver heap.")
    return spark


def build_levels(spark, root, path):
    """Sum of log(actual / usual) and trip count per day and time block."""
    from pyspark.sql import functions as F

    keys = ["PULocationID", "DOLocationID", "pickup_hour", "day_type"]
    totals = np.zeros((DAYS, BINS))
    counts = np.zeros((DAYS, BINS))

    # 2024 is compared with the full-2024 reference (labelled 2025-01).
    jobs = [(SOURCES[0], "2024-01-01", "2025-01-01", "2025-01")]
    for m in range(1, 13):
        end = f"2025-{m + 1:02d}-01" if m < 12 else "2026-01-01"
        jobs.append(
            (SOURCES[1], f"2025-{m:02d}-01", end, f"2025-{m:02d}")
        )

    for source, start, end, reference_month in jobs:
        print(f"Traffic level {start} to {end}...", flush=True)
        t = F.col("tpep_pickup_datetime")
        usual = (
            spark.read.parquet(
                str(root / cv.HOURLY / f"target_month={reference_month}")
            )
            .filter("hourly_trip_count >= 30")
            .select(*keys, "hourly_historical_duration")
        )
        ratio = F.col("duration_seconds") / F.col("hourly_historical_duration")
        rows = (
            spark.read.parquet(str(root / source))
            .filter(
                (t >= start) & (t < end)
                & F.col("duration_seconds").between(60, 10800)
            )
            .withColumn("pickup_hour", F.hour(t))
            .withColumn(
                "day_type",
                F.when(F.dayofweek(t).isin(1, 7), "Weekend")
                .otherwise("Weekday"),
            )
            .join(F.broadcast(usual), keys)
            .groupBy(
                F.datediff(t, F.lit(FIRST_DAY.isoformat())).alias("day"),
                F.floor(F.col("pickup_hour") / 4).cast("int").alias("block"),
            )
            .agg(
                F.sum(F.log(
                    F.greatest(F.lit(0.2), F.least(F.lit(5.0), ratio))
                )).alias("total"),
                F.count("*").alias("trips"),
            )
            .collect()
        )
        if not rows:
            raise ValueError(f"No matched trips from {start} to {end}.")
        for row in rows:
            totals[row["day"], row["block"]] += row["total"]
            counts[row["day"], row["block"]] += row["trips"]

    temporary = path.with_name("levels.partial")
    with open(temporary, "wb") as stream:
        np.savez(stream, totals=totals, counts=counts)
    os.replace(temporary, path)


def export_fold(spark, root, old, original, folder, cache):
    """Export the same trips as before, plus their day number."""
    from pyspark import StorageLevel
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F

    refs, indices = cv.load_references(spark, root)
    numeric = cv.common.NUMERIC
    raw_columns = ["tpep_pickup_datetime", "duration_seconds"] + list(
        cv.CATEGORIES
    ) + [c for c in numeric if c not in cv.common.DERIVED]
    t = F.col("tpep_pickup_datetime")
    bucket = F.pmod(
        F.xxhash64("tpep_pickup_datetime", "PULocationID", "DOLocationID"),
        F.lit(10000),
    )
    gold = (
        spark.read.parquet(str(root / cv.common.INPUTS[0]))
        .select(*raw_columns)
        .withColumn(DAY, F.datediff(t, F.lit(FIRST_DAY.isoformat())))
    )
    parts = {
        "train": (
            gold.filter(
                (t >= "2025-01-01") & (t < old["training_end_exclusive"])
                & (bucket < 600)
            ), None,
        ),
        "validation": (
            gold.filter(
                (t >= old["cutoff"]) & (t < old["end"]) & (bucket < 30)
            ), old["cutoff"][:7],
        ),
    }
    # Only the category indexer is applied: no one-hot expansion.
    indexer = PipelineModel.load(
        (original / "categorical_preprocessor").as_uri()
    ).stages[0]
    columns = list(numeric) + list(cv.EXTRA) + list(cv.CATEGORIES) + [DAY]
    assembler = VectorAssembler(
        inputCols=list(numeric) + list(cv.EXTRA)
        + [c + "_idx" for c in cv.CATEGORIES] + [DAY],
        outputCol="features",
    )
    folder.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="v8_", dir=cache) as temp:
        for name, (raw, frozen) in parts.items():
            frame = cv.enrich(
                raw, refs, indices, frozen, extra_columns=[DAY]
            ).persist(StorageLevel.DISK_ONLY)
            rows = frame.count()
            if rows != old[name]["rows"]:
                raise ValueError(
                    f"Fold {old['fold']} {name}: {rows} rows, "
                    f"expected {old[name]['rows']}."
                )
            files = cv.base.export_frame(
                assembler.transform(indexer.transform(frame))
                .select("features", "duration_seconds"),
                rows, len(columns), Path(temp), name,
            )
            for key, short in (("features", "X"), ("labels", "y")):
                shutil.copyfile(files[key], folder / f"{name}_{short}.npy")
            frame.unpersist()
    tune.write_json(folder / "manifest.json", {
        "columns": columns, "cutoff": old["cutoff"], "end": old["end"],
        "train_rows": old["train"]["rows"],
    })


# ---------------------------------------------------------------- NumPy part
def window_index(levels, first, last):
    """Geometric-mean level over the days first..last (inclusive)."""
    def cumulative(values):
        return np.vstack([np.zeros((1, BINS)), np.cumsum(values, axis=0)])

    totals = cumulative(levels["totals"])
    counts = cumulative(levels["counts"])
    n = counts[last + 1] - counts[first]
    if np.any(n <= 0):
        raise ValueError("A traffic window contains no trips.")
    return np.exp((totals[last + 1] - totals[first]) / n)


def make_tables(levels):
    """Index per day and time block. Only 2025 days are usable."""
    seasonal = np.full((DAYS, BINS), np.nan)
    recent = np.full((DAYS, BINS), np.nan)
    days = np.arange(DAYS_2024, DAYS)

    # 364 days back keeps the weekday; clipped so only 2024 is ever used.
    centre = days - 364
    seasonal[days] = window_index(
        levels,
        np.clip(centre - 10, 0, DAYS_2024 - 1),
        np.clip(centre + 10, 0, DAYS_2024 - 1),
    )
    # Trips last at most 3 hours, so day - 2 is always complete.
    recent[days] = window_index(levels, days - 8, days - 2)
    return seasonal, recent


def add_features(X, columns, tables):
    day = X[:, columns.index(DAY)].astype(int)
    block = (X[:, columns.index("pickup_hour_precise")] // 4).astype(int)
    usual = X[:, columns.index("hourly_historical_duration")]
    block = np.clip(block, 0, BINS - 1)
    extra = {}
    for prefix, table in zip(("seasonal", "recent"), tables):
        index = table[day, block].astype(np.float32)
        if not np.all(np.isfinite(index)):
            raise ValueError(f"{prefix}: trips outside 2025.")
        extra[f"{prefix}_index"] = index
        extra[f"{prefix}_adjusted_duration"] = index * usual
    return extra


def check_same_data(root, source, old, folder, columns):
    """The new export must hold the same trips and features as before."""
    number = old["fold"]
    y = np.load(folder / "validation_y.npy").reshape(-1)
    with np.load(
        source / f"fold_{number}" / "validation_predictions.npz"
    ) as saved:
        before = saved["actual"].reshape(-1)
    if not np.allclose(np.sort(y), np.sort(before)):
        raise ValueError(f"Fold {number}: validation trips differ.")
    earlier = (
        root / "data" / "ml_cache" / f"compact_{source.name}"
        / f"fold_{number}" / "X.npy"
    )
    if earlier.exists():
        a = np.load(earlier).mean(axis=0, dtype=np.float64)
        b = np.load(folder / "train_X.npy")[:, :-1].mean(
            axis=0, dtype=np.float64
        )
        bad = [
            c for c, u, v in zip(columns, a, b)
            if abs(u - v) > 1e-3 * max(1.0, abs(u))
        ]
        if bad:
            raise ValueError(f"Fold {number}: changed columns {bad}")


def fit_predict(X, y, V, names, categories, model, threads, path):
    experiment, rounds = MODELS[model]
    parameters = {
        **tune.BASE, **tune.EXPERIMENTS[experiment], "num_threads": threads,
    }
    data = lgb.Dataset(
        X, label=y, feature_name=names, categorical_feature=categories,
        params=parameters, free_raw_data=True,
    )
    booster = lgb.train(parameters, data, num_boost_round=rounds)
    predicted = booster.predict(V).astype(np.float32)
    booster.save_model(str(path))
    gain = dict(zip(
        names, (float(g) for g in booster.feature_importance("gain"))
    ))
    del booster, data
    gc.collect()
    return predicted, gain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="drift_v8")
    args = parser.parse_args()

    if "extra_columns" not in inspect.signature(cv.enrich).parameters:
        raise SystemExit("compare_hourly_v6_cv.enrich needs extra_columns.")

    root = Path.cwd().resolve()
    source, summary = tune.find_source(root, args.source_run)
    folds = summary["folds"]
    originals = root / "models" / "xgboost" / summary["previous_run"]
    cache = root / "data" / "ml_cache" / f"v8_{source.name}"
    reports = root / "reports" / "lightgbm" / args.tag
    models = root / "models" / "lightgbm" / args.tag
    for path in (cache, reports, models):
        path.mkdir(parents=True, exist_ok=True)

    level_path = cache / "levels.npz"
    missing = [
        f for f in folds
        if not (cache / f"fold_{f['fold']}" / "manifest.json").exists()
    ]
    if missing or not level_path.exists():
        spark = open_spark()
        try:
            if not level_path.exists():
                build_levels(spark, root, level_path)
            for old in missing:
                print(f"\nPREPARING FOLD {old['fold']}", flush=True)
                export_fold(
                    spark, root, old, originals / f"fold_{old['fold']}",
                    cache / f"fold_{old['fold']}", cache,
                )
        finally:
            spark.stop()

    with np.load(level_path) as saved:
        levels = {k: saved[k] for k in saved.files}
    tables = make_tables(levels)

    print("\nCITY TRAFFIC LEVEL (1.00 = usual, higher = slower)")
    print(f"{'month':10s}{'2024 same month':>18s}{'2025 actual':>14s}")
    for m in range(1, 13):
        values = []
        for year in (2024, 2025):
            first = (date(year, m, 1) - FIRST_DAY).days
            following = (
                date(year + 1, 1, 1) if m == 12 else date(year, m + 1, 1)
            )
            last = (following - timedelta(days=1) - FIRST_DAY).days
            total = levels["totals"][first:last + 1].sum()
            values.append(np.exp(
                total / levels["counts"][first:last + 1].sum()
            ))
        print(f"{m:02d}        {values[0]:18.3f}{values[1]:14.3f}")

    actual, collected, by_fold = [], {}, {}
    for old in folds:
        number = old["fold"]
        folder = cache / f"fold_{number}"
        columns = tune.read_json(folder / "manifest.json")["columns"]
        check_same_data(root, source, old, folder, columns)
        X = np.load(folder / "train_X.npy")
        y = np.load(folder / "train_y.npy").reshape(-1)
        V = np.load(folder / "validation_X.npy")
        target = np.load(folder / "validation_y.npy").reshape(-1)
        extra_X = add_features(X, columns, tables)
        extra_V = add_features(V, columns, tables)
        actual.append(target)

        for variant, features in VARIANTS.items():
            names = columns[:-1] + features  # the day number is not a feature
            predictions = {}
            for model in MODELS:
                stem = f"{variant}_{model}_fold_{number}"
                path = reports / f"{stem}.npy"
                if path.exists():
                    predictions[model] = np.load(path)
                    continue
                started = time.time()
                build = [
                    np.column_stack([A[:, :-1]] + [E[f] for f in features])
                    for A, E in ((X, extra_X), (V, extra_V))
                ]
                first = len(columns) - 1 - len(cv.CATEGORIES)
                predictions[model], gain = fit_predict(
                    build[0], y, build[1], names,
                    list(range(first, len(columns) - 1)),
                    model, args.threads, models / f"{stem}.txt",
                )
                del build
                tune.write_json(reports / f"{stem}_gain.json", gain)
                partial = reports / f"{stem}.partial"
                with open(partial, "wb") as stream:
                    np.save(stream, predictions[model])
                os.replace(partial, path)
                print(
                    f"Fold {number} {variant} {model}: "
                    f"MAE={tune.score(target, predictions[model])['mae']:.2f}"
                    f"  ({(time.time() - started) / 60:.1f} min)",
                    flush=True,
                )
            predictions["blend"] = (
                predictions["l1"].astype(np.float64) + predictions["l2"]
            ) / 2
            for model, p in predictions.items():
                key = f"{variant}_{model}"
                collected.setdefault(key, []).append(p)
                by_fold.setdefault(key, []).append(tune.score(target, p))
        del X, V, extra_X, extra_V
        gc.collect()

    everything = np.concatenate(actual)
    pooled = {
        k: tune.score(everything, np.concatenate(v))
        for k, v in collected.items()
    }
    tune.write_json(reports / "cv_summary.json", {
        "source_run": source.name, "variants": VARIANTS, "models": MODELS,
        "pooled": pooled, "folds": by_fold, "test_evaluated": False,
    })

    print("\nV8 TRAFFIC DRIFT COMPARISON (seconds)")
    print(
        f"{'model':18s}{'MAE':>8s}{'RMSE':>8s}{'R2':>9s}{'bias':>8s}"
        f"   {'MAE fold 1/2/3':24s}{'bias fold 1/2/3'}"
    )
    for name, s in sorted(pooled.items(), key=lambda kv: kv[1]["mae"]):
        maes = " ".join(f"{f['mae']:7.2f}" for f in by_fold[name])
        biases = " ".join(f"{f['bias']:7.1f}" for f in by_fold[name])
        print(
            f"{name:18s}{s['mae']:8.2f}{s['rmse']:8.2f}{s['r2']:9.5f}"
            f"{s['bias']:8.1f}   {maes:24s}{biases}"
        )
    print("\nChange in blend MAE versus baseline_blend:")
    for variant in list(VARIANTS)[1:]:
        change = (
            pooled[f"{variant}_blend"]["mae"] - pooled["baseline_blend"]["mae"]
        )
        won = sum(
            a["mae"] < b["mae"] for a, b in zip(
                by_fold[f"{variant}_blend"], by_fold["baseline_blend"]
            )
        )
        print(f"  {variant:10s}{change:+8.2f} s   folds won {won}/{len(folds)}")
    print("Reports:", reports)
    print("No 2026 validation or test evaluation.")


if __name__ == "__main__":
    main()
