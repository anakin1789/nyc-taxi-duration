"""Evaluate a saved V5 grid winner on ALL Aug-Sep 2026 trips; never retrain.

Run from the NYC taxi project root. Requires the existing Spark/XGBoost venv,
the selected run's best_model.json, saved preprocessing, and original data.
Predictions use CPU in bounded dense batches; no full test export is created.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import xgboost as xgb


EXPECTED_MONTHS = {"2026-08": 3_256_148, "2026-09": 3_790_872}
NUMERIC = [
    "pickup_hour_precise", "is_rush_hour", "hour_sin_precise", "hour_cos_precise",
    "is_cross_borough", "is_airport_pickup", "is_airport_dropoff",
    "estimated_distance_km", "distance_reference_missing", "is_same_zone",
    "distance_rush_hour_km", "rolling_historical_distance_km",
    "rolling_distance_available", "rolling_historical_duration",
    "rolling_duration_available", "manhattan_distance_km", "effective_distance_km",
    "daily_traffic_index", "day_type_traffic_index", "weekly_traffic_index",
    "distance_traffic_interaction", "traffic_history_available",
]
CATEGORICAL = [
    "pickup_day_of_week", "PULocationID", "DOLocationID",
    "pickup_borough", "dropoff_borough",
]
DERIVED = {
    "pickup_hour_precise", "hour_sin_precise", "hour_cos_precise",
    "rolling_historical_distance_km", "rolling_distance_available",
    "rolling_historical_duration", "rolling_duration_available",
    "manhattan_distance_km", "effective_distance_km", "daily_traffic_index",
    "day_type_traffic_index", "weekly_traffic_index", "distance_traffic_interaction",
    "traffic_history_available",
}
INPUTS = [
    "data/gold/trips_features_v4",
    "data/reference/zone_pair_distances_v4_2.csv",
    "data/reference/historical_traffic_monthly_v5",
    "data/reference/historical_distance_rolling_v5",
    "data/reference/historical_duration_rolling_v5",
]
RIDGE_TEST = {
    "mae": 261.6804248781287, "mse": 160348.81673255184,
    "rmse": 400.4357835315818, "r2": 0.7375984895244976,
}


@dataclass
class Metrics:
    n: int = 0
    mean_y: float = 0.0
    m2_y: float = 0.0
    absolute_error: float = 0.0
    squared_error: float = 0.0
    signed_error: float = 0.0
    within_60: int = 0
    within_300: int = 0
    negative: int = 0

    def update(self, actual, predicted):
        actual = np.asarray(actual, dtype=np.float64)
        predicted = np.asarray(predicted, dtype=np.float64)
        if actual.ndim != 1 or actual.shape != predicted.shape:
            raise ValueError("Targets and predictions must be matching 1D arrays.")
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError("Non-finite target or prediction.")
        k = len(actual)
        if not k:
            return
        mean = float(actual.mean())
        delta = mean - self.mean_y
        total = self.n + k
        self.m2_y += float(np.sum((actual - mean) ** 2)) + delta**2 * self.n * k / total
        self.mean_y += delta * k / total
        self.n = total
        error = predicted - actual
        absolute = np.abs(error)
        self.absolute_error += float(absolute.sum())
        self.squared_error += float(np.dot(error, error))
        self.signed_error += float(error.sum())
        self.within_60 += int(np.count_nonzero(absolute <= 60))
        self.within_300 += int(np.count_nonzero(absolute <= 300))
        self.negative += int(np.count_nonzero(predicted < 0))

    def result(self):
        if self.n < 2 or self.m2_y <= 0:
            raise ValueError("Metrics require at least two rows and a variable target.")
        mse = self.squared_error / self.n
        return {
            "rows": self.n, "mae": self.absolute_error / self.n, "mse": mse,
            "rmse": math.sqrt(mse), "r2": 1 - self.squared_error / self.m2_y,
            "bias_prediction_minus_actual": self.signed_error / self.n,
            "within_60_seconds": self.within_60 / self.n,
            "within_300_seconds": self.within_300 / self.n,
            "negative_prediction_rate": self.negative / self.n,
        }


def assert_unique(reference, keys, name):
    from pyspark.sql import functions as F
    if reference.groupBy(*keys).count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError(f"{name}: duplicate join keys; evaluation stopped.")
    if reference.limit(1).count() == 0:
        raise ValueError(f"{name}: reference is empty.")


def prepare_test(
    spark, root, preprocessor, assembler, partitions,
    start="2026-08-01", end="2026-10-01", sample_threshold=None,
):
    """Build selected features using frozen January 2026 history."""
    from pyspark.sql import functions as F

    base_columns = list(dict.fromkeys(
        ["tpep_pickup_datetime", "duration_seconds"] + CATEGORICAL
        + [c for c in NUMERIC if c not in DERIVED]
    ))
    timestamp = F.col("tpep_pickup_datetime")

    frame = (
        spark.read.parquet(str(root / INPUTS[0]))
        .filter((timestamp >= start) & (timestamp < end))
        .select(*base_columns)
    )

    if sample_threshold is not None:
        frame = frame.filter(
            F.pmod(
                F.xxhash64(
                    "tpep_pickup_datetime",
                    "PULocationID",
                    "DOLocationID",
                ),
                F.lit(10000),
            ) < sample_threshold
        )
    distances = (spark.read.option("header", True).csv(str(root / INPUTS[1]))
                 .select(F.col("PULocationID").cast("int").alias("PULocationID"),
                         F.col("DOLocationID").cast("int").alias("DOLocationID"),
                         F.col("manhattan_distance_km").cast("double"),
                         F.col("effective_distance_km").cast("double")))
    assert_unique(distances, ["PULocationID", "DOLocationID"], "Zone distances")
    frame = frame.join(F.broadcast(distances), ["PULocationID", "DOLocationID"], "left")
    frame = frame.fillna({"manhattan_distance_km": 0.0, "effective_distance_km": 0.0})
    precise = F.hour(timestamp) + F.minute(timestamp) / 60.0 + F.second(timestamp) / 3600.0
    frame = (frame.withColumn("pickup_hour_precise", precise)
             .withColumn("hour_sin_precise", F.sin(2 * math.pi * F.col("pickup_hour_precise") / 24))
             .withColumn("hour_cos_precise", F.cos(2 * math.pi * F.col("pickup_hour_precise") / 24))
             .withColumn("traffic_reference_month", F.lit("2026-01"))
             .withColumn("traffic_day", F.dayofweek(timestamp))
             .withColumn("time_interval", F.floor((F.hour(timestamp) * 60 + F.minute(timestamp)) / 15).cast("int"))
             .withColumn("rolling_time_bin", F.floor(F.hour(timestamp) / 4).cast("int")))

    index_columns = ["daily_traffic_index", "day_type_traffic_index", "weekly_traffic_index"]
    month_keys = ["traffic_reference_month", "PULocationID", "DOLocationID"]
    traffic_keys = ["traffic_reference_month", "traffic_day", "time_interval"]
    duration_keys = month_keys + ["rolling_time_bin"]

    def frozen(path):
        return spark.read.parquet(str(root / path)).filter(
            F.col("target_month").cast("string") == "2026-01")

    traffic = frozen(INPUTS[2]).select(
        F.col("target_month").cast("string").alias("traffic_reference_month"),
        F.col("day_of_week").alias("traffic_day"), "time_interval", *index_columns)
    distance = frozen(INPUTS[3]).filter(F.col("historical_trip_count") >= 30).select(
        F.col("target_month").cast("string").alias("traffic_reference_month"),
        "PULocationID", "DOLocationID",
        F.col("historical_distance_km").alias("rolling_historical_distance_km"))
    duration = frozen(INPUTS[4]).filter(F.col("historical_duration_count") >= 30).select(
        F.col("target_month").cast("string").alias("traffic_reference_month"),
        "PULocationID", "DOLocationID", F.col("time_bin").alias("rolling_time_bin"),
        F.col("historical_duration_by_route_time").alias("rolling_historical_duration"))
    for reference, keys, name in [(traffic, traffic_keys, "Traffic"),
                                  (distance, month_keys, "Historical distance"),
                                  (duration, duration_keys, "Historical duration")]:
        assert_unique(reference, keys, name)

    frame = (frame.join(F.broadcast(traffic), traffic_keys, "left")
             .withColumn("traffic_history_available", F.col("weekly_traffic_index").isNotNull().cast("int"))
             .fillna({c: 1.0 for c in index_columns})
             .withColumn("distance_traffic_interaction", F.col("estimated_distance_km") * F.col("weekly_traffic_index")))
    frame = (frame.join(distance, month_keys, "left")
             .withColumn("rolling_distance_available", F.col("rolling_historical_distance_km").isNotNull().cast("int"))
             .withColumn("rolling_historical_distance_km", F.coalesce(
                 F.col("rolling_historical_distance_km"), F.col("estimated_distance_km"))))
    frame = (frame.join(duration, duration_keys, "left")
             .withColumn("rolling_duration_available", F.col("rolling_historical_duration").isNotNull().cast("int"))
             .fillna({"rolling_historical_duration": 0.0}))
    # Transform with saved training mappings. No test categories are fitted.
    frame = assembler.transform(preprocessor.transform(frame))
    return (frame.select("features", "duration_seconds",
                         F.date_format(timestamp, "yyyy-MM").alias("test_month"))
            .repartition(partitions))


def evaluate_rows(rows, model, width, batch_size, expected_months=None):
    """Stream dense float32 vectors, preserving every explicit zero."""
    overall = Metrics()
    monthly = {month: Metrics() for month in (expected_months or EXPECTED_MONTHS)}
    features = np.empty((batch_size, width), dtype=np.float32)
    targets = np.empty(batch_size, dtype=np.float32)
    months = np.empty(batch_size, dtype="U7")
    used = 0
    next_progress = 250_000

    def consume(size):
        nonlocal next_progress
        predictions = model.predict(features[:size])
        overall.update(targets[:size], predictions)
        for month, accumulator in monthly.items():
            mask = months[:size] == month
            accumulator.update(targets[:size][mask], predictions[mask])
        if overall.n >= next_progress:
            print(f"Predicted {overall.n:,} test trips", flush=True)
            next_progress = (overall.n // 250_000 + 1) * 250_000

    for row in rows:
        values = np.asarray(row["features"].toArray(), dtype=np.float32)
        target = row["duration_seconds"]
        month = row["test_month"]
        if values.shape != (width,) or not np.isfinite(values).all():
            raise ValueError("Test features contain an invalid width or non-finite value.")
        if target is None or not np.isfinite(target) or month not in monthly:
            raise ValueError("Test target or month is invalid.")
        features[used], targets[used], months[used] = values, target, month
        used += 1
        if used == batch_size:
            consume(used)
            used = 0
    if used:
        consume(used)
    expected = expected_months or EXPECTED_MONTHS
    actual = {month: metric.n for month, metric in monthly.items()}
    if actual != expected or overall.n != sum(expected.values()):
        raise ValueError(f"Test population changed. Expected {expected}; observed {actual}.")
    return overall.result(), {month: metric.result() for month, metric in monthly.items()}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolve_path(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def validate_manifest(manifest, assembler, model):
    encoded = [c + "_encoded" for c in CATEGORICAL]
    order = NUMERIC + encoded
    required = {
        "configuration": "C - ROUTE WARMUP", "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL, "encoded_columns": encoded,
        "assembled_column_order": order, "input_dtype": "float32",
        "target": "duration_seconds", "reference_policy_2026": "frozen to 2026-01",
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Saved manifest differs at {key}; do not evaluate with this script.")
    if assembler.getInputCols() != order or assembler.getOutputCol() != "features":
        raise ValueError("Saved assembler differs from the selected feature order.")
    width = int(manifest["expanded_vector_dimensions"])
    if width != model.get_booster().num_features():
        raise ValueError("Saved model and preprocessing have different feature dimensions.")
    return width


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--best-report", type=Path, required=True,
                        help="The selected run's reports/xgboost/.../best_model.json")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--spark-partitions", type=int, default=128)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.n_jobs, args.spark_partitions) <= 0:
        parser.error("Batch size, jobs, and partitions must be positive.")
    root = args.project_root.expanduser().resolve()
    best_path = resolve_path(root, args.best_report)
    best = read_json(best_path)
    model_path = resolve_path(root, best["model_path"])
    preprocessing = resolve_path(root, best["preprocessing_directory"])
    required_paths = [root / p for p in INPUTS] + [model_path,
        preprocessing / "categorical_preprocessor", preprocessing / "vector_assembler",
        preprocessing / "feature_manifest.json"]
    missing = [str(p) for p in required_paths if not p.exists()]
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))
    manifest = read_json(preprocessing / "feature_manifest.json")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    model.set_params(device="cpu", n_jobs=args.n_jobs)
    rounds = model.get_booster().num_boosted_rounds()
    if rounds != int(best["best_round"]):
        raise ValueError("Selected report and model have different boosting round counts.")
    os.chdir(root)
    # Spark workers must use the same venv interpreter as this script.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import VectorAssembler
    spark = None
    try:
        spark = (SparkSession.builder.appName("XGBoost-V5-Full-Test-Evaluation")
                 .master("local[2]").config("spark.driver.memory", "4g")
                 .config("spark.sql.session.timeZone", "America/New_York")
                 .config("spark.sql.shuffle.partitions", str(args.spark_partitions))
                 .getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
        preprocessor = PipelineModel.load((preprocessing / "categorical_preprocessor").as_uri())
        assembler = VectorAssembler.load((preprocessing / "vector_assembler").as_uri())
        width = validate_manifest(manifest, assembler, model)
        print(f"Selected {best['trial']}: {rounds:,} trees, {width} dimensions", flush=True)
        print("Full test: 7,047,020 trips; August and September 2026", flush=True)
        print("Reusing saved preprocessing; CPU batch predictions; no training.", flush=True)
        frame = prepare_test(spark, root, preprocessor, assembler, args.spark_partitions)
        overall, monthly = evaluate_rows(
            frame.toLocalIterator(prefetchPartitions=False), model, width, args.batch_size)
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != model_hash:
            raise ValueError("Model file changed during evaluation; report not saved.")
        report = {
            "experiment": "Fixed XGBoost V5 grid winner - full chronological test",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "trial": best["trial"], "parameters": best["parameters"],
            "saved_boosting_rounds": rounds, "model_path": str(model_path),
            "model_sha256": model_hash, "preprocessing_directory": str(preprocessing),
            "best_report": str(best_path), "expanded_dimensions": width,
            "train_rows": manifest.get("train_rows"),
            "validation_rows": manifest.get("validation_rows"),
            "selected_validation_scores": best["validation"],
            "test_period": "2026-08-01 inclusive through 2026-10-01 exclusive",
            "reference_policy_2026": "frozen to 2026-01",
            "prediction_device": "cpu", "batch_size": args.batch_size,
            "test": overall, "test_by_month": monthly,
            "recorded_ridge_test": RIDGE_TEST,
            "test_xgboost_minus_recorded_ridge": {
                key: overall[key] - value for key, value in RIDGE_TEST.items()},
            "comparison_note": "Historical ridge scores on the same full test population. "
                "Ridge used a 3% training sample; this XGBoost run used 6%. "
                "The difference is not an isolated comparison of algorithms.",
            "metrics_note": "Errors in seconds; targets cast to float32 as in training. "
                "Predictions are not clipped. Bias = prediction minus actual. "
                "Within-threshold metrics are fractions, using inclusive thresholds.",
            "versions": {"xgboost": xgb.__version__, "numpy": np.__version__, "spark": spark.version},
            "retrained": False,
        }
        suffix = datetime.now(timezone.utc).strftime("test_%Y%m%dT%H%M%S_") + uuid4().hex[:8]
        output = best_path.parent / suffix
        output.mkdir(parents=True, exist_ok=False)
        (output / "test_metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        with (output / "test_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["split"] + list(overall))
            writer.writeheader()
            for name, metrics in [("TEST_ALL", overall)] + list(monthly.items()):
                writer.writerow({"split": name, **metrics})
        print("\nTEST:", overall)
        for month, metrics in monthly.items():
            print(month + ":", metrics)
        print("\nXGBoost minus recorded ridge:", report["test_xgboost_minus_recorded_ridge"])
        print("Reports saved:", output)
    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()
