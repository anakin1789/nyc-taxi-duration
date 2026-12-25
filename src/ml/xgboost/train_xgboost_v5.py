"""First XGBoost experiment for the NYC taxi duration project.

Run from the project root:
    python src/ml/xgboost/train_xgboost_v5.py

Defaults to a 6% training sample, depth 5, up to 1,200 rounds, and CUDA.
Uses the selected ridge inputs and chronological split. Evaluates TRAIN and
VALIDATION only. Raw/Gold/reference files are never modified. Every run writes
new model and report directories. No taxi test metrics are computed here.

Spark prepares the original vectors; Python XGBoost trains locally on Windows.
Disk-backed float32 arrays preserve explicit zeros from Spark one-hot vectors.
This is not XGBoost external-memory training: training still requires RAM.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import xgboost as xgb


EXPECTED_VALIDATION_ROWS = 77_452
RIDGE_BASELINE = {
    "train": {"mae": 259.9968951138508, "mse": 168195.56428282356,
              "rmse": 410.11652524962165, "r2": 0.7488902471974308},
    "validation": {"mae": 269.83282007030425, "mse": 191334.19908034257,
                   "rmse": 437.4176483411964, "r2": 0.7280247111596205},
}
REFERENCE_PATHS = [
    "data/gold/trips_features_v4",
    "data/reference/zone_pair_distances_v4_2.csv",
    "data/reference/historical_traffic_monthly_v5",
    "data/reference/historical_traffic_rolling_v5",
    "data/reference/historical_distance_rolling_v5",
    "data/reference/historical_duration_rolling_v5",
]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def export_rows(rows, expected_rows, width, feature_path, label_path):
    """Stream rows into dense .npy arrays, including every zero-valued entry."""
    if expected_rows <= 0 or width <= 0:
        raise ValueError("The export must have positive row and feature counts.")
    feature_path, label_path = Path(feature_path), Path(label_path)
    features = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=np.float32, shape=(expected_rows, width)
    )
    labels = np.lib.format.open_memmap(
        label_path, mode="w+", dtype=np.float32, shape=(expected_rows,)
    )
    count = 0
    try:
        for row in rows:
            if count >= expected_rows:
                raise ValueError("Export received more rows than the baseline sample.")
            vector = row["features"]
            values = np.asarray(vector.toArray(), dtype=np.float32)
            label = row["duration_seconds"]
            if values.shape != (width,):
                raise ValueError(f"Feature width changed at row {count}.")
            if label is None or not np.isfinite(label) or not np.isfinite(values).all():
                raise ValueError(f"Non-finite feature or target at export row {count}.")
            features[count] = values
            labels[count] = label
            count += 1
            if count % 50_000 == 0:
                print(f"Exported {count:,}/{expected_rows:,} rows", flush=True)
        if count != expected_rows:
            raise ValueError(f"Expected {expected_rows:,} rows; exported {count:,}.")
    finally:
        features.flush()
        labels.flush()
        del features, labels
        gc.collect()
    return {"features": str(feature_path), "labels": str(label_path),
            "rows": count, "dimensions": width}


def export_frame(frame, expected_rows, width, directory, name):
    # Limiting partition size bounds toLocalIterator's driver-side row buffering.
    rows = frame.repartition(32).toLocalIterator(prefetchPartitions=False)
    return export_rows(
        rows, expected_rows, width,
        directory / f"{name}_X.npy", directory / f"{name}_y.npy"
    )


def numpy_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.ndim != 1 or predicted.shape != actual.shape or not len(actual):
        raise ValueError("Targets and predictions must have matching nonempty shapes.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite targets or predictions.")
    error = predicted - actual
    mse = float(np.mean(error * error))
    variance = float(np.var(actual))
    if variance <= 0:
        raise ValueError("R2 is undefined for a constant target.")
    return {"mae": float(np.mean(np.abs(error))), "mse": mse,
            "rmse": float(np.sqrt(mse)), "r2": float(1 - mse / variance)}


def make_model(args):
    # RMSE selects the boosting round, matching the ridge selection criterion.
    return xgb.XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        device=args.device,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        min_child_weight=10,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=1.0,
        max_bin=256,
        n_jobs=args.n_jobs,
        random_state=42,
        missing=np.nan,
        eval_metric=["mae", "rmse"],
        callbacks=[xgb.callback.EarlyStopping(
            rounds=100, metric_name="rmse", data_name="validation_1",
            maximize=False, save_best=True,
        )],
    )


def prepare_features(export_directory, model_directory, train_percent):
    from pyspark.sql import SparkSession, functions as F
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
    from pyspark import StorageLevel

    spark = None
    try:
        # =====================================================
        # 1. SPARK SESSION
        # =====================================================

        spark = (
            SparkSession.builder
            .appName("XGBoost-V5-Feature-Preparation")
            .master("local[2]")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.session.timeZone", "America/New_York")
            .getOrCreate()
        )

        spark.sparkContext.setLogLevel("WARN")

        # =====================================================
        # 2. LOAD DATA
        # =====================================================

        gold = spark.read.parquet(
            "data/gold/trips_features_v4"
        )

        distances = (
            spark.read
            .option("header", True)
            .csv("data/reference/zone_pair_distances_v4_2.csv")
            .select(
                F.col("PULocationID").cast("int").alias("PULocationID"),
                F.col("DOLocationID").cast("int").alias("DOLocationID"),
                F.col("manhattan_distance_km").cast("double"),
                F.col("effective_distance_km").cast("double")
            )
        )

        assert (
            distances.groupBy("PULocationID", "DOLocationID")
            .count()
            .filter("count > 1")
            .limit(1)
            .count()
        ) == 0, "Duplicate zone-pair keys!"

        # =====================================================
        # 3. CHRONOLOGICAL SPLIT + STABLE SAMPLING
        # =====================================================

        def stable_sample(df, threshold):
            return df.filter(
                F.pmod(
                    F.xxhash64(
                        "tpep_pickup_datetime",
                        "PULocationID",
                        "DOLocationID"
                    ),
                    F.lit(10000)
                ) < threshold
            )

        # Training: 2025, configurable stable sample (6% by default).
        training_threshold = int(round(train_percent * 100))
        train = stable_sample(
            gold.filter(
                F.col("tpep_pickup_datetime") < "2026-01-01"
            ),
            training_threshold
        )

        # Validation: Jan-Jul 2026, approximately 0.3%
        validation = stable_sample(
            gold.filter(
                (F.col("tpep_pickup_datetime") >= "2026-01-01") &
                (F.col("tpep_pickup_datetime") < "2026-08-01")
            ),
            30
        )

        # =====================================================
        # 4. ATTACH DISTANCE FEATURES
        # =====================================================

        def attach_distance_features(df):
            return (
                df.join(
                    F.broadcast(distances),
                    ["PULocationID", "DOLocationID"],
                    "left"
                )
                .fillna({
                    "manhattan_distance_km": 0.0,
                    "effective_distance_km": 0.0,
                    "historical_duration_by_route_time": 0.0
                })
            )

        train = attach_distance_features(train)
        validation = attach_distance_features(validation)

        # =====================================================
        # 5. FEATURE SELECTION
        # =====================================================

        numeric = [
            "pickup_hour",
            "is_weekend",
            "is_rush_hour",
            "hour_sin",
            "hour_cos",
            "is_cross_borough",
            "is_airport_pickup",
            "is_airport_dropoff",
            "estimated_distance_km",
            "distance_reference_missing",
            "is_same_zone",
            "distance_rush_hour_km",
            "historical_distance_km",
            "historical_distance_available",
            "historical_duration_by_route_time",
            "historical_duration_available",
            "manhattan_distance_km",
            "effective_distance_km"
        ]


        categorical = [
            "pickup_day_of_week",
            "PULocationID",
            "DOLocationID",
            "pickup_borough",
            "dropoff_borough"
        ]

        indexed = [c + "_idx" for c in categorical]
        encoded = [c + "_encoded" for c in categorical]

        features = numeric + encoded

        # Prevent target leakage
        forbidden = {
            "duration_seconds",
            "trip_distance",
            "tpep_dropoff_datetime",
            "suspicious_distance",
            "extreme_distance",
            "unrealistic_speed"
        }

        assert forbidden.isdisjoint(features)

        # =====================================================
        # 6. FIT PREPROCESSING ON TRAINING ONLY
        # =====================================================

        preprocessor = Pipeline(stages=[
            StringIndexer(
                inputCols=categorical,
                outputCols=indexed,
                handleInvalid="keep"
            ),
            OneHotEncoder(
                inputCols=indexed,
                outputCols=encoded,
                handleInvalid="keep"
            )
        ]).fit(train)

        train_ready = (
            preprocessor.transform(train)
            .persist(StorageLevel.DISK_ONLY)
        )

        val_ready = (
            preprocessor.transform(validation)
            .persist(StorageLevel.DISK_ONLY)
        )

        expected_train_rows = train_ready.count()
        print("\nTraining sample percent:", training_threshold / 100.0)
        print("Training rows:", expected_train_rows)
        print("Validation rows:", val_ready.count())

        # =====================================================
        # 7. PRECISE TEMPORAL FEATURES
        # =====================================================

        import math

        def add_precise_time(df):

            timestamp = F.col("tpep_pickup_datetime")

            return (
                df.withColumn(
                    "pickup_hour_precise",
                    F.hour(timestamp)
                    + F.minute(timestamp) / 60.0
                    + F.second(timestamp) / 3600.0
                )
                .withColumn(
                    "hour_sin_precise",
                    F.sin(
                        2 * math.pi *
                        F.col("pickup_hour_precise") / 24
                    )
                )
                .withColumn(
                    "hour_cos_precise",
                    F.cos(
                        2 * math.pi *
                        F.col("pickup_hour_precise") / 24
                    )
                )
            )


        train_temporal = add_precise_time(train_ready)
        val_temporal = add_precise_time(val_ready)

        print("\n=== PRECISE TIME EXAMPLES ===")

        train_temporal.select(
            "tpep_pickup_datetime",
            "pickup_hour",
            "pickup_hour_precise",
            "hour_sin_precise",
            "hour_cos_precise"
        ).show(10, truncate=False)



        # =====================================================
        # 8. ORIGINAL AND ROLLING HISTORICAL REFERENCES
        # =====================================================

        TRAFFIC_KEYS = [
            "traffic_reference_month", "traffic_day", "time_interval"
        ]
        DISTANCE_KEYS = [
            "traffic_reference_month", "PULocationID", "DOLocationID"
        ]
        DURATION_KEYS = DISTANCE_KEYS + ["rolling_time_bin"]

        INDEX_COLUMNS = [
            "daily_traffic_index",
            "day_type_traffic_index",
            "weekly_traffic_index"
        ]


        def assert_unique(reference, keys, name):
            duplicates = (
                reference.groupBy(*keys).count()
                .filter(F.col("count") > 1).limit(1).count()
            )
            assert duplicates == 0, f"{name}: duplicate reference keys!"


        def load_traffic_reference(path, prefix=""):
            return spark.read.parquet(path).select(
                F.col("target_month").cast("string").alias(
                    "traffic_reference_month"
                ),
                F.col("day_of_week").alias("traffic_day"),
                "time_interval",
                *[F.col(c).alias(prefix + c) for c in INDEX_COLUMNS]
            )


        # A. Original V5 traffic reference (baseline)
        traffic_reference = load_traffic_reference(
            "data/reference/historical_traffic_monthly_v5"
        )

        # B. New rolling traffic reference
        rolling_traffic = load_traffic_reference(
            "data/reference/historical_traffic_rolling_v5", "rolling_"
        )

        # C. New rolling distance reference
        rolling_distance = (
            spark.read.parquet(
                "data/reference/historical_distance_rolling_v5"
            )
            .filter(F.col("historical_trip_count") >= 30)
            .select(
                F.col("target_month").cast("string").alias(
                    "traffic_reference_month"
                ),
                "PULocationID",
                "DOLocationID",
                F.col("historical_distance_km").alias(
                    "rolling_historical_distance_km"
                )
            )
        )

        # D. New rolling duration reference
        rolling_duration = (
            spark.read.parquet(
                "data/reference/historical_duration_rolling_v5"
            )
            .filter(F.col("historical_duration_count") >= 30)
            .select(
                F.col("target_month").cast("string").alias(
                    "traffic_reference_month"
                ),
                "PULocationID",
                "DOLocationID",
                F.col("time_bin").alias("rolling_time_bin"),
                F.col("historical_duration_by_route_time").alias(
                    "rolling_historical_duration"
                )
            )
        )

        assert_unique(traffic_reference, TRAFFIC_KEYS, "Original traffic")
        assert_unique(rolling_traffic, TRAFFIC_KEYS, "Rolling traffic")
        assert_unique(rolling_distance, DISTANCE_KEYS, "Rolling distance")
        assert_unique(rolling_duration, DURATION_KEYS, "Rolling duration")


        # =====================================================
        # 8.1. ADD TIME KEYS AND JOIN HISTORICAL REFERENCES
        # =====================================================

        def add_historical_features(df):
            timestamp = F.col("tpep_pickup_datetime")

            # Keep 2026 references frozen at January 2026.
            df = (
                df.withColumn(
                    "traffic_reference_month",
                    F.when(F.year(timestamp) >= 2026, F.lit("2026-01"))
                    .otherwise(F.date_format(timestamp, "yyyy-MM"))
                )
                .withColumn("traffic_day", F.dayofweek(timestamp))
                .withColumn(
                    "time_interval",
                    F.floor((F.hour(timestamp) * 60 + F.minute(timestamp)) / 15)
                    .cast("int")
                )
                .withColumn(
                    "rolling_time_bin", F.floor(F.hour(timestamp) / 4).cast("int")
                )
            )

            # Original traffic features: preserve the baseline fallback.
            df = df.join(F.broadcast(traffic_reference), TRAFFIC_KEYS, "left")
            df = df.withColumn(
                "traffic_history_available",
                F.col("weekly_traffic_index").isNotNull().cast("int")
            ).fillna({c: 1.0 for c in INDEX_COLUMNS})
            df = df.withColumn(
                "distance_traffic_interaction",
                F.col("estimated_distance_km") * F.col("weekly_traffic_index")
            )

            # Rolling traffic features.
            df = df.join(F.broadcast(rolling_traffic), TRAFFIC_KEYS, "left")
            df = df.withColumn(
                "rolling_traffic_available",
                F.col("rolling_weekly_traffic_index").isNotNull().cast("int")
            ).fillna({"rolling_" + c: 1.0 for c in INDEX_COLUMNS})
            df = df.withColumn(
                "rolling_distance_traffic_interaction",
                F.col("estimated_distance_km") * F.col("rolling_weekly_traffic_index")
            )

            # Rolling distance: fall back to the estimated (Haversine) distance.
            # Let Spark choose the join strategy for the larger route tables.
            df = df.join(rolling_distance, DISTANCE_KEYS, "left")
            df = df.withColumn(
                "rolling_distance_available",
                F.col("rolling_historical_distance_km").isNotNull().cast("int")
            ).withColumn(
                "rolling_historical_distance_km",
                F.coalesce(
                    F.col("rolling_historical_distance_km"),
                    F.col("estimated_distance_km")
                )
            )

            # Rolling duration: zero imputation plus an availability flag.
            df = df.join(rolling_duration, DURATION_KEYS, "left")
            df = df.withColumn(
                "rolling_duration_available",
                F.col("rolling_historical_duration").isNotNull().cast("int")
            ).fillna({"rolling_historical_duration": 0.0})

            return df


        # =====================================================
        # 8.2. SELECT THE RIDGE BASELINE FEATURE SET
        # =====================================================

        replacements = {
            "pickup_hour": "pickup_hour_precise",
            "hour_sin": "hour_sin_precise",
            "hour_cos": "hour_cos_precise"
        }

        baseline_numeric = [
            replacements.get(c, c) for c in numeric if c != "is_weekend"
        ]
        baseline_encoded = encoded.copy()

        statistical = [
            "daily_traffic_index",
            "day_type_traffic_index",
            "weekly_traffic_index",
            "distance_traffic_interaction",
            "traffic_history_available"
        ]

        # Best hybrid configuration: 22 numeric + 5 encoded inputs.
        hybrid_numeric = baseline_numeric + statistical

        traffic_replacements = {
            "daily_traffic_index": "rolling_daily_traffic_index",
            "day_type_traffic_index": "rolling_day_type_traffic_index",
            "weekly_traffic_index": "rolling_weekly_traffic_index",
            "distance_traffic_interaction": "rolling_distance_traffic_interaction",
            "traffic_history_available": "rolling_traffic_available"
        }

        route_replacements = {
            "historical_distance_km": "rolling_historical_distance_km",
            "historical_distance_available": "rolling_distance_available",
            "historical_duration_by_route_time": "rolling_historical_duration",
            "historical_duration_available": "rolling_duration_available"
        }


        def replace_features(columns, mapping):
            return [mapping.get(c, c) for c in columns]


        # Model C was selected using validation MSE only.
        experiments = [
            (
                "C - ROUTE WARMUP",
                replace_features(hybrid_numeric, route_replacements),
                baseline_encoded
            )
        ]

        # Keep only the columns used by at least one experiment, plus the label
        # and reference month for diagnostics. This reduces the disk cache size.
        required_columns = list(dict.fromkeys(
            ["duration_seconds", "traffic_reference_month",
             "historical_distance_available", "historical_duration_available",
             "rolling_distance_available", "rolling_duration_available",
             "traffic_history_available", "rolling_traffic_available"] +
            [c for _, nums, encs in experiments for c in nums + encs]
        ))

        for name, nums, encs in experiments:
            selected = nums + encs
            assert len(selected) == 27, f"{name}: unexpected feature count!"
            assert len(set(selected)) == len(selected), f"{name}: duplicate predictors!"
            assert forbidden.isdisjoint(selected), f"{name}: forbidden feature!"


        # =====================================================
        # 8.3. INTEGRATE AND CACHE THE SAMPLED DATASETS
        # =====================================================

        train_temporal = (
            add_historical_features(train_temporal)
            .select(*required_columns)
            .persist(StorageLevel.DISK_ONLY)
        )

        val_temporal = (
            add_historical_features(val_temporal)
            .select(*required_columns)
            .persist(StorageLevel.DISK_ONLY)
        )

        coverage_pairs = [
            ("historical_distance_available", "old_distance_coverage"),
            ("rolling_distance_available", "new_distance_coverage"),
            ("historical_duration_available", "old_duration_coverage"),
            ("rolling_duration_available", "new_duration_coverage"),
            ("traffic_history_available", "old_traffic_coverage"),
            ("rolling_traffic_available", "new_traffic_coverage")
        ]

        for name, dataset, expected_count in [
            ("TRAIN", train_temporal, expected_train_rows),
            ("VALIDATION", val_temporal, 77452)
        ]:
            print(f"\n=== {name} WARM-UP COVERAGE ===")
            summary = dataset.agg(
                F.count("*").alias("rows"),
                *[F.avg(c).alias(alias) for c, alias in coverage_pairs]
            ).first()

            print("Rows:", summary["rows"])
            for _, alias in coverage_pairs:
                print(f"{alias}: {summary[alias]:.6f} ({summary[alias]:.2%})")

            assert summary["rows"] == expected_count, (
                f"{name}: sample size changed!"
            )
            assert summary["new_traffic_coverage"] == 1.0, (
                f"{name}: missing rolling traffic reference!"
            )

        # Check January specifically, not just overall coverage.
        print("\n=== JANUARY 2025 TRAINING COVERAGE ===")
        train_temporal.filter(
            F.col("traffic_reference_month") == "2025-01"
        ).agg(
            F.count("*").alias("rows"),
            *[F.avg(c).alias(alias) for c, alias in coverage_pairs]
        ).show(vertical=True, truncate=False)

        # Final joined caches have been materialized. Release upstream caches.
        train_ready.unpersist()
        val_ready.unpersist()



        name, selected_numeric, selected_encoded = experiments[0]
        selected_features = selected_numeric + selected_encoded
        assert len(selected_numeric) == 22 and len(selected_encoded) == 5
        assembler = VectorAssembler(inputCols=selected_features, outputCol="features")
        training_frame = assembler.transform(train_temporal).select("features", "duration_seconds")
        validation_frame = assembler.transform(val_temporal).select("features", "duration_seconds")
        first = training_frame.first()
        if first is None:
            raise ValueError("The training sample is empty.")
        width = first["features"].size
        estimated_bytes = (expected_train_rows + EXPECTED_VALIDATION_ROWS) * (width + 1) * 4
        free_bytes = shutil.disk_usage(export_directory).free
        print(f"Expanded vector dimensions: {width:,}", flush=True)
        print(f"Temporary dense export: approximately {estimated_bytes / 2**30:.2f} GiB", flush=True)
        if free_bytes < estimated_bytes + 2 * 2**30:
            raise OSError("Insufficient free disk space for export plus a 2 GiB reserve.")

        # Save fitted category mappings and assembly order for future inference.
        # They require the same historical/temporal feature-building transformations.
        preprocessor.write().save((model_directory / "categorical_preprocessor").as_uri())
        assembler.write().save((model_directory / "vector_assembler").as_uri())
        manifest = {
            "configuration": name,
            "numeric_features": selected_numeric,
            "categorical_features": categorical,
            "encoded_columns": selected_encoded,
            "assembled_column_order": selected_features,
            "expanded_vector_dimensions": width,
            "input_dtype": "float32",
            "representation": "dense; zeros preserved; NaN is the missing marker",
            "target": "duration_seconds",
            "reference_paths": REFERENCE_PATHS,
            "reference_policy_2026": "frozen to 2026-01",
            "train_period": f"2025; stable approximately {training_threshold / 100.0:g}% sample",
            "validation_period": "2026-01 through 2026-07; stable approximately 0.3% sample",
            "train_sample_percent": training_threshold / 100.0,
            "train_hash_threshold": training_threshold,
            "train_rows": expected_train_rows,
            "validation_rows": EXPECTED_VALIDATION_ROWS,
            "spark_version": spark.version,
            "inference_note": "Recreate temporal and historical features before the saved categorical preprocessor and assembler.",
        }
        write_json(model_directory / "feature_manifest.json", manifest)
        print("Exporting TRAIN", flush=True)
        training_export = export_frame(training_frame, expected_train_rows, width, export_directory, "train")
        print("Exporting VALIDATION", flush=True)
        validation_export = export_frame(validation_frame, EXPECTED_VALIDATION_ROWS, width, export_directory, "validation")
        train_temporal.unpersist()
        val_temporal.unpersist()
        return training_export, validation_export, manifest

    finally:
        if spark is not None:
            spark.stop()


def train_and_report(args, training_export, validation_export, manifest,
                     model_directory, report_directory):
    X_train = np.load(training_export["features"], mmap_mode="r")
    y_train = np.load(training_export["labels"], mmap_mode="r")
    X_validation = np.load(validation_export["features"], mmap_mode="r")
    y_validation = np.load(validation_export["labels"], mmap_mode="r")
    try:
        model = make_model(args)
        model.set_params(**getattr(args, "grid_params", {}))
        print("\nTraining XGBoost; validation_0=TRAIN, validation_1=VALIDATION", flush=True)
        model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_validation, y_validation)],
            verbose=25,
        )
        model.get_booster().set_param({"device": "cpu"})

        scores = {
            "train": numpy_metrics(y_train, model.predict(X_train)),
            "validation": numpy_metrics(y_validation, model.predict(X_validation)),
        }
        for partition, metrics in scores.items():
            print(f"\n{partition.upper()}: {metrics}")

        difference = {
            metric: scores["validation"][metric] - RIDGE_BASELINE["validation"][metric]
            for metric in ["mae", "mse", "rmse", "r2"]
        }
        model_path = model_directory / "xgboost_v5.json"
        model.save_model(model_path)
        report = {
            "experiment": "XGBoost V5 - ridge feature baseline",
            "feature_configuration": manifest["configuration"],
            "train_rows": training_export["rows"],
            "train_sample_percent": manifest["train_sample_percent"],
            "prediction_device": "cpu",
            "validation_rows": validation_export["rows"],
            "expanded_dimensions": manifest["expanded_vector_dimensions"],
            "xgboost_version": xgb.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "parameters": {key: model.get_params()[key] for key in [
                "objective", "tree_method", "device", "n_estimators", "max_depth",
                "learning_rate", "min_child_weight", "subsample", "colsample_bytree",
                "reg_lambda", "max_bin", "n_jobs", "random_state", "eval_metric"
            ]},
            "early_stopping": {"rounds": 100, "metric": "validation RMSE", "save_best": True},
            "best_iteration_zero_based": int(model.best_iteration),
            "saved_boosting_rounds": model.get_booster().num_boosted_rounds(),
            "scores": scores,
            "recorded_ridge_baseline": RIDGE_BASELINE,
            "validation_xgboost_minus_ridge": difference,
            "baseline_note": (
                "Historical ridge metrics used a 3% training sample (1,427,665 rows) "
                "and the same 77,452-row validation sample. Ridge is not retrained here. "
                "A larger training sample changes the data as well as the algorithm."
            ),
            "test_evaluated": False,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_path": str(model_path),
        }
        write_json(report_directory / "metrics.json", report)
        write_json(report_directory / "learning_history.json", model.evals_result())
        fields = ["model", "partition", "mae", "mse", "rmse", "r2"]
        with (report_directory / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for label, results in [("ridge_recorded", RIDGE_BASELINE), ("xgboost", scores)]:
                for partition, metrics in results.items():
                    writer.writerow({"model": label, "partition": partition, **metrics})
        print(f"\nBest boosting round: {model.best_iteration + 1}")
        print("Validation differences (XGBoost minus recorded ridge):", difference)
        print("Lower MAE/RMSE and higher R2 indicate improvement.")
        print("Model saved:", model_path)
        print("Reports saved:", report_directory)
        print("The August-September 2026 test evaluation was not performed.")
        return report
    finally:
        # Release file handles before cleaning temporary files on Windows.
        del X_train, y_train, X_validation, y_validation
        gc.collect()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--train-percent", type=float, default=6.0,
                        help="Stable percentage of 2025 training trips (default: 6).")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--n-estimators", type=int, default=1200)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--keep-export", action="store_true",
                        help="Keep temporary .npy arrays for diagnostics (several GiB).")
    args = parser.parse_args(argv)
    if not 0.01 <= args.train_percent <= 100.0:
        parser.error("Training percentage must be between 0.01 and 100.")
    if min(args.n_estimators, args.max_depth, args.n_jobs) <= 0 or not 0 < args.learning_rate <= 1:
        parser.error("Tree count, depth and jobs must be positive; learning rate must be in (0, 1].")
    return args


def train_grid(args, training, validation, manifest,
               model_directory, report_directory):
    from copy import copy
    from sklearn.model_selection import ParameterGrid

    grid = {
        "max_depth": [4, 5, 6],
        "learning_rate": [0.03, 0.05],
        "n_estimators": [2400],
        "min_child_weight": [10],
        "reg_lambda": [1.0],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
        "max_bin": [256],
    }

    results = []
    configurations = list(ParameterGrid(grid))

    for number, parameters in enumerate(configurations, 1):
        trial = f"trial_{number:02d}"
        trial_args = copy(args)
        trial_args.grid_params = parameters

        trial_models = model_directory / trial
        trial_reports = report_directory / trial
        trial_models.mkdir()
        trial_reports.mkdir()

        print(f"\nTRIAL {number}/{len(configurations)}: {parameters}",
              flush=True)

        report = train_and_report(
            trial_args, training, validation, manifest,
            trial_models, trial_reports
        )

        results.append({
            "trial": trial,
            "parameters": parameters,
            "best_round": report["saved_boosting_rounds"],
            "validation": report["scores"]["validation"],
            "model_path": report["model_path"],
            "preprocessing_directory": str(model_directory),
        })

        results.sort(key=lambda item: item["validation"]["rmse"])
        write_json(report_directory / "grid_results.json", results)
        write_json(report_directory / "best_model.json", results[0])
        gc.collect()

    print("\nBEST TESTED CONFIGURATION:")
    print(json.dumps(results[0], indent=2))
    return results[0]

def main(argv=None):
    args = parse_args(argv)
    root = args.project_root.expanduser().resolve()
    missing = [relative for relative in REFERENCE_PATHS if not (root / relative).exists()]
    if missing:
        raise SystemExit("Run from the project root containing data/. Missing inputs:\n" + "\n".join(missing))
    os.chdir(root)
    cache_parent = root / "data" / "ml_cache"
    cache_parent.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_") + uuid4().hex[:8]
    model_directory = root / "models" / "xgboost" / run_id
    report_directory = root / "reports" / "xgboost" / run_id
    model_directory.mkdir(parents=True, exist_ok=False)
    report_directory.mkdir(parents=True, exist_ok=False)
    export_directory = Path(tempfile.mkdtemp(prefix="xgb_v5_", dir=cache_parent))
    print("XGBoost version:", xgb.__version__)
    print("Model directory:", model_directory)
    try:
        training, validation, manifest = prepare_features(export_directory, model_directory, args.train_percent)
        gc.collect()
        train_grid(args, training, validation, manifest, model_directory, report_directory)
    finally:
        if args.keep_export:
            print("Export retained:", export_directory)
        else:
            # Remove only this run's temporary export, never source datasets.
            shutil.rmtree(export_directory)


if __name__ == "__main__":
    main()
