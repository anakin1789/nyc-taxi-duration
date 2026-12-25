import argparse
import gc
import math
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb
import evaluate_xgboost_v5_test as common
import train_xgboost_v5 as base

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
)


FOLDS = [
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
    ("2025-11-01", "2026-01-01"),
]

EXTRA = [
    "hourly_historical_duration",
    "hourly_duration_available",
]

HOURLY = "data/reference/historical_duration_hourly_v6"

CATEGORIES = common.CATEGORICAL
ENCODED = [c + "_encoded" for c in CATEGORIES]

BASE_ORDER = common.NUMERIC + ENCODED
FULL_ORDER = BASE_ORDER + EXTRA


def load_references(spark, root):
    route = ["PULocationID", "DOLocationID"]
    monthly = ["reference_month"] + route

    traffic_keys = [
        "reference_month",
        "traffic_day",
        "time_interval",
    ]

    duration_keys = monthly + ["rolling_time_bin"]
    hourly_keys = monthly + ["pickup_hour", "day_type"]

    indices = [
        "daily_traffic_index",
        "day_type_traffic_index",
        "weekly_traffic_index",
    ]

    def read(path):
        return (
            spark.read.parquet(str(root / path))
            .withColumn(
                "reference_month",
                F.col("target_month").cast("string"),
            )
        )

    geometry = (
        spark.read.option("header", True)
        .csv(str(root / common.INPUTS[1]))
        .select(
            *[F.col(c).cast("int").alias(c) for c in route],
            F.col("manhattan_distance_km").cast("double"),
            F.col("effective_distance_km").cast("double"),
        )
    )

    traffic = (
        read(common.INPUTS[2])
        .withColumnRenamed("day_of_week", "traffic_day")
        .select(*traffic_keys, *indices)
    )

    distance = (
        read(common.INPUTS[3])
        .filter("historical_trip_count >= 30")
        .select(
            *monthly,
            F.col("historical_distance_km")
            .alias("rolling_historical_distance_km"),
        )
    )

    duration = (
        read(common.INPUTS[4])
        .filter("historical_duration_count >= 30")
        .withColumnRenamed("time_bin", "rolling_time_bin")
        .select(
            *duration_keys,
            F.col("historical_duration_by_route_time")
            .alias("rolling_historical_duration"),
        )
    )

    hourly = (
        read(HOURLY)
        .filter("hourly_trip_count >= 30")
        .select(*hourly_keys, EXTRA[0])
    )

    expected = {
        f"2025-{m:02d}" for m in range(1, 13)
    }

    references = [
        (geometry, route),
        (traffic, traffic_keys),
        (distance, monthly),
        (duration, duration_keys),
        (hourly, hourly_keys),
    ]

    for i, (table, keys) in enumerate(references):
        common.assert_unique(
            table, keys, f"Reference {i}"
        )

        if i:
            months = {
                r[0]
                for r in table.select(
                    "reference_month"
                ).distinct().collect()
            }

            required = (
                expected - {"2025-01"}
                if i == 1 else expected
            )

            if not required.issubset(months):
                raise ValueError(
                    f"Reference {i} missing months: "
                    f"{required - months}"
                )

    return references, indices


def enrich(
    frame,
    references,
    indices,
    frozen_month=None,
    extra_columns=(),
):
    t = F.col("tpep_pickup_datetime")

    month = (
        F.lit(frozen_month)
        if frozen_month
        else F.date_format(t, "yyyy-MM")
    )

    frame = (
        frame.withColumn("reference_month", month)
        .withColumn("pickup_hour", F.hour(t))
        .withColumn(
            "pickup_hour_precise",
            F.hour(t) + F.minute(t)/60 + F.second(t)/3600,
        )
        .withColumn(
            "hour_sin_precise",
            F.sin(2*math.pi*F.col("pickup_hour_precise")/24),
        )
        .withColumn(
            "hour_cos_precise",
            F.cos(2*math.pi*F.col("pickup_hour_precise")/24),
        )
        .withColumn("traffic_day", F.dayofweek(t))
        .withColumn(
            "time_interval",
            F.floor(
                (F.hour(t)*60 + F.minute(t))/15
            ).cast("int"),
        )
        .withColumn(
            "rolling_time_bin",
            F.floor(F.hour(t)/4).cast("int"),
        )
        .withColumn(
            "day_type",
            F.when(
                F.dayofweek(t).isin(1, 7),
                "Weekend",
            ).otherwise("Weekday"),
        )
    )

    for i, (table, keys) in enumerate(references):
        if frozen_month and i:
            table = table.filter(
                F.col("reference_month") == frozen_month
            )

        frame = frame.join(
            F.broadcast(table) if i < 2 else table,
            keys,
            "left",
        )

    return (
        frame.fillna({
            "manhattan_distance_km": 0.0,
            "effective_distance_km": 0.0,
        })
        .withColumn(
            "traffic_history_available",
            F.col("weekly_traffic_index")
            .isNotNull().cast("int"),
        )
        .fillna({c: 1.0 for c in indices})
        .withColumn(
            "distance_traffic_interaction",
            F.col("estimated_distance_km")
            * F.col("weekly_traffic_index"),
        )
        .withColumn(
            "rolling_distance_available",
            F.col("rolling_historical_distance_km")
            .isNotNull().cast("int"),
        )
        .withColumn(
            "rolling_historical_distance_km",
            F.coalesce(
                "rolling_historical_distance_km",
                "estimated_distance_km",
            ),
        )
        .withColumn(
            "rolling_duration_available",
            F.col("rolling_historical_duration")
            .isNotNull().cast("int"),
        )
        .fillna({
            "rolling_historical_duration": 0.0
        })
        .withColumn(
            EXTRA[1],
            F.col(EXTRA[0]).isNotNull().cast("int"),
        )
        .withColumn(
            EXTRA[0],
            F.coalesce(
                EXTRA[0],
                "rolling_historical_duration",
            ),
        )
        .select(
            "duration_seconds",
            *common.NUMERIC,
            *CATEGORIES,
            *EXTRA,
            *extra_columns,
        )
    )


def prepare_fold(
    root,
    cutoff,
    end,
    export,
    models,
    train_threshold,
    saved_preprocessing=None,
):
    spark = (
        SparkSession.builder
        .appName("Hourly-V6-CV")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config(
            "spark.sql.session.timeZone",
            "America/New_York",
        )
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    try:
        refs, indices = load_references(spark, root)

        cols = [
            "tpep_pickup_datetime",
            "duration_seconds",
        ] + CATEGORIES + [
            c for c in common.NUMERIC
            if c not in common.DERIVED
        ]

        gold = (
            spark.read.parquet(
                str(root / common.INPUTS[0])
            ).select(*cols)
        )

        t = F.col("tpep_pickup_datetime")

        # Prevent training trips from crossing
        # the validation cutoff.

        train_end = (
            datetime.fromisoformat(cutoff)
            - timedelta(hours=3)
        ).isoformat(sep=" ")

        h = F.pmod(
            F.xxhash64(
                "tpep_pickup_datetime",
                "PULocationID",
                "DOLocationID",
            ),
            F.lit(10000),
        )

        train_raw = gold.filter(
            (t >= "2025-01-01")
            & (t < train_end)
            & (h < train_threshold)
        )

        val_raw = gold.filter(
            (t >= cutoff)
            & (t < end)
            & (h < 30)
        )

        train = enrich(
            train_raw,
            refs,
            indices,
        ).persist(StorageLevel.DISK_ONLY)

        val = enrich(
            val_raw,
            refs,
            indices,
            cutoff[:7],
        ).persist(StorageLevel.DISK_ONLY)

        info = {}

        for label, raw, frame in [
            ("train", train_raw, train),
            ("validation", val_raw, val),
        ]:
            stat = frame.agg(
                F.count("*").alias("rows"),
                F.avg(EXTRA[1]).alias("hourly_coverage"),
            ).first().asDict()

            if (
                not stat["rows"]
                or stat["rows"] != raw.count()
            ):
                raise ValueError(
                    f"{label}: empty split or join changed row count"
                )

            info[label] = stat

            print(label, stat, flush=True)

        # ==========================================
        # CREATE OR REUSE PREPROCESSING
        # ==========================================

        if saved_preprocessing is None:
            indexed = [
                c + "_idx" for c in CATEGORIES
            ]

            pipeline = Pipeline(stages=[
                StringIndexer(
                    inputCols=CATEGORIES,
                    outputCols=indexed,
                    handleInvalid="keep",
                ),
                OneHotEncoder(
                    inputCols=indexed,
                    outputCols=ENCODED,
                    handleInvalid="keep",
                ),
            ]).fit(train)

            assembler = VectorAssembler(
                inputCols=FULL_ORDER,
                outputCol="features",
            )

        else:
            pipeline = PipelineModel.load(
                (
                    saved_preprocessing
                    / "categorical_preprocessor"
                ).as_uri()
            )

            assembler = VectorAssembler.load(
                (
                    saved_preprocessing
                    / "hourly_assembler"
                ).as_uri()
            )

            if assembler.getInputCols() != FULL_ORDER:
                raise ValueError(
                    "Saved feature order differs."
                )

            print(
                "Reusing saved XGBoost preprocessing.",
                flush=True,
            )

        train_frame = assembler.transform(
            pipeline.transform(train)
        ).select("features", "duration_seconds")

        val_frame = assembler.transform(
            pipeline.transform(val)
        ).select("features", "duration_seconds")

        width = train_frame.first().features.size

        required = (
            sum(s["rows"] for s in info.values())
            * (width + 1) * 4
        )

        if (
            shutil.disk_usage(export).free
            < required + 2 * 2**30
        ):
            raise OSError(
                "Insufficient temporary disk space."
            )

        pipeline.write().save(
            (models / "categorical_preprocessor").as_uri()
        )

        assembler.write().save(
            (models / "hourly_assembler").as_uri()
        )

        VectorAssembler(
            inputCols=BASE_ORDER,
            outputCol="features",
        ).write().save(
            (models / "baseline_assembler").as_uri()
        )

        info["expanded_dimensions"] = {
            "baseline": width - 2,
            "hourly": width,
        }

        info["cutoff"] = cutoff
        info["end"] = end
        info["training_end_exclusive"] = train_end

        base.write_json(
            models / "feature_manifest.json",
            info,
        )

        a = base.export_frame(
            train_frame,
            info["train"]["rows"],
            width,
            export,
            "train",
        )

        b = base.export_frame(
            val_frame,
            info["validation"]["rows"],
            width,
            export,
            "validation",
        )

        return a, b, info

    finally:
        spark.stop()


def fit_fold(
    training,
    validation,
    models,
    device,
    pooled,
    rounds=202,
):
    X = np.load(training["features"], mmap_mode="r")
    y = np.load(training["labels"], mmap_mode="r")

    V = np.load(validation["features"], mmap_mode="r")
    target = np.load(validation["labels"], mmap_mode="r")

    results = {}

    try:
        for name in ("baseline", "hourly"):

            width = X.shape[1] - (
                2 if name == "baseline" else 0
            )

            params = dict(
                objective="reg:absoluteerror",
                tree_method="hist",
                device=device,
                n_estimators=rounds,
                max_depth=6,
                learning_rate=0.05,
                min_child_weight=10,
                subsample=1.0,
                colsample_bytree=1.0,
                reg_lambda=1.0,
                max_bin=256,
                n_jobs=2,
                random_state=42,
            )

            model = xgb.XGBRegressor(**params)

            try:
                print(
                    f"Training {name}: {width} dimensions",
                    flush=True,
                )

                model.fit(X[:, :width], y)

                model.get_booster().set_param({
                    "device": "cpu",
                    "nthread": 2,
                })

                p = model.predict(V[:, :width])

                score = common.Metrics()

                score.update(target, p)
                pooled[name].update(target, p)

                results[name] = score.result()

                model.save_model(
                    models / f"{name}.json"
                )

                print(
                    name,
                    results[name],
                    flush=True,
                )

            finally:
                del model
                gc.collect()

        return results

    finally:
        del X, y, V, target
        gc.collect()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
    )

    args = parser.parse_args()

    root = Path.cwd().resolve()

    for path in common.INPUTS + [HOURLY]:
        if not (root / path).exists():
            raise SystemExit(
                f"Missing input: {path}"
            )

    manifest = common.read_json(
        root / HOURLY / "_reference_manifest.json"
    )

    if manifest["minimum_observations"] != 30:
        raise ValueError(
            "Unexpected hourly reference minimum."
        )

    os.environ.setdefault(
        "PYSPARK_PYTHON", sys.executable
    )

    run = (
        datetime.now(timezone.utc)
        .strftime("hourly_cv_%Y%m%dT%H%M%S_")
        + uuid4().hex[:8]
    )

    reports = root / "reports" / "xgboost" / run
    models = root / "models" / "xgboost" / run
    cache = root / "data" / "ml_cache"

    reports.mkdir(parents=True)
    models.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)

    pooled = {
        name: common.Metrics()
        for name in ("baseline", "hourly")
    }

    results = []

    for number, (cutoff, end) in enumerate(FOLDS, 1):
        folder = models / f"fold_{number}"
        folder.mkdir()

        print(
            f"\nFOLD {number} — validation {cutoff} to {end}",
            flush=True,
        )

        with tempfile.TemporaryDirectory(
            prefix="hourly_cv_",
            dir=cache,
        ) as temp:

            a, b, info = prepare_fold(
                root,
                cutoff,
                end,
                Path(temp),
                folder,
                600,
            )

            scores = fit_fold(
                a,
                b,
                folder,
                args.device,
                pooled,
            )

        results.append(
            dict(
                fold=number,
                **info,
                scores=scores,
            )
        )

        base.write_json(
            reports / "fold_results.json",
            results,
        )

    overall = {
        name: metric.result()
        for name, metric in pooled.items()
    }

    base.write_json(
        reports / "cv_summary.json",
        dict(
            folds=results,
            pooled_validation=overall,
            objective="reg:absoluteerror",
            fixed_rounds=202,
            max_depth=6,
            learning_rate=0.05,
            train_percent=6.0,
            validation_percent=0.3,
            test_evaluated=False,
        ),
    )

    print("\nTIME-BASED CV SUMMARY")

    for name, score in overall.items():
        print(
            f"{name:10s} "
            f"MAE={score['mae']:.2f}s "
            f"RMSE={score['rmse']:.2f}s "
            f"R2={score['r2']:.5f}"
        )

    print(
        "MAE reduction:",
        overall["baseline"]["mae"]
        - overall["hourly"]["mae"],
        "seconds",
    )

    print("Reports:", reports)
    print("No 2026 validation or test evaluation.")


if __name__ == "__main__":
    main()