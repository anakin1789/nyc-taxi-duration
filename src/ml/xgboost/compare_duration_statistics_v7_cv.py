import gc
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb
import compare_hourly_v6_cv as cv

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
)


PREVIOUS_RUN = "hourly_cv_20261223T214026_c5a7b42e"

STATS = "data/reference/historical_duration_statistics_v7"

RECENT = [
    "recent_historical_duration_90d",
    "recent_duration_available",
    "recent_to_historical_duration_ratio",
]

VARIABILITY = [
    "historical_duration_p90",
    "historical_duration_iqr",
    "historical_trip_count",
]

RAW_STATS = RECENT[:2] + VARIABILITY

ORDERS = {
    "recent": cv.FULL_ORDER + RECENT,
    "variability": cv.FULL_ORDER + VARIABILITY,
    "both": cv.FULL_ORDER + RECENT + VARIABILITY,
}

EXPERIMENTS = ("recent", "both", "variability")


def load_references(spark, root):
    refs, indices = cv.load_references(spark, root)

    keys = [
        "reference_month",
        "PULocationID",
        "DOLocationID",
        "pickup_hour",
        "day_type",
    ]

    stats = (
        spark.read.parquet(str(root / STATS))
        .withColumn(
            "reference_month",
            F.col("target_month").cast("string"),
        )
        .select(*keys, *RAW_STATS)
    )

    cv.common.assert_unique(
        stats, keys, "V7 statistics"
    )

    return refs + [(stats, keys)], indices


def enrich(raw, refs, indices, frozen_month=None):
    frame = cv.enrich(
        raw,
        refs,
        indices,
        frozen_month,
        extra_columns=RAW_STATS,
    )

    return (
        frame.withColumn(
            "_stats_available",
            F.col("historical_trip_count")
            .isNotNull().cast("int"),
        )
        .fillna({
            "recent_duration_available": 0,
            "historical_trip_count": 0,
            "historical_duration_iqr": 0.0,
        })
        .withColumn(
            "recent_historical_duration_90d",
            F.coalesce(
                "recent_historical_duration_90d",
                "hourly_historical_duration",
            ),
        )
        .withColumn(
            "historical_duration_p90",
            F.coalesce(
                "historical_duration_p90",
                "hourly_historical_duration",
            ),
        )
        .withColumn(
            "recent_to_historical_duration_ratio",
            F.when(
                (F.col("recent_duration_available") == 1)
                & (F.col("hourly_historical_duration") > 0),

                F.col("recent_historical_duration_90d")
                / F.col("hourly_historical_duration"),

            ).otherwise(1.0),
        )
    )


def prepare_fold(root, old, export, folder):
    spark = (
        SparkSession.builder
        .appName("Duration-Statistics-CV-V7")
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

        common = cv.common

        cols = [
            "tpep_pickup_datetime",
            "duration_seconds",
        ] + cv.CATEGORIES + [
            c for c in common.NUMERIC
            if c not in common.DERIVED
        ]

        gold = (
            spark.read.parquet(
                str(root / common.INPUTS[0])
            ).select(*cols)
        )

        t = F.col("tpep_pickup_datetime")

        h = F.pmod(
            F.xxhash64(
                "tpep_pickup_datetime",
                "PULocationID",
                "DOLocationID",
            ),
            F.lit(10000),
        )

        training = gold.filter(
            (t >= "2025-01-01")
            & (t < old["training_end_exclusive"])
            & (h < 600)
        )

        validation = gold.filter(
            (t >= old["cutoff"])
            & (t < old["end"])
            & (h < 30)
        )

        train = enrich(
            training, refs, indices
        ).persist(StorageLevel.DISK_ONLY)

        val = enrich(
            validation,
            refs,
            indices,
            old["cutoff"][:7],
        ).persist(StorageLevel.DISK_ONLY)

        info = {}

        for name, frame in [
            ("train", train),
            ("validation", val),
        ]:
            summary = frame.agg(
                F.count("*").alias("rows"),

                F.avg("hourly_duration_available")
                .alias("hourly_coverage"),

                F.avg("recent_duration_available")
                .alias("recent_coverage"),

                F.sum(
                    F.when(
                        F.col("_stats_available")
                        != F.col("hourly_duration_available"),
                        1,
                    ).otherwise(0)
                ).alias("mismatched_groups"),

            ).first().asDict()

            if (
                summary["rows"] != old[name]["rows"]
                or abs(
                    summary["hourly_coverage"]
                    - old[name]["hourly_coverage"]
                ) > 1e-9
                or summary["mismatched_groups"]
            ):
                raise ValueError(
                    f"{name}: sample size or coverage changed."
                )

            info[name] = summary
            print(name, summary, flush=True)

        indexed = [
            c + "_idx" for c in cv.CATEGORIES
        ]

        pipeline = Pipeline(stages=[
            StringIndexer(
                inputCols=cv.CATEGORIES,
                outputCols=indexed,
                handleInvalid="keep",
            ),
            OneHotEncoder(
                inputCols=indexed,
                outputCols=cv.ENCODED,
                handleInvalid="keep",
            ),
        ]).fit(train)

        assembler = VectorAssembler(
            inputCols=ORDERS["both"],
            outputCol="features",
        )

        a = assembler.transform(
            pipeline.transform(train)
        ).select("features", "duration_seconds")

        b = assembler.transform(
            pipeline.transform(val)
        ).select("features", "duration_seconds")

        width = a.first().features.size

        baseline_width = old[
            "expanded_dimensions"
        ]["hourly"]

        if width != baseline_width + 6:
            raise ValueError("Unexpected feature dimensions.")

        required = (
            info["train"]["rows"]
            + info["validation"]["rows"]
        ) * (width + 1) * 4

        if (
            shutil.disk_usage(export).free
            < required + 2 * 2**30
        ):
            raise OSError("Insufficient temporary disk space.")

        pipeline.write().save(
            (folder / "categorical_preprocessor").as_uri()
        )

        for name, order in ORDERS.items():
            VectorAssembler(
                inputCols=order,
                outputCol="features",
            ).write().save(
                (folder / f"{name}_assembler").as_uri()
            )

        info["expanded_dimensions"] = {
            "baseline_v6": baseline_width,
            "recent": baseline_width + 3,
            "variability": baseline_width + 3,
            "both": width,
        }

        cv.base.write_json(
            folder / "feature_manifest.json",
            dict(
                info=info,
                orders=ORDERS,
                cutoff=old["cutoff"],
                end=old["end"],
            ),
        )

        return (
            cv.base.export_frame(
                a,
                info["train"]["rows"],
                width,
                export,
                "train",
            ),
            cv.base.export_frame(
                b,
                info["validation"]["rows"],
                width,
                export,
                "validation",
            ),
            info,
        )

    finally:
        spark.stop()


def fit_fold(
    training, validation, folder, pooled, device="cuda"
):
    X = np.load(training["features"], mmap_mode="r+")
    y = np.load(training["labels"], mmap_mode="r")

    V = np.load(validation["features"], mmap_mode="r+")
    target = np.load(validation["labels"], mmap_mode="r")

    results = {}

    try:
        base_width = X.shape[1] - 6

        for name in EXPERIMENTS:

            if name == "variability":
                # Reuse temporary arrays to avoid another
                # several-gigabyte feature export.
                for array in (X, V):
                    for i in range(3):
                        array[:, base_width + i] = (
                            array[:, base_width + 3 + i]
                        )

                del array

            width = (
                X.shape[1]
                if name == "both"
                else base_width + 3
            )

            params = dict(
                objective="reg:absoluteerror",
                tree_method="hist",
                device=device,
                n_estimators=202,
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

            print(
                f"Training {name}: {width} dimensions",
                flush=True,
            )

            model = xgb.XGBRegressor(**params)

            try:
                model.fit(X[:, :width], y)

                model.get_booster().set_param({
                    "device": "cpu",
                    "nthread": 2,
                })

                p = model.predict(V[:, :width])

                metric = cv.common.Metrics()
                metric.update(target, p)
                pooled[name].update(target, p)

                results[name] = metric.result()

                model.save_model(
                    folder / f"{name}.json"
                )

                print(name, results[name], flush=True)

            finally:
                del model
                gc.collect()

        return results

    finally:
        del X, y, V, target
        gc.collect()


def main():
    root = Path.cwd().resolve()

    previous = cv.common.read_json(
        root / "reports/xgboost"
        / PREVIOUS_RUN / "cv_summary.json"
    )

    expected = dict(
        fixed_rounds=202,
        max_depth=6,
        learning_rate=0.05,
        train_percent=6.0,
        validation_percent=0.3,
        objective="reg:absoluteerror",
    )

    if any(
        previous.get(k) != v
        for k, v in expected.items()
    ):
        raise ValueError("Previous CV parameters differ.")

    if [
        (f["cutoff"], f["end"])
        for f in previous["folds"]
    ] != cv.FOLDS:
        raise ValueError("Previous folds differ.")

    manifest = cv.common.read_json(
        root / STATS / "_reference_manifest.json"
    )

    expected_months = {
        f"2025-{m:02d}" for m in range(1, 13)
    } | {"2026-01"}

    if (
        manifest["minimum_observations"] != 30
        or manifest["recent_window_days"] != 90
        or manifest["rolling_window_months"] != 12
        or set(manifest["months"]) != expected_months
    ):
        raise ValueError(
            "Unexpected V7 reference configuration."
        )

    os.environ.setdefault(
        "PYSPARK_PYTHON", sys.executable
    )

    run = (
        datetime.now(timezone.utc)
        .strftime("statistics_cv_%Y%m%dT%H%M%S_")
        + uuid4().hex[:8]
    )

    reports = root / "reports/xgboost" / run
    models = root / "models/xgboost" / run
    cache = root / "data/ml_cache"

    reports.mkdir(parents=True)
    models.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)

    pooled = {
        name: cv.common.Metrics()
        for name in EXPERIMENTS
    }

    results = []

    for old in previous["folds"]:
        number = old["fold"]

        folder = models / f"fold_{number}"
        folder.mkdir()

        print(
            f"\nV7 FOLD {number}",
            flush=True,
        )

        with tempfile.TemporaryDirectory(
            prefix="statistics_cv_",
            dir=cache,
        ) as temp:

            a, b, info = prepare_fold(
                root,
                old,
                Path(temp),
                folder,
            )

            scores = fit_fold(
                a, b, folder, pooled
            )

        results.append(
            dict(
                fold=number,
                cutoff=old["cutoff"],
                end=old["end"],
                **info,
                scores={
                    "baseline_v6": old["scores"]["hourly"],
                    **scores,
                },
            )
        )

        cv.base.write_json(
            reports / "fold_results.json",
            results,
        )

    overall = {
        "baseline_v6": previous[
            "pooled_validation"
        ]["hourly"],

        **{
            name: metric.result()
            for name, metric in pooled.items()
        },
    }

    cv.base.write_json(
        reports / "cv_summary.json",
        dict(
            previous_run=PREVIOUS_RUN,
            **expected,
            folds=results,
            pooled_validation=overall,
            test_evaluated=False,
        ),
    )

    print("\nV7 FEATURE COMPARISON")

    for name, s in sorted(
        overall.items(),
        key=lambda item: item[1]["mae"],
    ):
        print(
            f"{name:12s} "
            f"MAE={s['mae']:.2f}s "
            f"RMSE={s['rmse']:.2f}s "
            f"R2={s['r2']:.5f}"
        )

    print(
        "Best by MAE:",
        min(overall, key=lambda k: overall[k]["mae"]),
    )

    print("Reports:", reports)


if __name__ == "__main__":
    main()