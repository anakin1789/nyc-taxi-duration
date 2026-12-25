import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F


MONTHS = [
    f"2025-{month:02d}" for month in range(1, 13)
] + ["2026-01"]

KEYS = [
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "day_type",
]

SOURCES = [
    "data/warmup/silver/trips_2024",
    "data/silver/trips_stage3_strict_v4",
]


def make_reference(pool, month, minimum):
    year, number = map(int, month.split("-"))

    cutoff = month + "-01"
    start = f"{year - 1}-{number:02d}-01"

    past = pool.filter(
        (F.col("tpep_pickup_datetime") >= start)
        & (F.col("tpep_pickup_datetime") < cutoff)
        & (F.col("tpep_dropoff_datetime") < cutoff)
    )

    return (
        past.groupBy(*KEYS)
        .agg(
            F.count("*").alias("hourly_trip_count"),
            F.percentile_approx(
                "duration_seconds", 0.5, 1000
            ).cast("double").alias("hourly_historical_duration"),
            F.max("tpep_dropoff_datetime")
            .alias("latest_historical_dropoff"),
        )
        .filter(F.col("hourly_trip_count") >= minimum)
        .withColumn("window_start", F.lit(start).cast("date"))
        .withColumn("window_cutoff", F.lit(cutoff).cast("date"))
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build past-only hourly route history."
    )

    parser.add_argument(
        "--project-root", type=Path, default=Path.cwd()
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/reference/historical_duration_hourly_v6"
        ),
    )

    parser.add_argument("--min-count", type=int, default=30)

    args = parser.parse_args(argv)

    if args.min_count <= 0:
        parser.error("Minimum observation count must be positive.")

    root = args.project_root.expanduser().resolve()

    output = args.output.expanduser()
    output = (
        output if output.is_absolute() else root / output
    ).resolve()

    if output.exists():
        raise SystemExit(
            f"Output already exists. Use --output with "
            f"a new directory:\n{output}"
        )

    missing = [
        name for name in SOURCES
        if not (root / name).exists()
    ]

    if missing:
        raise SystemExit(
            "Missing historical inputs:\n" + "\n".join(missing)
        )

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    spark = None
    pool = None
    reference = None

    try:
        spark = (
            SparkSession.builder
            .appName("Hourly-Route-Duration-V6")
            .master("local[2]")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "64")
            .config(
                "spark.sql.session.timeZone",
                "America/New_York",
            )
            .getOrCreate()
        )

        spark.sparkContext.setLogLevel("WARN")

        columns = [
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "PULocationID",
            "DOLocationID",
            "duration_seconds",
        ]

        history_2024 = (
            spark.read.parquet(str(root / SOURCES[0]))
            .select(*columns)
        )

        history_2025 = (
            spark.read.parquet(str(root / SOURCES[1]))
            .filter(
                (F.col("tpep_pickup_datetime") >= "2025-01-01")
                & (F.col("tpep_pickup_datetime") < "2026-01-01")
            )
            .select(*columns)
        )

        pool = (
            history_2024.unionByName(history_2025)
            .filter(
                (F.col("tpep_pickup_datetime") >= "2024-01-01")
                & (F.col("tpep_pickup_datetime") < "2026-01-01")
                & (F.col("tpep_dropoff_datetime") < "2026-01-01")
                & F.col("duration_seconds").between(60, 10800)
                & F.col("PULocationID").isNotNull()
                & F.col("DOLocationID").isNotNull()
            )
            .withColumn(
                "pickup_hour",
                F.hour("tpep_pickup_datetime"),
            )
            .withColumn(
                "day_type",
                F.when(
                    F.dayofweek("tpep_pickup_datetime").isin(1, 7),
                    "Weekend",
                ).otherwise("Weekday"),
            )
            .persist(StorageLevel.DISK_ONLY)
        )

        eligible = pool.count()

        if eligible == 0:
            raise ValueError("The historical pool is empty.")

        print(f"Eligible historical trips: {eligible:,}", flush=True)
        print("Building 13 monthly references.", flush=True)

        summaries = []

        for month in MONTHS:
            print(f"\nBuilding reference for {month}...", flush=True)

            reference = make_reference(
                pool, month, args.min_count
            ).persist(StorageLevel.DISK_ONLY)

            summary = reference.agg(
                F.count("*").alias("supported_groups"),
                F.sum("hourly_trip_count").alias("represented_trips"),
                F.min("hourly_trip_count").alias("minimum_group_count"),
                F.date_format(
                    F.max("latest_historical_dropoff"),
                    "yyyy-MM-dd HH:mm:ss",
                ).alias("latest_source_dropoff"),
            ).first().asDict()

            summary["target_month"] = month
            summary["represented_trips"] = (
                summary["represented_trips"] or 0
            )

            reference.coalesce(2).write.mode(
                "errorifexists"
            ).parquet(
                str(output / f"target_month={month}")
            )

            summaries.append(summary)

            print(
                f"Supported groups: {summary['supported_groups']:,}",
                flush=True,
            )

            reference.unpersist()
            reference = None

        manifest = dict(
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            spark_version=spark.version,
            sources=[str(root / p) for p in SOURCES],
            keys=KEYS,
            minimum_observations=args.min_count,
            rolling_window_months=12,
            feature="hourly_historical_duration",
            statistic="approximate median duration in seconds",
            timezone="America/New_York",
            months=MONTHS,
            validation_policy=(
                "Freeze each CV validation block "
                "to its training cutoff reference."
            ),
            fallback_policy=(
                "Join-time fallback to the existing "
                "four-hour route-duration estimate."
            ),
            trained_model=False,
            monthly_summaries=summaries,
        )

        (output / "_reference_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        print("\nHOURLY REFERENCE SUMMARY")

        for row in summaries:
            print(
                f"{row['target_month']} "
                f"groups={row['supported_groups']:,} "
                f"represented_trips={row['represented_trips']:,}"
            )

        print("Saved:", output)
        print("Reference building complete. No model training performed.")

    finally:
        if reference is not None:
            reference.unpersist()

        if pool is not None:
            pool.unpersist()

        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()