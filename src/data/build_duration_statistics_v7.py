import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F

from build_hourly_duration_v6 import KEYS, MONTHS, SOURCES


MIN_COUNT = 30
RECENT_DAYS = 90

OUTPUT = "data/reference/historical_duration_statistics_v7"
BASE_REFERENCE = "data/reference/historical_duration_hourly_v6"


def make_reference(pool, month):
    year, number = map(int, month.split("-"))

    cutoff = date(year, number, 1)
    start = date(year - 1, number, 1)
    recent_start = cutoff - timedelta(days=RECENT_DAYS)

    past = pool.filter(
        (F.col("tpep_pickup_datetime") >= start.isoformat())
        & (F.col("tpep_pickup_datetime") < cutoff.isoformat())
        & (F.col("tpep_dropoff_datetime") < cutoff.isoformat())
    )

    recent = (
        F.col("tpep_pickup_datetime")
        >= recent_start.isoformat()
    )

    return (
        past.groupBy(*KEYS)
        .agg(
            F.count("*").alias("historical_trip_count"),

            F.count(
                F.when(recent, F.lit(1))
            ).alias("recent_trip_count_90d"),

            F.percentile_approx(
                F.when(recent, F.col("duration_seconds")),
                0.5,
                1000,
            ).cast("double")
            .alias("recent_historical_duration_90d"),

            F.percentile_approx(
                "duration_seconds",
                [0.25, 0.75, 0.90],
                1000,
            ).alias("quantiles"),

            F.max("tpep_dropoff_datetime")
            .alias("latest_historical_dropoff"),
        )
        .filter(
            F.col("historical_trip_count") >= MIN_COUNT
        )
        .withColumn(
            "recent_duration_available",
            (
                F.col("recent_trip_count_90d") >= MIN_COUNT
            ).cast("int"),
        )
        .withColumn(
            "recent_historical_duration_90d",
            F.when(
                F.col("recent_duration_available") == 1,
                F.col("recent_historical_duration_90d"),
            ),
        )
        .withColumn(
            "historical_duration_p90",
            F.col("quantiles")[2].cast("double"),
        )
        .withColumn(
            "historical_duration_iqr",
            (
                F.col("quantiles")[1]
                - F.col("quantiles")[0]
            ).cast("double"),
        )
        .drop("quantiles")
        .withColumn(
            "window_start",
            F.lit(start.isoformat()).cast("date"),
        )
        .withColumn(
            "recent_window_start",
            F.lit(recent_start.isoformat()).cast("date"),
        )
        .withColumn(
            "window_cutoff",
            F.lit(cutoff.isoformat()).cast("date"),
        )
    )


def main():
    root = Path.cwd().resolve()
    output = root / OUTPUT

    if output.exists():
        raise SystemExit(f"Output already exists: {output}")

    old = json.loads(
        (root / BASE_REFERENCE / "_reference_manifest.json")
        .read_text(encoding="utf-8")
    )

    if old["minimum_observations"] != MIN_COUNT:
        raise ValueError(
            "V6 reference uses a different observation threshold."
        )

    expected = {
        r["target_month"]: r
        for r in old["monthly_summaries"]
    }

    if set(expected) != set(MONTHS):
        raise ValueError("Incomplete V6 monthly reference manifest.")

    os.environ.setdefault(
        "PYSPARK_PYTHON", sys.executable
    )

    spark = (
        SparkSession.builder
        .appName("Duration-Statistics-V7")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "128")
        .config(
            "spark.sql.session.timeZone",
            "America/New_York",
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    pool = None
    reference = None

    try:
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
                    F.dayofweek(
                        "tpep_pickup_datetime"
                    ).isin(1, 7),
                    "Weekend",
                ).otherwise("Weekday"),
            )
            .persist(StorageLevel.DISK_ONLY)
        )

        eligible = pool.count()

        print(
            f"Eligible historical trips: {eligible:,}",
            flush=True,
        )

        summaries = []

        for month in MONTHS:
            print(
                f"\nBuilding statistics for {month}...",
                flush=True,
            )

            reference = make_reference(
                pool, month
            ).persist(StorageLevel.DISK_ONLY)

            summary = reference.agg(
                F.count("*").alias("supported_groups"),

                F.sum("historical_trip_count")
                .alias("represented_trips"),

                F.sum("recent_duration_available")
                .alias("recent_supported_groups"),

                F.sum(
                    F.when(
                        F.col("recent_duration_available") == 1,
                        F.col("recent_trip_count_90d"),
                    ).otherwise(0)
                ).alias("recent_represented_trips"),

                F.count(
                    F.when(
                        ~F.col("historical_duration_p90")
                        .between(60, 10800)
                        | (F.col("historical_duration_iqr") < 0)
                        | F.col("historical_duration_p90").isNull()
                        | F.col("historical_duration_iqr").isNull()
                        | (
                            (F.col("recent_duration_available") == 1)
                            & F.col(
                                "recent_historical_duration_90d"
                            ).isNull()
                        )
                        | (
                            F.col("latest_historical_dropoff")
                            >= month + "-01"
                        ),
                        1,
                    )
                ).alias("invalid_groups"),
            ).first().asDict()

            summary["target_month"] = month

            # Verify consistency with our previous reference.
            for key in ("supported_groups", "represented_trips"):
                if summary[key] != expected[month][key]:
                    raise ValueError(
                        f"{month}: V6 history mismatch for {key}"
                    )

            if summary["invalid_groups"]:
                raise ValueError(
                    f"{month}: invalid statistics detected"
                )

            reference.coalesce(2).write.mode(
                "errorifexists"
            ).parquet(
                str(output / f"target_month={month}")
            )

            summaries.append(summary)

            print(summary, flush=True)

            reference.unpersist(blocking=True)
            reference = None

        manifest = dict(
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            keys=KEYS,
            months=MONTHS,
            minimum_observations=MIN_COUNT,
            rolling_window_months=12,
            recent_window_days=RECENT_DAYS,
            timezone="America/New_York",
            monthly_summaries=summaries,
            recent_ratio_policy=(
                "Calculate at join time using the existing "
                "hourly median; use ratio 1 on fallback."
            ),
            trained_model=False,
        )

        (output / "_reference_manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        print("\nDURATION STATISTICS SUMMARY")

        for row in summaries:
            print(
                f"{row['target_month']} "
                f"12m_groups={row['supported_groups']:,} "
                f"90d_groups={row['recent_supported_groups']:,}"
            )

        print("Saved:", output)
        print("No model training performed.")

    finally:
        if reference is not None:
            reference.unpersist()

        if pool is not None:
            pool.unpersist()

        spark.stop()


if __name__ == "__main__":
    main()