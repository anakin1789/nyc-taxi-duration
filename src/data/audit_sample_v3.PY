"""Profile the deterministic 10% NYC Taxi Gold v3 training sample.

Run from repository root:
    python src/data/audit_sample_v3.py

Writes a compact JSON report plus up to 100 illustrative flagged trips. Does not
mutate Silver or Gold data, and never uses validation/test data to fit anything.
"""

import csv
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


OUT_DIR = Path("reports/data_quality")
OUT_DIR.mkdir(parents=True, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Gold-V3-10pct-Profile")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

try:
    df = spark.read.parquet("data/gold/trips_features_v3")
    train = df.filter(
        (F.col("tpep_pickup_datetime") >= "2025-10-01")
        & (F.col("tpep_pickup_datetime") < "2026-06-01")
    )
    sample = train.filter(
        F.pmod(
            F.xxhash64("tpep_pickup_datetime", "PULocationID", "DOLocationID"),
            F.lit(10000),
        ) < 1000
    )

    duration = F.col("duration_seconds")
    distance = F.col("estimated_distance_km")
    missing = F.col("distance_reference_missing")
    speed = distance * F.lit(3600.0) / duration

    # Heuristics are investigation flags, NOT proof of invalid taxi trips.
    # Centroid distance is a straight-line estimate, not driven road distance.
    flagged = sample.withColumn("centroid_speed_kmh", speed).withColumn(
        "audit_flag",
        F.when((distance == 0) & (duration > 1800), "zero_centroid_distance_long_trip")
         .when(speed > 120, "high_centroid_speed")
         .when(distance > 50, "large_centroid_distance")
         .when(missing == 1, "missing_zone_reference"),
    )

    print("\n=== GLOBAL PROFILE (10% OF TRAINING PERIOD) ===")
    summary = flagged.agg(
        F.count("*").alias("rows"),
        F.min("duration_seconds").alias("min_duration_s"),
        F.max("duration_seconds").alias("max_duration_s"),
        F.avg("duration_seconds").alias("mean_duration_s"),
        F.expr("percentile_approx(duration_seconds, array(0.5, 0.95, 0.99), 10000)").alias("duration_percentiles_s"),
        F.min("estimated_distance_km").alias("min_estimated_distance_km"),
        F.max("estimated_distance_km").alias("max_estimated_distance_km"),
        F.avg("estimated_distance_km").alias("mean_estimated_distance_km"),
        F.expr("percentile_approx(estimated_distance_km, array(0.5, 0.95, 0.99), 10000)").alias("distance_percentiles_km"),
        F.sum((distance == 0).cast("long")).alias("zero_centroid_distances"),
        F.sum((missing == 1).cast("long")).alias("missing_zone_references"),
        F.sum(((distance == 0) & (duration > 1800)).cast("long")).alias("zero_distance_over_30min"),
        F.sum((speed > 120).cast("long")).alias("centroid_speed_over_120kmh"),
        F.sum((distance > 50).cast("long")).alias("centroid_distance_over_50km"),
        F.sum(((F.col("pickup_hour") < 0) | (F.col("pickup_hour") > 23)).cast("long")).alias("invalid_pickup_hour"),
        F.sum(((F.col("pickup_month") < 1) | (F.col("pickup_month") > 12)).cast("long")).alias("invalid_pickup_month"),
        F.sum((~F.col("is_rush_hour").isin(0, 1)).cast("long")).alias("invalid_rush_indicator"),
        F.sum((duration < 60).cast("long")).alias("duration_below_60s"),
        F.sum((duration > 10800).cast("long")).alias("duration_above_10800s"),
    ).first().asDict()
    print(json.dumps(summary, indent=2, default=str))

    print("\n=== DISTRIBUTION BY ZONE-REFERENCE STATUS ===")
    by_missing = [r.asDict() for r in flagged.groupBy("distance_reference_missing").agg(
        F.count("*").alias("rows"),
        F.avg("duration_seconds").alias("mean_duration_s"),
        F.avg("estimated_distance_km").alias("mean_estimated_distance_km"),
    ).orderBy("distance_reference_missing").collect()]
    for row in by_missing:
        print(row)

    print("\n=== DISTRIBUTION BY PICKUP HOUR ===")
    by_hour = [r.asDict() for r in flagged.groupBy("pickup_hour").agg(
        F.count("*").alias("rows"),
        F.avg("duration_seconds").alias("mean_duration_s"),
    ).orderBy("pickup_hour").collect()]
    for row in by_hour:
        print(row)

    print("\n=== TOP 15 PICKUP ZONES ===")
    top_pickup_zones = [r.asDict() for r in flagged.groupBy("PULocationID")
                        .count().orderBy(F.desc("count"))
                        .limit(15).collect()]

    report = {
        "purpose": "Exploratory profiling: identify candidate data-quality problems, then verify against the full dataset",
        "dataset": "data/gold/trips_features_v3",
        "training_window": "2025-10-01 inclusive through 2026-06-01 exclusive",
        "sample": "deterministic approx. 10%, pmod(xxhash64(pickup_datetime, PU, DO), 10000) < 1000",
        "warning": "Flags are not grounds for automatic deletion. Taxi-zone centroid distance is not actual road distance.",
        "summary": summary,
        "by_distance_reference_missing": by_missing,
        "by_pickup_hour": by_hour,
        "top_15_pickup_zones": top_pickup_zones,
    }
    report_path = OUT_DIR / "gold_v3_train_10pct_profile.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    # A small, varied selection for manual inspection. Priority flags are shown
    # in the specified order; these are EXAMPLES, not a random probability sample.
    csv_path = OUT_DIR / "gold_v3_flagged_examples.csv"
    csv_columns = [
        "audit_flag", "tpep_pickup_datetime", "PULocationID", "DOLocationID",
        "duration_seconds", "estimated_distance_km", "centroid_speed_kmh",
        "distance_reference_missing", "pickup_hour", "is_rush_hour",
    ]
    examples = []
    for category in [
        "zero_centroid_distance_long_trip", "high_centroid_speed",
        "large_centroid_distance", "missing_zone_reference",
    ]:
        examples.extend(flagged.filter(F.col("audit_flag") == category)
                        .select(*csv_columns).limit(25).collect())

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=csv_columns)
        writer.writeheader()
        for example in examples:
            writer.writerow(example.asDict())

    print(f"\nSaved: {report_path} ({summary['rows']:,} sample rows profiled)")
    print(f"Saved: {csv_path} ({len(examples)} flagged examples)")
    print("Nothing has been deleted or changed in Gold v3.")
finally:
    spark.stop()
