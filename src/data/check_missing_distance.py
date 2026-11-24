from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# Check how often Gold v3 could not match a taxi zone to coordinates.
spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Check-Missing-Distance")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

try:
    # Run this script from the NYC taxi project root folder.
    df = spark.read.parquet("data/gold/trips_features_v3")

    # Aggregate once, then calculate percentages from the two small groups.
    summary = (
        df.groupBy("distance_reference_missing")
        .agg(
            F.count("*").alias("trips"),
            F.round(F.avg("duration_seconds"), 2).alias("avg_duration_seconds"),
        )
        .orderBy("distance_reference_missing")
        .collect()
    )

    total_trips = sum(row["trips"] for row in summary)
    print("\n=== GOLD V3 DISTANCE REFERENCE QUALITY ===")
    print(f"Total trips: {total_trips:,}")

    for row in summary:
        flag = row["distance_reference_missing"]
        trips = row["trips"]
        percent = 100.0 * trips / total_trips if total_trips else 0.0
        avg_duration = row["avg_duration_seconds"]
        print(
            f"distance_reference_missing={flag} | "
            f"trips={trips:,} | percent={percent:.4f}% | "
            f"average_duration={avg_duration} seconds"
        )

finally:
    spark.stop()
