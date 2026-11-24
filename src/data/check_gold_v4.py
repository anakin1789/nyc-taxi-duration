
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Check-Gold-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

df = spark.read.parquet("data/gold/trips_features_v4")

df.agg(
    F.count("*").alias("total_trips"),

    F.sum(
        F.col("historical_distance_km").isNull().cast("int")
    ).alias("null_historical_distances"),

    F.sum(
        F.col("historical_duration_by_route_time").isNull().cast("int")
    ).alias("missing_historical_durations"),

    F.sum("historical_distance_available").alias(
        "historical_distance_available"
    ),

    F.sum("historical_duration_available").alias(
        "historical_duration_available"
    ),

    F.sum(
        (~F.col("duration_seconds").between(60, 10800))
        .cast("int")
    ).alias("invalid_durations"),

    F.sum(
        (
            (F.col("tpep_pickup_datetime") < "2025-02-01") &
            (F.col("historical_duration_available") == 1)
        ).cast("int")
    ).alias("january_2025_leakage_check")

).show(truncate=False)

spark.stop()
