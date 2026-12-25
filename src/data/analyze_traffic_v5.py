
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel
from pathlib import Path

spark = (
    SparkSession.builder
    .appName("Traffic-Analysis-V5")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD HISTORICAL DATA
# =====================================================

df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

df = df.filter(
    (F.col("tpep_pickup_datetime") >= "2025-01-01") &
    (F.col("tpep_pickup_datetime") < "2026-01-01") &
    (F.col("tpep_dropoff_datetime") < "2026-01-01")
)

df = df.select(
    "tpep_pickup_datetime",
    "duration_seconds",
    "trip_distance",
    "PULocationID",
    "DOLocationID"
)


# =====================================================
# 2. CLEAN TRAFFIC REFERENCE DATA
# =====================================================

df = df.withColumn(
    "distance_km",
    F.col("trip_distance") * 1.609344
)

df = df.withColumn(
    "speed_kmh",
    F.col("distance_km") * 3600 /
    F.col("duration_seconds")
)

df = df.filter(
    (F.col("trip_distance") >= 0.1) &
    (F.col("trip_distance") <= 100) &
    (F.col("speed_kmh") <= 160.9344) &
    (F.col("duration_seconds") > 0)
)


# =====================================================
# 3. PRECISE TEMPORAL REPRESENTATION
# =====================================================

timestamp = F.col("tpep_pickup_datetime")

df = (
    df.withColumn(
        "pickup_hour",
        F.hour(timestamp)
    )
    .withColumn(
        "pickup_minute",
        F.minute(timestamp)
    )
    .withColumn(
        "day_of_week",
        F.dayofweek(timestamp)
    )
    .withColumn(
        "time_interval",
        F.floor(
            (
                F.col("pickup_hour") * 60 +
                F.col("pickup_minute")
            ) / 15
        ).cast("int")
    )
    .withColumn(
        "day_type",
        F.when(
            F.col("day_of_week").isin(1, 7),
            "Weekend"
        ).otherwise("Weekday")
    )
)


# =====================================================
# 4. CALCULATE TRAVEL PACE
# =====================================================

df = df.withColumn(
    "pace_seconds_per_km",
    F.col("duration_seconds") /
    F.col("distance_km")
)

df = df.persist(StorageLevel.DISK_ONLY)

print("\nEligible historical trips:", df.count())


# =====================================================
# 5. HISTORICAL REFERENCE PACE
# =====================================================

reference_pace = df.agg(
    F.percentile_approx(
        "pace_seconds_per_km",
        0.10,
        10000
    ).alias("reference_pace")
).first()["reference_pace"]

print("\nReference pace:", reference_pace)


# =====================================================
# 6. TRAFFIC AGGREGATION FUNCTION
# =====================================================

def calculate_traffic_statistics(group_columns):

    return (
        df.groupBy(*group_columns)
        .agg(
            F.count("*").alias("trip_count"),

            F.avg(
                "duration_seconds"
            ).alias("mean_duration"),

            F.percentile_approx(
                "duration_seconds", 0.5, 1000
            ).alias("median_duration"),

            F.avg(
                "pace_seconds_per_km"
            ).alias("mean_pace"),

            F.percentile_approx(
                "pace_seconds_per_km", 0.5, 1000
            ).alias("median_pace"),

            F.percentile_approx(
                "speed_kmh", 0.5, 1000
            ).alias("median_speed"),

            F.var_pop(
                "pace_seconds_per_km"
            ).alias("pace_variance"),

            F.stddev_pop(
                "pace_seconds_per_km"
            ).alias("pace_std"),

            F.percentile_approx(
                "pace_seconds_per_km", 0.90, 1000
            ).alias("pace_p90")
        )
        .withColumn(
            "traffic_index",
            F.col("median_pace") /
            F.lit(reference_pace)
        )
        .withColumn(
            "pace_cv",
            F.col("pace_std") /
            F.col("mean_pace")
        )
    )


# =====================================================
# 7. DAILY TRAFFIC PROFILE - 96 INTERVALS
# =====================================================

daily = calculate_traffic_statistics(
    ["time_interval"]
)

print("\n=== DAILY TRAFFIC PEAKS ===")

daily.orderBy(
    F.desc("traffic_index")
).show(10, truncate=False)


# =====================================================
# 8. WEEKLY TRAFFIC PROFILE - 672 INTERVALS
# =====================================================

weekly = calculate_traffic_statistics(
    ["day_of_week", "time_interval"]
)

print("\n=== WEEKLY TRAFFIC PEAKS ===")

weekly.orderBy(
    F.desc("traffic_index")
).show(10, truncate=False)


# =====================================================
# 9. WEEKDAY VS WEEKEND
# =====================================================

day_type = calculate_traffic_statistics(
    ["day_type", "time_interval"]
)

print("\n=== WEEKDAY VS WEEKEND ===")

day_type.orderBy(
    "day_type",
    F.desc("traffic_index")
).show(20, truncate=False)


# =====================================================
# 10. SAVE ANALYTICAL RESULTS
# =====================================================

output = Path("reports/traffic_v5")
output.mkdir(parents=True, exist_ok=True)

daily.orderBy(
    "time_interval"
).toPandas().to_csv(
    output / "daily_traffic.csv",
    index=False
)

weekly.orderBy(
    "day_of_week", "time_interval"
).toPandas().to_csv(
    output / "weekly_traffic.csv",
    index=False
)

day_type.orderBy(
    "day_type", "time_interval"
).toPandas().to_csv(
    output / "weekday_weekend_traffic.csv",
    index=False
)

print("\nResults saved:", output)

df.unpersist()
spark.stop()
