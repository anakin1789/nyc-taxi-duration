
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("Historical-Traffic-Features-V5")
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
    "tpep_dropoff_datetime",
    "duration_seconds",
    "trip_distance"
)


# =====================================================
# 2. CLEAN HISTORICAL OBSERVATIONS
# =====================================================

df = (
    df.withColumn(
        "distance_km",
        F.col("trip_distance") * 1.609344
    )
    .withColumn(
        "speed_kmh",
        F.col("distance_km") * 3600 /
        F.col("duration_seconds")
    )
)

df = df.filter(
    (F.col("trip_distance") >= 0.1) &
    (F.col("trip_distance") <= 100) &
    (F.col("speed_kmh") <= 160.9344) &
    (F.col("duration_seconds") > 0)
)


# =====================================================
# 3. TEMPORAL FEATURES
# =====================================================

timestamp = F.col("tpep_pickup_datetime")

df = (
    df.withColumn(
        "day_of_week",
        F.dayofweek(timestamp)
    )
    .withColumn(
        "time_interval",
        F.floor(
            (
                F.hour(timestamp) * 60 +
                F.minute(timestamp)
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
    .withColumn(
        "pace",
        F.col("duration_seconds") /
        F.col("distance_km")
    )
)

df = df.persist(StorageLevel.DISK_ONLY)

print("\nEligible historical trips:", df.count())


# =====================================================
# 4. CHRONOLOGICAL CONFIGURATION
# =====================================================

target_months = [
    f"2025-{month:02d}"
    for month in range(2, 13)
] + ["2026-01"]

output_path = (
    "data/reference/historical_traffic_monthly_v5"
)


# =====================================================
# 5. GENERATE MONTHLY REFERENCES
# =====================================================

for target_month in target_months:

    cutoff = target_month + "-01"

    print(f"\n=== TARGET MONTH: {target_month} ===")

    # Only completed trips before the cutoff
    history = df.filter(
        F.col("tpep_dropoff_datetime") < cutoff
    )

    # Calculate reference pace using past data only
    reference_pace = history.agg(
        F.percentile_approx(
            "pace", 0.10, 10000
        ).alias("reference_pace")
    ).first()["reference_pace"]

    assert reference_pace is not None
    assert reference_pace > 0

    print("Reference pace:", reference_pace)

    # -------------------------------------------------
    # A. DAILY TRAFFIC INDEX
    # -------------------------------------------------

    daily = history.groupBy(
        "time_interval"
    ).agg(
        F.count("*").alias("daily_count"),

        F.percentile_approx(
            "pace", 0.5, 1000
        ).alias("daily_median_pace")

    ).withColumn(
        "daily_traffic_index",
        F.col("daily_median_pace") /
        F.lit(reference_pace)
    )

    # -------------------------------------------------
    # B. WEEKDAY / WEEKEND TRAFFIC INDEX
    # -------------------------------------------------

    day_type = history.groupBy(
        "day_type",
        "time_interval"
    ).agg(
        F.count("*").alias("day_type_count"),

        F.percentile_approx(
            "pace", 0.5, 1000
        ).alias("day_type_median_pace")

    ).withColumn(
        "day_type_traffic_index",
        F.col("day_type_median_pace") /
        F.lit(reference_pace)
    )

    # -------------------------------------------------
    # C. WEEKLY TRAFFIC INDEX
    # -------------------------------------------------

    weekly = history.groupBy(
        "day_of_week",
        "day_type",
        "time_interval"
    ).agg(
        F.count("*").alias("weekly_count"),

        F.percentile_approx(
            "pace", 0.5, 1000
        ).alias("historical_median_pace")

    ).withColumn(
        "weekly_traffic_index",
        F.col("historical_median_pace") /
        F.lit(reference_pace)
    )

    # -------------------------------------------------
    # D. COMBINE REFERENCES
    # -------------------------------------------------

    reference = (
        weekly.join(
            daily,
            on="time_interval",
            how="left"
        )
        .join(
            day_type,
            on=["day_type", "time_interval"],
            how="left"
        )
        .withColumn(
            "reference_pace",
            F.lit(reference_pace)
        )
    )

    # -------------------------------------------------
    # E. SAVE MONTHLY REFERENCE
    # -------------------------------------------------

    reference.write.mode("overwrite").parquet(
        f"{output_path}/target_month={target_month}"
    )

    print("Reference saved:", target_month)


# =====================================================
# 6. VERIFY FINAL REFERENCE
# =====================================================

reference = spark.read.parquet(output_path)

print("\n=== MONTHLY REFERENCE COVERAGE ===")

reference.groupBy(
    "target_month"
).agg(
    F.count("*").alias("intervals"),
    F.min("weekly_count").alias("min_observations"),
    F.max("weekly_count").alias("max_observations")
).orderBy(
    "target_month"
).show(12, truncate=False)


# =====================================================
# 7. VERIFY UNIQUE KEYS
# =====================================================

duplicates = (
    reference.groupBy(
        "target_month",
        "day_of_week",
        "time_interval"
    )
    .count()
    .filter(F.col("count") > 1)
    .count()
)

assert duplicates == 0, "Duplicate traffic references!"

print("Duplicate references:", duplicates)
print("Total reference rows:", reference.count())


# =====================================================
# 8. INSPECT 2026 TRAFFIC REFERENCE
# =====================================================

final_reference = reference.filter(
    F.col("target_month") == "2026-01"
)

print("\n=== HIGHEST WEEKLY TRAFFIC INDICES ===")

final_reference.select(
    "day_of_week",
    "time_interval",
    "weekly_count",
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index",
    "historical_median_pace"
).orderBy(
    F.desc("weekly_traffic_index")
).show(10, truncate=False)


# =====================================================
# 9. MONDAY VS SUNDAY AT 08:00
# =====================================================

print("\n=== MONDAY VS SUNDAY AT 08:00 ===")

final_reference.filter(
    (F.col("day_of_week").isin(1, 2)) &
    (F.col("time_interval") == 32)
).select(
    "day_of_week",
    "day_type",
    "time_interval",
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index",
    "historical_median_pace"
).show(truncate=False)

df.unpersist()
spark.stop()
