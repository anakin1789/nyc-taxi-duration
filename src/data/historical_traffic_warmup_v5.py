
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("Historical-Traffic-Warmup-V5")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD 2024 AND 2025 HISTORICAL DATA
# =====================================================

columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "duration_seconds",
    "trip_distance"
]

history_2024 = (
    spark.read.parquet(
        "data/warmup/silver/trips_2024"
    )
    .select(*columns)
)

history_2025 = (
    spark.read.parquet(
        "data/silver/trips_stage3_strict_v4"
    )
    .filter(
        (F.col("tpep_pickup_datetime") >= "2025-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-01-01")
    )
    .select(*columns)
)

df = history_2024.unionByName(history_2025)

print("\n=== COMBINED HISTORICAL DATA ===")
print("Combined historical rows:", df.count())


# =====================================================
# 2. FILTER ELIGIBLE TRAFFIC OBSERVATIONS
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
    (F.col("duration_seconds").between(60, 10800)) &
    (F.col("tpep_dropoff_datetime") < "2026-01-01")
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

# Retain only columns required for aggregation
df = df.select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "day_of_week",
    "time_interval",
    "day_type",
    "pace"
)

df = df.persist(StorageLevel.DISK_ONLY)

print("\nEligible historical trips:", df.count())


# =====================================================
# 4. ROLLING HISTORICAL CONFIGURATION
# =====================================================

target_months = [
    f"2025-{month:02d}"
    for month in range(1, 13)
] + ["2026-01"]

output_path = (
    "data/reference/historical_traffic_rolling_v5"
)

print("\nNumber of reference months:", len(target_months))


# =====================================================
# 5. GENERATE MONTHLY REFERENCES
# =====================================================

for target_month in target_months:

    cutoff = target_month + "-01"

    # Beginning of the rolling 12-month window
    year, month = map(int, target_month.split("-"))

    window_start = f"{year - 1}-{month:02d}-01"

    print(f"\n=== TARGET MONTH: {target_month} ===")
    print("Historical window start:", window_start)
    print("Historical cutoff:", cutoff)

    # Only historical trips completed before the cutoff
    history = df.filter(
        (F.col("tpep_pickup_datetime") >= window_start) &
        (F.col("tpep_pickup_datetime") < cutoff) &
        (F.col("tpep_dropoff_datetime") < cutoff)
    )

    # -------------------------------------------------
    # A. CALCULATE REFERENCE PACE
    # -------------------------------------------------

    statistics = history.agg(
        F.count("*").alias("historical_count"),

        F.percentile_approx(
            "pace", 0.10, 10000
        ).alias("reference_pace")

    ).first()

    historical_count = statistics["historical_count"]
    reference_pace = statistics["reference_pace"]

    assert historical_count > 0
    assert reference_pace is not None
    assert reference_pace > 0

    print("Historical trips:", historical_count)
    print("Reference pace:", reference_pace)


    # -------------------------------------------------
    # B. DAILY TRAFFIC INDEX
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
    # C. WEEKDAY / WEEKEND TRAFFIC INDEX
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
    # D. WEEKLY TRAFFIC INDEX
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
    # E. COMBINE REFERENCES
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
        .withColumn(
            "window_start",
            F.lit(window_start).cast("date")
        )
        .withColumn(
            "window_cutoff",
            F.lit(cutoff).cast("date")
        )
        .withColumn(
            "historical_count",
            F.lit(historical_count).cast("long")
        )
    )


    # -------------------------------------------------
    # F. SAVE MONTHLY REFERENCE
    # -------------------------------------------------

    reference.coalesce(1).write.mode(
        "overwrite"
    ).parquet(
        f"{output_path}/target_month={target_month}"
    )

    print("Reference saved:", target_month)


# =====================================================
# 6. VERIFY FINAL REFERENCE
# =====================================================

reference = spark.read.parquet(output_path)

print("\n=== MONTHLY REFERENCE COVERAGE ===")

monthly_summary = reference.groupBy(
    "target_month"
).agg(
    F.count("*").alias("intervals"),

    F.first("window_start").alias(
        "history_start"
    ),

    F.first("window_cutoff").alias(
        "history_cutoff"
    ),

    F.first("historical_count").alias(
        "historical_trips"
    ),

    F.min("weekly_count").alias(
        "min_observations"
    ),

    F.max("weekly_count").alias(
        "max_observations"
    ),

    F.first("reference_pace").alias(
        "reference_pace"
    )

).orderBy("target_month")

monthly_summary.show(13, truncate=False)


# =====================================================
# 7. VERIFY UNIQUE KEYS AND COVERAGE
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

total_reference_rows = reference.count()

monthly_counts = monthly_summary.collect()

actual_months = {
    str(row["target_month"])
    for row in monthly_counts
}

invalid_months = [
    row["target_month"]
    for row in monthly_counts
    if row["intervals"] != 672
]

assert duplicates == 0, "Duplicate traffic references!"

assert actual_months == set(target_months), (
    "Missing or unexpected reference months!"
)

assert len(invalid_months) == 0, (
    f"Incomplete monthly coverage: {invalid_months}"
)

assert total_reference_rows == 13 * 672, (
    "Unexpected number of reference rows!"
)

print("\n=== REFERENCE VALIDATION ===")

print("Duplicate references:", duplicates)
print("Reference months:", len(actual_months))
print("Total reference rows:", total_reference_rows)
print("Incomplete months:", invalid_months)


# =====================================================
# 8. VERIFY MISSING AND INVALID VALUES
# =====================================================

traffic_columns = [
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index",
    "historical_median_pace",
    "reference_pace"
]

invalid_values = F.lit(False)

for column in traffic_columns:

    invalid_values = invalid_values | (
        F.col(column).isNull() |
        F.isnan(F.col(column)) |
        (F.col(column) <= 0) |
        (F.col(column) >= float("inf"))
    )

invalid_rows = reference.filter(
    invalid_values
).count()

print("Invalid reference rows:", invalid_rows)

assert invalid_rows == 0, (
    "Invalid historical traffic values!"
)


# =====================================================
# 9. INSPECT JANUARY 2025 REFERENCE
# =====================================================

january_2025 = reference.filter(
    F.col("target_month") == "2025-01"
)

print("\n=== JANUARY 2025 REFERENCE ===")

january_2025.select(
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
# 10. INSPECT JANUARY 2026 REFERENCE
# =====================================================

january_2026 = reference.filter(
    F.col("target_month") == "2026-01"
)

print("\n=== JANUARY 2026 REFERENCE ===")

january_2026.select(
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
# 11. COMPARE JANUARY 2025 VS JANUARY 2026
# =====================================================

print("\n=== JANUARY 2025 VS JANUARY 2026 AT 08:00 ===")

reference.filter(
    (F.col("target_month").isin("2025-01", "2026-01")) &
    (F.col("day_of_week").isin(1, 2)) &
    (F.col("time_interval") == 32)
).select(
    "target_month",
    "day_of_week",
    "day_type",
    "weekly_count",
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index",
    "historical_median_pace"
).orderBy(
    "target_month",
    "day_of_week"
).show(truncate=False)


# =====================================================
# 12. CLEANUP
# =====================================================

df.unpersist()

print("\n==============================================")
print("ROLLING HISTORICAL TRAFFIC FEATURES COMPLETED")
print("==============================================")

print("Output:", output_path)

spark.stop()
