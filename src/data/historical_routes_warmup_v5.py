
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("Historical-Routes-Warmup-V5")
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

columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "duration_seconds"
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


# =====================================================
# 2. COMMON HISTORICAL CLEANING
# =====================================================

df = df.filter(
    (F.col("duration_seconds").between(60, 10800)) &
    (F.col("tpep_dropoff_datetime") < "2026-01-01") &
    F.col("PULocationID").isNotNull() &
    F.col("DOLocationID").isNotNull()
)


# =====================================================
# 3. DERIVE HISTORICAL FEATURES
# =====================================================

df = (
    df.withColumn(
        "distance_km",
        F.col("trip_distance") * 1.609344
    )
    .withColumn(
        "speed_mph",
        F.col("trip_distance") * 3600 /
        F.col("duration_seconds")
    )
    .withColumn(
        "time_bin",
        F.floor(
            F.hour("tpep_pickup_datetime") / 4
        ).cast("int")
    )
    .withColumn(
        "valid_distance",
        F.when(
            (F.col("trip_distance") > 0) &
            (F.col("trip_distance") <= 100) &
            (F.col("speed_mph") <= 100),
            1
        ).otherwise(0)
    )
)

df = df.select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "duration_seconds",
    "distance_km",
    "time_bin",
    "valid_distance"
)

df = df.persist(StorageLevel.DISK_ONLY)

print("\n=== COMBINED HISTORICAL POOL ===")

df.agg(
    F.count("*").alias("duration_eligible"),
    F.sum("valid_distance").alias("distance_eligible")
).show(truncate=False)


# =====================================================
# 4. ROLLING WINDOW CONFIGURATION
# =====================================================

target_months = [
    f"2025-{month:02d}"
    for month in range(1, 13)
] + ["2026-01"]

distance_output = (
    "data/reference/historical_distance_rolling_v5"
)

duration_output = (
    "data/reference/historical_duration_rolling_v5"
)

MIN_OBSERVATIONS = 30

route_keys = [
    "PULocationID",
    "DOLocationID"
]


# =====================================================
# 5. GENERATE MONTHLY REFERENCES
# =====================================================

for target_month in target_months:

    year, month = map(int, target_month.split("-"))

    cutoff = target_month + "-01"

    window_start = f"{year - 1}-{month:02d}-01"

    print(f"\n=== TARGET MONTH: {target_month} ===")
    print("Window start:", window_start)
    print("Window cutoff:", cutoff)

    history = df.filter(
        (F.col("tpep_pickup_datetime") >= window_start) &
        (F.col("tpep_pickup_datetime") < cutoff) &
        (F.col("tpep_dropoff_datetime") < cutoff)
    )


    # -------------------------------------------------
    # A. HISTORICAL DISTANCE
    # -------------------------------------------------

    distance_reference = (
        history.filter(
            F.col("valid_distance") == 1
        )
        .groupBy(*route_keys)
        .agg(
            F.count("*").alias(
                "historical_trip_count"
            ),

            F.percentile_approx(
                "distance_km",
                0.5,
                1000
            ).alias("historical_distance_km")
        )
        .withColumn(
            "historical_distance_available",
            (
                F.col("historical_trip_count")
                >= MIN_OBSERVATIONS
            ).cast("int")
        )
        .withColumn(
            "window_start",
            F.lit(window_start).cast("date")
        )
        .withColumn(
            "window_cutoff",
            F.lit(cutoff).cast("date")
        )
    )

    distance_reference.coalesce(2).write.mode(
        "overwrite"
    ).parquet(
        f"{distance_output}/target_month={target_month}"
    )

    print("Distance reference saved:", target_month)


    # -------------------------------------------------
    # B. HISTORICAL DURATION
    # -------------------------------------------------

    duration_reference = (
        history.groupBy(
            *route_keys,
            "time_bin"
        )
        .agg(
            F.count("*").alias(
                "historical_duration_count"
            ),

            F.percentile_approx(
                "duration_seconds",
                0.5,
                1000
            ).cast("double").alias(
                "historical_duration_by_route_time"
            )
        )
        .withColumn(
            "historical_duration_available",
            (
                F.col("historical_duration_count")
                >= MIN_OBSERVATIONS
            ).cast("int")
        )
        .withColumn(
            "window_start",
            F.lit(window_start).cast("date")
        )
        .withColumn(
            "window_cutoff",
            F.lit(cutoff).cast("date")
        )
    )

    duration_reference.coalesce(2).write.mode(
        "overwrite"
    ).parquet(
        f"{duration_output}/target_month={target_month}"
    )

    print("Duration reference saved:", target_month)


# =====================================================
# 6. RELEASE HISTORICAL POOL
# =====================================================

df.unpersist()


# =====================================================
# 7. LOAD GENERATED REFERENCES
# =====================================================

distance = spark.read.parquet(distance_output)

duration = spark.read.parquet(duration_output)


# =====================================================
# 8. DISTANCE REFERENCE COVERAGE
# =====================================================

print("\n=== MONTHLY DISTANCE COVERAGE ===")

distance.groupBy(
    "target_month"
).agg(
    F.count("*").alias("total_routes"),

    F.sum(
        "historical_distance_available"
    ).alias("eligible_routes"),

    F.avg(
        "historical_distance_available"
    ).alias("route_coverage"),

    F.sum(
        "historical_trip_count"
    ).alias("historical_trips")

).orderBy("target_month").show(13, truncate=False)


# =====================================================
# 9. DURATION REFERENCE COVERAGE
# =====================================================

print("\n=== MONTHLY DURATION COVERAGE ===")

duration.groupBy(
    "target_month"
).agg(
    F.count("*").alias("total_route_time_groups"),

    F.sum(
        "historical_duration_available"
    ).alias("eligible_groups"),

    F.avg(
        "historical_duration_available"
    ).alias("group_coverage"),

    F.sum(
        "historical_duration_count"
    ).alias("historical_trips")

).orderBy("target_month").show(13, truncate=False)


# =====================================================
# 10. VERIFY UNIQUE KEYS
# =====================================================

distance_duplicates = (
    distance.groupBy(
        "target_month",
        *route_keys
    )
    .count()
    .filter(F.col("count") > 1)
    .count()
)

duration_duplicates = (
    duration.groupBy(
        "target_month",
        *route_keys,
        "time_bin"
    )
    .count()
    .filter(F.col("count") > 1)
    .count()
)

assert distance_duplicates == 0
assert duration_duplicates == 0

print("\n=== DUPLICATE VERIFICATION ===")

print("Distance duplicates:", distance_duplicates)
print("Duration duplicates:", duration_duplicates)


# =====================================================
# 11. VERIFY MONTHLY COVERAGE
# =====================================================

for name, reference in [
    ("Distance", distance),
    ("Duration", duration)
]:

    months = {
        str(row["target_month"])
        for row in reference.select(
            "target_month"
        ).distinct().collect()
    }

    assert months == set(target_months), (
        f"{name}: missing reference months!"
    )

    print(f"{name} reference months:", len(months))
    print(f"{name} reference rows:", reference.count())


# =====================================================
# 12. VERIFY STATISTICAL VALUES
# =====================================================

invalid_distance = distance.filter(
    F.col("historical_distance_km").isNull() |
    F.isnan("historical_distance_km") |
    (F.col("historical_distance_km") <= 0) |
    (F.col("historical_distance_km") > 160.9344)
).count()

invalid_duration = duration.filter(
    F.col("historical_duration_by_route_time").isNull() |
    F.isnan("historical_duration_by_route_time") |
    (
        ~F.col(
            "historical_duration_by_route_time"
        ).between(60, 10800)
    )
).count()

assert invalid_distance == 0
assert invalid_duration == 0

print("\n=== STATISTICAL VALIDATION ===")

print("Invalid distance rows:", invalid_distance)
print("Invalid duration rows:", invalid_duration)


# =====================================================
# 13. JANUARY 2025 VS JANUARY 2026
# =====================================================

print("\n=== SAME-ZONE HISTORICAL DISTANCE ===")

distance.filter(
    (F.col("target_month").isin("2025-01", "2026-01")) &
    (F.col("PULocationID") == 236) &
    (F.col("DOLocationID") == 236)
).select(
    "target_month",
    "PULocationID",
    "DOLocationID",
    "historical_trip_count",
    "historical_distance_km",
    "historical_distance_available"
).orderBy("target_month").show(truncate=False)


print("\n=== SAME-ZONE HISTORICAL DURATION ===")

duration.filter(
    (F.col("target_month").isin("2025-01", "2026-01")) &
    (F.col("PULocationID") == 236) &
    (F.col("DOLocationID") == 236)
).select(
    "target_month",
    "time_bin",
    "historical_duration_count",
    "historical_duration_by_route_time",
    "historical_duration_available"
).orderBy(
    "target_month",
    "time_bin"
).show(12, truncate=False)


# =====================================================
# 14. COMPLETION
# =====================================================

print("\n============================================")
print("ROLLING HISTORICAL ROUTE FEATURES COMPLETED")
print("============================================")

print("Distance output:", distance_output)
print("Duration output:", duration_output)

spark.stop()
