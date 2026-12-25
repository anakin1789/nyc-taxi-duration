
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("Clean-Warmup-2024")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD BRONZE
# =====================================================

df = spark.read.option(
    "mergeSchema", "true"
).parquet("data/warmup/bronze/2024")


# =====================================================
# 2. RETAIN NECESSARY COLUMNS
# =====================================================

columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount",
    "tolls_amount",
    "Airport_fee",
    "congestion_surcharge"
]

df = df.select(*columns)


# =====================================================
# 3. CALCULATE TRIP DURATION
# =====================================================

df = df.withColumn(
    "duration_seconds",
    F.expr(
        "timestampdiff(SECOND, "
        "tpep_pickup_datetime, "
        "tpep_dropoff_datetime)"
    )
)


# =====================================================
# 4. APPLY STRICT TEMPORAL CLEANING
# =====================================================

df = df.filter(
    (F.col("tpep_pickup_datetime") >= "2024-01-01") &
    (F.col("tpep_pickup_datetime") < "2025-01-01") &
    (F.col("duration_seconds").between(60, 10800))
)


# =====================================================
# 5. CALCULATE DISTANCE AND SPEED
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
)


# =====================================================
# 6. HISTORICAL DISTANCE ELIGIBILITY
# =====================================================

df = df.withColumn(
    "valid_distance_history",

    F.when(
        (F.col("trip_distance") > 0) &
        (F.col("trip_distance") <= 100) &
        (F.col("speed_mph") <= 100),
        1
    ).otherwise(0)
)


# =====================================================
# 7. HISTORICAL TRAFFIC ELIGIBILITY
# =====================================================

df = df.withColumn(
    "valid_traffic_history",

    F.when(
        (F.col("valid_distance_history") == 1) &
        (F.col("trip_distance") >= 0.1),
        1
    ).otherwise(0)
)


# =====================================================
# 8. FINANCIAL ELIGIBILITY
# =====================================================

df = df.withColumn(
    "valid_financial_history",

    F.when(
        (F.col("valid_distance_history") == 1) &
        (F.col("fare_amount") > 0) &
        (F.col("fare_amount") < float("inf")) &
        (F.col("total_amount") > 0) &
        (F.col("total_amount") < float("inf")),
        1
    ).otherwise(0)
)


# =====================================================
# 9. SAVE SILVER
# =====================================================

output_path = "data/warmup/silver/trips_2024"

df.write.mode("overwrite").parquet(output_path)

print("\nSilver saved:", output_path)


# =====================================================
# 10. VERIFY CLEANED DATASET
# =====================================================

silver = spark.read.parquet(output_path)

print("\n=== SILVER 2024 SUMMARY ===")

silver.agg(
    F.count("*").alias("total_cleaned_trips"),

    F.min("duration_seconds").alias("min_duration"),
    F.max("duration_seconds").alias("max_duration"),
    F.avg("duration_seconds").alias("mean_duration"),

    F.sum("valid_distance_history").alias(
        "eligible_distance_trips"
    ),

    F.sum("valid_traffic_history").alias(
        "eligible_traffic_trips"
    ),

    F.sum("valid_financial_history").alias(
        "eligible_financial_trips"
    ),

    F.avg("valid_distance_history").alias(
        "distance_coverage"
    ),

    F.avg("valid_traffic_history").alias(
        "traffic_coverage"
    )

).show(vertical=True, truncate=False)


# =====================================================
# 11. MONTHLY COVERAGE
# =====================================================

print("\n=== MONTHLY COVERAGE ===")

silver.groupBy(
    F.date_format(
        "tpep_pickup_datetime", "yyyy-MM"
    ).alias("month")
).agg(
    F.count("*").alias("trips"),

    F.sum("valid_distance_history").alias(
        "distance_eligible"
    ),

    F.sum("valid_traffic_history").alias(
        "traffic_eligible"
    )

).orderBy("month").show(12, truncate=False)

silver.printSchema()

spark.stop()
