
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("Historical-Financial-Features-V4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD SILVER DATA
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
    "PULocationID",
    "DOLocationID",
    "tpep_dropoff_datetime",
    "duration_seconds",
    "trip_distance",
    "fare_amount",
    "total_amount",
    "tolls_amount",
    "Airport_fee",
    "congestion_surcharge"
)


# =====================================================
# 2. CLEAN FINANCIAL REFERENCE DATA
# =====================================================

df = df.withColumn(
    "speed_mph",
    F.col("trip_distance") * 3600 /
    F.col("duration_seconds")
)

valid = df.filter(
    (F.col("trip_distance") > 0) &
    (F.col("trip_distance") <= 100) &
    (F.col("speed_mph") <= 100) &
    (F.col("fare_amount") > 0) &
    (F.col("fare_amount") < float("inf")) &
    (F.col("total_amount") > 0) &
    (F.col("total_amount") < float("inf"))
)

valid = valid.withColumn(
    "distance_km",
    F.col("trip_distance") * 1.609344
)


# =====================================================
# 3. FARE PER KILOMETER
# =====================================================

valid = valid.withColumn(
    "fare_per_km",
    F.when(
        F.col("trip_distance") >= 0.1,
        F.col("fare_amount") / F.col("distance_km")
    )
)


# =====================================================
# 4. FINANCIAL INDICATORS
# =====================================================

def paid_indicator(column):

    return F.when(
        (F.col(column) >= 0) &
        (F.col(column) < float("inf")),
        F.when(
            F.col(column) > 0, 1.0
        ).otherwise(0.0)
    )


valid = (
    valid
    .withColumn(
        "paid_toll",
        paid_indicator("tolls_amount")
    )
    .withColumn(
        "paid_airport_fee",
        paid_indicator("Airport_fee")
    )
    .withColumn(
        "paid_congestion_fee",
        paid_indicator("congestion_surcharge")
    )
)

valid = valid.persist(StorageLevel.DISK_ONLY)

print("\nValid historical trips:", valid.count())


# =====================================================
# 5. CHRONOLOGICAL HISTORICAL AGGREGATION
# =====================================================

target_months = [
    f"2025-{month:02d}"
    for month in range(2, 13)
] + ["2026-01"]

output_path = (
    "data/reference/"
    "historical_financial_monthly_v4"
)

for target_month in target_months:

    cutoff = target_month + "-01"

    print(f"\n=== TARGET MONTH: {target_month} ===")

    history = valid.filter(
        F.col("tpep_dropoff_datetime") < cutoff
    )

    reference = history.groupBy(
        "PULocationID",
        "DOLocationID"
    ).agg(

        F.count("*").alias(
            "historical_financial_count"
        ),

        F.percentile_approx(
            "fare_amount", 0.5, 1000
        ).alias("historical_fare_amount"),

        F.percentile_approx(
            "total_amount", 0.5, 1000
        ).alias("historical_total_amount"),

        F.percentile_approx(
            "fare_per_km", 0.5, 1000
        ).alias("historical_fare_per_km"),

        F.avg("paid_toll").alias(
            "historical_toll_probability"
        ),

        F.avg("paid_airport_fee").alias(
            "historical_airport_fee_rate"
        ),

        F.avg("paid_congestion_fee").alias(
            "historical_congestion_fee_rate"
        ),

        F.count("fare_per_km").alias(
            "historical_fare_per_km_count"
        ),

        F.count("paid_toll").alias(
            "historical_toll_count"
        ),

        F.count("paid_airport_fee").alias(
            "historical_airport_fee_count"
        ),

        F.count("paid_congestion_fee").alias(
            "historical_congestion_fee_count"
        )
    )

    reference.write.mode("overwrite").parquet(
        f"{output_path}/target_month={target_month}"
    )

    print("Reference saved:", target_month)


# =====================================================
# 6. INSPECT FINAL REFERENCE
# =====================================================

reference_2026 = spark.read.parquet(
    f"{output_path}/target_month=2026-01"
)

print("\n=== FINAL FINANCIAL REFERENCE ===")

print("Total zone pairs:", reference_2026.count())

reference_2026.orderBy(
    F.desc("historical_financial_count")
).show(10, truncate=False)

print("\n=== SAME-ZONE EXAMPLE ===")

reference_2026.filter(
    (F.col("PULocationID") == 236) &
    (F.col("DOLocationID") == 236)
).show(truncate=False)

valid.unpersist()

spark.stop()
