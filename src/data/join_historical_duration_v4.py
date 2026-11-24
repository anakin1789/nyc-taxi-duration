
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Gold-v4-Historical-Duration")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

# 1. Read Gold v4 with historical distance
gold = spark.read.parquet(
    "data/gold/trips_features_v4_distance"
)

# 2. Read monthly historical-duration lookups
history = spark.read.parquet(
    "data/reference/historical_duration_monthly_v4"
)

# 3. Determine the appropriate lookup month
gold = gold.withColumn(
    "target_month",
    F.when(
        F.year("tpep_pickup_datetime") == 2026,
        F.lit("2026-01")
    ).otherwise(
        F.date_format("tpep_pickup_datetime", "yyyy-MM")
    )
)

# 4. Divide pickup time into six four-hour periods
gold = gold.withColumn(
    "pickup_time_bin",
    F.floor(F.col("pickup_hour") / 4).cast("int")
)

# 5. Verify the historical lookup has unique keys
keys = [
    "PULocationID",
    "DOLocationID",
    "pickup_time_bin",
    "target_month"
]

duplicates = (
    history.groupBy(*keys)
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

assert duplicates == 0, "Duplicate historical duration keys!"

# 6. Join the correct historical records
df = gold.join(
    history,
    keys,
    "left"
)

# 7. Require at least 30 previous trips
df = df.withColumn(
    "historical_duration_available",
    F.when(
        (F.col("historical_duration_trip_count") >= 30) &
        F.col("historical_duration_by_route_time").isNotNull(),
        1
    ).otherwise(0)
)

# 8. Keep estimates only when sufficiently supported
df = df.withColumn(
    "historical_duration_by_route_time",
    F.when(
        F.col("historical_duration_available") == 1,
        F.col("historical_duration_by_route_time")
    ).otherwise(F.lit(None).cast("double"))
)

df = df.withColumn(
    "historical_duration_trip_count",
    F.coalesce(
        F.col("historical_duration_trip_count"),
        F.lit(0)
    )
)

# Remove temporary join column
df = df.drop("target_month")

# 9. Inspect examples from 2026
print("=== HISTORICAL DURATION EXAMPLES ===")

df.filter(
    F.year("tpep_pickup_datetime") == 2026
).select(
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "pickup_time_bin",
    "historical_distance_km",
    "historical_duration_by_route_time",
    "historical_duration_trip_count",
    "historical_duration_available"
).show(10, truncate=False)

# 10. Save final Gold v4
df.write.mode("overwrite").parquet(
    "data/gold/trips_features_v4"
)

print("Final Gold v4 saved successfully!")

spark.stop()
