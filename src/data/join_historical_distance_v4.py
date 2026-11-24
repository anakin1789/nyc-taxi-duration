
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Gold-v4-Historical-Distance")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read Gold v4 Base
gold = spark.read.parquet(
    "data/gold/trips_features_v4_base"
)

# Read leakage-safe monthly reference tables
history = spark.read.parquet(
    "data/reference/historical_distance_monthly_v4"
)

history = history.select(
    "PULocationID",
    "DOLocationID",
    "target_month",
    F.col("historical_distance_km").alias(
        "historical_distance_candidate_km"
    ),
    "historical_trip_count"
)

# Determine which historical lookup each trip may use
gold = gold.withColumn(
    "target_month",
    F.when(
        F.year("tpep_pickup_datetime") == 2026,
        F.lit("2026-01")
    ).otherwise(
        F.date_format("tpep_pickup_datetime", "yyyy-MM")
    )
)

# Protect against duplicate lookup keys
keys = ["PULocationID", "DOLocationID", "target_month"]

duplicates = (
    history.groupBy(*keys)
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

assert duplicates == 0, "Duplicate historical lookup keys!"

# Join historical data
df = gold.join(
    F.broadcast(history),
    keys,
    "left"
)

# Require at least 30 reliable historical trips
df = df.withColumn(
    "historical_distance_available",
    F.when(
        (F.col("historical_trip_count") >= 30) &
        (F.col("historical_distance_candidate_km") > 0),
        1
    ).otherwise(0)
)

# Use historical distance when reliable;
# otherwise fall back to the centroid distance
df = df.withColumn(
    "historical_distance_km",
    F.when(
        F.col("historical_distance_available") == 1,
        F.col("historical_distance_candidate_km")
    ).otherwise(F.col("estimated_distance_km"))
)

df = df.withColumn(
    "historical_trip_count",
    F.coalesce(F.col("historical_trip_count"), F.lit(0))
)

# Remove temporary lookup columns
df = df.drop(
    "target_month",
    "historical_distance_candidate_km"
)

# Inspect 2026 same-zone trips
print("=== HISTORICAL DISTANCE EXAMPLES ===")

df.filter(
    (F.year("tpep_pickup_datetime") == 2026) &
    (F.col("is_same_zone") == 1)
).select(
    "PULocationID",
    "DOLocationID",
    "estimated_distance_km",
    "historical_distance_km",
    "historical_trip_count",
    "historical_distance_available"
).show(10, truncate=False)

# Save without overwriting Gold Base
df.write.mode("overwrite").parquet(
    "data/gold/trips_features_v4_distance"
)

print("Gold v4 historical distance saved!")

spark.stop()
