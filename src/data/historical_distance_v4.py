
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Historical-Distance-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 1. Read strictly cleaned Silver
df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

# 2. Use only 2025 trips
history = df.filter(
    (F.col("tpep_pickup_datetime") >= "2025-01-01") &
    (F.col("tpep_pickup_datetime") < "2026-01-01")
)

# 3. Exclude unreliable distance measurements
history = history.filter(
    (F.col("trip_distance") > 0) &
    (F.col("trip_distance") <= 100) &
    (~F.coalesce(F.col("unrealistic_speed"), F.lit(False))) &
    (~F.coalesce(F.col("extreme_distance"), F.lit(False)))
)

# 4. Historical median distance for each zone pair
historical_distance = history.groupBy(
    "PULocationID",
    "DOLocationID"
).agg(
    F.expr(
        "percentile_approx(trip_distance * 1.609344, 0.5, 1000)"
    ).alias("historical_distance_km"),
    F.count("*").alias("historical_trip_count")
)

# 5. Inspect examples
historical_distance.orderBy(
    F.desc("historical_trip_count")
).show(10, truncate=False)

# 6. Save the reference table
historical_distance.write.mode("overwrite").parquet(
    "data/reference/historical_distance_2025_v4"
)

print("2025 historical distance reference saved!")

spark.stop()
