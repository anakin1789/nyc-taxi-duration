
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Historical-Distance-Monthly-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read historical records from Silver, not Gold
df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

# Use only 2025 completed trips with reliable distances
history = (
    df.filter(
        (F.col("tpep_pickup_datetime") >= "2025-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-01-01") &
        (F.col("tpep_dropoff_datetime") < "2026-01-01") &
        (F.col("trip_distance") > 0) &
        (F.col("trip_distance") <= 100) &
        (~F.coalesce(F.col("unrealistic_speed"), F.lit(False))) &
        (~F.coalesce(F.col("extreme_distance"), F.lit(False)))
    )
    .select(
        "PULocationID",
        "DOLocationID",
        "tpep_dropoff_datetime",
        "trip_distance"
    )
)

output = "data/reference/historical_distance_monthly_v4"

# February–December 2025, plus January 2026
cutoffs = [
    f"2025-{month:02d}-01"
    for month in range(2, 13)
] + ["2026-01-01"]

for i, cutoff in enumerate(cutoffs):
    target_month = cutoff[:7]

    # Only journeys completed BEFORE the target month
    past = history.filter(
        F.col("tpep_dropoff_datetime") < cutoff
    )

    lookup = past.groupBy(
        "PULocationID",
        "DOLocationID"
    ).agg(
        F.expr(
            "percentile_approx(trip_distance * 1.609344, 0.5, 1000)"
        ).alias("historical_distance_km"),
        F.count("*").alias("historical_trip_count")
    ).withColumn(
        "target_month", F.lit(target_month)
    )

    lookup.write \
        .mode("overwrite" if i == 0 else "append") \
        .partitionBy("target_month") \
        .parquet(output)

    print(f"Saved historical lookup for {target_month}")

print("All monthly historical-distance lookups saved!")

spark.stop()
