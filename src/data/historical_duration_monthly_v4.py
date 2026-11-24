
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Historical-Duration-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 1. Read our cleaned Silver v4 dataset
df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

# 2. Select only trips picked up in 2025
history = (
    df.filter(
        (F.col("tpep_pickup_datetime") >= "2025-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-01-01") &
        F.col("duration_seconds").between(60, 10800)
    )
    .select(
        "PULocationID",
        "DOLocationID",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "duration_seconds"
    )
)

# 3. Divide the day into six four-hour periods
history = history.withColumn(
    "pickup_time_bin",
    F.floor(
        F.hour("tpep_pickup_datetime") / 4
    ).cast("int")
)

# 4. Create time-aware monthly lookups
cutoffs = [
    f"2025-{month:02d}-01"
    for month in range(2, 13)
] + ["2026-01-01"]

output = "data/reference/historical_duration_monthly_v4"

for i, cutoff in enumerate(cutoffs):

    target_month = cutoff[:7]

    # Only use trips completed before the target month
    past = history.filter(
        F.col("tpep_dropoff_datetime") < F.lit(cutoff)
    )

    # 5. Aggregate historical trip durations
    lookup = past.groupBy(
        "PULocationID",
        "DOLocationID",
        "pickup_time_bin"
    ).agg(
        F.expr(
            "percentile_approx(duration_seconds, 0.5, 1000)"
        ).cast("double").alias(
            "historical_duration_by_route_time"
        ),

        F.count("*").alias(
            "historical_duration_trip_count"
        )
    ).withColumn(
        "target_month",
        F.lit(target_month)
    )

    # 6. Save the monthly reference
    lookup.write \
        .mode("overwrite" if i == 0 else "append") \
        .partitionBy("target_month") \
        .parquet(output)

    print(f"Saved duration lookup for {target_month}")

print("All historical-duration lookups saved!")

spark.stop()
