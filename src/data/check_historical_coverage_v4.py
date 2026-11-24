from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Historical-Coverage-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

gold = spark.read.parquet(
    "data/gold/trips_features_v4_base"
)

history = spark.read.parquet(
    "data/reference/historical_distance_2025_v4"
)

# Sample 0.3% of the 2026 validation period
validation = gold.filter(
    (F.col("tpep_pickup_datetime") >= "2026-01-01") &
    (F.col("tpep_pickup_datetime") < "2026-08-01")
)

validation = validation.filter(
    F.pmod(
        F.xxhash64(
            "tpep_pickup_datetime",
            "PULocationID",
            "DOLocationID"
        ),
        F.lit(10000)
    ) < 30
)

joined = validation.join(
    F.broadcast(history),
    ["PULocationID", "DOLocationID"],
    "left"
)

joined.agg(
    F.count("*").alias("validation_sample"),
    F.sum(
        F.when(
            F.col("historical_trip_count") >= 30, 1
        ).otherwise(0)
    ).alias("routes_with_30_plus_history"),
    F.sum(
        F.when(
            F.col("historical_trip_count").isNull(), 1
        ).otherwise(0)
    ).alias("routes_without_history"),
    F.sum(
        F.when(
            F.col("historical_trip_count").between(1, 29), 1
        ).otherwise(0)
    ).alias("routes_with_limited_history")
).show(truncate=False)

spark.stop()