
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Gold-V3-Quality-Audit")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read the existing Gold v3 dataset
df = spark.read.parquet("data/gold/trips_features_v3")

# Features to inspect
columns = [
    "tpep_pickup_datetime",
    "duration_seconds",
    "pickup_hour",
    "pickup_day_of_week",
    "pickup_month",
    "is_rush_hour",
    "PULocationID",
    "DOLocationID",
    "estimated_distance_km",
    "distance_reference_missing"
]

print("\n=== 1. NULL VALUES ===")

df.select([
    F.count(F.when(F.col(c).isNull(), 1)).alias(c)
    for c in columns
]).show(truncate=False)

print("\n=== 2. INVALID VALUES ===")

df.agg(
    F.count("*").alias("total_trips"),

    F.sum(
        (F.col("duration_seconds") < 60).cast("long")
    ).alias("under_1_minute"),

    F.sum(
        (F.col("duration_seconds") > 10800).cast("long")
    ).alias("over_3_hours"),

    F.sum(
        (F.col("estimated_distance_km") < 0).cast("long")
    ).alias("negative_distances"),

    F.sum(
        F.isnan("estimated_distance_km").cast("long")
    ).alias("nan_distances"),

    F.sum(
        (F.col("distance_reference_missing") == 1).cast("long")
    ).alias("missing_zone_references"),

    F.sum(
        (F.col("PULocationID") <= 0).cast("long")
    ).alias("invalid_pickup_ids"),

    F.sum(
        (F.col("DOLocationID") <= 0).cast("long")
    ).alias("invalid_dropoff_ids")

).show(truncate=False)

spark.stop()
