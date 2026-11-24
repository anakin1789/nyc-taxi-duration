from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Check-Gold-v4-Base")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

df = spark.read.parquet("data/gold/trips_features_v4_base")

df.select(
    F.count("*").alias("total_trips"),
    F.sum(F.col("estimated_distance_km").isNull().cast("long"))
        .alias("null_distances"),
    F.sum("distance_reference_missing")
        .alias("missing_centroids"),
    F.sum("is_same_zone")
        .alias("same_zone_trips")
).show()

spark.stop()