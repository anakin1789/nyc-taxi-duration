
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Split-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read final Gold v4
df = spark.read.parquet(
    "data/gold/trips_features_v4"
)

# Chronological split
df = df.withColumn(
    "dataset_split",
    F.when(
        F.col("tpep_pickup_datetime") < "2026-01-01",
        "train"
    )
    .when(
        F.col("tpep_pickup_datetime") < "2026-08-01",
        "validation"
    )
    .otherwise("test")
)

# Check distribution
df.groupBy("dataset_split") \
    .agg(
        F.count("*").alias("total_trips"),
        F.min("tpep_pickup_datetime").alias("first_pickup"),
        F.max("tpep_pickup_datetime").alias("last_pickup")
    ) \
    .orderBy("dataset_split") \
    .show(truncate=False)

spark.stop()
