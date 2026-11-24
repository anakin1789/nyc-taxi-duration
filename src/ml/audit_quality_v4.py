
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Quality-Audit-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

df = spark.read.parquet(
    "data/gold/trips_features_v4"
)

# Exclude the test period from this experiment
df = df.filter(
    F.col("tpep_pickup_datetime") < "2026-08-01"
)

df = df.withColumn(
    "split",
    F.when(
        F.col("tpep_pickup_datetime") < "2026-01-01",
        "train"
    ).otherwise("validation")
)

flags = [
    "suspicious_distance",
    "extreme_distance",
    "unrealistic_speed"
]

# Treat null flags as false for this audit
for flag in flags:
    df = df.withColumn(
        flag,
        F.coalesce(F.col(flag), F.lit(False))
    )

df = df.withColumn(
    "any_suspicious",
    F.col("suspicious_distance") |
    F.col("extreme_distance") |
    F.col("unrealistic_speed")
)

result = df.groupBy("split").agg(
    F.count("*").alias("total_trips"),
    F.sum(F.col("suspicious_distance").cast("long"))
        .alias("suspicious_distance"),
    F.sum(F.col("extreme_distance").cast("long"))
        .alias("extreme_distance"),
    F.sum(F.col("unrealistic_speed").cast("long"))
        .alias("unrealistic_speed"),
    F.sum(F.col("any_suspicious").cast("long"))
        .alias("any_suspicious")
)

result.show(truncate=False)

spark.stop()
