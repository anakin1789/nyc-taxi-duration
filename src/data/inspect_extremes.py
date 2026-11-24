
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Extreme-Trip-Investigation")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read original Silver dataset before strict filtering
df = spark.read.parquet("data/silver/trips_stage3")

# Investigate the five most suspicious validation trips
suspicious_pickups = [
    "2026-07-13 14:13:29",
    "2026-06-10 11:18:05",
    "2026-06-05 18:31:35",
    "2026-07-13 20:06:28",
    "2026-06-29 16:06:33"
]

# Compare recorded pickup, dropoff, duration and distance
df.filter(
    F.col("tpep_pickup_datetime").cast("string").isin(
        suspicious_pickups
    )
).select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "duration_seconds"
).orderBy("tpep_pickup_datetime").show(20, truncate=False)

spark.stop()
