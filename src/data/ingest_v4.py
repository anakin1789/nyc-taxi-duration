
from pathlib import Path
from collections import Counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Bronze-v4")
    .master("local[2]")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 2. Discover all monthly files recursively
files = sorted(
    Path("data/bronze").rglob("yellow_tripdata_*.parquet")
)

# Expected study period: Jan 2025 - Sep 2026
expected = {
    f"yellow_tripdata_2025-{m:02d}.parquet"
    for m in range(1, 13)
} | {
    f"yellow_tripdata_2026-{m:02d}.parquet"
    for m in range(1, 10)
}

file_counts = Counter(file.name for file in files)

missing = expected - set(file_counts)
duplicates = [
    name for name, count in file_counts.items()
    if count > 1
]
unexpected = set(file_counts) - expected

if missing or duplicates or unexpected:
    raise ValueError(
        f"Missing: {sorted(missing)}\n"
        f"Duplicates: {duplicates}\n"
        f"Unexpected: {sorted(unexpected)}"
    )

print("Monthly files detected:", len(files))

# 3. Read and merge the two compatible schemas
df = (
    spark.read
    .option("mergeSchema", "true")
    .parquet(*[str(file.resolve()) for file in files])
)

# 4. Inspect the unified dataset
df.printSchema()

df.select(
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance"
).show(5, truncate=False)

# 5. Check record count and timestamp range
print("Total raw trips:", df.count())

df.select(
    F.min("tpep_pickup_datetime").alias("first_pickup"),
    F.max("tpep_pickup_datetime").alias("last_pickup")
).show(truncate=False)

# 6. Count trips outside the study period
outside = df.filter(
    (F.col("tpep_pickup_datetime") < "2025-01-01") |
    (F.col("tpep_pickup_datetime") >= "2026-10-01")
)

print("Trips outside study period:", outside.count())

# Important: Do not filter or modify Bronze data.
spark.stop()
