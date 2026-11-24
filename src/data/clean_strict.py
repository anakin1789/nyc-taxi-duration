
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Start Spark
spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Strict-Cleaning")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read the original Silver Stage 3 dataset
df = spark.read.parquet(
    "data/silver/trips_stage3"
)

# Apply experimental duration cleaning rules
df_strict = df.filter(
    (F.col("duration_seconds") >= 60) &
    (F.col("duration_seconds") <= 10800)
)

# Compare the number of records
original_count = df.count()
cleaned_count = df_strict.count()

print("Original Silver records:", original_count)
print("Strict Silver records:", cleaned_count)
print("Removed records:", original_count - cleaned_count)

# Save a new Silver version without overwriting the original
df_strict.write \
    .mode("overwrite") \
    .parquet("data/silver/trips_stage3_strict")

print("Strict Silver dataset saved successfully!")

spark.stop()
