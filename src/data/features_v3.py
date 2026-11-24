
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Start Spark
spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Gold-V3")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read cleaned Gold v2
df = spark.read.parquet("data/gold/trips_features_v2")

# Read taxi-zone center coordinates
zones = (
    spark.read
    .option("header", True)
    .csv("data/reference/taxi_zone_centroids.csv")
    .select(
        F.col("LocationID").cast("int").alias("LocationID"),
        F.col("latitude").cast("double").alias("latitude"),
        F.col("longitude").cast("double").alias("longitude")
    )
)

# Prepare pickup zone coordinates
pickup_zones = zones.select(
    F.col("LocationID").alias("pickup_zone_id"),
    F.col("latitude").alias("pickup_lat"),
    F.col("longitude").alias("pickup_lon")
)

# Prepare drop-off zone coordinates
dropoff_zones = zones.select(
    F.col("LocationID").alias("dropoff_zone_id"),
    F.col("latitude").alias("dropoff_lat"),
    F.col("longitude").alias("dropoff_lon")
)

# Join pickup and drop-off coordinates
df_geo = (
    df.join(
        F.broadcast(pickup_zones),
        F.col("PULocationID") == F.col("pickup_zone_id"),
        "left"
    )
    .drop("pickup_zone_id")
    .join(
        F.broadcast(dropoff_zones),
        F.col("DOLocationID") == F.col("dropoff_zone_id"),
        "left"
    )
    .drop("dropoff_zone_id")
)

# Identify records with missing geographical references
df_geo = df_geo.withColumn(
    "distance_reference_missing",
    F.when(
        F.col("pickup_lat").isNull() |
        F.col("pickup_lon").isNull() |
        F.col("dropoff_lat").isNull() |
        F.col("dropoff_lon").isNull(),
        1
    ).otherwise(0)
)

# Convert coordinates to radians
lat1 = F.radians(F.col("pickup_lat"))
lon1 = F.radians(F.col("pickup_lon"))

lat2 = F.radians(F.col("dropoff_lat"))
lon2 = F.radians(F.col("dropoff_lon"))

# Calculate Haversine distance
a = (
    F.pow(F.sin((lat2 - lat1) / 2), 2)
    +
    F.cos(lat1) * F.cos(lat2)
    *
    F.pow(F.sin((lon2 - lon1) / 2), 2)
)

# Keep a within [0, 1] for numerical stability
a = F.least(F.lit(1.0), F.greatest(F.lit(0.0), a))

# Earth's approximate radius in kilometers
R = 6371.0

# Calculate estimated distance between zone centroids
df_geo = df_geo.withColumn(
    "estimated_distance_km",
    F.when(
        F.col("distance_reference_missing") == 0,
        2 * R * F.asin(F.sqrt(a))
    ).otherwise(F.lit(0.0))
)

# Keep original Gold features and new geographical features
df_gold_v3 = df_geo.select(
    *df.columns,
    "estimated_distance_km",
    "distance_reference_missing"
)

# Verify results
print("\n=== GOLD V3 GEOGRAPHICAL FEATURES ===")

df_gold_v3.select(
    "PULocationID",
    "DOLocationID",
    "estimated_distance_km",
    "distance_reference_missing",
    "duration_seconds"
).show(10, truncate=False)

# Save Gold v3 without overwriting previous versions
df_gold_v3.write.mode("overwrite").parquet(
    "data/gold/trips_features_v3"
)

print("\nGold v3 saved successfully!")

spark.stop()
