
import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Gold-v4-Base")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 1. Read the new strictly cleaned Silver dataset
df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

# 2. Existing temporal features
df = (
    df.withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
      .withColumn("pickup_day_of_week", F.dayofweek("tpep_pickup_datetime"))
      .withColumn("pickup_month", F.month("tpep_pickup_datetime"))
      .withColumn(
          "is_weekend",
          F.when(F.col("pickup_day_of_week").isin(1, 7), 1).otherwise(0)
      )
      .withColumn(
          "is_rush_hour",
          F.when(
              (F.col("is_weekend") == 0) &
              (
                  F.col("pickup_hour").between(7, 9) |
                  F.col("pickup_hour").between(16, 19)
              ),
              1
          ).otherwise(0)
      )
)

# 3. New cyclical hour features
df = (
    df.withColumn(
        "hour_sin",
        F.sin(2 * math.pi * F.col("pickup_hour") / 24)
    )
    .withColumn(
        "hour_cos",
        F.cos(2 * math.pi * F.col("pickup_hour") / 24)
    )
)

# 4. Borough and airport features
df = (
    df.withColumn(
        "is_cross_borough",
        F.when(
            F.col("pickup_borough").isNotNull() &
            F.col("dropoff_borough").isNotNull() &
            (F.col("pickup_borough") != F.col("dropoff_borough")),
            1
        ).otherwise(0)
    )
    .withColumn(
        "is_airport_pickup",
        F.when(F.col("pickup_zone").rlike("(?i)airport"), 1).otherwise(0)
    )
    .withColumn(
        "is_airport_dropoff",
        F.when(F.col("dropoff_zone").rlike("(?i)airport"), 1).otherwise(0)
    )
)

# 5. Load zone centroids
zones = (
    spark.read
    .option("header", True)
    .csv("data/reference/taxi_zone_centroids.csv")
    .select(
        F.col("LocationID").cast("int").alias("LocationID"),
        F.col("latitude").cast("double").alias("latitude"),
        F.col("longitude").cast("double").alias("longitude")
    )
    .dropDuplicates(["LocationID"])
)

pickup_zones = zones.select(
    F.col("LocationID").alias("pickup_id"),
    F.col("latitude").alias("pickup_lat"),
    F.col("longitude").alias("pickup_lon")
)

dropoff_zones = zones.select(
    F.col("LocationID").alias("dropoff_id"),
    F.col("latitude").alias("dropoff_lat"),
    F.col("longitude").alias("dropoff_lon")
)

# 6. Join centroid coordinates
df = (
    df.join(
        F.broadcast(pickup_zones),
        F.col("PULocationID") == F.col("pickup_id"),
        "left"
    )
    .drop("pickup_id")
    .join(
        F.broadcast(dropoff_zones),
        F.col("DOLocationID") == F.col("dropoff_id"),
        "left"
    )
    .drop("dropoff_id")
)

df = df.withColumn(
    "distance_reference_missing",
    F.when(
        F.col("pickup_lat").isNull() |
        F.col("pickup_lon").isNull() |
        F.col("dropoff_lat").isNull() |
        F.col("dropoff_lon").isNull(),
        1
    ).otherwise(0)
)

# 7. Calculate centroid Haversine distance
lat1 = F.radians(F.col("pickup_lat"))
lat2 = F.radians(F.col("dropoff_lat"))
lon1 = F.radians(F.col("pickup_lon"))
lon2 = F.radians(F.col("dropoff_lon"))

a = (
    F.pow(F.sin((lat2 - lat1) / 2), 2)
    + F.cos(lat1) * F.cos(lat2)
    * F.pow(F.sin((lon2 - lon1) / 2), 2)
)

a = F.least(F.lit(1.0), F.greatest(F.lit(0.0), a))

df = df.withColumn(
    "estimated_distance_km",
    F.when(
        F.col("distance_reference_missing") == 0,
        2 * 6371.0 * F.asin(F.sqrt(a))
    ).otherwise(0.0)
)

# 8. Existing ML interaction features
df = (
    df.withColumn(
        "is_same_zone",
        F.when(
            (F.col("PULocationID") == F.col("DOLocationID")) &
            (F.col("distance_reference_missing") == 0),
            1
        ).otherwise(0)
    )
    .withColumn(
        "distance_rush_hour_km",
        F.col("estimated_distance_km") * F.col("is_rush_hour")
    )
)

# 9. Select only safe predictors and the target label
df_gold = df.select(
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "pickup_hour",
    "pickup_day_of_week",
    "pickup_month",
    "is_weekend",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "pickup_borough",
    "dropoff_borough",
    "is_cross_borough",
    "is_airport_pickup",
    "is_airport_dropoff",
    "estimated_distance_km",
    "distance_reference_missing",
    "is_same_zone",
    "distance_rush_hour_km",
    "duration_seconds",
    "suspicious_distance",
    "extreme_distance",
    "unrealistic_speed",
)

print("=== GOLD V4 BASE SCHEMA ===")
df_gold.printSchema()

df_gold.select(
    "PULocationID",
    "DOLocationID",
    "estimated_distance_km",
    "is_same_zone",
    "hour_sin",
    "hour_cos"
).show(5, truncate=False)

# 10. Save separately from the old Gold datasets
df_gold.write.mode("overwrite").parquet(
    "data/gold/trips_features_v4_base"
)

print("Gold v4 base saved successfully!")

spark.stop()
