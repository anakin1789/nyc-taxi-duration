
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Gold-v4.1")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 1. Existing Gold v4
df = spark.read.parquet(
    "data/gold/trips_features_v4"
)

# 2. Zone geometry
geometry = (
    spark.read.option("header", True)
    .csv("data/reference/taxi_zone_geometry_v4.csv")
    .select(
        F.col("LocationID").cast("int").alias("zone_id"),
        *[
            F.col(c).cast("double").alias(c)
            for c in [
                "zone_area_km2",
                "zone_radius_km",
                "zone_diameter_km"
            ]
        ]
    )
)

# 3. Zone centroid coordinates
centroids = (
    spark.read.option("header", True)
    .csv("data/reference/taxi_zone_centroids.csv")
    .select(
        F.col("LocationID").cast("int").alias("zone_id"),
        F.col("latitude").cast("double").alias("lat"),
        F.col("longitude").cast("double").alias("lon")
    )
)

# Validate lookup uniqueness before joining
for name, lookup in [
    ("geometry", geometry),
    ("centroids", centroids)
]:
    duplicates = (
        lookup.groupBy("zone_id")
        .count()
        .filter(F.col("count") > 1)
        .limit(1)
        .count()
    )
    assert duplicates == 0, f"Duplicate {name} zone IDs"

zones = geometry.join(centroids, "zone_id", "left")

columns = [
    "zone_area_km2",
    "zone_radius_km",
    "zone_diameter_km",
    "lat",
    "lon"
]

# 4. Prepare pickup and drop-off references
pickup = zones.select(
    F.col("zone_id").alias("pickup_geo_id"),
    *[F.col(c).alias("pickup_" + c) for c in columns]
)

dropoff = zones.select(
    F.col("zone_id").alias("dropoff_geo_id"),
    *[F.col(c).alias("dropoff_" + c) for c in columns]
)

# 5. Join geometry to each trip
df = (
    df.join(
        F.broadcast(pickup),
        F.col("PULocationID") == F.col("pickup_geo_id"),
        "left"
    ).drop("pickup_geo_id")
    .join(
        F.broadcast(dropoff),
        F.col("DOLocationID") == F.col("dropoff_geo_id"),
        "left"
    ).drop("dropoff_geo_id")
)

# 6. Flag missing geometry
df = df.withColumn(
    "geometry_reference_missing",
    F.when(
        F.col("pickup_zone_area_km2").isNull() |
        F.col("dropoff_zone_area_km2").isNull(),
        1
    ).otherwise(0)
)

# 7. Same-zone geographical diameter
df = df.withColumn(
    "same_zone_diameter_km",
    F.when(
        F.col("PULocationID") == F.col("DOLocationID"),
        F.col("pickup_zone_diameter_km")
    ).otherwise(0.0)
)

# 8. Geographical direction features
df = (
    df.withColumn(
        "delta_lat",
        F.col("dropoff_lat") - F.col("pickup_lat")
    )
    .withColumn(
        "delta_lon",
        F.col("dropoff_lon") - F.col("pickup_lon")
    )
)

# Missing references: use 0, but preserve missing flags
new_features = [
    "pickup_zone_area_km2",
    "dropoff_zone_area_km2",
    "pickup_zone_radius_km",
    "dropoff_zone_radius_km",
    "pickup_lat",
    "pickup_lon",
    "dropoff_lat",
    "dropoff_lon",
    "delta_lat",
    "delta_lon",
    "same_zone_diameter_km"
]

df = df.fillna(0.0, subset=new_features)

# 9. Inspect examples
df.select(
    "PULocationID",
    "DOLocationID",
    "estimated_distance_km",
    "historical_distance_km",
    "pickup_zone_area_km2",
    "same_zone_diameter_km",
    "geometry_reference_missing"
).show(10, truncate=False)

# 10. Save new Gold version
df.write.mode("overwrite").parquet(
    "data/gold/trips_features_v4_1"
)

print("Gold v4.1 saved successfully!")

spark.stop()
