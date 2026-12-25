
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("Audit-Warmup-2024")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD DATA
# =====================================================

df = spark.read.option(
    "mergeSchema", "true"
).parquet("data/warmup/bronze/2024")


# =====================================================
# 2. INSPECT SCHEMA
# =====================================================

print("\n=== 2024 SCHEMA ===")

df.printSchema()

print("Number of columns:", len(df.columns))


# =====================================================
# 3. COMPARE WITH EXISTING SILVER DATASET
# =====================================================

existing = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

common = set(df.columns) & set(existing.columns)

print("\n=== COMMON COLUMNS ===")
print(sorted(common))

print("\n=== ONLY IN 2024 BRONZE ===")
print(sorted(set(df.columns) - set(existing.columns)))

print("\n=== ONLY IN EXISTING SILVER ===")
print(sorted(set(existing.columns) - set(df.columns)))

print("\n=== DIFFERENT DATA TYPES ===")

types_2024 = dict(df.dtypes)
types_existing = dict(existing.dtypes)

for c in sorted(common):
    if types_2024[c] != types_existing[c]:
        print(c, types_2024[c], types_existing[c])


# =====================================================
# 4. DERIVE TRIP DURATION
# =====================================================

df = df.withColumn(
    "duration_seconds",
    F.expr(
        "timestampdiff(SECOND, "
        "tpep_pickup_datetime, "
        "tpep_dropoff_datetime)"
    )
)


# =====================================================
# 5. DATA QUALITY AUDIT
# =====================================================

def count_if(condition, name):
    return F.count(
        F.when(condition, 1)
    ).alias(name)


df.agg(
    F.count("*").alias("total_rows"),

    F.min("tpep_pickup_datetime").alias("min_pickup"),
    F.max("tpep_pickup_datetime").alias("max_pickup"),

    F.min("duration_seconds").alias("min_duration"),
    F.max("duration_seconds").alias("max_duration"),
    F.avg("duration_seconds").alias("mean_duration"),

    count_if(
        F.col("duration_seconds") <= 0,
        "non_positive_duration"
    ),

    count_if(
        F.col("duration_seconds") < 60,
        "under_1_minute"
    ),

    count_if(
        F.col("duration_seconds") > 10800,
        "over_3_hours"
    ),

    count_if(
        F.col("duration_seconds").isNull(),
        "missing_duration"
    ),

    count_if(
        (F.col("tpep_pickup_datetime") < "2024-01-01") |
        (F.col("tpep_pickup_datetime") >= "2025-01-01"),
        "outside_2024"
    ),

    count_if(
        F.col("trip_distance") <= 0,
        "non_positive_distance"
    ),

    count_if(
        F.col("trip_distance") > 100,
        "distance_over_100_miles"
    ),

    count_if(
        F.col("trip_distance").isNull(),
        "missing_distance"
    )

).show(vertical=True, truncate=False)


# =====================================================
# 6. MONTHLY DISTRIBUTION
# =====================================================

print("\n=== MONTHLY DISTRIBUTION ===")

df.groupBy(
    F.date_format(
        "tpep_pickup_datetime", "yyyy-MM"
    ).alias("month")
).agg(
    F.count("*").alias("trips")
).orderBy("month").show(50, truncate=False)


# =====================================================
# 7. FINANCIAL FEATURES
# =====================================================

financial = [
    "fare_amount",
    "total_amount",
    "tolls_amount",
    "Airport_fee",
    "congestion_surcharge",
    "cbd_congestion_fee"
]

print("\n=== FINANCIAL COLUMN AVAILABILITY ===")

for c in financial:

    if c in df.columns:
        print(f"{c}: AVAILABLE")
    else:
        print(f"{c}: MISSING")


print("\n=== FINANCIAL QUALITY ===")

available = [
    c for c in financial if c in df.columns
]

expressions = []

for c in available:

    expressions.extend([
        F.min(c).alias(f"{c}_min"),
        F.max(c).alias(f"{c}_max"),
        F.avg(c).alias(f"{c}_mean"),

        count_if(
            F.col(c).isNull(),
            f"{c}_missing"
        ),

        count_if(
            F.col(c) < 0,
            f"{c}_negative"
        )
    ])

if expressions:
    df.agg(*expressions).show(
        vertical=True,
        truncate=False
    )

spark.stop()
