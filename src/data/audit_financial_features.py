
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("Financial-Feature-Audit")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# Load Silver: financial columns are not in Gold
df = spark.read.parquet(
    "data/silver/trips_stage3_strict_v4"
)

# Use 2025 training data only
df = df.filter(
    (F.col("tpep_pickup_datetime") >= "2025-01-01") &
    (F.col("tpep_pickup_datetime") < "2026-01-01")
)

# Same deterministic 3% training sample
df = df.filter(
    F.pmod(
        F.xxhash64(
            "tpep_pickup_datetime",
            "PULocationID",
            "DOLocationID"
        ),
        F.lit(10000)
    ) < 300
)

# Financial columns to investigate
financial = [
    "fare_amount",
    "total_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
    "cbd_congestion_fee"
]

columns = [
    "duration_seconds",
    "trip_distance"
] + financial

missing = [
    c for c in columns
    if c not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.select(*columns).cache()

print("\nTotal sampled trips:", df.count())

# =====================================================
# 1. FINANCIAL DATA QUALITY
# =====================================================

print("\n=== FINANCIAL DATA QUALITY ===")

results = []

for feature in financial:

    stats = df.agg(
        F.count(F.col(feature)).alias("non_null"),

        F.sum(
            F.when(
                F.col(feature).isNull(), 1
            ).otherwise(0)
        ).alias("nulls"),

        F.sum(
            F.when(
                F.col(feature) < 0, 1
            ).otherwise(0)
        ).alias("negative"),

        F.sum(
            F.when(
                F.col(feature) == 0, 1
            ).otherwise(0)
        ).alias("zeros"),

        F.min(feature).alias("minimum"),
        F.max(feature).alias("maximum"),
        F.avg(feature).alias("mean"),

        F.percentile_approx(
            feature, 0.5, 10000
        ).alias("median")

    ).first()

    results.append({
        "feature": feature,
        **stats.asDict()
    })

spark.createDataFrame(results).show(
    20, truncate=False
)

# =====================================================
# 2. PEARSON CORRELATION
# =====================================================

print("\n=== FINANCIAL CORRELATIONS ===")

expressions = []

for feature in financial:

    expressions.extend([
        F.corr(
            feature,
            "duration_seconds"
        ).alias(feature + "_duration"),

        F.corr(
            feature,
            "trip_distance"
        ).alias(feature + "_distance")
    ])

correlations = df.agg(*expressions).first()

correlation_results = []

for feature in financial:

    correlation_results.append({
        "feature": feature,
        "corr_duration": correlations[
            feature + "_duration"
        ],
        "corr_distance": correlations[
            feature + "_distance"
        ]
    })

spark.createDataFrame(
    correlation_results
).orderBy(
    F.desc(F.abs(F.col("corr_duration")))
).show(20, truncate=False)



# =====================================================
# 3. TRIP DISTANCE QUALITY
# =====================================================

print("\n=== DISTANCE QUALITY ===")

df.agg(
    F.min("trip_distance").alias("minimum"),

    F.max("trip_distance").alias("maximum"),

    F.avg("trip_distance").alias("mean"),

    F.percentile_approx(
        "trip_distance",
        [0.25, 0.5, 0.75, 0.95, 0.99, 0.999],
        10000
    ).alias("percentiles"),

    F.count(
        F.when(F.col("trip_distance") == 0, 1)
    ).alias("zero_distance"),

    F.count(
        F.when(F.col("trip_distance") < 0, 1)
    ).alias("negative_distance"),

    F.count(
        F.when(F.col("trip_distance") > 100, 1)
    ).alias("over_100_miles"),

    F.count(
        F.when(F.col("trip_distance") > 1000, 1)
    ).alias("over_1000_miles")

).show(truncate=False)


# =====================================================
# 4. FILTERED CORRELATION ANALYSIS
# =====================================================

valid_distance = df.filter(
    (F.col("trip_distance") > 0) &
    (F.col("trip_distance") <= 100)
)

valid_financial = valid_distance.filter(
    (F.col("fare_amount") > 0) &
    (F.col("total_amount") > 0) &
    (F.col("fare_amount") < float("inf")) &
    (F.col("total_amount") < float("inf"))
)

datasets = [
    ("Original sample", df),
    ("Valid distance only", valid_distance),
    ("Valid distance and prices", valid_financial)
]

for name, dataset in datasets:

    print(f"\n=== {name.upper()} ===")

    dataset.agg(
        F.count("*").alias("rows"),

        F.corr(
            "fare_amount",
            "trip_distance"
        ).alias("fare_vs_distance"),

        F.corr(
            "total_amount",
            "trip_distance"
        ).alias("total_vs_distance"),

        F.corr(
            "fare_amount",
            "duration_seconds"
        ).alias("fare_vs_duration"),

        F.corr(
            "total_amount",
            "duration_seconds"
        ).alias("total_vs_duration"),

        F.corr(
            "trip_distance",
            "duration_seconds"
        ).alias("distance_vs_duration"),

        F.corr(
            "fare_amount",
            "total_amount"
        ).alias("fare_vs_total")

    ).show(truncate=False)


df.unpersist()
spark.stop()

