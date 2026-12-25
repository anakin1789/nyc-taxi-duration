
from pyspark.sql import SparkSession, functions as F

spark = (
    SparkSession.builder
    .appName("Join-Historical-Financial-V4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# =====================================================
# 1. LOAD GOLD AND FINANCIAL REFERENCES
# =====================================================

gold = spark.read.parquet(
    "data/gold/trips_features_v4"
)

reference = spark.read.parquet(
    "data/reference/historical_financial_monthly_v4"
)

reference = reference.withColumnRenamed(
    "target_month",
    "financial_reference_month"
)

reference = reference.withColumn(
    "financial_reference_month",
    F.col("financial_reference_month").cast("string")
)


# =====================================================
# 2. DEFINE CHRONOLOGICAL REFERENCE MONTH
# =====================================================

gold = gold.withColumn(
    "financial_reference_month",

    F.when(
        F.year("tpep_pickup_datetime") >= 2026,
        F.lit("2026-01")
    ).otherwise(
        F.date_format(
            "tpep_pickup_datetime",
            "yyyy-MM"
        )
    )
)


# =====================================================
# 3. VERIFY REFERENCE UNIQUENESS
# =====================================================

join_keys = [
    "PULocationID",
    "DOLocationID",
    "financial_reference_month"
]

duplicates = (
    reference.groupBy(*join_keys)
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

assert duplicates == 0, "Duplicate financial references!"


# =====================================================
# 4. JOIN FINANCIAL FEATURES
# =====================================================

df = gold.join(
    reference,
    on=join_keys,
    how="left"
)


# =====================================================
# 5. MINIMUM HISTORICAL OBSERVATIONS
# =====================================================

minimum_count = 30

financial_features = {
    "historical_fare_amount":
        "historical_financial_count",

    "historical_total_amount":
        "historical_financial_count",

    "historical_fare_per_km":
        "historical_fare_per_km_count",

    "historical_toll_probability":
        "historical_toll_count",

    "historical_airport_fee_rate":
        "historical_airport_fee_count",

    "historical_congestion_fee_rate":
        "historical_congestion_fee_count"
}

for feature, count_column in financial_features.items():

    df = df.withColumn(
        feature,

        F.when(
            F.col(count_column) >= minimum_count,
            F.col(feature)
        ).otherwise(
            F.lit(None).cast("double")
        )
    )


# =====================================================
# 6. DATA AVAILABILITY INDICATORS
# =====================================================

for feature in financial_features:

    df = df.withColumn(
        feature + "_available",

        F.when(
            F.col(feature).isNotNull(), 1
        ).otherwise(0)
    )


# =====================================================
# 7. SAVE NEW GOLD DATASET
# =====================================================

output_path = (
    "data/gold/trips_features_v4_financial"
)

df.write.mode("overwrite").parquet(output_path)

print("\nFinancial Gold saved:", output_path)


# =====================================================
# 8. VERIFY OUTPUT
# =====================================================

result = spark.read.parquet(output_path)

total_rows = result.count()

print("\nTotal rows:", total_rows)

assert total_rows == 80415813, "Unexpected row count!"


# =====================================================
# 9. CHECK FINANCIAL FEATURE COVERAGE
# =====================================================

# Inspect training and validation only
evaluation = result.filter(
    F.col("tpep_pickup_datetime") < "2026-08-01"
)

evaluation = evaluation.withColumn(
    "dataset",

    F.when(
        F.year("tpep_pickup_datetime") == 2025,
        F.lit("TRAIN")
    ).otherwise(F.lit("VALIDATION"))
)

expressions = [
    F.count("*").alias("total_trips")
]

for feature in financial_features:

    expressions.append(
        F.round(
            F.avg(
                F.col(feature + "_available")
            ) * 100,
            4
        ).alias(feature + "_coverage_pct")
    )

print("\n=== FINANCIAL FEATURE COVERAGE ===")

evaluation.groupBy("dataset").agg(
    *expressions
).show(truncate=False)


# =====================================================
# 10. INSPECT EXAMPLE
# =====================================================

print("\n=== FINANCIAL FEATURE EXAMPLES ===")

evaluation.filter(
    (F.col("PULocationID") == 236) &
    (F.col("DOLocationID") == 236) &
    (F.col("financial_reference_month") == "2026-01")
).select(
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "historical_distance_km",
    *financial_features.keys()
).show(5, truncate=False)

spark.stop()

