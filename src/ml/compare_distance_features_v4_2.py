
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler
)
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark import StorageLevel

# =====================================================
# 1. SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("Evaluate-Best-Distance-Model-v4.2")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# =====================================================
# 2. LOAD DATA
# =====================================================

gold = spark.read.parquet(
    "data/gold/trips_features_v4"
)

distances = (
    spark.read
    .option("header", True)
    .csv("data/reference/zone_pair_distances_v4_2.csv")
    .select(
        F.col("PULocationID").cast("int").alias("PULocationID"),
        F.col("DOLocationID").cast("int").alias("DOLocationID"),
        F.col("manhattan_distance_km").cast("double"),
        F.col("effective_distance_km").cast("double")
    )
)

assert (
    distances.groupBy("PULocationID", "DOLocationID")
    .count()
    .filter("count > 1")
    .limit(1)
    .count()
) == 0, "Duplicate zone-pair keys!"

# =====================================================
# 3. CHRONOLOGICAL SPLIT + STABLE SAMPLING
# =====================================================

def stable_sample(df, threshold):
    return df.filter(
        F.pmod(
            F.xxhash64(
                "tpep_pickup_datetime",
                "PULocationID",
                "DOLocationID"
            ),
            F.lit(10000)
        ) < threshold
    )

# Training: 2025, approximately 3%
train = stable_sample(
    gold.filter(
        F.col("tpep_pickup_datetime") < "2026-01-01"
    ),
    300
)

# Validation: Jan-Jul 2026, approximately 0.3%
validation = stable_sample(
    gold.filter(
        (F.col("tpep_pickup_datetime") >= "2026-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-08-01")
    ),
    30
)

# =====================================================
# 4. ATTACH DISTANCE FEATURES
# =====================================================

def attach_distance_features(df):
    return (
        df.join(
            F.broadcast(distances),
            ["PULocationID", "DOLocationID"],
            "left"
        )
        .fillna({
            "manhattan_distance_km": 0.0,
            "effective_distance_km": 0.0,
            "historical_duration_by_route_time": 0.0
        })
    )

train = attach_distance_features(train)
validation = attach_distance_features(validation)

# =====================================================
# 5. FEATURE SELECTION
# =====================================================

numeric = [
    "pickup_hour",
    "is_weekend",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "is_cross_borough",
    "is_airport_pickup",
    "is_airport_dropoff",
    "estimated_distance_km",
    "distance_reference_missing",
    "is_same_zone",
    "distance_rush_hour_km",
    "historical_distance_km",
    "historical_distance_available",
    "historical_duration_by_route_time",
    "historical_duration_available",
    "manhattan_distance_km",
    "effective_distance_km"
]

categorical = [
    "pickup_day_of_week",
    "pickup_month",
    "PULocationID",
    "DOLocationID",
    "pickup_borough",
    "dropoff_borough"
]

indexed = [c + "_idx" for c in categorical]
encoded = [c + "_encoded" for c in categorical]

features = numeric + encoded

# Prevent target leakage
forbidden = {
    "duration_seconds",
    "trip_distance",
    "tpep_dropoff_datetime",
    "suspicious_distance",
    "extreme_distance",
    "unrealistic_speed"
}

assert forbidden.isdisjoint(features)

# =====================================================
# 6. FIT PREPROCESSING ON TRAINING ONLY
# =====================================================

preprocessor = Pipeline(stages=[
    StringIndexer(
        inputCols=categorical,
        outputCols=indexed,
        handleInvalid="keep"
    ),
    OneHotEncoder(
        inputCols=indexed,
        outputCols=encoded,
        handleInvalid="keep"
    )
]).fit(train)

train_ready = (
    preprocessor.transform(train)
    .persist(StorageLevel.DISK_ONLY)
)

val_ready = (
    preprocessor.transform(validation)
    .persist(StorageLevel.DISK_ONLY)
)

print("\nTraining rows:", train_ready.count())
print("Validation rows:", val_ready.count())

# =====================================================
# 7. ASSEMBLE FEATURES
# =====================================================

assembler = VectorAssembler(
    inputCols=features,
    outputCol="features"
)

tr = assembler.transform(train_ready)
va = assembler.transform(val_ready)

# =====================================================
# 8. TRAIN BEST MODEL C
# =====================================================

print("\n=== TRAINING MODEL C ===")

regression = LinearRegression(
    featuresCol="features",
    labelCol="duration_seconds",
    regParam=10.0,
    elasticNetParam=0.0,
    maxIter=50,
    solver="l-bfgs"
)

model = regression.fit(tr)


# =====================================================
# DIAGNOSE HISTORICAL FEATURE COEFFICIENTS
# =====================================================

print("\n=== HISTORICAL FEATURE COEFFICIENTS ===")

coefficients = model.coefficients.toArray()

for feature in [
    "historical_duration_by_route_time",
    "historical_duration_available",
    "historical_distance_km",
    "historical_distance_available",
    "estimated_distance_km",
    "effective_distance_km"
]:
    index = numeric.index(feature)

    print(
        f"{feature}: {coefficients[index]:.6f}"
    )

# Compare historical feature availability
# in January 2025 vs January 2026

print("\n=== JANUARY FEATURE COMPARISON ===")

for label, df, start, end in [
    ("JAN 2025 TRAIN", train_ready,
     "2025-01-01", "2025-02-01"),
    ("JAN 2026 VALIDATION", val_ready,
     "2026-01-01", "2026-02-01")
]:
    print(f"\n{label}")

    df.filter(
        (F.col("tpep_pickup_datetime") >= start) &
        (F.col("tpep_pickup_datetime") < end)
    ).agg(
        F.count("*").alias("trips"),
        F.avg("historical_duration_available")
         .alias("history_coverage"),
        F.avg("historical_duration_by_route_time")
         .alias("historical_duration_avg")
    ).show(truncate=False)


# =====================================================
# 9. PREDICTIONS ON BOTH DATASETS
# =====================================================

train_predictions = (
    model.transform(tr)
    .select(
        "tpep_pickup_datetime",
        "duration_seconds",
        "prediction",
        "is_same_zone"
    )
    .persist(StorageLevel.DISK_ONLY)
)

val_predictions = (
    model.transform(va)
    .select(
        "tpep_pickup_datetime",
        "duration_seconds",
        "prediction",
        "is_same_zone"
    )
    .persist(StorageLevel.DISK_ONLY)
)

# =====================================================
# 10. TRAINING AND VALIDATION METRICS
# =====================================================

def calculate_metrics(df, split_name):
    print(f"\n=== {split_name} RESULTS ===")

    scores = {}

    for metric in ["mae", "rmse", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol="duration_seconds",
            predictionCol="prediction",
            metricName=metric
        )

        scores[metric] = evaluator.evaluate(df)
        print(f"{metric.upper()}: {scores[metric]:.4f}")

    scores["mse"] = scores["rmse"] ** 2

    print(f"MSE: {scores['mse']:.4f}")

    return scores


training_scores = calculate_metrics(
    train_predictions,
    "TRAINING"
)

validation_scores = calculate_metrics(
    val_predictions,
    "VALIDATION"
)

# =====================================================
# 11. GENERALIZATION GAP
# =====================================================

print("\n=== GENERALIZATION GAP ===")

mae_gap = (
    validation_scores["mae"] -
    training_scores["mae"]
)

rmse_gap = (
    validation_scores["rmse"] -
    training_scores["rmse"]
)

print(f"MAE gap: {mae_gap:.4f} seconds")
print(f"RMSE gap: {rmse_gap:.4f} seconds")

# =====================================================
# 12. SAME-ZONE VS DIFFERENT-ZONE ERRORS
# =====================================================

print("\n=== VALIDATION ERROR BY TRIP TYPE ===")

val_predictions.groupBy("is_same_zone").agg(
    F.count("*").alias("trips"),
    F.avg(
        F.abs(
            F.col("duration_seconds") -
            F.col("prediction")
        )
    ).alias("mae_seconds")
).orderBy("is_same_zone").show()





# =====================================================
# 13. MONTHLY ERROR ANALYSIS
# =====================================================

def monthly_metrics(df, split_name):

    error = (
        F.col("duration_seconds")
        - F.col("prediction")
    )

    return (
        df.withColumn(
            "month",
            F.date_format(
                "tpep_pickup_datetime",
                "yyyy-MM"
            )
        )
        .groupBy("month")
        .agg(
            F.count("*").alias("trips"),

            F.avg("duration_seconds")
             .alias("avg_actual_duration"),

            F.avg(F.abs(error))
             .alias("MAE"),

            F.sqrt(
                F.avg(F.pow(error, 2))
            ).alias("RMSE")
        )
        .withColumn(
            "dataset",
            F.lit(split_name)
        )
        .select(
            "month",
            "dataset",
            "trips",
            "avg_actual_duration",
            "MAE",
            "RMSE"
        )
    )


train_monthly = monthly_metrics(
    train_predictions,
    "TRAINING"
)

validation_monthly = monthly_metrics(
    val_predictions,
    "VALIDATION"
)

monthly_results = (
    train_monthly
    .unionByName(validation_monthly)
    .orderBy("month")
)

print("\n=== MONTHLY MODEL PERFORMANCE ===")

monthly_results.show(
    25,
    truncate=False
)


# =====================================================
# JANUARY VS FEBRUARY 2026 DIAGNOSTIC
# =====================================================

diagnostic = model.transform(
    va.filter(
        (F.col("tpep_pickup_datetime") >= "2026-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-03-01")
    )
)

error = (
    F.col("prediction") -
    F.col("duration_seconds")
)

diagnostic.groupBy(
    F.date_format(
        "tpep_pickup_datetime", "yyyy-MM"
    ).alias("month")
).agg(
    F.count("*").alias("trips"),

    F.avg("duration_seconds").alias("actual_avg"),
    F.avg("prediction").alias("predicted_avg"),

    F.avg(error).alias("prediction_bias"),
    F.avg(F.abs(error)).alias("MAE"),

    F.avg("historical_duration_available")
     .alias("duration_history_coverage"),

    F.avg("historical_distance_available")
     .alias("distance_history_coverage")

).orderBy("month").show(truncate=False)





# =====================================================
# DIAGNOSE JANUARY VS FEBRUARY FEATURE VALUES
# =====================================================

diagnostic = model.transform(
    va.filter(
        (F.col("tpep_pickup_datetime") >= "2026-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-03-01")
    )
)

diagnostic.groupBy(
    F.date_format(
        "tpep_pickup_datetime", "yyyy-MM"
    ).alias("month")
).agg(
    F.count("*").alias("trips"),

    F.avg("duration_seconds").alias("actual_avg"),
    F.avg("prediction").alias("predicted_avg"),

    F.avg(
        F.when(
            F.col("historical_duration_available") == 1,
            F.col("historical_duration_by_route_time")
        )
    ).alias("historical_duration_avg"),

    F.avg("historical_distance_km")
     .alias("historical_distance_avg"),

    F.avg("estimated_distance_km")
     .alias("centroid_distance_avg"),

    F.avg(
        F.when(F.col("prediction") < 0, 1).otherwise(0)
    ).alias("negative_prediction_rate")

).orderBy("month").show(truncate=False)


# =====================================================
# 14. CLEANUP
# =====================================================

train_predictions.unpersist()
val_predictions.unpersist()
train_ready.unpersist()
val_ready.unpersist()

spark.stop()
