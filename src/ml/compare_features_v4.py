
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler
)
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Feature-Comparison-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# 1. Read Gold v4
df = spark.read.parquet("data/gold/trips_features_v4")

TARGET = "duration_seconds"

# 2. Baseline: features from our previous experiments
baseline_numeric = [
    "pickup_hour",
    "is_weekend",
    "is_rush_hour",
    "estimated_distance_km",
    "distance_reference_missing",
    "distance_rush_hour_km",
    "is_same_zone"
]

baseline_categorical = [
    "pickup_day_of_week",
    "pickup_month",
    "PULocationID",
    "DOLocationID"
]

# 3. Additional Gold v4 features
new_numeric = [
    "hour_sin",
    "hour_cos",
    "is_cross_borough",
    "is_airport_pickup",
    "is_airport_dropoff",
    "historical_distance_km",
    "historical_distance_available",
    "historical_duration_by_route_time",
    "historical_duration_available"
]

new_categorical = [
    "pickup_borough",
    "dropoff_borough"
]

# Explicit predictor whitelist
forbidden = {
    "duration_seconds",
    "trip_distance",
    "tpep_dropoff_datetime",
    "suspicious_distance",
    "extreme_distance",
    "unrealistic_speed"
}

all_predictors = (
    baseline_numeric + baseline_categorical
    + new_numeric + new_categorical
)

assert forbidden.isdisjoint(all_predictors), \
    "DATA LEAKAGE: forbidden predictor!"

# 4. Sample deterministically
def stable_sample(data, threshold):
    return data.filter(
        F.pmod(
            F.xxhash64(
                "tpep_pickup_datetime",
                "PULocationID",
                "DOLocationID"
            ),
            F.lit(10000)
        ) < threshold
    )

# Select only the required columns
df = df.select(
    "tpep_pickup_datetime",
    TARGET,
    *all_predictors
)

train = stable_sample(
    df.filter(
        F.col("tpep_pickup_datetime") < "2026-01-01"
    ),
    300  # 3%
)

validation = stable_sample(
    df.filter(
        (F.col("tpep_pickup_datetime") >= "2026-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-08-01")
    ),
    30  # 0.3%
)

# Missing historical duration means unavailable history.
# Availability is separately represented by a flag.
train = train.fillna({
    "historical_duration_by_route_time": 0.0
})
validation = validation.fillna({
    "historical_duration_by_route_time": 0.0
})

train = train.persist(StorageLevel.DISK_ONLY)
validation = validation.persist(StorageLevel.DISK_ONLY)

print("Training sample:", train.count())
print("Validation sample:", validation.count())

# 5. Train and evaluate one feature configuration
def evaluate_model(name, numeric, categorical):
    print(f"\n=== {name} ===")

    indexed = [c + "_idx" for c in categorical]
    encoded = [c + "_encoded" for c in categorical]

    pipeline = Pipeline(stages=[
        StringIndexer(
            inputCols=categorical,
            outputCols=indexed,
            handleInvalid="keep"
        ),
        OneHotEncoder(
            inputCols=indexed,
            outputCols=encoded,
            handleInvalid="keep"
        ),
        VectorAssembler(
            inputCols=numeric + encoded,
            outputCol="features"
        )
    ])

    # Fit preprocessing using TRAINING ONLY
    preprocessor = pipeline.fit(train)

    train_ready = preprocessor.transform(train)
    val_ready = preprocessor.transform(validation)

    regressor = LinearRegression(
        featuresCol="features",
        labelCol=TARGET,
        maxIter=50,
        regParam=10.0,
        elasticNetParam=0.0,
        solver="l-bfgs"
    )

    model = regressor.fit(train_ready)
    predictions = model.transform(val_ready)

    results = {}

    for metric in ["mae", "rmse", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol=TARGET,
            predictionCol="prediction",
            metricName=metric
        )
        results[metric] = evaluator.evaluate(predictions)
        print(f"{metric.upper()}: {results[metric]:.4f}")

    return results

# 6. Model A: Baseline
baseline = evaluate_model(
    "MODEL A - BASELINE",
    baseline_numeric,
    baseline_categorical
)

# 7. Model B: Enhanced Gold v4
enhanced = evaluate_model(
    "MODEL B - ENHANCED GOLD V4",
    baseline_numeric + new_numeric,
    baseline_categorical + new_categorical
)

# 8. Compare improvement
print("\n=== FINAL COMPARISON ===")

print(f"Baseline MAE: {baseline['mae']:.4f}")
print(f"Enhanced MAE: {enhanced['mae']:.4f}")

print(f"Baseline RMSE: {baseline['rmse']:.4f}")
print(f"Enhanced RMSE: {enhanced['rmse']:.4f}")

print(
    "MAE improvement (seconds):",
    round(baseline["mae"] - enhanced["mae"], 4)
)

print(
    "RMSE improvement (seconds):",
    round(baseline["rmse"] - enhanced["rmse"], 4)
)

train.unpersist()
validation.unpersist()

spark.stop()
