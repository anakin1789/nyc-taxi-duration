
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
# 8. RIDGE HYPERPARAMETER OPTIMIZATION
# =====================================================

reg_params = [0.0, 0.1, 1.0, 10.0, 50.0]

results = []

def calculate_metrics(predictions):

    error = (
        F.col("duration_seconds") -
        F.col("prediction")
    )

    row = predictions.agg(
        F.avg(F.abs(error)).alias("mae"),
        F.avg(F.pow(error, 2)).alias("mse"),
        F.var_pop("duration_seconds").alias("variance")
    ).first()

    mse = row["mse"]

    return {
        "mae": row["mae"],
        "mse": mse,
        "rmse": mse ** 0.5,
        "r2": 1 - mse / row["variance"]
    }


for reg_param in reg_params:

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: regParam = {reg_param}")
    print("=" * 60)

    regression = LinearRegression(
        featuresCol="features",
        labelCol="duration_seconds",
        regParam=reg_param,
        elasticNetParam=0.0,
        maxIter=50,
        solver="l-bfgs"
    )

    # Train the model
    model = regression.fit(tr)

    # Evaluate training performance
    train_scores = calculate_metrics(
        model.transform(tr)
    )

    # Evaluate validation performance
    val_scores = calculate_metrics(
        model.transform(va)
    )

    # Inspect optimizer convergence
    history = model.summary.objectiveHistory
    iterations = model.summary.totalIterations

    print("\n--- TRAINING ---")

    for metric, value in train_scores.items():
        print(f"{metric.upper()}: {value:.4f}")

    print("\n--- VALIDATION ---")

    for metric, value in val_scores.items():
        print(f"{metric.upper()}: {value:.4f}")

    mae_gap = (
        val_scores["mae"] -
        train_scores["mae"]
    )

    print("\n--- GENERALIZATION ---")
    print(f"MAE gap: {mae_gap:.4f}")

    print("\n--- OPTIMIZATION ---")
    print(f"Iterations: {iterations}")

    if history:
        print(f"Initial objective: {history[0]:.8f}")
        print(f"Final objective: {history[-1]:.8f}")

    if len(history) > 1:
        print(
            "Last objective change:",
            abs(history[-2] - history[-1])
        )

    results.append({
        "regParam": reg_param,
        "train_MAE": train_scores["mae"],
        "train_MSE": train_scores["mse"],
        "val_MAE": val_scores["mae"],
        "val_MSE": val_scores["mse"],
        "val_RMSE": val_scores["rmse"],
        "val_R2": val_scores["r2"],
        "MAE_gap": mae_gap,
        "iterations": iterations
    })


# =====================================================
# 9. COMPARE ALL EXPERIMENTS
# =====================================================

results_df = spark.createDataFrame(results)

print("\n=== RIDGE OPTIMIZATION RESULTS ===")

results_df.select(
    "regParam",
    "train_MAE",
    "train_MSE",
    "val_MAE",
    "val_MSE",
    "val_RMSE",
    "val_R2",
    "MAE_gap",
    "iterations"
).orderBy("val_MSE").show(
    truncate=False
)

best = results_df.orderBy("val_MSE").first()

print("\n=== BEST CONFIGURATION BY VALIDATION MSE ===")

print(f"Best regParam: {best['regParam']}")
print(f"Validation MAE: {best['val_MAE']:.4f}")
print(f"Validation MSE: {best['val_MSE']:.4f}")
print(f"Validation RMSE: {best['val_RMSE']:.4f}")
print(f"Validation R2: {best['val_R2']:.4f}")


# =====================================================
# 10. CLEANUP
# =====================================================

train_ready.unpersist()
val_ready.unpersist()

spark.stop()
