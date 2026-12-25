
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
# 7. PRECISE TEMPORAL FEATURES
# =====================================================

import math

def add_precise_time(df):

    timestamp = F.col("tpep_pickup_datetime")

    return (
        df.withColumn(
            "pickup_hour_precise",
            F.hour(timestamp)
            + F.minute(timestamp) / 60.0
            + F.second(timestamp) / 3600.0
        )
        .withColumn(
            "hour_sin_precise",
            F.sin(
                2 * math.pi *
                F.col("pickup_hour_precise") / 24
            )
        )
        .withColumn(
            "hour_cos_precise",
            F.cos(
                2 * math.pi *
                F.col("pickup_hour_precise") / 24
            )
        )
    )


train_temporal = add_precise_time(train_ready)
val_temporal = add_precise_time(val_ready)

print("\n=== PRECISE TIME EXAMPLES ===")

train_temporal.select(
    "tpep_pickup_datetime",
    "pickup_hour",
    "pickup_hour_precise",
    "hour_sin_precise",
    "hour_cos_precise"
).show(10, truncate=False)


# =====================================================
# 8. FEATURE CONFIGURATIONS
# =====================================================

# A: Original features
features_a = numeric.copy()

# B: Remove weekend indicator
features_b = [
    c for c in features_a
    if c != "is_weekend"
]

# Replace coarse time features with precise ones
replacements = {
    "pickup_hour": "pickup_hour_precise",
    "hour_sin": "hour_sin_precise",
    "hour_cos": "hour_cos_precise"
}

# C: Precise temporal features
features_c = [
    replacements.get(c, c)
    for c in features_a
]

# D: Precise time + remove weekend
features_d = [
    c for c in features_c
    if c != "is_weekend"
]


# Current best temporal configuration
baseline = features_d.copy()

experiments = [
    (
        "A - BASELINE",
        baseline
    ),
    (
        "B - NO HISTORICAL DISTANCE AVAILABLE",
        [
            c for c in baseline
            if c != "historical_distance_available"
        ]
    ),
    (
        "C - NO SAME ZONE",
        [
            c for c in baseline
            if c != "is_same_zone"
        ]
    ),
    (
        "D - REMOVE BOTH",
        [
            c for c in baseline
            if c not in [
                "historical_distance_available",
                "is_same_zone"
            ]
        ]
    )
]



# =====================================================
# 9. EVALUATION FUNCTION
# =====================================================

def calculate_metrics(predictions):

    error = (
        F.col("duration_seconds")
        - F.col("prediction")
    )

    row = predictions.agg(
        F.avg(F.abs(error)).alias("mae"),
        F.avg(F.pow(error, 2)).alias("mse"),
        F.var_pop("duration_seconds").alias("variance")
    ).first()

    return {
        "mae": row["mae"],
        "mse": row["mse"],
        "rmse": row["mse"] ** 0.5,
        "r2": 1 - row["mse"] / row["variance"]
    }


# =====================================================
# 10. TRAIN AND COMPARE MODELS
# =====================================================

results = []

for name, selected_numeric in experiments:

    print(f"\n=== {name} ===")

    selected_features = selected_numeric + encoded

    assert forbidden.isdisjoint(selected_features)

    assembler = VectorAssembler(
        inputCols=selected_features,
        outputCol="features"
    )

    tr = assembler.transform(train_temporal)
    va = assembler.transform(val_temporal)

    regression = LinearRegression(
        featuresCol="features",
        labelCol="duration_seconds",
        regParam=0.1,
        elasticNetParam=0.0,
        maxIter=50,
        solver="l-bfgs"
    )

    model = regression.fit(tr)

    train_scores = calculate_metrics(
        model.transform(tr)
    )

    val_scores = calculate_metrics(
        model.transform(va)
    )

    print("Training:", train_scores)
    print("Validation:", val_scores)

    results.append({
        "experiment": name,
        "raw_features": len(selected_features),
        "train_MAE": train_scores["mae"],
        "train_MSE": train_scores["mse"],
        "val_MAE": val_scores["mae"],
        "val_MSE": val_scores["mse"],
        "val_RMSE": val_scores["rmse"],
        "val_R2": val_scores["r2"],
        "MAE_gap": (
            val_scores["mae"]
            - train_scores["mae"]
        )
    })


# =====================================================
# 11. FINAL COMPARISON
# =====================================================

results_df = spark.createDataFrame(results)

print("\n=== TEMPORAL FEATURE EXPERIMENT RESULTS ===")

results_df.select(
    "experiment",
    "raw_features",
    "train_MAE",
    "train_MSE",
    "val_MAE",
    "val_MSE",
    "val_RMSE",
    "val_R2",
    "MAE_gap"
).orderBy("val_MSE").show(truncate=False)


# =====================================================
# 12. CLEANUP
# =====================================================

train_ready.unpersist()
val_ready.unpersist()

spark.stop()
