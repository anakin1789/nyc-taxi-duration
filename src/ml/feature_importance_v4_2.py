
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
# 8. FEATURE SELECTION + RANDOM NOISE
# =====================================================

import numpy as np
from pyspark.ml.functions import vector_to_array

# Keep the best temporal configuration (Model D)
replacements = {
    "pickup_hour": "pickup_hour_precise",
    "hour_sin": "hour_sin_precise",
    "hour_cos": "hour_cos_precise"
}

selected_numeric = [
    replacements.get(c, c)
    for c in numeric
    if c != "is_weekend"
]

# Add independent random noise
train_noise = train_temporal.withColumn(
    "random_noise",
    F.randn(seed=42)
)

val_noise = val_temporal.withColumn(
    "random_noise",
    F.randn(seed=43)
)

numeric_with_noise = selected_numeric + [
    "random_noise"
]

selected_features = numeric_with_noise + encoded

assert forbidden.isdisjoint(selected_features)

print("\n=== FEATURE CONFIGURATION ===")
print("Real features:", len(selected_features) - 1)
print("Features including noise:", len(selected_features))

# =====================================================
# 9. ASSEMBLE FEATURES
# =====================================================

assembler = VectorAssembler(
    inputCols=selected_features,
    outputCol="features"
)

tr = (
    assembler.transform(train_noise)
    .persist(StorageLevel.DISK_ONLY)
)

va = (
    assembler.transform(val_noise)
    .persist(StorageLevel.DISK_ONLY)
)

print("Training rows:", tr.count())
print("Validation rows:", va.count())

# =====================================================
# 10. TRAIN RIDGE WITH RANDOM NOISE
# =====================================================

regression = LinearRegression(
    featuresCol="features",
    labelCol="duration_seconds",
    regParam=0.1,
    elasticNetParam=0.0,
    maxIter=50,
    solver="l-bfgs"
)

print("\n=== TRAINING MODEL WITH NOISE ===")

model = regression.fit(tr)

predictions = model.transform(va)

weights = model.coefficients.toArray()

# =====================================================
# 11. CALCULATE FEATURE CONTRIBUTIONS
# =====================================================

contributions = []
feature_names = []

offset = 0

# Numerical feature contributions: w_j * x_j
for feature in numeric_with_noise:

    coefficient = float(weights[offset])

    contributions.append(
        (
            F.col(feature) * F.lit(coefficient)
        ).alias(feature)
    )

    feature_names.append(feature)

    offset += 1

# Determine sizes of one-hot encoded vectors
example = tr.select(*encoded).first()

# Group categorical feature contributions
for original, encoded_col in zip(
    categorical, encoded
):

    size = example[encoded_col].size

    group_weights = weights[
        offset:offset + size
    ]

    weight_array = F.array(*[
        F.lit(float(w))
        for w in group_weights
    ])

    products = F.zip_with(
        vector_to_array(F.col(encoded_col)),
        weight_array,
        lambda x, w: x * w
    )

    contribution = F.aggregate(
        products,
        F.lit(0.0),
        lambda acc, x: acc + x
    )

    contributions.append(
        contribution.alias(original)
    )

    feature_names.append(original)

    offset += size

assert offset == len(weights)

# =====================================================
# 12. PREPARE VALIDATION DATA
# =====================================================

# Only collect the target, prediction and individual
# feature contributions, not the full encoded vectors.

evaluation = predictions.select(
    F.col("duration_seconds").alias("actual"),
    "prediction",
    *contributions
)

matrix = np.asarray(
    [tuple(row) for row in evaluation.collect()],
    dtype=np.float64
)

actual = matrix[:, 0]
predicted = matrix[:, 1]

feature_contributions = matrix[:, 2:]

# Verify that contributions reconstruct predictions
reconstructed = (
    float(model.intercept)
    + feature_contributions.sum(axis=1)
)

assert np.allclose(
    reconstructed,
    predicted,
    rtol=1e-7,
    atol=1e-6
), "Feature contribution reconstruction failed!"

# =====================================================
# 13. ORIGINAL VALIDATION PERFORMANCE
# =====================================================

original_mse = float(
    np.mean((actual - predicted) ** 2)
)

original_mae = float(
    np.mean(np.abs(actual - predicted))
)

original_rmse = np.sqrt(original_mse)

original_r2 = (
    1 - original_mse / np.var(actual)
)

print("\n=== MODEL WITH NOISE ===")
print(f"MAE: {original_mae:.6f}")
print(f"MSE: {original_mse:.6f}")
print(f"RMSE: {original_rmse:.6f}")
print(f"R2: {original_r2:.6f}")

# =====================================================
# 14. REPEATED PERMUTATION IMPORTANCE
# =====================================================

n_repeats = 10

rng = np.random.default_rng(42)

results = []

print("\n=== PERMUTATION IMPORTANCE ===")

for j, feature in enumerate(feature_names):

    scores = []

    original_contribution = (
        feature_contributions[:, j]
    )

    for repeat in range(n_repeats):

        shuffled_contribution = rng.permutation(
            original_contribution
        )

        # Exact shuffled prediction for a linear model
        shuffled_prediction = (
            predicted
            - original_contribution
            + shuffled_contribution
        )

        shuffled_mse = np.mean(
            (actual - shuffled_prediction) ** 2
        )

        importance = shuffled_mse - original_mse

        scores.append(importance)

    mean_importance = float(np.mean(scores))

    std_importance = float(np.std(scores))

    results.append({
        "feature": feature,
        "importance": mean_importance,
        "std": std_importance
    })

    print(
        f"{feature}: "
        f"{mean_importance:.6f}"
    )

# =====================================================
# 15. RANDOM NOISE BENCHMARK
# =====================================================

noise_importance = next(
    r["importance"]
    for r in results
    if r["feature"] == "random_noise"
)

print("\n=== NOISE BENCHMARK ===")
print(f"Noise importance: {noise_importance:.6f}")

for result in results:

    if result["feature"] == "random_noise":
        result["decision"] = "NOISE BENCHMARK"

    elif result["importance"] <= noise_importance:
        result["decision"] = "REMOVAL CANDIDATE"

    else:
        result["decision"] = "ABOVE NOISE"

# =====================================================
# 16. FINAL FEATURE RANKING
# =====================================================

results_df = spark.createDataFrame(results)

print("\n=== FINAL FEATURE IMPORTANCE RANKING ===")

results_df.select(
    "feature",
    F.round("importance", 6).alias("importance"),
    F.round("std", 6).alias("std"),
    "decision"
).orderBy(
    F.desc("importance")
).show(30, truncate=False)

print("\n=== POTENTIAL REMOVAL CANDIDATES ===")

results_df.filter(
    F.col("decision") == "REMOVAL CANDIDATE"
).select(
    "feature",
    "importance",
    "std"
).show(truncate=False)

# =====================================================
# 17. SAVE EXPERIMENT RESULTS
# =====================================================

from pathlib import Path
import csv

output = Path(
    "reports/feature_selection/"
    "permutation_importance_v4_2.csv"
)

output.parent.mkdir(
    parents=True,
    exist_ok=True
)

with output.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "feature",
            "importance",
            "std",
            "decision"
        ]
    )

    writer.writeheader()

    writer.writerows(
        sorted(
            results,
            key=lambda r: r["importance"],
            reverse=True
        )
    )

print("\nResults saved:", output)

# =====================================================
# 18. CLEANUP
# =====================================================

tr.unpersist()
va.unpersist()

train_ready.unpersist()
val_ready.unpersist()

spark.stop()
