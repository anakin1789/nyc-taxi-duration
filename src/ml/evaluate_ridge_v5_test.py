from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer, OneHotEncoder, VectorAssembler
)
from pyspark.ml.regression import LinearRegression
from pyspark import StorageLevel

# =====================================================
# 1. SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("Ridge-V5-Frozen-Test-Evaluation")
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
# 8. ORIGINAL AND ROLLING HISTORICAL REFERENCES
# =====================================================

TRAFFIC_KEYS = [
    "traffic_reference_month", "traffic_day", "time_interval"
]
DISTANCE_KEYS = [
    "traffic_reference_month", "PULocationID", "DOLocationID"
]
DURATION_KEYS = DISTANCE_KEYS + ["rolling_time_bin"]

INDEX_COLUMNS = [
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index"
]


def assert_unique(reference, keys, name):
    duplicates = (
        reference.groupBy(*keys).count()
        .filter(F.col("count") > 1).limit(1).count()
    )
    assert duplicates == 0, f"{name}: duplicate reference keys!"


def load_traffic_reference(path, prefix=""):
    return spark.read.parquet(path).select(
        F.col("target_month").cast("string").alias(
            "traffic_reference_month"
        ),
        F.col("day_of_week").alias("traffic_day"),
        "time_interval",
        *[F.col(c).alias(prefix + c) for c in INDEX_COLUMNS]
    )


# A. Original V5 traffic reference (baseline)
traffic_reference = load_traffic_reference(
    "data/reference/historical_traffic_monthly_v5"
)

# B. New rolling traffic reference
rolling_traffic = load_traffic_reference(
    "data/reference/historical_traffic_rolling_v5", "rolling_"
)

# C. New rolling distance reference
rolling_distance = (
    spark.read.parquet(
        "data/reference/historical_distance_rolling_v5"
    )
    .filter(F.col("historical_trip_count") >= 30)
    .select(
        F.col("target_month").cast("string").alias(
            "traffic_reference_month"
        ),
        "PULocationID",
        "DOLocationID",
        F.col("historical_distance_km").alias(
            "rolling_historical_distance_km"
        )
    )
)

# D. New rolling duration reference
rolling_duration = (
    spark.read.parquet(
        "data/reference/historical_duration_rolling_v5"
    )
    .filter(F.col("historical_duration_count") >= 30)
    .select(
        F.col("target_month").cast("string").alias(
            "traffic_reference_month"
        ),
        "PULocationID",
        "DOLocationID",
        F.col("time_bin").alias("rolling_time_bin"),
        F.col("historical_duration_by_route_time").alias(
            "rolling_historical_duration"
        )
    )
)

assert_unique(traffic_reference, TRAFFIC_KEYS, "Original traffic")
assert_unique(rolling_traffic, TRAFFIC_KEYS, "Rolling traffic")
assert_unique(rolling_distance, DISTANCE_KEYS, "Rolling distance")
assert_unique(rolling_duration, DURATION_KEYS, "Rolling duration")


# =====================================================
# 8.1. ADD TIME KEYS AND JOIN HISTORICAL REFERENCES
# =====================================================

def add_historical_features(df):
    timestamp = F.col("tpep_pickup_datetime")

    # Keep 2026 references frozen at January 2026.
    df = (
        df.withColumn(
            "traffic_reference_month",
            F.when(F.year(timestamp) >= 2026, F.lit("2026-01"))
            .otherwise(F.date_format(timestamp, "yyyy-MM"))
        )
        .withColumn("traffic_day", F.dayofweek(timestamp))
        .withColumn(
            "time_interval",
            F.floor((F.hour(timestamp) * 60 + F.minute(timestamp)) / 15)
            .cast("int")
        )
        .withColumn(
            "rolling_time_bin", F.floor(F.hour(timestamp) / 4).cast("int")
        )
    )

    # Original traffic features: preserve the baseline fallback.
    df = df.join(F.broadcast(traffic_reference), TRAFFIC_KEYS, "left")
    df = df.withColumn(
        "traffic_history_available",
        F.col("weekly_traffic_index").isNotNull().cast("int")
    ).fillna({c: 1.0 for c in INDEX_COLUMNS})
    df = df.withColumn(
        "distance_traffic_interaction",
        F.col("estimated_distance_km") * F.col("weekly_traffic_index")
    )

    # Rolling traffic features.
    df = df.join(F.broadcast(rolling_traffic), TRAFFIC_KEYS, "left")
    df = df.withColumn(
        "rolling_traffic_available",
        F.col("rolling_weekly_traffic_index").isNotNull().cast("int")
    ).fillna({"rolling_" + c: 1.0 for c in INDEX_COLUMNS})
    df = df.withColumn(
        "rolling_distance_traffic_interaction",
        F.col("estimated_distance_km") * F.col("rolling_weekly_traffic_index")
    )

    # Rolling distance: fall back to the estimated (Haversine) distance.
    # Let Spark choose the join strategy for the larger route tables.
    df = df.join(rolling_distance, DISTANCE_KEYS, "left")
    df = df.withColumn(
        "rolling_distance_available",
        F.col("rolling_historical_distance_km").isNotNull().cast("int")
    ).withColumn(
        "rolling_historical_distance_km",
        F.coalesce(
            F.col("rolling_historical_distance_km"),
            F.col("estimated_distance_km")
        )
    )

    # Rolling duration: zero imputation plus an availability flag.
    df = df.join(rolling_duration, DURATION_KEYS, "left")
    df = df.withColumn(
        "rolling_duration_available",
        F.col("rolling_historical_duration").isNotNull().cast("int")
    ).fillna({"rolling_historical_duration": 0.0})

    return df


# =====================================================
# 8.2. DEFINE FOUR CONTROLLED EXPERIMENTS
# =====================================================

replacements = {
    "pickup_hour": "pickup_hour_precise",
    "hour_sin": "hour_sin_precise",
    "hour_cos": "hour_cos_precise"
}

baseline_numeric = [
    replacements.get(c, c) for c in numeric if c != "is_weekend"
]
baseline_encoded = encoded.copy()

statistical = [
    "daily_traffic_index",
    "day_type_traffic_index",
    "weekly_traffic_index",
    "distance_traffic_interaction",
    "traffic_history_available"
]

# Best hybrid configuration: 22 numeric + 5 encoded inputs.
hybrid_numeric = baseline_numeric + statistical

traffic_replacements = {
    "daily_traffic_index": "rolling_daily_traffic_index",
    "day_type_traffic_index": "rolling_day_type_traffic_index",
    "weekly_traffic_index": "rolling_weekly_traffic_index",
    "distance_traffic_interaction": "rolling_distance_traffic_interaction",
    "traffic_history_available": "rolling_traffic_available"
}

route_replacements = {
    "historical_distance_km": "rolling_historical_distance_km",
    "historical_distance_available": "rolling_distance_available",
    "historical_duration_by_route_time": "rolling_historical_duration",
    "historical_duration_available": "rolling_duration_available"
}


def replace_features(columns, mapping):
    return [mapping.get(c, c) for c in columns]


# Model C was selected using validation MSE only.
experiments = [
    (
        "C - ROUTE WARMUP",
        replace_features(hybrid_numeric, route_replacements),
        baseline_encoded
    )
]

# Keep only the columns used by at least one experiment, plus the label
# and reference month for diagnostics. This reduces the disk cache size.
required_columns = list(dict.fromkeys(
    ["duration_seconds", "traffic_reference_month",
     "historical_distance_available", "historical_duration_available",
     "rolling_distance_available", "rolling_duration_available",
     "traffic_history_available", "rolling_traffic_available"] +
    [c for _, nums, encs in experiments for c in nums + encs]
))

for name, nums, encs in experiments:
    selected = nums + encs
    assert len(selected) == 27, f"{name}: unexpected feature count!"
    assert len(set(selected)) == len(selected), f"{name}: duplicate predictors!"
    assert forbidden.isdisjoint(selected), f"{name}: forbidden feature!"


# =====================================================
# 8.3. INTEGRATE AND CACHE THE SAMPLED DATASETS
# =====================================================

train_temporal = (
    add_historical_features(train_temporal)
    .select(*required_columns)
    .persist(StorageLevel.DISK_ONLY)
)

val_temporal = (
    add_historical_features(val_temporal)
    .select(*required_columns)
    .persist(StorageLevel.DISK_ONLY)
)

coverage_pairs = [
    ("historical_distance_available", "old_distance_coverage"),
    ("rolling_distance_available", "new_distance_coverage"),
    ("historical_duration_available", "old_duration_coverage"),
    ("rolling_duration_available", "new_duration_coverage"),
    ("traffic_history_available", "old_traffic_coverage"),
    ("rolling_traffic_available", "new_traffic_coverage")
]

for name, dataset, expected_count in [
    ("TRAIN", train_temporal, 1427665),
    ("VALIDATION", val_temporal, 77452)
]:
    print(f"\n=== {name} WARM-UP COVERAGE ===")
    summary = dataset.agg(
        F.count("*").alias("rows"),
        *[F.avg(c).alias(alias) for c, alias in coverage_pairs]
    ).first()

    print("Rows:", summary["rows"])
    for _, alias in coverage_pairs:
        print(f"{alias}: {summary[alias]:.6f} ({summary[alias]:.2%})")

    assert summary["rows"] == expected_count, (
        f"{name}: sample size changed!"
    )
    assert summary["new_traffic_coverage"] == 1.0, (
        f"{name}: missing rolling traffic reference!"
    )

# Check January specifically, not just overall coverage.
print("\n=== JANUARY 2025 TRAINING COVERAGE ===")
train_temporal.filter(
    F.col("traffic_reference_month") == "2025-01"
).agg(
    F.count("*").alias("rows"),
    *[F.avg(c).alias(alias) for c, alias in coverage_pairs]
).show(vertical=True, truncate=False)

# Final joined caches have been materialized. Release upstream caches.
train_ready.unpersist()
val_ready.unpersist()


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

for name, selected_numeric, selected_encoded in experiments:

    print(f"\n=== {name} ===", flush=True)

    selected_features = (
        selected_numeric + selected_encoded
    )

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

    print("Optimizer iterations:", model.summary.totalIterations)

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
# 11. VERIFY THE FROZEN VALIDATION BENCHMARK
# =====================================================

expected_val_mse = 191334.19908034257
actual_val_mse = val_scores["mse"]

print("\n=== FROZEN VALIDATION CHECK ===")
print("Previous validation MSE:", expected_val_mse)
print("Current validation MSE:", actual_val_mse)

# Abort before opening the test set if this run does not reproduce
# the selected model's validation MSE within 0.1%.
assert abs(actual_val_mse - expected_val_mse) / expected_val_mse <= 0.001, (
    "Validation benchmark changed. Investigate before evaluating the test set."
)

train_temporal.unpersist()
val_temporal.unpersist()


# =====================================================
# 12. FULL TEST SET: AUGUST-SEPTEMBER 2026
# =====================================================

# No sampling, refitting, tuning, or reference updates.
test = gold.filter(
    (F.col("tpep_pickup_datetime") >= "2026-08-01") &
    (F.col("tpep_pickup_datetime") < "2026-10-01")
)

test = attach_distance_features(test)
test = preprocessor.transform(test)
test = add_precise_time(test)
test = add_historical_features(test)

# Keep the actual pickup month, not the frozen reference month.
test = test.withColumn(
    "test_month", F.date_format("tpep_pickup_datetime", "yyyy-MM")
).select("test_month", "duration_seconds", *selected_features)

predictions = model.transform(assembler.transform(test)).select(
    "test_month", "duration_seconds", "prediction"
)

# One aggregation for overall and monthly metrics.
error = F.col("prediction") - F.col("duration_seconds")
absolute_error = F.abs(error)

summary = predictions.rollup("test_month").agg(
    F.grouping("test_month").alias("is_total"),
    F.count("*").alias("rows"),
    F.count(F.when(F.col("prediction").isNull() | F.isnan("prediction") |
                   (F.abs("prediction") >= float("inf")), 1)).alias("invalid_predictions"),
    F.avg(absolute_error).alias("MAE"),
    F.avg(F.pow(error, 2)).alias("MSE"),
    F.var_pop("duration_seconds").alias("label_variance"),
    F.avg(error).alias("bias_seconds"),
    F.avg((absolute_error <= 60).cast("double")).alias("within_60s"),
    F.avg((absolute_error <= 300).cast("double")).alias("within_300s"),
    F.avg((F.col("prediction") < 0).cast("double")).alias("negative_prediction_rate")
).withColumn("RMSE", F.sqrt("MSE")).withColumn(
    "R2", 1 - F.col("MSE") / F.col("label_variance")
).withColumn(
    "period", F.when(F.col("is_total") == 1, F.lit("ALL TEST"))
    .otherwise(F.col("test_month"))
).select(
    "period", "rows", "invalid_predictions", "MAE", "MSE", "RMSE", "R2",
    "bias_seconds", "within_60s", "within_300s", "negative_prediction_rate"
).collect()

by_period = {row["period"]: row.asDict() for row in summary}
assert set(by_period) == {"ALL TEST", "2026-08", "2026-09"}, "Unexpected test months!"
assert by_period["ALL TEST"]["rows"] == 7047020, "Unexpected test row count!"
assert all(row["invalid_predictions"] == 0 for row in summary), "Invalid test predictions!"

for period in ["ALL TEST", "2026-08", "2026-09"]:
    row = by_period[period]
    print(f"\n=== {period} RESULTS ===")
    for key, value in row.items():
        if key == "period":
            continue
        if key in {"within_60s", "within_300s", "negative_prediction_rate"}:
            print(f"{key}: {value:.4%}")
        elif isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

print("\n=== VALIDATION VS TEST ===")
print("Validation:", val_scores)
print("Test:", by_period["ALL TEST"])

spark.stop()
