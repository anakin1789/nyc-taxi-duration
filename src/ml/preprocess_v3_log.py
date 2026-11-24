from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, OneHotEncoder
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator

import time
from pathlib import Path
import csv
import matplotlib.pyplot as plt

from hyperparameters import (
    REG_PARAMS,
    ELASTIC_NET_PARAM,
    MAX_ITER,
    SOLVER
)


# Enable this only when we want to repeat Lasso tuning
RUN_LASSO_TUNING = False


spark = (
    SparkSession.builder
    .appName("NYC-Taxi-ML-Preprocessing-V3")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)


# ============================================================
# 1. LOAD CLEANED GOLD DATASET
# ============================================================

# Read strictly cleaned Gold v3 for training, validation and test
# Silver Strict already retains only durations between 60 and 10800 seconds
# Read Gold v3 with geographical features
df_v3 = spark.read.parquet("data/gold/trips_features_v3")

# Deterministic sampling for fair model comparisons
# Use the same hash keys and thresholds in v2 and v3
# No dependence on Spark partition order or Parquet row order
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


# ============================================================
# 2. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

# Select training period only
df_train = df_v3.filter(
    (F.col("tpep_pickup_datetime") >= "2025-10-01") &
    (F.col("tpep_pickup_datetime") < "2026-06-01")
)

# Select validation period: June to July 2026
# Use the SAME cleaned Gold v3 dataset
df_val = df_v3.filter(
    (F.col("tpep_pickup_datetime") >= "2026-06-01") &
    (F.col("tpep_pickup_datetime") < "2026-08-01")
)

# Select test period: August to September 2026
# Do not fit preprocessing, tune hyperparameters, or evaluate on test yet
df_test = df_v3.filter(
    (F.col("tpep_pickup_datetime") >= "2026-08-01") &
    (F.col("tpep_pickup_datetime") < "2026-10-01")
)

# Small sample for testing the preprocessing pipeline
# Keep approximately 3% of training rows with a stable hash
train_sample = stable_sample(df_train, 300)


# Transform the training target using natural logarithm
train_sample = train_sample.withColumn(
    "log_duration",
    F.log(F.col("duration_seconds"))
)

# Analyze the distribution of training target values
print("\n=== TRAINING TARGET QUALITY ===")

train_sample.select(
    F.count("*").alias("sample_rows"),

    F.sum(
        (F.col("duration_seconds") < 60).cast("long")
    ).alias("under_1_minute"),

    F.sum(
        (F.col("duration_seconds") > 10800).cast("long")
    ).alias("over_3_hours"),

    F.percentile_approx(
        "duration_seconds",
        [0.50, 0.95, 0.99, 0.999]
    ).alias("duration_percentiles")

).show(truncate=False)


# ============================================================
# 3. CATEGORICAL PREPROCESSING
# ============================================================

# Categorical columns
categorical_cols = [
    "pickup_day_of_week",
    "pickup_month",
    "PULocationID",
    "DOLocationID"
]

# Convert categories into indices
indexers = [
    StringIndexer(
        inputCol=col,
        outputCol=col + "_index",
        handleInvalid="keep"
    )
    for col in categorical_cols
]

# Convert category indices into vectors
encoder = OneHotEncoder(
    inputCols=[col + "_index" for col in categorical_cols],
    outputCols=[col + "_encoded" for col in categorical_cols],
    dropLast=True
)

# Build the preprocessing pipeline
pipeline = Pipeline(stages=indexers + [encoder])

# Learn the encoding using training data
pipeline_model = pipeline.fit(train_sample)

# Transform the training sample
encoded_train = pipeline_model.transform(train_sample)


# ============================================================
# 4. FEATURE ASSEMBLY
# ============================================================

# Combine numerical, geographical and encoded categorical features
assembler = VectorAssembler(
    inputCols=[
        "pickup_hour",
        "is_rush_hour",

        # New geographical features
        "estimated_distance_km",
        "distance_reference_missing",

        # Encoded categorical features
        "pickup_day_of_week_encoded",
        "pickup_month_encoded",
        "PULocationID_encoded",
        "DOLocationID_encoded"
    ],
    outputCol="features"
)

# Create the final feature vector
ml_train = assembler.transform(encoded_train)

# Display features and target
ml_train.select(
    "features",
    "duration_seconds"
).show(5, truncate=False)

# Verify results
encoded_train.select(
    "pickup_day_of_week",
    "pickup_day_of_week_encoded",
    "PULocationID",
    "PULocationID_encoded"
).show(10, truncate=False)


# ============================================================
# 5. LINEAR REGRESSION TRAINING
# ============================================================

# Create our first Linear Regression model
lr = LinearRegression(
    featuresCol="features",
    labelCol="log_duration",  # Predict log(duration) instead of duration
    maxIter=50,
    regParam=0.0,
    solver="l-bfgs"
)

# Train the model
start = time.perf_counter()

# Train Linear Regression
lr_model = lr.fit(ml_train)

elapsed = time.perf_counter() - start

print(f"Training completed in {elapsed:.2f} seconds")

print("\n=== LINEAR REGRESSION TRAINING ===")

# Get training metrics
training_summary = lr_model.summary

# Convert training predictions back to seconds; all reported MAE/RMSE use seconds
train_predictions = (
    lr_model.transform(ml_train)
    .withColumn("prediction_log", F.col("prediction"))
    .withColumn("prediction", F.exp(F.col("prediction")))
)

# Evaluate training predictions in seconds
train_evaluator = RegressionEvaluator(
    labelCol="duration_seconds",
    predictionCol="prediction"
)

train_mae = train_evaluator.evaluate(
    train_predictions,
    {train_evaluator.metricName: "mae"}
)

train_rmse = train_evaluator.evaluate(
    train_predictions,
    {train_evaluator.metricName: "rmse"}
)

train_r2 = train_evaluator.evaluate(
    train_predictions,
    {train_evaluator.metricName: "r2"}
)




# ============================================================
# LINEAR REGRESSION OPTIMIZATION ANALYSIS
# ============================================================

# Number of iterations performed by L-BFGS
print("\n=== OPTIMIZATION ANALYSIS ===")
print("Maximum iterations allowed:", lr.getMaxIter())
print("Actual iterations:", training_summary.totalIterations)

# Objective function values during training (log-duration scale)
objective_history = training_summary.objectiveHistory

print("\n=== OBJECTIVE HISTORY ===")

for iteration, cost in enumerate(objective_history):
    print(f"Iteration {iteration}: Cost = {cost:.8f}")

# Measure the improvement between first and last cost
if len(objective_history) >= 2:
    initial_cost = objective_history[0]
    final_cost = objective_history[-1]

    print("\nInitial cost:", initial_cost)
    print("Final cost:", final_cost)
    print("Cost reduction:", initial_cost - final_cost)

# Visualize the optimization process
plt.figure(figsize=(9, 5))
plt.plot(range(len(objective_history)), objective_history, marker="o")
plt.xlabel("Iteration")
plt.ylabel("Objective function value")
plt.title("Log-Target Linear Regression - L-BFGS Optimization")
plt.grid(True)
plt.tight_layout()

Path("reports/optimization").mkdir(parents=True, exist_ok=True)
plt.savefig("reports/optimization/lr_v3_log_objective_history.png")
plt.close()



# Report errors in seconds, not in log-duration units
print("Training MAE (seconds):", train_mae)
print("Training RMSE (seconds):", train_rmse)
print("Training R2 (seconds scale):", train_r2)

# Compare real and predicted durations in seconds
train_predictions.select(
    "duration_seconds",
    "prediction"
).show(10, truncate=False)


# ============================================================
# 6. VALIDATION DATASET
# ============================================================

# Validation period was selected from cleaned Gold v3 in Section 2

# Small validation sample for our first experiment
# Keep approximately 0.3% of validation rows with the same stable hash
val_sample = stable_sample(df_val, 30)

# Apply the same preprocessing learned from training
encoded_val = pipeline_model.transform(val_sample)

# Assemble validation features
ml_val = assembler.transform(encoded_val)

# Convert predicted log-duration back to seconds; preserve the log prediction
predictions_val = (
    lr_model.transform(ml_val)
    .withColumn("prediction_log", F.col("prediction"))
    .withColumn("prediction", F.exp(F.col("prediction")))
)



# Analyze prediction accuracy within time tolerances
errors = predictions_val.withColumn(
    "absolute_error",
    F.abs(
        F.col("duration_seconds") - F.col("prediction")
    )
)

print("\n=== PREDICTION ACCURACY BY TOLERANCE ===")

errors.agg(
    F.avg(
        (F.col("absolute_error") <= 120).cast("double")
    ).alias("within_2_minutes"),

    F.avg(
        (F.col("absolute_error") <= 300).cast("double")
    ).alias("within_5_minutes"),

    F.avg(
        (F.col("absolute_error") <= 600).cast("double")
    ).alias("within_10_minutes")
).show(truncate=False)





# ============================================================
# PREDICTION BIAS ANALYSIS
# ============================================================

errors = predictions_val.withColumn(
    "signed_error",
    F.col("prediction") - F.col("duration_seconds")
)

print("\n=== PREDICTION BIAS ===")

errors.agg(
    F.avg("signed_error").alias("mean_signed_error"),

    F.avg(
        (F.col("signed_error") > 0).cast("double")
    ).alias("overprediction_rate"),

    F.avg(
        (F.col("signed_error") < 0).cast("double")
    ).alias("underprediction_rate"),

    F.sum(
        (F.col("prediction") < 0).cast("long")
    ).alias("negative_predictions")
).show(truncate=False)







# ============================================================
# PREDICTION BIAS BY TRIP DURATION
# ============================================================

print("\n=== BIAS BY TRIP DURATION ===")

errors.withColumn(
    "duration_group",
    F.when(
        F.col("duration_seconds") <= 300,
        "1. 1-5 minutes"
    ).when(
        F.col("duration_seconds") <= 900,
        "2. 5-15 minutes"
    ).when(
        F.col("duration_seconds") <= 1800,
        "3. 15-30 minutes"
    ).when(
        F.col("duration_seconds") <= 3600,
        "4. 30-60 minutes"
    ).otherwise("5. 60-180 minutes")
).groupBy("duration_group").agg(
    F.count("*").alias("trips"),

    F.avg("signed_error").alias("mean_signed_error"),

    F.avg(
        (F.col("signed_error") > 0).cast("double")
    ).alias("overprediction_rate"),

    F.avg(
        F.abs(F.col("signed_error"))
    ).alias("MAE")

).orderBy("duration_group").show(truncate=False)



# ============================================================
# 7. VALIDATION METRICS
# ============================================================

# Evaluate the predictions
evaluator = RegressionEvaluator(
    labelCol="duration_seconds",
    predictionCol="prediction"
)

val_mae = evaluator.evaluate(
    predictions_val,
    {evaluator.metricName: "mae"}
)

val_rmse = evaluator.evaluate(
    predictions_val,
    {evaluator.metricName: "rmse"}
)

val_r2 = evaluator.evaluate(
    predictions_val,
    {evaluator.metricName: "r2"}
)

print("\n=== VALIDATION RESULTS ===")
print("Validation MAE:", val_mae)
print("Validation RMSE:", val_rmse)
print("Validation R2:", val_r2)


# Compare training and validation
print("\n=== TRAINING VS VALIDATION ===")
print("Training MAE (seconds):", train_mae)
print("Validation MAE (seconds):", val_mae)

print("Training RMSE (seconds):", train_rmse)
print("Validation RMSE (seconds):", val_rmse)


# ============================================================
# 8. VALIDATE THE RESTRICTED DURATION RANGE
# ============================================================

# Check that validation contains only trips between 1 minute and 3 hours
print("\n=== CLEANED VALIDATION SCOPE CHECK ===")

out_of_range_val = val_sample.filter(
    (F.col("duration_seconds") < 60) |
    (F.col("duration_seconds") > 10800)
).count()

print("Validation trips outside 60-10800 seconds:", out_of_range_val)
print("Test split is defined but not evaluated yet.")


# ============================================================
# 9. ERROR ANALYSIS BY DURATION GROUP
# ============================================================

# Analyze prediction errors by actual trip duration
error_analysis = predictions_val.withColumn(
    "duration_group",
    F.when(
        F.col("duration_seconds") < 60,
        "1. Under 1 minute"
    ).when(
        F.col("duration_seconds") <= 1800,
        "2. 1-30 minutes"
    ).when(
        F.col("duration_seconds") <= 10800,
        "3. 30 minutes-3 hours"
    ).otherwise("4. Over 3 hours")
)

# Calculate MAE and RMSE for each group
error_analysis.groupBy("duration_group").agg(
    F.count("*").alias("trips"),

    F.avg(
        F.abs(
            F.col("duration_seconds") -
            F.col("prediction")
        )
    ).alias("MAE"),

    F.sqrt(
        F.avg(
            F.pow(
                F.col("duration_seconds") -
                F.col("prediction"),
                2
            )
        )
    ).alias("RMSE")

).orderBy("duration_group").show(truncate=False)


# ============================================================
# 10. BASELINE MODEL
# ============================================================

# Calculate average duration from training data only
mean_duration = train_sample.agg(
    F.avg("duration_seconds")
).first()[0]

# Predict the same average duration for every validation trip
baseline_predictions = val_sample.withColumn(
    "prediction",
    F.lit(mean_duration)
)

# Evaluate baseline model
baseline_mae = evaluator.evaluate(
    baseline_predictions,
    {evaluator.metricName: "mae"}
)

baseline_rmse = evaluator.evaluate(
    baseline_predictions,
    {evaluator.metricName: "rmse"}
)

print("\n=== BASELINE VS LINEAR REGRESSION ===")
print("Baseline MAE:", baseline_mae)
print("Linear Regression MAE:", val_mae)

print("Baseline RMSE:", baseline_rmse)
print("Linear Regression RMSE:", val_rmse)


# ============================================================
# 11. EXTREME TRIP CHECK
# ============================================================

# Verify that extreme validation trips were excluded by Silver Strict
print("\n=== EXTREME TRIP CHECK (EXPECT EMPTY) ===")

extreme_trips = predictions_val.filter(
    F.col("duration_seconds") > 10800
).withColumn(
    "error_seconds",
    F.abs(
        F.col("duration_seconds") -
        F.col("prediction")
    )
)

extreme_trips.select(
    "tpep_pickup_datetime",
    "PULocationID",
    "DOLocationID",
    "duration_seconds",
    "prediction",
    "error_seconds"
).orderBy(
    F.desc("error_seconds")
).show(20, truncate=False)


# ============================================================
# 12. OPTIONAL LASSO HYPERPARAMETER TUNING
# ============================================================

# End the log-target v3 experiment after evaluating Linear Regression
# Lasso runs only when RUN_LASSO_TUNING = True

if RUN_LASSO_TUNING:

    # Store experiment results
    results = []

    print("\n=== LASSO HYPERPARAMETER TUNING ===")

    for reg in REG_PARAMS:

        model = LinearRegression(
            featuresCol="features",
            labelCol="log_duration",
            regParam=reg,
            elasticNetParam=ELASTIC_NET_PARAM,
            maxIter=MAX_ITER,
            solver=SOLVER
        )

        # Fit on the same training dataset
        fitted_model = model.fit(ml_train)

        # Count coefficients reduced to approximately zero
        coefficients = fitted_model.coefficients

        zero_coefficients = sum(
            1 for w in coefficients if abs(w) < 1e-8
        )

        total_coefficients = len(coefficients)

        print(
            f"lambda={reg} | "
            f"Zero coefficients="
            f"{zero_coefficients}/{total_coefficients}"
        )

        # Calculate training errors on the original seconds scale
        tuning_train_predictions = (
            fitted_model.transform(ml_train)
            .withColumn("prediction_log", F.col("prediction"))
            .withColumn("prediction", F.exp(F.col("prediction")))
        )
        tuning_train_mae = train_evaluator.evaluate(
            tuning_train_predictions,
            {train_evaluator.metricName: "mae"}
        )
        tuning_train_rmse = train_evaluator.evaluate(
            tuning_train_predictions,
            {train_evaluator.metricName: "rmse"}
        )

        # Predict validation data and convert back to seconds
        predictions = (
            fitted_model.transform(ml_val)
            .withColumn("prediction_log", F.col("prediction"))
            .withColumn("prediction", F.exp(F.col("prediction")))
        )

        tuning_val_mae = evaluator.evaluate(
            predictions,
            {evaluator.metricName: "mae"}
        )

        tuning_val_rmse = evaluator.evaluate(
            predictions,
            {evaluator.metricName: "rmse"}
        )

        results.append({
            "regParam": reg,
            "train_mae": tuning_train_mae,
            "val_mae": tuning_val_mae,
            "train_rmse": tuning_train_rmse,
            "val_rmse": tuning_val_rmse,
            "zero_coefficients": zero_coefficients,
            "total_coefficients": total_coefficients
        })

        print(
            f"regParam={reg} | "
            f"Train MAE={tuning_train_mae:.2f} | "
            f"Val MAE={tuning_val_mae:.2f} | "
            f"Train RMSE={tuning_train_rmse:.2f} | "
            f"Val RMSE={tuning_val_rmse:.2f}"
        )

    # Save results for later comparisons
    output_dir = Path("reports/tuning")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "lasso_results_v3_log.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)


    # Plot training and validation MAE
    x = [str(r["regParam"]) for r in results]

    plt.figure(figsize=(9, 5))

    plt.plot(
        x,
        [r["train_mae"] for r in results],
        marker="o",
        label="Training MAE"
    )

    plt.plot(
        x,
        [r["val_mae"] for r in results],
        marker="o",
        label="Validation MAE"
    )

    plt.xlabel("regParam (L1 regularization strength)")
    plt.ylabel("MAE (seconds)")
    plt.title("Lasso Regression v3 Log: Training vs Validation MAE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "lasso_mae_v3_log.png")
    plt.close()


    # Plot training and validation RMSE
    plt.figure(figsize=(9, 5))

    plt.plot(
        x,
        [r["train_rmse"] for r in results],
        marker="o",
        label="Training RMSE"
    )

    plt.plot(
        x,
        [r["val_rmse"] for r in results],
        marker="o",
        label="Validation RMSE"
    )

    plt.xlabel("regParam (L1 regularization strength)")
    plt.ylabel("RMSE (seconds)")
    plt.title("Lasso Regression v3 Log: Training vs Validation RMSE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "lasso_rmse_v3_log.png")
    plt.close()


    # Plot number of zero coefficients
    plt.figure(figsize=(9, 5))

    plt.plot(
        x,
        [r["zero_coefficients"] for r in results],
        marker="o",
        label="Zero coefficients"
    )

    plt.xlabel("regParam (L1 regularization strength)")
    plt.ylabel("Number of zero coefficients")
    plt.title("Lasso Regression v3 Log: Feature Coefficient Sparsity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "lasso_zero_coefficients_v3_log.png"
    )
    plt.close()


    # Identify the best setting using validation RMSE
    best = min(results, key=lambda r: r["val_rmse"])

    print("\n=== BEST LASSO CONFIGURATION ===")
    print("Best regParam:", best["regParam"])
    print("Validation RMSE:", best["val_rmse"])
    print("Validation MAE:", best["val_mae"])
    print("Zero coefficients:", best["zero_coefficients"])


# ============================================================
# 13. STOP SPARK
# ============================================================

spark.stop()
