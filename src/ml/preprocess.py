
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import StringIndexer, OneHotEncoder
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import time

from hyperparameters import (
    REG_PARAMS,
    ELASTIC_NET_PARAM,
    MAX_ITER,
    SOLVER
)

from pathlib import Path
import csv
import matplotlib.pyplot as plt

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-ML-Preprocessing")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

# Read Gold
df = spark.read.parquet("data/gold/trips_features")

# Select training period only
df_train = df.filter(
    (F.col("tpep_pickup_datetime") >= "2025-10-01") &
    (F.col("tpep_pickup_datetime") < "2026-06-01")
)

# Small sample for testing the preprocessing pipeline
train_sample = df_train.sample(
    withReplacement=False,
    fraction=0.03,
    seed=42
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


# Combine numerical and encoded categorical features
assembler = VectorAssembler(
    inputCols=[
        "pickup_hour",
        "is_rush_hour",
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


# Create our first Linear Regression model
lr = LinearRegression(
    featuresCol="features",
    labelCol="duration_seconds",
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

print("Training MAE:", training_summary.meanAbsoluteError)
print("Training RMSE:", training_summary.rootMeanSquaredError)
print("Training R2:", training_summary.r2)

# Compare real and predicted durations
lr_model.transform(ml_train).select(
    "duration_seconds",
    "prediction"
).show(10, truncate=False)


# Select validation period: June to July 2026
df_val = df.filter(
    (F.col("tpep_pickup_datetime") >= "2026-06-01") &
    (F.col("tpep_pickup_datetime") < "2026-08-01")
)

# Small validation sample for our first experiment
val_sample = df_val.sample(
    withReplacement=False,
    fraction=0.003,
    seed=42
)

# Apply the same preprocessing learned from training
encoded_val = pipeline_model.transform(val_sample)

# Assemble validation features
ml_val = assembler.transform(encoded_val)

# Predict validation trip durations
predictions_val = lr_model.transform(ml_val)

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
print("Training MAE:", training_summary.meanAbsoluteError)
print("Validation MAE:", val_mae)

print("Training RMSE:", training_summary.rootMeanSquaredError)
print("Validation RMSE:", val_rmse)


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


# Store experiment results
results = []

print("\n=== LASSO HYPERPARAMETER TUNING ===")

for reg in REG_PARAMS:

    model = LinearRegression(
        featuresCol="features",
        labelCol="duration_seconds",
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
        f"Zero coefficients={zero_coefficients}/{total_coefficients}"
    )

    # Get training errors
    summary = fitted_model.summary
    train_mae = summary.meanAbsoluteError
    train_rmse = summary.rootMeanSquaredError

    # Predict validation data
    predictions = fitted_model.transform(ml_val)

    val_mae = evaluator.evaluate(
        predictions,
        {evaluator.metricName: "mae"}
    )

    val_rmse = evaluator.evaluate(
        predictions,
        {evaluator.metricName: "rmse"}
    )

    results.append({
        "regParam": reg,
        "train_mae": train_mae,
        "val_mae": val_mae,
        "train_rmse": train_rmse,
        "val_rmse": val_rmse,
        "zero_coefficients": zero_coefficients,
        "total_coefficients": total_coefficients
    })

    print(
        f"regParam={reg} | "
        f"Train MAE={train_mae:.2f} | "
        f"Val MAE={val_mae:.2f} | "
        f"Train RMSE={train_rmse:.2f} | "
        f"Val RMSE={val_rmse:.2f}"
    )

# Save results for later comparisons
output_dir = Path("reports/tuning")
output_dir.mkdir(parents=True, exist_ok=True)

with open(
    output_dir / "lasso_results.csv",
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
plt.title("Lasso Regression: Training vs Validation MAE")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(output_dir / "lasso_mae.png")
plt.show()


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
plt.title("Lasso Regression: Training vs Validation RMSE")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(output_dir / "lasso_rmse.png")
plt.show()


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
plt.title("Lasso Regression: Feature Coefficient Sparsity")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(output_dir / "lasso_zero_coefficients.png")
plt.show()


# Identify the best setting using validation RMSE
best = min(results, key=lambda r: r["val_rmse"])

print("\n=== BEST LASSO CONFIGURATION ===")
print("Best regParam:", best["regParam"])
print("Validation RMSE:", best["val_rmse"])
print("Validation MAE:", best["val_mae"])
print("Zero coefficients:", best["zero_coefficients"])

spark.stop()
