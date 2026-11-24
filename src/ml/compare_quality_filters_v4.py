
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark import StorageLevel

spark = (
    SparkSession.builder
    .appName("NYC-Taxi-Quality-Comparison-v4")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.session.timeZone", "America/New_York")
    .getOrCreate()
)

df = spark.read.parquet("data/gold/trips_features_v4")

# Fixed, reproducible sampling
def sample(df, threshold):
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

train = sample(
    df.filter(F.col("tpep_pickup_datetime") < "2026-01-01"),
    300   # 3%
)

validation = sample(
    df.filter(
        (F.col("tpep_pickup_datetime") >= "2026-01-01") &
        (F.col("tpep_pickup_datetime") < "2026-08-01")
    ),
    30    # 0.3%
)

flags = [
    "suspicious_distance",
    "extreme_distance",
    "unrealistic_speed"
]

def prepare(df):
    for flag in flags:
        df = df.withColumn(
            flag, F.coalesce(F.col(flag), F.lit(False))
        )

    # Missing historical duration means insufficient past data.
    # The availability flag remains available to the model.
    return df.fillna({
        "historical_duration_by_route_time": 0.0
    })

train = prepare(train)
validation = prepare(validation)

# Explicit predictor whitelist: no target or post-trip values
numeric_features = [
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
    "historical_duration_available"
]

categorical_features = [
    "pickup_day_of_week",
    "pickup_month",
    "PULocationID",
    "DOLocationID",
    "pickup_borough",
    "dropoff_borough"
]

forbidden = {
    "duration_seconds",
    "trip_distance",
    "tpep_dropoff_datetime",
    *flags
}

assert forbidden.isdisjoint(
    numeric_features + categorical_features
), "Data leakage in predictor list!"

indexed = [c + "_idx" for c in categorical_features]
encoded = [c + "_encoded" for c in categorical_features]

preprocessing = Pipeline(stages=[
    StringIndexer(
        inputCols=categorical_features,
        outputCols=indexed,
        handleInvalid="keep"
    ),
    OneHotEncoder(
        inputCols=indexed,
        outputCols=encoded,
        handleInvalid="keep"
    ),
    VectorAssembler(
        inputCols=numeric_features + encoded,
        outputCol="features"
    )
])

# Fit encoders ONLY on the 2025 training sample
prep_model = preprocessing.fit(train)

columns = ["features", "duration_seconds"] + flags

train_ready = (
    prep_model.transform(train)
    .select(*columns)
    .persist(StorageLevel.DISK_ONLY)
)

val_ready = (
    prep_model.transform(validation)
    .select("features", "duration_seconds")
    .persist(StorageLevel.DISK_ONLY)
)

print("Training sample:", train_ready.count())
print("Validation sample:", val_ready.count())

# Same model and hyperparameters for every experiment
regressor = LinearRegression(
    featuresCol="features",
    labelCol="duration_seconds",
    maxIter=50,
    regParam=10.0,
    elasticNetParam=0.0,
    solver="l-bfgs"
)

experiments = [
    (
        "A - All eligible trips",
        train_ready
    ),
    (
        "B - Exclude severe issues",
        train_ready.filter(
            ~F.col("unrealistic_speed") &
            ~F.col("extreme_distance")
        )
    ),
    (
        "C - Exclude all flagged trips",
        train_ready.filter(
            ~F.col("suspicious_distance") &
            ~F.col("unrealistic_speed") &
            ~F.col("extreme_distance")
        )
    )
]

for name, training_data in experiments:
    print(f"\n=== {name} ===")
    print("Training rows:", training_data.count())

    model = regressor.fit(training_data)
    predictions = model.transform(val_ready)

    for metric in ["mae", "rmse", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol="duration_seconds",
            predictionCol="prediction",
            metricName=metric
        )
        print(f"{metric.upper()}: {evaluator.evaluate(predictions):.4f}")

train_ready.unpersist()
val_ready.unpersist()
spark.stop()
