"""Predict one NYC taxi trip with the fixed, evaluated XGBoost V5 model.

Inputs: New York local pickup time and pickup/drop-off taxi-zone IDs.
No training, no Gold trip scan, no actual duration/distance required.
Requires the existing venv, selected run artifacts, and original reference files.
January 2026 history stays frozen, exactly as in validation/test evaluation.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import xgboost as xgb


DEFAULT_REPORT = "reports/xgboost/run_20261222T161441_8ef377d6/best_model.json"
NUMERIC = [
    "pickup_hour_precise", "is_rush_hour", "hour_sin_precise", "hour_cos_precise",
    "is_cross_borough", "is_airport_pickup", "is_airport_dropoff",
    "estimated_distance_km", "distance_reference_missing", "is_same_zone",
    "distance_rush_hour_km", "rolling_historical_distance_km",
    "rolling_distance_available", "rolling_historical_duration",
    "rolling_duration_available", "manhattan_distance_km", "effective_distance_km",
    "daily_traffic_index", "day_type_traffic_index", "weekly_traffic_index",
    "distance_traffic_interaction", "traffic_history_available",
]
CATEGORICAL = [
    "pickup_day_of_week", "PULocationID", "DOLocationID",
    "pickup_borough", "dropoff_borough",
]
REFERENCES = {
    "zones": "data/reference/taxi_zone_lookup.csv",
    "centroids": "data/reference/taxi_zone_centroids.csv",
    "distances": "data/reference/zone_pair_distances_v4_2.csv",
    "traffic": "data/reference/historical_traffic_monthly_v5",
    "history_distance": "data/reference/historical_distance_rolling_v5",
    "history_duration": "data/reference/historical_duration_rolling_v5",
}


def pickup_time(value):
    """Accept a wall-clock time, avoiding host/Windows timezone conversion."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?", value):
        raise argparse.ArgumentTypeError("Use New York local time: YYYY-MM-DD HH:MM:SS")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid pickup date/time.") from exc
    if parsed.year < 2026:
        raise argparse.ArgumentTypeError("This frozen-reference predictor supports 2026 onward.")
    return parsed.strftime("%Y-%m-%d %H:%M:%S")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolve_path(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def assert_unique(frame, keys, name):
    from pyspark.sql import functions as F
    if frame.groupBy(*keys).count().filter(F.col("count") > 1).limit(1).count():
        raise ValueError(f"Duplicate {name} keys; prediction stopped.")


def basic_features(spark, root, when, pickup, dropoff):
    """Recreate enrich_v4.py and the selected parts of features_v4_base.py."""
    from pyspark.sql import functions as F

    frame = (spark.createDataFrame([(when, pickup, dropoff)],
             "pickup_text string, PULocationID int, DOLocationID int")
             .withColumn("tpep_pickup_datetime", F.to_timestamp("pickup_text", "yyyy-MM-dd HH:mm:ss"))
             .drop("pickup_text"))
    # Reject a nonexistent spring DST wall time rather than silently shifting it.
    actual_time = frame.select(F.date_format("tpep_pickup_datetime", "yyyy-MM-dd HH:mm:ss")).first()[0]
    if actual_time != when:
        raise ValueError("Pickup time does not exist in America/New_York (DST transition).")

    zones = (spark.read.option("header", True).csv(str(root / REFERENCES["zones"]))
             .select(F.col("LocationID").cast("int").alias("LocationID"), "Borough", "Zone")
             .filter(F.col("LocationID").isin(pickup, dropoff)))
    assert_unique(zones, ["LocationID"], "zone lookup")
    known = {row.LocationID for row in zones.select("LocationID").collect()}
    missing = {pickup, dropoff} - known
    if missing:
        raise ValueError(f"Zone IDs absent from taxi_zone_lookup.csv: {sorted(missing)}")
    centroids = (spark.read.option("header", True).csv(str(root / REFERENCES["centroids"]))
                 .select(F.col("LocationID").cast("int").alias("LocationID"),
                         F.col("latitude").cast("double"), F.col("longitude").cast("double"))
                 .filter(F.col("LocationID").isin(pickup, dropoff)))
    assert_unique(centroids, ["LocationID"], "centroid")
    for role, id_column in [("pickup", "PULocationID"), ("dropoff", "DOLocationID")]:
        lookup = zones.select(F.col("LocationID").alias(id_column),
                              F.col("Borough").alias(role + "_borough"),
                              F.col("Zone").alias(role + "_zone"))
        coords = centroids.select(F.col("LocationID").alias(id_column),
                                  F.col("latitude").alias(role + "_lat"),
                                  F.col("longitude").alias(role + "_lon"))
        frame = frame.join(F.broadcast(lookup), id_column, "left")
        frame = frame.join(F.broadcast(coords), id_column, "left")

    timestamp = F.col("tpep_pickup_datetime")
    frame = (frame.withColumn("pickup_day_of_week", F.dayofweek(timestamp))
             .withColumn("pickup_hour", F.hour(timestamp))
             .withColumn("is_weekend", F.col("pickup_day_of_week").isin(1, 7).cast("int"))
             .withColumn("is_rush_hour", F.when(
                 (F.col("is_weekend") == 0) & (F.col("pickup_hour").between(7, 9) |
                                              F.col("pickup_hour").between(16, 19)), 1).otherwise(0))
             .withColumn("is_cross_borough", F.when(
                 F.col("pickup_borough").isNotNull() & F.col("dropoff_borough").isNotNull() &
                 (F.col("pickup_borough") != F.col("dropoff_borough")), 1).otherwise(0))
             .withColumn("is_airport_pickup", F.when(F.col("pickup_zone").rlike("(?i)airport"), 1).otherwise(0))
             .withColumn("is_airport_dropoff", F.when(F.col("dropoff_zone").rlike("(?i)airport"), 1).otherwise(0)))
    frame = frame.withColumn("distance_reference_missing", F.when(
        F.col("pickup_lat").isNull() | F.col("pickup_lon").isNull() |
        F.col("dropoff_lat").isNull() | F.col("dropoff_lon").isNull(), 1).otherwise(0))
    lat1, lat2 = F.radians("pickup_lat"), F.radians("dropoff_lat")
    lon1, lon2 = F.radians("pickup_lon"), F.radians("dropoff_lon")
    a = F.pow(F.sin((lat2 - lat1) / 2), 2) + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin((lon2 - lon1) / 2), 2)
    a = F.least(F.lit(1.0), F.greatest(F.lit(0.0), a))
    return (frame.withColumn("estimated_distance_km", F.when(
                F.col("distance_reference_missing") == 0, 2 * 6371.0 * F.asin(F.sqrt(a))).otherwise(0.0))
            .withColumn("is_same_zone", F.when(
                (F.col("PULocationID") == F.col("DOLocationID")) &
                (F.col("distance_reference_missing") == 0), 1).otherwise(0))
            .withColumn("distance_rush_hour_km", F.col("estimated_distance_km") * F.col("is_rush_hour")))


def selected_features(spark, root, frame, pickup, dropoff):
    """Recreate trainer configuration C using the fixed reference month."""
    from pyspark.sql import functions as F

    def this_route(reference):
        return reference.filter((F.col("PULocationID") == pickup) & (F.col("DOLocationID") == dropoff))

    distances = this_route(spark.read.option("header", True).csv(str(root / REFERENCES["distances"]))
        .select(F.col("PULocationID").cast("int").alias("PULocationID"),
                F.col("DOLocationID").cast("int").alias("DOLocationID"),
                F.col("manhattan_distance_km").cast("double"),
                F.col("effective_distance_km").cast("double")))
    assert_unique(distances, ["PULocationID", "DOLocationID"], "zone-pair distance")
    frame = (frame.join(F.broadcast(distances), ["PULocationID", "DOLocationID"], "left")
             .fillna({"manhattan_distance_km": 0.0, "effective_distance_km": 0.0}))
    timestamp = F.col("tpep_pickup_datetime")
    precise = F.hour(timestamp) + F.minute(timestamp) / 60.0 + F.second(timestamp) / 3600.0
    frame = (frame.withColumn("pickup_hour_precise", precise)
             .withColumn("hour_sin_precise", F.sin(2 * math.pi * F.col("pickup_hour_precise") / 24))
             .withColumn("hour_cos_precise", F.cos(2 * math.pi * F.col("pickup_hour_precise") / 24))
             .withColumn("traffic_reference_month", F.lit("2026-01"))
             .withColumn("traffic_day", F.dayofweek(timestamp))
             .withColumn("time_interval", F.floor((F.hour(timestamp) * 60 + F.minute(timestamp)) / 15).cast("int"))
             .withColumn("rolling_time_bin", F.floor(F.hour(timestamp) / 4).cast("int")))
    keys = frame.select("traffic_day", "time_interval", "rolling_time_bin").first()

    def frozen(name):
        return spark.read.parquet(str(root / REFERENCES[name])).filter(
            F.col("target_month").cast("string") == "2026-01")

    indices = ["daily_traffic_index", "day_type_traffic_index", "weekly_traffic_index"]
    traffic_keys = ["traffic_reference_month", "traffic_day", "time_interval"]
    route_keys = ["traffic_reference_month", "PULocationID", "DOLocationID"]
    duration_keys = route_keys + ["rolling_time_bin"]
    traffic = (frozen("traffic").filter((F.col("day_of_week") == keys.traffic_day) &
                                        (F.col("time_interval") == keys.time_interval))
               .select(F.col("target_month").cast("string").alias("traffic_reference_month"),
                       F.col("day_of_week").alias("traffic_day"), "time_interval", *indices))
    distance = this_route(frozen("history_distance")).filter(F.col("historical_trip_count") >= 30).select(
        F.col("target_month").cast("string").alias("traffic_reference_month"), "PULocationID", "DOLocationID",
        F.col("historical_distance_km").alias("rolling_historical_distance_km"))
    duration = (this_route(frozen("history_duration"))
                .filter((F.col("historical_duration_count") >= 30) & (F.col("time_bin") == keys.rolling_time_bin))
                .select(F.col("target_month").cast("string").alias("traffic_reference_month"),
                        "PULocationID", "DOLocationID", F.col("time_bin").alias("rolling_time_bin"),
                        F.col("historical_duration_by_route_time").alias("rolling_historical_duration")))
    for reference, join_keys, name in [(traffic, traffic_keys, "traffic"),
                                      (distance, route_keys, "historical distance"),
                                      (duration, duration_keys, "historical duration")]:
        assert_unique(reference, join_keys, name)
    frame = (frame.join(F.broadcast(traffic), traffic_keys, "left")
             .withColumn("traffic_history_available", F.col("weekly_traffic_index").isNotNull().cast("int"))
             .fillna({c: 1.0 for c in indices})
             .withColumn("distance_traffic_interaction", F.col("estimated_distance_km") * F.col("weekly_traffic_index")))
    frame = (frame.join(F.broadcast(distance), route_keys, "left")
             .withColumn("rolling_distance_available", F.col("rolling_historical_distance_km").isNotNull().cast("int"))
             .withColumn("rolling_historical_distance_km", F.coalesce(
                 F.col("rolling_historical_distance_km"), F.col("estimated_distance_km"))))
    return (frame.join(F.broadcast(duration), duration_keys, "left")
            .withColumn("rolling_duration_available", F.col("rolling_historical_duration").isNotNull().cast("int"))
            .fillna({"rolling_historical_duration": 0.0}))


def validate_artifacts(manifest, preprocessor, assembler, model, best):
    encoded = [c + "_encoded" for c in CATEGORICAL]
    required = {
        "configuration": "C - ROUTE WARMUP", "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL, "encoded_columns": encoded,
        "assembled_column_order": NUMERIC + encoded, "input_dtype": "float32",
        "target": "duration_seconds", "reference_policy_2026": "frozen to 2026-01",
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Unsupported saved manifest at {key}.")
    if assembler.getInputCols() != NUMERIC + encoded or assembler.getOutputCol() != "features":
        raise ValueError("Saved assembler feature order differs from this predictor.")
    if (len(preprocessor.stages) != 2 or preprocessor.stages[0].getInputCols() != CATEGORICAL
            or preprocessor.stages[1].getOutputCols() != encoded):
        raise ValueError("Saved categorical pipeline differs from this predictor.")
    booster = model.get_booster()
    if booster.num_features() != int(manifest["expanded_vector_dimensions"]):
        raise ValueError("Saved model and feature manifest have different dimensions.")
    if booster.num_boosted_rounds() != int(best["best_round"]):
        raise ValueError("Saved model and selected report have different tree counts.")


def predict_one(spark, root, when, pickup, dropoff, preprocessor, assembler, model, width):
    frame = basic_features(spark, root, when, pickup, dropoff)
    frame = selected_features(spark, root, frame, pickup, dropoff)
    frame = assembler.transform(preprocessor.transform(frame))
    rows = frame.select("features", "pickup_zone", "dropoff_zone", *NUMERIC).take(2)
    if len(rows) != 1:
        raise ValueError("Reference joins changed the number of input trips.")
    row = rows[0]
    # Dense float32 keeps one-hot zeros identical to the evaluated model input.
    values = np.asarray(row.features.toArray(), dtype=np.float32)
    if values.shape != (width,) or not np.isfinite(values).all():
        raise ValueError("Invalid feature dimensions or non-finite features.")
    raw = float(model.predict(values.reshape(1, -1))[0])
    if not math.isfinite(raw):
        raise ValueError("The saved model returned a non-finite prediction.")
    result = {
        "pickup_time_new_york": when, "pickup_zone_id": pickup, "pickup_zone": row.pickup_zone,
        "dropoff_zone_id": dropoff, "dropoff_zone": row.dropoff_zone,
        "raw_prediction_seconds": raw,
        "estimated_duration_seconds": raw if raw > 0 else None,
        "estimated_duration_minutes": raw / 60 if raw > 0 else None,
        "status": "ok" if raw > 0 else "nonpositive_prediction_no_usable_estimate",
        "historical_reference_month": "2026-01",
        "history_available": {
            "distance": bool(row.rolling_distance_available),
            "duration": bool(row.rolling_duration_available),
            "traffic": bool(row.traffic_history_available),
        },
        "numeric_features": {c: row[c] for c in NUMERIC},
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--best-report", type=Path, default=Path(DEFAULT_REPORT))
    parser.add_argument("--pickup-time", type=pickup_time, required=True,
                        help="New York local time, e.g. '2026-09-15 08:30:00'")
    parser.add_argument("--pickup-zone", type=int, required=True)
    parser.add_argument("--dropoff-zone", type=int, required=True)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--show-features", action="store_true")
    parser.add_argument("--output", type=Path, help="Optional NEW JSON output path (never overwrite).")
    args = parser.parse_args(argv)
    if min(args.pickup_zone, args.dropoff_zone, args.n_jobs) <= 0:
        parser.error("Zone IDs and jobs must be positive integers.")
    root = args.project_root.expanduser().resolve()
    best_path = resolve_path(root, args.best_report)
    best = read_json(best_path)
    model_path = resolve_path(root, best["model_path"])
    preprocessing = resolve_path(root, best["preprocessing_directory"])
    required = [model_path, preprocessing / "feature_manifest.json",
                preprocessing / "categorical_preprocessor", preprocessing / "vector_assembler"]
    required += [root / path for path in REFERENCES.values()]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit("Missing inputs:\n" + "\n".join(missing))
    output = resolve_path(root, args.output) if args.output else None
    if output and output.exists():
        raise SystemExit(f"Output already exists; choose a new path: {output}")
    manifest = read_json(preprocessing / "feature_manifest.json")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    model.set_params(device="cpu", n_jobs=args.n_jobs)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import VectorAssembler
    spark = None
    try:
        spark = (SparkSession.builder.appName("NYC-XGBoost-V5-Single-Trip-Prediction")
                 .master("local[2]").config("spark.driver.memory", "4g")
                 .config("spark.sql.session.timeZone", "America/New_York")
                 .config("spark.sql.shuffle.partitions", "4").getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
        preprocessor = PipelineModel.load((preprocessing / "categorical_preprocessor").as_uri())
        assembler = VectorAssembler.load((preprocessing / "vector_assembler").as_uri())
        validate_artifacts(manifest, preprocessor, assembler, model, best)
        print(f"Loaded {best['trial']}: {best['best_round']:,} saved trees; no training.", flush=True)
        result = predict_one(spark, root, args.pickup_time, args.pickup_zone, args.dropoff_zone,
                             preprocessor, assembler, model, int(manifest["expanded_vector_dimensions"]))
        result.update(trial=best["trial"], model_path=str(model_path),
                      prediction_device="cpu", evaluated_test_period="2026-08 through 2026-09")
        print(f"\nRoute: {result['pickup_zone']} -> {result['dropoff_zone']}")
        print(f"Pickup: {args.pickup_time} (America/New_York)")
        if result["status"] == "ok":
            print(f"Estimated duration: {result['estimated_duration_minutes']:.2f} minutes "
                  f"({result['estimated_duration_seconds']:.2f} seconds)")
        else:
            print(f"No usable duration: model returned {result['raw_prediction_seconds']:.2f} seconds.")
        print("Historical references: frozen January 2026; not live traffic.")
        print("History available:", result["history_available"])
        if args.show_features:
            print("Numeric features:", json.dumps(result["numeric_features"], indent=2, allow_nan=False))
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, allow_nan=False)
            print("Prediction saved:", output)
    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()
