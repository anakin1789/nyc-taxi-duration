import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb
import evaluate_xgboost_v5_test as common


RUN = "reports/xgboost/mae_20261222T181157_e8e4b0e7"
NAMES = ["baseline_rmse", "absolute_mae"]


def summarize(actual, predicted):
    error = predicted.astype(np.float64) - actual.astype(np.float64)
    absolute = np.abs(error)
    groups = np.digitize(actual, [600, 1200, 2400])

    labels = [
        "under_10min",
        "10_to_under_20min",
        "20_to_under_40min",
        "40min_plus",
    ]

    masks = [("ALL", np.ones(len(actual), dtype=bool))]
    masks += [
        (label, groups == number)
        for number, label in enumerate(labels)
    ]

    rows = []
    for name, mask in masks:
        if not mask.any():
            continue

        ae = absolute[mask]
        rows.append(dict(
            group=name,
            rows=int(mask.sum()),
            mae_s=float(ae.mean()),
            median_ae_s=float(np.median(ae)),
            p90_ae_s=float(np.percentile(ae, 90)),
            median_ape_pct=float(
                np.median(100 * ae / actual[mask])
            ),
            within_120s_pct=float(100 * np.mean(ae <= 120)),
            bias_s=float(error[mask].mean()),
        ))

    return rows


def main():
    root = Path.cwd().resolve()
    report_root = root / RUN

    recorded = {
        r["trial"]: r
        for r in common.read_json(report_root / "comparison.json")
    }
    selected = [recorded[name] for name in NAMES]

    preprocessing = common.resolve_path(
        root, selected[0]["preprocessing_directory"]
    )

    if any(
        common.resolve_path(root, r["preprocessing_directory"])
        != preprocessing
        for r in selected
    ):
        raise ValueError("Models must share saved preprocessing.")

    manifest = common.read_json(
        preprocessing / "feature_manifest.json"
    )
    width = int(manifest["expanded_vector_dimensions"])
    expected = int(manifest["validation_rows"])

    if (expected, width) != (77452, 570):
        raise ValueError("Unexpected validation size or dimensions.")

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    from pyspark.ml.feature import VectorAssembler

    spark = None
    try:
        spark = (
            SparkSession.builder
            .appName("Validation-Duration-Comparison")
            .master("local[2]")
            .config("spark.driver.memory", "4g")
            .config(
                "spark.sql.session.timeZone",
                "America/New_York",
            )
            .config("spark.sql.shuffle.partitions", "32")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("WARN")

        preprocessor = PipelineModel.load(
            (preprocessing / "categorical_preprocessor").as_uri()
        )
        assembler = VectorAssembler.load(
            (preprocessing / "vector_assembler").as_uri()
        )

        models = {}
        for record in selected:
            model = xgb.XGBRegressor()
            model.load_model(
                common.resolve_path(root, record["model_path"])
            )
            model.get_booster().set_param({
                "device": "cpu",
                "nthread": 2,
            })

            common.validate_manifest(manifest, assembler, model)

            if (
                model.get_booster().num_boosted_rounds()
                != record["best_round"]
            ):
                raise ValueError(
                    "Model tree count differs from its report."
                )

            models[record["trial"]] = model

        frame = common.prepare_test(
            spark, root, preprocessor, assembler, 32,
            start="2026-01-01",
            end="2026-08-01",
            sample_threshold=30,
        )

        X = np.empty((expected, width), dtype=np.float32)
        y = np.empty(expected, dtype=np.float32)
        count = 0

        for row in frame.toLocalIterator(prefetchPartitions=False):
            if count >= expected:
                raise ValueError("Too many validation rows.")

            values = np.asarray(
                row.features.toArray(), dtype=np.float32
            )
            target = row.duration_seconds

            if (
                values.shape != (width,)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid features.")

            if (
                target is None
                or not np.isfinite(target)
                or target <= 0
            ):
                raise ValueError("Invalid duration target.")

            X[count], y[count] = values, target
            count += 1

        if count != expected:
            raise ValueError(
                f"Expected {expected} validation rows; found {count}."
            )

        rows = []
        predictions = {}

        # Predict each saved model once.
        for record in selected:
            name = record["trial"]
            predicted = models[name].predict(X).astype(np.float64)

            if not np.isfinite(predicted).all():
                raise ValueError("Non-finite predictions.")

            summary = summarize(y, predicted)

            if not np.isclose(
                summary[0]["mae_s"],
                record["validation"]["mae"],
                rtol=0,
                atol=0.01,
            ):
                raise ValueError(
                    f"{name}: MAE differs from its saved result."
                )

            predictions[name] = predicted
            rows.extend(
                dict(model=name, **row) for row in summary
            )

        # Compare fixed weighted averages of the two models.
        base_prediction = predictions["baseline_rmse"]
        mae_prediction = predictions["absolute_mae"]
        blend_results = []

        for weight in [0.0, 0.10, 0.25, 0.50, 0.75, 1.0]:
            predicted = (
                weight * base_prediction
                + (1 - weight) * mae_prediction
            )

            accumulator = common.Metrics()
            accumulator.update(y, predicted)
            scores = accumulator.result()

            blend_results.append(dict(
                baseline_weight=weight,
                mae_weight=1 - weight,
                **scores,
            ))

            # The two endpoints already appear under their model names.
            if 0 < weight < 1:
                name = f"blend_B{round(100 * weight):02d}"
                rows.extend(
                    dict(model=name, **row)
                    for row in summarize(y, predicted)
                )

        blend_results.sort(key=lambda item: item["mae"])

        print("\nBLEND COMPARISON — lowest validation MAE first")
        for item in blend_results:
            print(
                f"Baseline weight={item['baseline_weight']:.2f} "
                f"MAE={item['mae']:.2f}s "
                f"RMSE={item['rmse']:.2f}s "
                f"R2={item['r2']:.5f}"
            )

        suffix = (
            datetime.now(timezone.utc).strftime(
                "validation_duration_%Y%m%dT%H%M%S_"
            )
            + uuid4().hex[:8]
        )
        output = report_root / suffix
        output.mkdir(exist_ok=False)

        (output / "blend_comparison.json").write_text(
            json.dumps(
                blend_results,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        with (output / "duration_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

        report = dict(
            validation_rows=count,
            period="January-July 2026; stable 0.3% sample",
            models=selected,
            blends=blend_results,
            results=rows,
            test_evaluated=False,
            cross_validated=False,
            note=(
                "Actual duration is used only for diagnostic grouping. "
                "Errors are in seconds. Predictions are not clipped."
            ),
        )

        (output / "duration_comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        print("\nVALIDATION ERRORS BY ACTUAL TRIP DURATION")
        print(
            f"{'Model':14} {'Group':19} {'N':>6} "
            f"{'MAE_s':>8} {'Median_s':>9} {'P90_s':>8} "
            f"{'MedAPE%':>8} {'Within2m%':>10}"
        )

        for row in rows:
            print(
                f"{row['model']:14} {row['group']:19} "
                f"{row['rows']:6d} "
                f"{row['mae_s']:8.2f} "
                f"{row['median_ae_s']:9.2f} "
                f"{row['p90_ae_s']:8.2f} "
                f"{row['median_ape_pct']:8.2f} "
                f"{row['within_120s_pct']:10.2f}"
            )

        print("\nReports:", output)
        print("Validation only; no retraining or test predictions.")

    finally:
        if spark is not None:
            spark.stop()


if __name__ == "__main__":
    main()