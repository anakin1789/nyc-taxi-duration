import gc
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb
import train_xgboost_v5 as base


EXPERIMENTS = [
    ("baseline_rmse", "reg:squarederror", "rmse"),
    ("squared_mae", "reg:squarederror", "mae"),
    ("absolute_mae", "reg:absoluteerror", "mae"),
]


def run_experiments(
    training, validation, manifest, models, reports, device="cuda"
):
    X_train = np.load(training["features"], mmap_mode="r")
    y_train = np.load(training["labels"], mmap_mode="r")
    X_val = np.load(validation["features"], mmap_mode="r")
    y_val = np.load(validation["labels"], mmap_mode="r")
    results = []

    try:
        for name, objective, metric in EXPERIMENTS:
            parameters = dict(
                objective=objective,
                tree_method="hist",
                device=device,
                n_estimators=2400,
                max_depth=6,
                learning_rate=0.05,
                min_child_weight=10,
                subsample=1.0,
                colsample_bytree=1.0,
                reg_lambda=1.0,
                max_bin=256,
                n_jobs=2,
                random_state=42,
                eval_metric=["mae", "rmse"],
            )

            # Each experiment needs its own early-stopping callback.
            model = xgb.XGBRegressor(
                **parameters,
                callbacks=[
                    xgb.callback.EarlyStopping(
                        rounds=100,
                        metric_name=metric,
                        data_name="validation_1",
                        maximize=False,
                        save_best=True,
                    )
                ],
            )

            try:
                print(
                    f"\nEXPERIMENT: {name}; "
                    f"objective={objective}; stopping={metric}",
                    flush=True,
                )

                model.fit(
                    X_train,
                    y_train,
                    eval_set=[
                        (X_train, y_train),
                        (X_val, y_val),
                    ],
                    verbose=100,
                )

                # Predict CPU-based NumPy arrays without device mismatch.
                model.get_booster().set_param({"device": "cpu"})

                scores = base.numpy_metrics(
                    y_val, model.predict(X_val)
                )

                model_folder = models / name
                report_folder = reports / name
                model_folder.mkdir()
                report_folder.mkdir()

                model_path = model_folder / "xgboost_v5.json"
                model.save_model(model_path)

                result = dict(
                    trial=name,
                    parameters=parameters,
                    early_stopping=dict(
                        rounds=100,
                        metric=metric,
                        save_best=True,
                    ),
                    best_round=int(
                        model.get_booster().num_boosted_rounds()
                    ),
                    validation=scores,
                    model_path=str(model_path),
                    preprocessing_directory=str(models),
                    train_rows=training["rows"],
                    validation_rows=validation["rows"],
                    expanded_dimensions=manifest[
                        "expanded_vector_dimensions"
                    ],
                    xgboost_version=xgb.__version__,
                    test_evaluated=False,
                )

                base.write_json(
                    report_folder / "metrics.json", result
                )
                base.write_json(
                    report_folder / "learning_history.json",
                    model.evals_result(),
                )

                results.append(result)

                # Compare all three models using validation MAE.
                ranked = sorted(
                    results,
                    key=lambda item: item["validation"]["mae"],
                )

                base.write_json(
                    reports / "comparison.json", ranked
                )
                base.write_json(
                    reports / "best_model.json", ranked[0]
                )

                print("VALIDATION:", scores, flush=True)

            finally:
                del model
                gc.collect()

        print("\nVALIDATION COMPARISON (lowest MAE first)")

        for result in ranked:
            scores = result["validation"]
            print(
                f"{result['trial']:16s} "
                f"MAE={scores['mae']:.2f}s "
                f"RMSE={scores['rmse']:.2f}s "
                f"R2={scores['r2']:.5f} "
                f"trees={result['best_round']}"
            )

        print("\nBest by validation MAE:", ranked[0]["trial"])
        print("Reports:", reports)
        print("No test evaluation was performed.")
        return ranked

    finally:
        del X_train, y_train, X_val, y_val
        gc.collect()


def main():
    root = Path.cwd().resolve()

    missing = [
        path
        for path in base.REFERENCE_PATHS
        if not (root / path).exists()
    ]
    if missing:
        raise SystemExit(
            "Run from your project root. Missing:\n"
            + "\n".join(missing)
        )

    run_id = (
        datetime.now(timezone.utc).strftime("mae_%Y%m%dT%H%M%S_")
        + uuid4().hex[:8]
    )

    models = root / "models" / "xgboost" / run_id
    reports = root / "reports" / "xgboost" / run_id
    models.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)

    cache = root / "data" / "ml_cache"
    cache.mkdir(parents=True, exist_ok=True)
    export = Path(tempfile.mkdtemp(prefix="mae_", dir=cache))

    try:
        # Prepare features once; reuse identical arrays for all fits.
        training, validation, manifest = base.prepare_features(
            export, models, 6.0
        )

        observed = (
            training["rows"],
            validation["rows"],
            manifest["expanded_vector_dimensions"],
        )
        if observed != (2856399, 77452, 570):
            raise ValueError(
                "Sample or feature dimensions changed; "
                "stop and check preparation."
            )

        base.write_json(
            reports / "experiment_setup.json",
            dict(
                train_percent=6.0,
                selection_metric="validation MAE",
                feature_manifest=str(
                    models / "feature_manifest.json"
                ),
                test_evaluated=False,
            ),
        )

        run_experiments(
            training, validation, manifest, models, reports
        )

    finally:
        # Release memmaps before deleting this run's temporary arrays.
        shutil.rmtree(export)


if __name__ == "__main__":
    main()