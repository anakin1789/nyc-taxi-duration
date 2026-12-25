import gc
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import xgboost as xgb
import compare_hourly_v6_cv as cv


PREVIOUS_RUN = "hourly_cv_20261223T214026_c5a7b42e"

ROUNDS = [202, 400, 800]

PARAMS = {
    "objective": "regression_l1",
    "metric": ["l1", "rmse"],
    "boosting_type": "gbdt",
    "device_type": "cpu",
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "num_threads": 4,
    "seed": 42,
    "deterministic": True,
    "force_col_wise": True,
    "zero_as_missing": False,
    "verbosity": -1,
}


def fit_fold(
    training,
    validation,
    old,
    previous_model,
    folder,
    report,
    pooled,
):
    X = np.load(training["features"], mmap_mode="r")
    y = np.load(training["labels"], mmap_mode="r")

    V = np.load(validation["features"], mmap_mode="r")
    target = np.load(validation["labels"], mmap_mode="r")

    predictions = {}
    scores = {}

    def record(name, p):
        metric = cv.common.Metrics()
        metric.update(target, p)

        scores[name] = metric.result()

        pooled[name].update(target, p)

        predictions[name] = p

    try:
        # Reload the existing XGBoost model.
        # No additional XGBoost training is performed.

        baseline = xgb.XGBRegressor()

        baseline.load_model(
            previous_model / "hourly.json"
        )

        baseline.get_booster().set_param({
            "device": "cpu",
            "nthread": 2,
        })

        if (
            baseline.get_booster().num_features()
            != V.shape[1]
        ):
            raise ValueError(
                "Saved XGBoost model width differs."
            )

        if (
            baseline.get_booster().num_boosted_rounds()
            != 202
        ):
            raise ValueError(
                "Saved XGBoost tree count differs."
            )

        record("xgboost", baseline.predict(V))

        # Verify that we reproduce our previous benchmark.

        for key, tolerance in [
            ("mae", 0.01),
            ("rmse", 0.01),
            ("r2", 1e-5),
        ]:
            if abs(
                scores["xgboost"][key]
                - old["scores"]["hourly"][key]
            ) > tolerance:
                raise ValueError(
                    f"XGBoost benchmark mismatch: {key}"
                )

        del baseline
        gc.collect()

        # LightGBM training.

        train_set = lgb.Dataset(
            X,
            label=y,
            free_raw_data=True,
        )

        val_set = lgb.Dataset(
            V,
            label=target,
            reference=train_set,
        )

        model = lgb.train(
            PARAMS,
            train_set,
            num_boost_round=max(ROUNDS),
            valid_sets=[val_set],
            valid_names=["validation"],
            callbacks=[
                lgb.log_evaluation(100)
            ],
        )

        actual_rounds = model.current_iteration()

        # Evaluate different boosting-round configurations.

        for rounds in ROUNDS:
            name = f"lightgbm_{rounds}"

            record(
                name,
                model.predict(
                    V,
                    num_iteration=rounds,
                    num_threads=4,
                ),
            )

            print(name, scores[name], flush=True)

        model.save_model(
            str(folder / "lightgbm.txt"),
            num_iteration=-1,
        )

        # Retain aligned validation data for ensemble learning.

        shutil.copyfile(
            validation["features"],
            report / "validation_X.npy",
        )

        np.savez_compressed(
            report / "validation_predictions.npz",
            actual=np.asarray(target),
            **predictions,
        )

        del model, train_set, val_set

        return scores, actual_rounds

    finally:
        del X, y, V, target
        gc.collect()


def main():
    root = Path.cwd().resolve()

    previous = cv.common.read_json(
        root / "reports/xgboost"
        / PREVIOUS_RUN / "cv_summary.json"
    )

    expected = dict(
        fixed_rounds=202,
        max_depth=6,
        learning_rate=0.05,
        train_percent=6.0,
        validation_percent=0.3,
        objective="reg:absoluteerror",
    )

    if any(
        previous.get(k) != v
        for k, v in expected.items()
    ):
        raise ValueError(
            "Previous CV configuration differs."
        )

    if [
        (f["cutoff"], f["end"])
        for f in previous["folds"]
    ] != cv.FOLDS:
        raise ValueError(
            "Previous chronological folds differ."
        )

    os.environ.setdefault(
        "PYSPARK_PYTHON",
        sys.executable,
    )

    run = (
        datetime.now(timezone.utc)
        .strftime("v6_cv_%Y%m%dT%H%M%S_")
        + uuid4().hex[:8]
    )

    reports = root / "reports/lightgbm" / run
    models = root / "models/lightgbm" / run
    cache = root / "data/ml_cache"

    reports.mkdir(parents=True)
    models.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)

    previous_models = (
        root / "models/xgboost" / PREVIOUS_RUN
    )

    pooled = {
        name: cv.common.Metrics()
        for name in ["xgboost"] + [
            f"lightgbm_{r}" for r in ROUNDS
        ]
    }

    results = []

    for old in previous["folds"]:
        number = old["fold"]

        folder = models / f"fold_{number}"
        report = reports / f"fold_{number}"

        original = (
            previous_models / f"fold_{number}"
        )

        folder.mkdir()
        report.mkdir()

        print(
            f"\nLIGHTGBM FOLD {number}",
            flush=True,
        )

        with tempfile.TemporaryDirectory(
            prefix="lgbm_cv_",
            dir=cache,
        ) as temp:

            a, b, info = cv.prepare_fold(
                root,
                old["cutoff"],
                old["end"],
                Path(temp),
                folder,
                600,
                saved_preprocessing=original,
            )

            for name in ("train", "validation"):
                if (
                    info[name]["rows"]
                    != old[name]["rows"]
                ):
                    raise ValueError(
                        "Different sampled row count."
                    )

            if (
                info["expanded_dimensions"]
                != old["expanded_dimensions"]
            ):
                raise ValueError(
                    "Different feature dimensions."
                )

            if (
                info["training_end_exclusive"]
                != old["training_end_exclusive"]
            ):
                raise ValueError(
                    "Different training cutoff."
                )

            scores, actual_rounds = fit_fold(
                a,
                b,
                old,
                original,
                folder,
                report,
                pooled,
            )

        results.append(
            dict(
                fold=number,
                **info,
                scores=scores,
                actual_lightgbm_rounds=actual_rounds,
            )
        )

        cv.base.write_json(
            reports / "fold_results.json",
            results,
        )

    overall = {
        name: m.result()
        for name, m in pooled.items()
    }

    winner = min(
        (
            name for name in overall
            if name.startswith("lightgbm_")
        ),
        key=lambda name: overall[name]["mae"],
    )

    cv.base.write_json(
        reports / "cv_summary.json",
        dict(
            previous_run=PREVIOUS_RUN,
            parameters=PARAMS,
            candidate_rounds=ROUNDS,
            best_lightgbm_rounds=int(
                winner.split("_")[-1]
            ),
            lightgbm_version=lgb.__version__,
            folds=results,
            pooled_validation=overall,
            test_evaluated=False,
        ),
    )

    print("\nLIGHTGBM CV COMPARISON")

    for name, s in sorted(
        overall.items(),
        key=lambda item: item[1]["mae"],
    ):
        print(
            f"{name:14s} "
            f"MAE={s['mae']:.2f}s "
            f"RMSE={s['rmse']:.2f}s "
            f"R2={s['r2']:.5f}"
        )

    print("Best LightGBM configuration:", winner)
    print("Reports:", reports)
    print("No test evaluation performed.")


if __name__ == "__main__":
    main()