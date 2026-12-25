import gc
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import xgboost as xgb
import compare_hourly_v6_cv as cv


PREVIOUS_RUN = "hourly_cv_20261223T214026_c5a7b42e"

REPLACEMENTS = {
    "rolling_historical_duration": "hourly_historical_duration",
    "rolling_duration_available": "hourly_duration_available",
}

REPLACEMENT_ORDER = [
    REPLACEMENTS.get(c, c) for c in cv.BASE_ORDER
]


def train_replacement(
    training, validation, folder, pooled, device="cuda"
):
    X = np.load(training["features"], mmap_mode="r+")
    y = np.load(training["labels"], mmap_mode="r")

    V = np.load(validation["features"], mmap_mode="r+")
    target = np.load(validation["labels"], mmap_mode="r")

    try:
        width = X.shape[1] - len(cv.EXTRA)

        for old, new in REPLACEMENTS.items():
            old_index = cv.BASE_ORDER.index(old)
            new_index = width + cv.EXTRA.index(new)

            X[:, old_index] = X[:, new_index]
            V[:, old_index] = V[:, new_index]

        parameters = dict(
            objective="reg:absoluteerror",
            tree_method="hist",
            device=device,
            n_estimators=202,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=10,
            subsample=1.0,
            colsample_bytree=1.0,
            reg_lambda=1.0,
            max_bin=256,
            n_jobs=2,
            random_state=42,
        )

        model = xgb.XGBRegressor(**parameters)

        model.fit(X[:, :width], y)

        model.get_booster().set_param({
            "device": "cpu",
            "nthread": 2,
        })

        predicted = model.predict(V[:, :width])

        metrics = cv.common.Metrics()
        metrics.update(target, predicted)
        pooled.update(target, predicted)

        scores = metrics.result()

        model.save_model(folder / "replacement.json")

        cv.base.write_json(
            folder / "replacement_manifest.json",
            dict(
                assembled_column_order=REPLACEMENT_ORDER,
                expanded_vector_dimensions=width,
                parameters=parameters,
                fallback=(
                    "four-hour duration when hourly "
                    "history is unavailable"
                ),
                test_evaluated=False,
            ),
        )

        return scores

    finally:
        del X, y, V, target
        gc.collect()


def main():
    root = Path.cwd().resolve()

    previous = cv.common.read_json(
        root / "reports" / "xgboost"
        / PREVIOUS_RUN / "cv_summary.json"
    )

    expected = dict(
        fixed_rounds=202,
        max_depth=6,
        learning_rate=0.05,
        train_percent=6.,
        validation_percent=0.3,
        objective="reg:absoluteerror",
    )

    if any(
        previous.get(k) != v for k, v in expected.items()
    ):
        raise ValueError(
            "Previous experiment uses different parameters."
        )

    old_folds = previous["folds"]

    if [
        (f["cutoff"], f["end"]) for f in old_folds
    ] != cv.FOLDS:
        raise ValueError("Previous chronological folds differ.")

    os.environ.setdefault(
        "PYSPARK_PYTHON", sys.executable
    )

    run = (
        datetime.now(timezone.utc)
        .strftime("replacement_cv_%Y%m%dT%H%M%S_")
        + uuid4().hex[:8]
    )

    reports = root / "reports" / "xgboost" / run
    models = root / "models" / "xgboost" / run
    cache = root / "data" / "ml_cache"

    reports.mkdir(parents=True)
    models.mkdir(parents=True)
    cache.mkdir(parents=True, exist_ok=True)

    pooled = cv.common.Metrics()
    comparison = []

    for old in old_folds:
        number = old["fold"]

        folder = models / f"fold_{number}"
        folder.mkdir()

        print(
            f"\nREPLACEMENT — FOLD {number}",
            flush=True,
        )

        with tempfile.TemporaryDirectory(
            prefix="replacement_cv_", dir=cache
        ) as temp:

            a, b, info = cv.prepare_fold(
                root,
                old["cutoff"],
                old["end"],
                Path(temp),
                folder,
                600,
            )

            for key in ("train", "validation"):
                if info[key]["rows"] != old[key]["rows"]:
                    raise ValueError(
                        f"Fold {number}: sample count changed"
                    )

            if (
                info["expanded_dimensions"]
                != old["expanded_dimensions"]
            ):
                raise ValueError(
                    f"Fold {number}: dimensions changed"
                )

            scores = train_replacement(
                a, b, folder, pooled
            )

        comparison.append({
            "fold": number,
            **info,
            "scores": {
                **old["scores"],
                "replacement": scores,
            },
        })

        cv.base.write_json(
            reports / "fold_results.json",
            comparison,
        )

        print(f"Fold {number}:", scores, flush=True)

    overall = {
        **previous["pooled_validation"],
        "replacement": pooled.result(),
    }

    cv.base.write_json(
        reports / "cv_summary.json",
        dict(
            previous_run=PREVIOUS_RUN,
            **expected,
            folds=comparison,
            pooled_validation=overall,
            test_evaluated=False,
        ),
    )

    print("\nFINAL FEATURE COMPARISON")

    for name, s in sorted(
        overall.items(),
        key=lambda item: item[1]["mae"],
    ):
        print(
            f"{name:12s} "
            f"MAE={s['mae']:.2f}s "
            f"RMSE={s['rmse']:.2f}s "
            f"R2={s['r2']:.5f}"
        )

    print(
        "Best by MAE:",
        min(overall, key=lambda name: overall[name]["mae"]),
    )

    print("Reports:", reports)


if __name__ == "__main__":
    main()