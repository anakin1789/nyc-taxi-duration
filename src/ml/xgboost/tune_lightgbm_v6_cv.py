"""Controlled LightGBM improvement experiments on the V6 feature set.

Place in src/ml/xgboost/ and run from the project root:

    python .\\src\\ml\\xgboost\\tune_lightgbm_v6_cv.py

What it does
  1. Finds the completed v6_cv_* LightGBM run and its saved validation arrays.
  2. Rebuilds each fold's training sample ONCE with Spark, then collapses the
     one-hot columns back to 5 category codes (572 columns -> 29) and caches it.
     Later runs reuse the cache and do not start Spark.
  3. Trains the experiments below on the same three chronological folds.
  4. Scores every checkpoint against the saved XGBoost and LightGBM predictions
     for exactly the same validation trips.

It can be stopped and restarted: finished fold/experiment pairs are skipped.
It never reads 2026 validation or test trips.
"""
import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

import compare_hourly_v6_cv as cv

REFERENCE = "lightgbm_800"
CHECKPOINTS = [400, 800, 1200, 1600, 2000]
CHUNK = 100_000

BASE = {
    "objective": "regression_l1",
    "metric": "None",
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
    "seed": 42,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}

LARGE = {"max_depth": -1, "num_leaves": 127, "min_data_in_leaf": 100}

# Each experiment answers one question.
EXPERIMENTS = {
    # Same parameters as the current model: isolates native categories.
    "native_31": {},
    # Adds capacity: isolates tree size.
    "native_127": LARGE,
    # Same trees with randomness and stronger regularization.
    "native_127_reg": {
        **LARGE,
        "min_data_in_leaf": 200,
        "lambda_l2": 5.0,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
    },
    # Squared error: isolates the effect of the objective on bias and RMSE.
    "native_127_l2": {**LARGE, "objective": "regression"},
}

GROUPS = [
    ("under_10m", 0, 600),
    ("10_20m", 600, 1200),
    ("20_40m", 1200, 2400),
    ("over_40m", 2400, np.inf),
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def score(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    error = np.asarray(predicted, dtype=np.float64) - actual
    absolute = np.abs(error)
    result = {
        "rows": int(actual.size),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(
            1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2)
        ),
        "bias": float(error.mean()),
        "median_ae": float(np.median(absolute)),
        "within_2m": float(np.mean(absolute <= 120)),
        "groups": {},
    }
    for name, low, high in GROUPS:
        mask = (actual >= low) & (actual < high)
        if mask.any():
            result["groups"][name] = {
                "rows": int(mask.sum()),
                "mae": float(absolute[mask].mean()),
                "bias": float(error[mask].mean()),
            }
    return result


def find_source(root, name):
    base = root / "reports" / "lightgbm"
    runs = [base / name] if name else sorted(
        base.glob("v6_cv_*"), reverse=True
    )
    for run in runs:
        if not (run / "cv_summary.json").exists():
            continue
        summary = read_json(run / "cv_summary.json")
        files = [
            run / f"fold_{f['fold']}" / file
            for f in summary["folds"]
            for file in ("validation_X.npy", "validation_predictions.npz")
        ]
        if (
            len(summary["folds"]) == len(cv.FOLDS)
            and all(f.exists() for f in files)
        ):
            return run, summary
    raise SystemExit(
        "No complete v6_cv_* run found in reports/lightgbm. "
        "Run train_lightgbm_v6_cv.py first."
    )


def category_sizes(paths):
    """Read encoded widths from each fold's saved Spark preprocessing."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import SparkSession

    spark = (
                SparkSession.builder.appName("Read-Encoder-Sizes")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        return {
            number: [
                int(n) for n in PipelineModel.load(
                    (path / "categorical_preprocessor").as_uri()
                ).stages[-1].categorySizes
            ]
            for number, path in paths.items()
        }
    finally:
        spark.stop()


def compact(matrix, sizes):
    """[numeric | one-hot blocks | extra] -> [numeric | extra | codes]."""
    first = len(cv.common.NUMERIC)
    encoded = sum(sizes)
    extra = len(cv.EXTRA)

    if matrix.shape[1] != first + encoded + extra:
        raise ValueError(
            f"Encoder widths {sizes} do not match {matrix.shape[1]} columns."
        )

    out = np.empty(
        (matrix.shape[0], first + extra + len(sizes)), dtype=np.float32
    )
    for start in range(0, matrix.shape[0], CHUNK):
        rows = slice(start, start + CHUNK)
        block = np.asarray(matrix[rows])
        out[rows, :first] = block[:, :first]
        out[rows, first:first + extra] = block[:, first + encoded:]
        position = first
        for i, size in enumerate(sizes):
            hot = block[:, position:position + size]
            if not (
                np.all(hot.sum(axis=1) == 1) and np.all(hot.max(axis=1) == 1)
            ):
                raise ValueError(
                    f"{cv.CATEGORIES[i]}: block is not a clean one-hot."
                )
            out[rows, first + extra + i] = hot.argmax(axis=1)
            position += size
    return out


def build_cache(root, cache, folds, originals):
    """Create compact training arrays for folds that are not cached yet."""
    missing = [
        f for f in folds
        if not (cache / f"fold_{f['fold']}" / "manifest.json").exists()
    ]
    if not missing:
        print("Using cached training arrays (Spark not needed).", flush=True)
        return

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    sizes = category_sizes(
        {f["fold"]: originals / f"fold_{f['fold']}" for f in missing}
    )

    for old in missing:
        number = old["fold"]
        folder = cache / f"fold_{number}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\nPREPARING FOLD {number}", flush=True)

        with tempfile.TemporaryDirectory(
            prefix="lgbm_tune_", dir=root / "data" / "ml_cache"
        ) as temp:
            temp = Path(temp)
            (temp / "export").mkdir()
            (temp / "preprocessing").mkdir()

            training, _, info = cv.prepare_fold(
                root, old["cutoff"], old["end"],
                temp / "export", temp / "preprocessing", 600,
                saved_preprocessing=originals / f"fold_{number}",
            )
            for name in ("train", "validation"):
                if info[name]["rows"] != old[name]["rows"]:
                    raise ValueError(f"Fold {number}: {name} rows changed.")

            X = np.load(training["features"], mmap_mode="r")
            y = np.load(training["labels"], mmap_mode="r")
            try:
                data = compact(X, sizes[number])
                np.save(folder / "X.npy", data)
                np.save(
                    folder / "y.npy",
                    np.asarray(y, dtype=np.float32).reshape(-1),
                )
            finally:
                del X, y  # Windows cannot delete files that are still mapped.
                gc.collect()

        write_json(folder / "manifest.json", {
            "fold": number,
            "cutoff": old["cutoff"],
            "end": old["end"],
            "rows": int(data.shape[0]),
            "category_sizes": sizes[number],
            "columns": (
                list(cv.common.NUMERIC) + list(cv.EXTRA) + list(cv.CATEGORIES)
            ),
        })
        del data
        gc.collect()


def load_fold(cache, source, old):
    number = old["fold"]
    folder = cache / f"fold_{number}"
    manifest = read_json(folder / "manifest.json")

    if (
        manifest["cutoff"] != old["cutoff"]
        or manifest["end"] != old["end"]
        or manifest["rows"] != old["train"]["rows"]
    ):
        raise ValueError(f"Fold {number}: cached data is from another setup.")

    raw = np.load(
        source / f"fold_{number}" / "validation_X.npy", mmap_mode="r"
    )
    V = compact(raw, manifest["category_sizes"])
    del raw

    with np.load(
        source / f"fold_{number}" / "validation_predictions.npz"
    ) as saved:
        target = saved["actual"].reshape(-1)
        previous = {
            k: saved[k].reshape(-1) for k in ("xgboost", REFERENCE)
        }

    X = np.load(folder / "X.npy")
    y = np.load(folder / "y.npy")
    if len(X) != len(y) or len(V) != len(target):
        raise ValueError(f"Fold {number}: features and labels differ.")
    return X, y, V, target, previous, manifest["columns"]


def train_one(X, y, V, columns, parameters, model_path):
    first_category = len(columns) - len(cv.CATEGORIES)
    dataset = lgb.Dataset(
        X, label=y, feature_name=columns,
        categorical_feature=list(range(first_category, len(columns))),
        params=parameters, free_raw_data=True,
    )
    model = lgb.train(
        parameters, dataset, num_boost_round=max(CHECKPOINTS)
    )

    # Add each block of trees to the running sum instead of restarting.
    predictions = {}
    running = np.zeros(len(V), dtype=np.float64)
    done = 0
    for rounds in CHECKPOINTS:
        running = running + model.predict(
            V, start_iteration=done, num_iteration=rounds - done
        )
        predictions[f"r{rounds}"] = running.astype(np.float32)
        done = rounds

    model.save_model(str(model_path))
    importance = dict(zip(
        columns,
        (float(v) for v in model.feature_importance("gain")),
    ))
    del model, dataset
    gc.collect()
    return predictions, importance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", help="a v6_cv_* folder name")
    parser.add_argument(
        "--only", nargs="+", choices=list(EXPERIMENTS),
        default=list(EXPERIMENTS),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="tune_v6_native")
    args = parser.parse_args()

    root = Path.cwd().resolve()
    source, summary = find_source(root, args.source_run)
    folds = summary["folds"]
    if [(f["cutoff"], f["end"]) for f in folds] != cv.FOLDS:
        raise SystemExit("The saved run uses different chronological folds.")
    print("Reference run:", source.name, flush=True)

    originals = root / "models" / "xgboost" / summary["previous_run"]
    cache = root / "data" / "ml_cache" / f"compact_{source.name}"
    reports = root / "reports" / "lightgbm" / args.tag
    models = root / "models" / "lightgbm" / args.tag
    for folder in (cache, reports, models):
        folder.mkdir(parents=True, exist_ok=True)

    parameters = {
        name: {**BASE, **EXPERIMENTS[name], "num_threads": args.threads}
        for name in args.only
    }
    # Guard against resuming with settings that no longer match.
    for name, value in parameters.items():
        setup = {
            "source": source.name,
            "checkpoints": CHECKPOINTS,
            "parameters": {
                k: v for k, v in value.items() if k != "num_threads"
            },
        }
        path = reports / f"{name}_setup.json"
        if path.exists() and read_json(path) != setup:
            raise SystemExit(
                f"{name}: saved results used other settings. Use a new --tag."
            )
        write_json(path, setup)

    build_cache(root, cache, folds, originals)

    actual = []
    collected = {}
    fold_scores = {}

    for old in folds:
        number = old["fold"]
        X, y, V, target, previous, columns = load_fold(cache, source, old)
        actual.append(target)

        def add(name, predicted):
            collected.setdefault(name, []).append(predicted)
            fold_scores.setdefault(name, []).append(score(target, predicted))

        for name, predicted in previous.items():
            add(name, predicted)
            stated = old["scores"][name]["mae"]
            if abs(fold_scores[name][-1]["mae"] - stated) > 0.01:
                raise ValueError(f"Fold {number}: {name} does not reproduce.")

        for name, value in parameters.items():
            stem = f"{name}_fold_{number}"
            saved = reports / f"{stem}.npz"
            if saved.exists():
                with np.load(saved) as data:
                    predictions = {k: data[k] for k in data.files}
                print(f"Fold {number} {name}: already done", flush=True)
            else:
                print(f"Fold {number} {name}: training...", flush=True)
                started = time.time()
                predictions, importance = train_one(
                    X, y, V, columns, value, models / f"{stem}.txt"
                )
                write_json(reports / f"{stem}_importance.json", importance)
                temporary = reports / f"{stem}.partial"
                with open(temporary, "wb") as stream:
                    np.savez_compressed(stream, **predictions)
                os.replace(temporary, saved)
                print(
                    f"  finished in {(time.time() - started) / 60:.1f} min",
                    flush=True,
                )
            for checkpoint, predicted in predictions.items():
                add(f"{name}_{checkpoint}", predicted)
            print("  MAE " + "  ".join(
                f"{c}={score(target, p)['mae']:.2f}"
                for c, p in predictions.items()
            ), flush=True)

        del X, y, V
        gc.collect()

    everything = np.concatenate(actual)
    pooled = {
        name: score(everything, np.concatenate(parts))
        for name, parts in collected.items()
    }
    reference = fold_scores[REFERENCE]
    for name, result in pooled.items():
        result["fold_mae"] = [s["mae"] for s in fold_scores[name]]
        result["folds_better_than_reference"] = sum(
            a["mae"] < b["mae"]
            for a, b in zip(fold_scores[name], reference)
        )

    write_json(reports / "cv_summary.json", {
        "source_run": source.name,
        "reference": REFERENCE,
        "lightgbm_version": lgb.__version__,
        "parameters": parameters,
        "checkpoints": CHECKPOINTS,
        "pooled": pooled,
        "folds": fold_scores,
        "test_evaluated": False,
    })

    print("\nLIGHTGBM TUNING SUMMARY (seconds)")
    print(
        f"{'model':26s}{'MAE':>8s}{'RMSE':>8s}{'R2':>9s}{'bias':>8s}"
        f"{'<=2min':>8s}{'folds won':>11s}"
    )
    for name, s in sorted(pooled.items(), key=lambda kv: kv[1]["mae"]):
        won = (
            "ref" if name == REFERENCE
            else f"{s['folds_better_than_reference']}/{len(folds)}"
        )
        print(
            f"{name:26s}{s['mae']:8.2f}{s['rmse']:8.2f}{s['r2']:9.5f}"
            f"{s['bias']:8.1f}{100 * s['within_2m']:7.1f}%{won:>11s}"
        )

    best = min(
        (n for n in pooled if n not in ("xgboost", REFERENCE)),
        key=lambda n: pooled[n]["mae"],
    )
    print("\nMAE BY ACTUAL DURATION")
    names = ["xgboost", REFERENCE, best]
    print(f"{'group':12s}{'rows':>9s}" + "".join(f"{n:>24s}" for n in names))
    for group, _, _ in GROUPS:
        if group in pooled[best]["groups"]:
            rows = pooled[best]["groups"][group]["rows"]
            print(f"{group:12s}{rows:9,d}" + "".join(
                f"{pooled[n]['groups'][group]['mae']:24.2f}" for n in names
            ))

    print("\nBest new configuration by MAE:", best)
    print(
        "Change versus reference: "
        f"{pooled[best]['mae'] - pooled[REFERENCE]['mae']:+.2f} s"
    )
    if best.endswith(f"r{max(CHECKPOINTS)}"):
        print("Best checkpoint is the last one: more trees may still help.")
    print("Reports:", reports)
    print("No 2026 validation or test evaluation.")


if __name__ == "__main__":
    main()
