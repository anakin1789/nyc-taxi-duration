"""Fair benchmark: five model families, same trips, same V8 features.

Place in src/ml/xgboost/ and run from the project root:

    python .\\src\\ml\\xgboost\\benchmark_v8.py                (validation)
    python .\\src\\ml\\xgboost\\benchmark_v8.py --final-test   (once, at the end)

Every model learns from the same 2,856,399 trips of 2025. Each boosting
family is the equal average of an absolute-error and a squared-error model.
Ridge and XGBoost are trained here with the settings already used in this
project; LightGBM and CatBoost are loaded from their saved files.

Without --final-test, only January-July 2026 is scored.
"""
import argparse
import gc
import os
import sys
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor

import compare_hourly_v6_cv as cv
import train_catboost_v8 as cat
import tune_lightgbm_v6_cv as tune
import validate_lightgbm_v8_2026 as val

TEST_ROWS = 7_047_020
CHUNK = 500_000
RIDGE_PENALTY = 0.1
XGB_BASE = {
    "tree_method": "hist", "max_depth": 6, "learning_rate": 0.05,
    "min_child_weight": 10, "reg_lambda": 1.0, "max_bin": 256, "seed": 42,
}
XGB_MODELS = {
    "l1": ("reg:absoluteerror", 202), "l2": ("reg:squarederror", 1593),
}
SAVED_MAE = {"lightgbm": "seasonal_blend", "catboost": "catboost_blend"}


class Ridge:
    """Closed-form Ridge on numeric columns plus one-hot categories."""

    def expand(self, M):
        numeric = M[:, self.numeric].astype(np.float64)
        parts = [numeric]
        for column, size in zip(self.categorical, self.sizes):
            code = M[:, column].astype(int)
            hot = np.zeros((len(M), size))
            known = code < size  # an unseen category becomes all zeros
            hot[np.flatnonzero(known), code[known]] = 1
            parts.append(hot)
        return np.hstack(parts)

    def fit(self, M, y, categorical, step=50_000):
        self.categorical = categorical
        self.numeric = [
            c for c in range(M.shape[1]) if c not in categorical
        ]
        self.sizes = [int(M[:, c].max()) + 1 for c in categorical]
        width = len(self.numeric) + sum(self.sizes)
        gram, cross = np.zeros((width, width)), np.zeros(width)
        total = np.zeros(width)
        mean_y = float(np.mean(y, dtype=np.float64))
        for i in range(0, len(M), step):
            A = self.expand(M[i:i + step])
            gram += A.T @ A
            cross += A.T @ (y[i:i + step].astype(np.float64) - mean_y)
            total += A.sum(axis=0)
        n = len(M)
        mean = total / n
        covariance = gram / n - np.outer(mean, mean)
        scale = np.sqrt(np.clip(np.diag(covariance), 0, None))
        safe = np.where(scale > 1e-9, scale, 1.0)
        # Same penalty as before: applied to standardized coefficients.
        system = covariance / np.outer(safe, safe)
        system += RIDGE_PENALTY * np.eye(width)
        weights = np.linalg.solve(system, cross / n / safe) / safe
        self.weights = np.where(scale > 1e-9, weights, 0.0)
        self.intercept = mean_y - float(mean @ self.weights)
        return self

    def predict(self, M):
        return self.expand(M) @ self.weights + self.intercept


def dmatrix(M, categorical, label=None):
    types = [
        "c" if i in categorical else "q" for i in range(M.shape[1])
    ]
    return xgb.DMatrix(
        M, label=label, feature_types=types, enable_categorical=True
    )


def prepare_test(root, cache, indexer_path):
    """Export the complete August-September 2026 test population."""
    from pyspark.ml.feature import StringIndexerModel
    from pyspark.sql import SparkSession, functions as F

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (
        SparkSession.builder.appName("Final-Test-V8")
        .master("local[2]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "America/New_York")
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        refs, indices = cv.load_references(spark, root)
        numeric, categories = list(cv.common.NUMERIC), list(cv.CATEGORIES)
        t = F.col("tpep_pickup_datetime")
        frame = (
            spark.read.parquet(str(root / val.GOLD))
            .select(
                "tpep_pickup_datetime", "duration_seconds", *categories,
                *[c for c in numeric if c not in cv.common.DERIVED],
                val.RATIO,
            )
            .withColumn(val.DAY, F.datediff(t, F.lit("2026-01-01")))
            .filter((t >= "2026-08-01") & (t < "2026-10-01"))
        )
        exported = (
            numeric + list(cv.EXTRA) + [c + "_idx" for c in categories]
            + [val.RATIO, val.DAY, "duration_seconds"]
        )
        enriched = cv.enrich(
            frame, refs, indices, "2026-01",
            extra_columns=[val.RATIO, val.DAY],
        )
        with tempfile.TemporaryDirectory(prefix="test_", dir=cache) as temp:
            output = Path(temp) / "test"
            print("Writing the test trips...", flush=True)
            (
                StringIndexerModel.load(indexer_path.as_uri())
                .transform(enriched)
                .select(*[F.col(c).cast("double").alias(c) for c in exported])
                .write.csv(str(output))
            )
            data = val.read_rows(output, len(exported))
        if len(data) != TEST_ROWS:
            raise ValueError(f"{len(data):,} test rows, not {TEST_ROWS:,}.")
        np.save(cache / "test_X.npy", data[:, :-1])
        np.save(cache / "test_y.npy", data[:, -1])
    finally:
        spark.stop()


def load_models(root, cache, columns, categorical, args):
    models = root / "models" / "benchmark_v8"
    models.mkdir(parents=True, exist_ok=True)
    X = np.load(cache / "train_X.npy")
    y = np.load(cache / "train_y.npy")
    M = val.matrix(X, columns, [val.RATIO, val.ADJUSTED])
    del X

    started = time.time()
    ridge = Ridge().fit(M, y, categorical)
    print(f"Ridge trained ({(time.time() - started) / 60:.1f} min)")

    boosters = {}
    for name, (objective, rounds) in XGB_MODELS.items():
        path = models / f"xgboost_{name}.json"
        booster = xgb.Booster()
        if path.exists():
            booster.load_model(path)
        else:
            started = time.time()
            booster = xgb.train(
                {**XGB_BASE, "objective": objective, "device": args.device},
                dmatrix(M, categorical, y), num_boost_round=rounds,
            )
            booster.save_model(path)
            print(
                f"XGBoost {name} trained "
                f"({(time.time() - started) / 60:.1f} min)", flush=True,
            )
        booster.set_param({"device": "cpu"})
        boosters[name] = booster
    del M, y
    gc.collect()

    light = [
        lgb.Booster(model_file=str(
            root / "models/lightgbm/v8_validation_2026" / f"seasonal_{m}.txt"
        )) for m in ("l1", "l2")
    ]
    summary = tune.read_json(root / "reports/catboost/v8/summary.json")
    cats = []
    for name, rounds in summary["chosen"].values():
        model = CatBoostRegressor()
        model.load_model(str(
            root / "models/catboost/v8" / f"{name}_r{rounds}_2025.cbm"
        ))
        cats.append(model)
    return ridge, boosters, light, cats, summary


def predict(loaded, X, columns, categorical):
    ridge, boosters, light, cats, _ = loaded
    parts = {k: [] for k in ("ridge", "xgboost", "lightgbm", "catboost")}
    for i in range(0, len(X), CHUNK):
        block = np.asarray(X[i:i + CHUNK])
        M = val.matrix(block, columns, [val.RATIO, val.ADJUSTED])
        parts["ridge"].append(np.concatenate([
            ridge.predict(M[j:j + 50_000]) for j in range(0, len(M), 50_000)
        ]))
        data = dmatrix(M, categorical)
        parts["xgboost"].append(
            np.mean([b.predict(data) for b in boosters.values()], axis=0,
                    dtype=np.float64)
        )
        parts["lightgbm"].append(
            np.mean([b.predict(M) for b in light], axis=0)
        )
        features = cat.pool(
            cat.frame(block, columns, block[:, columns.index(val.RATIO)])
        )
        parts["catboost"].append(
            np.mean([m.predict(features) for m in cats], axis=0)
        )
        if len(X) > CHUNK:
            print(f"  scored {min(i + CHUNK, len(X)):,}/{len(X):,}",
                  flush=True)
    result = {k: np.concatenate(v) for k, v in parts.items()}
    result["ensemble (lgbm + cat)"] = (
        result["lightgbm"] + result["catboost"]
    ) / 2
    return result


def report(title, target, predictions):
    print(f"\n{title}")
    print(
        f"{'model':24s}{'MAE':>9s}{'RMSE':>9s}{'R2':>9s}{'bias':>8s}"
        f"{'<=5 min':>9s}"
    )
    scores = {}
    for name, p in predictions.items():
        s = tune.score(target, p)
        s["within_5m"] = float(np.mean(np.abs(p - target) <= 300))
        scores[name] = s
        print(
            f"{name:24s}{s['mae']:9.2f}{s['rmse']:9.2f}{s['r2']:9.4f}"
            f"{s['bias']:8.1f}{100 * s['within_5m']:8.1f}%"
        )
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    root = Path.cwd().resolve()
    cache = root / "data" / "ml_cache" / "v8_validation_2026"
    reports = root / "reports" / "benchmark_v8"
    reports.mkdir(parents=True, exist_ok=True)
    columns = tune.read_json(cache / "manifest.json")["columns"]
    first = len(cv.common.NUMERIC) + len(cv.EXTRA)
    categorical = list(range(first, first + len(cv.CATEGORIES)))

    loaded = load_models(root, cache, columns, categorical, args)
    target = np.load(cache / "validation_y.npy")
    scores = report(
        "VALIDATION JANUARY-JULY 2026 - same features for every model",
        target,
        predict(loaded, np.load(cache / "validation_X.npy"), columns,
                categorical),
    )
    # The reloaded models must give exactly the scores already reported.
    light = tune.read_json(
        root / "reports/lightgbm/v8_validation_2026/summary.json"
    )["scores"][SAVED_MAE["lightgbm"]]["mae"]
    saved = {
        "lightgbm": light,
        "catboost": loaded[-1]["validation_2026"][SAVED_MAE["catboost"]]["mae"],
    }
    for name, mae in saved.items():
        if abs(scores[name]["mae"] - mae) > 0.05:
            raise ValueError(f"{name}: {scores[name]['mae']} is not {mae}.")
    tune.write_json(reports / "validation.json", scores)

    if not args.final_test:
        print("\nTest not read. Add --final-test once all choices are final.")
        return

    if not (cache / "test_y.npy").exists():
        prepare_test(
            root, cache,
            root / "models/lightgbm/v8_validation_2026/category_indexer",
        )
    target = np.load(cache / "test_y.npy")
    X = np.load(cache / "test_X.npy", mmap_mode="r")
    predictions = predict(loaded, X, columns, categorical)
    result = {"all": report(
        "FINAL TEST AUGUST-SEPTEMBER 2026", target, predictions
    )}
    september = np.asarray(X[:, columns.index(val.DAY)]) >= 243
    for name, mask in (("AUGUST", ~september), ("SEPTEMBER", september)):
        result[name.lower()] = report(
            f"{name} ONLY", target[mask],
            {k: p[mask] for k, p in predictions.items()},
        )
    print("\nRecorded earlier with the older V5 features:")
    print("  Ridge   MAE 261.68  RMSE 400.44  R2 0.7376")
    print("  XGBoost MAE 254.84  RMSE 386.77  R2 0.7552")
    tune.write_json(reports / "final_test.json", result)
    print("\nReports:", reports)


if __name__ == "__main__":
    main()
