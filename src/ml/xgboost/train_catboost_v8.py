"""CatBoost on the V8 features, plus the ensemble with LightGBM.

Place in src/ml/xgboost/ and run from the project root:

    python .\\src\\ml\\xgboost\\train_catboost_v8.py

Step 1  tunes on the three 2025 folds (loss, depth, number of trees).
Step 2  trains the choices on 2025 and scores January-July 2026 once.

Uses the arrays saved by the V8 scripts, so Spark is not needed. The
August-September 2026 test is never read. Finished models are skipped.
"""
import argparse
import gc
import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import compare_hourly_v6_cv as cv
import compare_traffic_drift_v8_cv as drift
import tune_lightgbm_v6_cv as tune

CHECKPOINTS = [1000, 2000, 3000]
BASE = {
    "learning_rate": 0.08,
    "boosting_type": "Plain",
    "border_count": 254,
    "max_ctr_complexity": 2,
    "random_seed": 42,
    "allow_writing_files": False,
    "verbose": False,
}
EXPERIMENTS = {
    "mae_d8": {"loss_function": "MAE", "depth": 8},
    "rmse_d8": {"loss_function": "RMSE", "depth": 8},
    "rmse_d10": {"loss_function": "RMSE", "depth": 10},
}
FEATURES = ["seasonal_ratio", "seasonal_adjusted_duration"]


def frame(X, columns, ratio):
    """Numeric columns as float32, zone and day columns as categories."""
    data = {
        c: X[:, columns.index(c)]
        for c in list(cv.common.NUMERIC) + list(cv.EXTRA)
    }
    data[FEATURES[0]] = np.asarray(ratio, dtype=np.float32)
    data[FEATURES[1]] = (
        data[FEATURES[0]] * X[:, columns.index("hourly_historical_duration")]
    )
    for c in cv.CATEGORIES:
        data[c] = X[:, columns.index(c)].astype(np.int32)
    return pd.DataFrame(data)


def make_model(name, iterations, device):
    settings = {**BASE, **EXPERIMENTS[name], "iterations": iterations}
    settings["task_type"] = device.upper()
    if device == "gpu":
        settings["devices"] = "0"
    return CatBoostRegressor(**settings)


def pool(data, target=None):
    return Pool(data, target, cat_features=list(cv.CATEGORIES))


def fit(name, iterations, training, data, device, path):
    model = make_model(name, iterations, device)
    model.fit(training)
    model.save_model(str(path))
    features = pool(data)
    result = {
        c: model.predict(features, ntree_end=c).astype(np.float32)
        for c in CHECKPOINTS if c <= iterations
    }
    del model
    gc.collect()
    return result


def store(path, arrays):
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as stream:
        np.savez(stream, **{f"r{k}": v for k, v in arrays.items()})
    os.replace(partial, path)


def restore(path):
    with np.load(path) as saved:
        return {int(k[1:]): saved[k] for k in saved.files}


def table(title, scores):
    print(f"\n{title}")
    print(f"{'model':34s}{'MAE':>9s}{'RMSE':>9s}{'R2':>9s}{'bias':>8s}")
    for name, s in sorted(scores.items(), key=lambda kv: kv[1]["mae"]):
        print(
            f"{name:34s}{s['mae']:9.2f}{s['rmse']:9.2f}{s['r2']:9.5f}"
            f"{s['bias']:8.1f}"
        )


def ensembles(light, cat):
    """Equal weights only: nothing is tuned here."""
    cat_blend = (cat["mae"].astype(np.float64) + cat["rmse"]) / 2
    return {
        "lightgbm_blend": light,
        "catboost_mae_loss": cat["mae"],
        "catboost_rmse_loss": cat["rmse"],
        "catboost_blend": cat_blend,
        "ENSEMBLE lightgbm + catboost": (light + cat_blend) / 2,
    }


def year_check(V, target, columns, month):
    """Is 2026 slower than the same months of 2025?"""
    usable = V[:, columns.index("hourly_duration_available")] == 1
    usual = V[:, columns.index("hourly_historical_duration")]
    expected = V[:, columns.index("seasonal_traffic_ratio")]
    print("\nYEAR CHECK (level against the usual duration, 1.00 = usual)")
    print("month   2025 level   2026 actual   difference")
    for m in np.unique(month):
        mask = usable & (month == m)
        ratio = np.clip(target[mask] / usual[mask], 0.2, 5.0)
        actual = float(np.exp(np.log(ratio).mean()))
        before = float(np.exp(np.log(expected[mask]).mean()))
        print(
            f"{m:02d}{before:16.3f}{actual:14.3f}"
            f"{100 * (actual / before - 1):+12.1f}%"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--source-run")
    args = parser.parse_args()

    root = Path.cwd().resolve()
    source, summary = tune.find_source(root, args.source_run)
    folds = [f["fold"] for f in summary["folds"]]
    fold_cache = root / "data" / "ml_cache" / f"v8_{source.name}"
    year_cache = root / "data" / "ml_cache" / "v8_validation_2026"
    light_folds = root / "reports" / "lightgbm" / "drift_v8"
    light_year = root / "reports" / "lightgbm" / "v8_validation_2026"
    reports = root / "reports" / "catboost" / "v8"
    models = root / "models" / "catboost" / "v8"
    needed = [
        fold_cache / "levels.npz", year_cache / "manifest.json",
        *[light_folds / f"seasonal_{m}_fold_{n}.npy"
          for m in ("l1", "l2") for n in folds],
        *[light_year / f"seasonal_{m}.npy" for m in ("l1", "l2")],
    ]
    for path in needed:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")
    for path in (reports, models):
        path.mkdir(parents=True, exist_ok=True)

    setup = {
        "base": BASE, "experiments": EXPERIMENTS,
        "checkpoints": CHECKPOINTS, "device": args.device,
        "source": source.name,
    }
    if (reports / "setup.json").exists():
        if tune.read_json(reports / "setup.json") != setup:
            raise SystemExit(
                f"{reports} was made with other settings. Rename it first."
            )

    with np.load(fold_cache / "levels.npz") as saved:
        seasonal, _ = drift.make_tables({k: saved[k] for k in saved.files})

    # ------------------------------------------------ step 1: 2025 folds
    actual, light = [], []
    collected = {n: {c: [] for c in CHECKPOINTS} for n in EXPERIMENTS}
    checked = False
    for number in folds:
        folder = fold_cache / f"fold_{number}"
        columns = tune.read_json(folder / "manifest.json")["columns"]
        X, y, V, target = (
            np.load(folder / f"{n}.npy").astype(np.float32)
            for n in ("train_X", "train_y", "validation_X", "validation_y")
        )
        y, target = y.reshape(-1), target.reshape(-1)

        def ratio(A):
            block = np.clip(
                A[:, columns.index("pickup_hour_precise")] // 4, 0, 5
            ).astype(int)
            return seasonal[A[:, columns.index(drift.DAY)].astype(int), block]

        actual.append(target)
        light.append(sum(
            np.load(light_folds / f"seasonal_{m}_fold_{number}.npy")
            .astype(np.float64) for m in ("l1", "l2")
        ) / 2)

        todo = [
            n for n in EXPERIMENTS
            if not (reports / f"{n}_fold_{number}.npz").exists()
        ]
        if todo:
            train_frame, V_frame = (
                frame(A, columns, ratio(A)) for A in (X, V)
            )
            if not checked:
                print(f"Quick {args.device.upper()} check...", flush=True)
                small = pool(train_frame.iloc[:20000], y[:20000])
                for name in EXPERIMENTS:
                    make_model(name, 20, args.device).fit(small)
                print("  all configurations run", flush=True)
                checked = True
                tune.write_json(reports / "setup.json", setup)
            training = pool(train_frame, y)
        for name in EXPERIMENTS:
            path = reports / f"{name}_fold_{number}.npz"
            if name in todo:
                started = time.time()
                result = fit(
                    name, max(CHECKPOINTS), training, V_frame, args.device,
                    models / f"{name}_fold_{number}.cbm",
                )
                store(path, result)
                print(
                    f"Fold {number} {name}: " + "  ".join(
                        f"r{c}={tune.score(target, p)['mae']:.2f}"
                        for c, p in result.items()
                    ) + f"  ({(time.time() - started) / 60:.1f} min)",
                    flush=True,
                )
            for c, p in restore(path).items():
                collected[name][c].append(p)
        if todo:
            del training, train_frame, V_frame
        del X, V
        gc.collect()

    everything = np.concatenate(actual)
    joined = {
        (n, c): np.concatenate(collected[n][c])
        for n in EXPERIMENTS for c in CHECKPOINTS
    }
    fold_scores = {
        f"{n}_r{c}": tune.score(everything, p) for (n, c), p in joined.items()
    }
    table("CATBOOST ON THE 2025 FOLDS (seconds)", fold_scores)

    # One model per loss, chosen on the folds by its own objective.
    chosen = {
        loss: min(
            (k for k in joined
             if EXPERIMENTS[k[0]]["loss_function"].lower() == loss),
            key=lambda k: fold_scores[f"{k[0]}_r{k[1]}"][loss],
        ) for loss in ("mae", "rmse")
    }
    print("\nChosen on the folds:", {
        k: f"{n}, {c} trees" for k, (n, c) in chosen.items()
    })
    fold_final = {
        k: tune.score(everything, p) for k, p in ensembles(
            np.concatenate(light), {k: joined[v] for k, v in chosen.items()}
        ).items()
    }
    table("ENSEMBLE ON THE 2025 FOLDS (seconds)", fold_final)

    # ------------------------------------------------ step 2: 2026
    columns = tune.read_json(year_cache / "manifest.json")["columns"]
    X, y, V, target = (
        np.load(year_cache / f"{n}.npy")
        for n in ("train_X", "train_y", "validation_X", "validation_y")
    )
    ratio_column = columns.index("seasonal_traffic_ratio")
    training, V_frame, picked = None, None, {}
    for loss, (name, rounds) in chosen.items():
        path = reports / f"{name}_r{rounds}_2026.npz"
        if not path.exists():
            if training is None:
                training = pool(frame(X, columns, X[:, ratio_column]), y)
                V_frame = frame(V, columns, V[:, ratio_column])
            started = time.time()
            result = fit(
                name, rounds, training, V_frame, args.device,
                models / f"{name}_r{rounds}_2025.cbm",
            )
            store(path, {rounds: result[rounds]})
            print(
                f"Trained {name} on 2025 "
                f"({(time.time() - started) / 60:.1f} min)", flush=True,
            )
        picked[loss] = restore(path)[rounds]
    light_2026 = sum(
        np.load(light_year / f"seasonal_{m}.npy").astype(np.float64)
        for m in ("l1", "l2")
    ) / 2
    final = {
        k: tune.score(target, p)
        for k, p in ensembles(light_2026, picked).items()
    }
    table("VALIDATION JANUARY-JULY 2026 (seconds)", final)
    print("Recorded earlier: best XGBoost MAE 253.05, best RMSE 408.25")

    day = V[:, columns.index("day_of_2026")].astype(int)
    month = np.array([
        (date(2026, 1, 1) + timedelta(days=d)).month
        for d in range(day.max() + 1)
    ])[day]
    year_check(V, target, columns, month)

    tune.write_json(reports / "summary.json", {
        "setup": setup, "folds": fold_scores, "fold_ensemble": fold_final,
        "chosen": {k: list(v) for k, v in chosen.items()},
        "validation_2026": final, "test_evaluated": False,
    })
    print("\nReports:", reports)
    print("The August-September 2026 test was not read.")


if __name__ == "__main__":
    main()
