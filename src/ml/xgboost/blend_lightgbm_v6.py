"""Blend saved LightGBM predictions and locate the remaining error.

Run from the project root after tune_lightgbm_v6_cv.py:

    python .\\src\\ml\\xgboost\\blend_lightgbm_v6.py

Uses saved files only: no Spark, no training, no 2026 data.
"""
import argparse
import json
from pathlib import Path

import numpy as np

L1 = ("native_127_reg", "r800")
L2 = ("native_127_l2", "r400")
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    error = np.asarray(predicted, dtype=np.float64) - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": float(
            1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2)
        ),
        "bias": float(error.mean()),
    }


def show(name, s):
    print(
        f"{name:30s}{s['mae']:9.2f}{s['rmse']:9.2f}"
        f"{s['r2']:9.5f}{s['bias']:9.1f}"
    )


def load(root, tag):
    reports = root / "reports" / "lightgbm" / tag
    summary = read_json(reports / "cv_summary.json")
    source = root / "reports" / "lightgbm" / summary["source_run"]
    cache = (
        root / "data" / "ml_cache" / f"compact_{summary['source_run']}"
    )
    folds = []
    for path in sorted(source.glob("fold_*")):
        if not path.is_dir():  # skips fold_results.json
            continue
        number = int(path.name.split("_")[1])
        columns = read_json(cache / path.name / "manifest.json")["columns"]
        X = np.load(path / "validation_X.npy", mmap_mode="r")
        with np.load(path / "validation_predictions.npz") as saved:
            fold = {
                "fold": number,
                "actual": saved["actual"].reshape(-1).astype(np.float64),
                "xgboost": saved["xgboost"].reshape(-1).astype(np.float64),
            }
        for key, (name, checkpoint) in {"l1": L1, "l2": L2}.items():
            with np.load(reports / f"{name}_fold_{number}.npz") as saved:
                fold[key] = saved[checkpoint].astype(np.float64)
            expected = summary["folds"][f"{name}_{checkpoint}"]
            stated = expected[number - 1]["mae"]
            if abs(score(fold["actual"], fold[key])["mae"] - stated) > 0.01:
                raise ValueError(f"Fold {number}: {name} does not reproduce.")
        for name in (
            "pickup_hour_precise", "is_airport_pickup", "is_airport_dropoff",
            "is_cross_borough", "is_same_zone", "hourly_duration_available",
        ):
            # The extra columns sit at the end of the original matrix.
            position = (
                X.shape[1] - 1 if name == "hourly_duration_available"
                else columns.index(name)
            )
            fold[name] = np.asarray(X[:, position])
        folds.append(fold)
    if len(folds) != 3:
        raise SystemExit(f"Expected 3 folds, found {len(folds)}.")
    return reports, folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="tune_v6_native")
    args = parser.parse_args()
    reports, folds = load(Path.cwd().resolve(), args.tag)

    def pool(key, subset=folds):
        return np.concatenate([f[key] for f in subset])

    def mix(weight, subset=folds):
        return weight * pool("l1", subset) + (1 - weight) * pool("l2", subset)

    actual = pool("actual")
    header = f"{'':30s}{'MAE':>9s}{'RMSE':>9s}{'R2':>9s}{'bias':>9s}"
    results = {}

    print("\nBLEND: weight = share of the L1 model")
    print(header)
    for weight in WEIGHTS:
        name = f"weight_{weight:.1f}"
        results[name] = score(actual, mix(weight))
        show(name, results[name])

    # Honest check: each fold uses a weight chosen on the other two only.
    held_out, chosen = [], []
    for fold in folds:
        others = [f for f in folds if f is not fold]
        weight = min(
            WEIGHTS,
            key=lambda w: score(pool("actual", others), mix(w, others))["mae"],
        )
        chosen.append(float(weight))
        held_out.append(mix(weight, [fold]))
    results["held_out_weight"] = score(actual, np.concatenate(held_out))
    results["mean_l1_l2_xgboost"] = score(
        actual, (pool("l1") + pool("l2") + pool("xgboost")) / 3
    )
    print("\nCOMPARISON")
    print(header)
    show("L1 only", results["weight_1.0"])
    show("L2 only", results["weight_0.0"])
    show("50/50 blend", results["weight_0.5"])
    show("blend, held-out weight", results["held_out_weight"])
    show("mean of L1, L2, XGBoost", results["mean_l1_l2_xgboost"])
    print("Weights chosen without each fold:", chosen)

    print("\nBY FOLD (50/50 blend)")
    print(header)
    per_fold = {}
    for fold in folds:
        for label, p in (
            ("L1", fold["l1"]), ("L2", fold["l2"]),
            ("blend", (fold["l1"] + fold["l2"]) / 2),
        ):
            name = f"fold {fold['fold']} {label}"
            per_fold[name] = score(fold["actual"], p)
            show(name, per_fold[name])

    error = mix(0.5) - actual
    absolute = np.abs(error)
    hour = pool("pickup_hour_precise")
    airport = (pool("is_airport_pickup") + pool("is_airport_dropoff")) > 0
    segments = {
        "airport trip": airport,
        "non-airport trip": ~airport,
        "cross-borough": pool("is_cross_borough") > 0,
        "same zone": pool("is_same_zone") > 0,
        "no hourly history": pool("hourly_duration_available") == 0,
        "00-06h": hour < 6,
        "06-10h": (hour >= 6) & (hour < 10),
        "10-15h": (hour >= 10) & (hour < 15),
        "15-20h": (hour >= 15) & (hour < 20),
        "20-24h": hour >= 20,
    }
    print("\nWHERE THE REMAINING ERROR IS (50/50 blend)")
    print(
        f"{'segment':20s}{'trips':>9s}{'% trips':>9s}{'% error':>9s}"
        f"{'MAE':>9s}{'bias':>9s}"
    )
    where = {}
    for name, mask in segments.items():
        if not mask.any():
            continue
        s = where[name] = {
            "trips": int(mask.sum()),
            "share_trips": float(mask.mean()),
            "share_error": float(absolute[mask].sum() / absolute.sum()),
            "mae": float(absolute[mask].mean()),
            "bias": float(error[mask].mean()),
        }
        print(
            f"{name:20s}{s['trips']:9,d}{100 * s['share_trips']:8.1f}%"
            f"{100 * s['share_error']:8.1f}%{s['mae']:9.2f}{s['bias']:9.1f}"
        )

    output = reports / "blend_summary.json"
    output.write_text(json.dumps({
        "l1": L1, "l2": L2, "pooled": results,
        "held_out_weights": chosen, "folds": per_fold, "segments": where,
        "test_evaluated": False,
    }, indent=2), encoding="utf-8")
    print("\nSaved:", output)


if __name__ == "__main__":
    main()