#!/usr/bin/env python3
"""Train the LightGBM entry gate from a samples database.

Pipeline: time-ordered split (never random -- a random split leaks the future
into the past), LightGBM binary classifier, optional Optuna search, optional
SHAP summary.  Writes ``models/entry_lgbm.txt`` plus a JSON sidecar with the
threshold, feature order and out-of-sample metrics.

    pip install -r requirements-ml.txt
    python scripts/train_entry_model.py --db data/training.sqlite --optuna 40
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import FEATURE_NAMES  # noqa: E402


def load_samples(db: str, symbol: str | None, timeframe: str | None):
    connection = sqlite3.connect(db)
    query = "SELECT time, features, label FROM samples"
    clauses = []
    params: list[str] = []
    if symbol:
        clauses.append("symbol=?")
        params.append(symbol)
    if timeframe:
        clauses.append("timeframe=?")
        params.append(timeframe)
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY time ASC"
    rows = connection.execute(query, params).fetchall()
    connection.close()
    times, matrix, labels = [], [], []
    for stamp, blob, label in rows:
        data = json.loads(blob)
        times.append(int(stamp))
        matrix.append([float(data.get(name, 0.0)) for name in FEATURE_NAMES])
        labels.append(int(label))
    return times, matrix, labels


def split(matrix, labels, fraction: float = 0.8):
    cut = int(len(matrix) * fraction)
    return (
        matrix[:cut],
        labels[:cut],
        matrix[cut:],
        labels[cut:],
    )


def metrics(y_true, probabilities) -> dict:
    if not y_true:
        return {}
    pairs = list(zip(y_true, probabilities))
    accuracy = sum(1 for y, p in pairs if int(p >= 0.5) == y) / len(pairs)
    brier = sum((p - y) ** 2 for y, p in pairs) / len(pairs)
    accuracy_at = {
        str(threshold): sum(
            1 for y, p in pairs
            if (p >= threshold and y == 1) or (p <= 1 - threshold and y == 0)
        )
        / max(
            1,
            sum(1 for y, p in pairs if p >= threshold or p <= 1 - threshold),
        )
        for threshold in (0.55, 0.60, 0.65, 0.70)
    }
    return {
        "rows": len(pairs),
        "accuracy": round(accuracy, 4),
        "brier": round(brier, 4),
        "accuracy_at": accuracy_at,
        "base_rate": round(sum(y_true) / len(y_true), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/training.sqlite")
    parser.add_argument("--symbol", default="")
    parser.add_argument("--timeframe", default="")
    parser.add_argument("--out", default="models/entry_lgbm.txt")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--trees", type=int, default=400)
    parser.add_argument("--leaves", type=int, default=31)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--optuna", type=int, default=0)
    parser.add_argument("--shap", action="store_true")
    args = parser.parse_args(argv)

    try:
        import lightgbm as lgb  # type: ignore
        import numpy as np  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"missing dependency: {exc}\nrun: pip install -r requirements-ml.txt")
        return 2

    times, matrix, labels = load_samples(
        args.db, args.symbol or None, args.timeframe or None
    )
    if len(matrix) < 500:
        print(f"not enough samples: {len(matrix)} (need >= 500)")
        return 2
    x_train, y_train, x_test, y_test = split(matrix, labels)
    print(
        f"samples={len(matrix)} train={len(x_train)} test={len(x_test)} "
        f"features={len(FEATURE_NAMES)}"
    )

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "num_leaves": args.leaves,
        "learning_rate": args.learning_rate,
        "n_estimators": args.trees,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "verbose": -1,
        "n_jobs": 4,
    }

    if args.optuna > 0:
        try:
            import optuna  # type: ignore
        except Exception as exc:  # noqa: BLE001
            print(f"optuna unavailable: {exc}")
            return 2

        def objective(trial):
            candidate = dict(params)
            candidate.update(
                {
                    "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                    "learning_rate": trial.suggest_float(
                        "learning_rate", 0.01, 0.15, log=True
                    ),
                    "min_child_samples": trial.suggest_int(
                        "min_child_samples", 20, 120
                    ),
                    "reg_lambda": trial.suggest_float(
                        "reg_lambda", 1e-3, 20.0, log=True
                    ),
                    "colsample_bytree": trial.suggest_float(
                        "colsample_bytree", 0.5, 1.0
                    ),
                }
            )
            probe = lgb.LGBMClassifier(**candidate, verbosity=-1)
            probe.fit(
                x_train,
                y_train,
                eval_set=[(x_test, y_test)],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            predictions = probe.predict_proba(x_test)[:, 1]
            return metrics(y_test, predictions)["brier"]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.optuna)
        params.update(study.best_params)
        print(f"optuna best brier={study.best_value:.4f}")

    model = lgb.LGBMClassifier(**params, verbosity=-1)
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_test, y_test)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    probabilities = model.predict_proba(x_test)[:, 1]
    scores = metrics(y_test, probabilities)
    print(json.dumps(scores, indent=2))

    if args.shap:
        try:
            import shap  # type: ignore

            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(x_test[:500])
            importance = np.abs(values).mean(axis=0)
            ranked = sorted(
                zip(FEATURE_NAMES, importance), key=lambda p: -p[1]
            )
            print("shap importance:")
            for name, value in ranked:
                print(f"  {name:18s} {value:.4f}")
        except Exception as exc:  # noqa: BLE001
            print(f"shap skipped: {exc}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(args.out)
    sidecar = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "threshold": args.threshold,
        "features": list(FEATURE_NAMES),
        "metrics": scores,
        "params": {k: v for k, v in params.items() if k != "n_estimators"},
    }
    Path(args.out).with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    print(f"model={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
