from __future__ import annotations

import csv
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from attrition.config import PROJECT_ROOT, load_config
from attrition.data import clean, load_raw, split_features_target

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
}

# Metrics computed in cross-validation; "average_precision" is scikit-learn's PR-AUC.
CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
}


def load_train_config(path: Path | None = None) -> dict:
    """Read config/train_config.yaml."""
    path = path or PROJECT_ROOT / "config" / "train_config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_xy(train_cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Load the cleaned dataset and return features X and target y (1 = left)."""
    X, y = split_features_target(clean(load_raw()))
    return X.drop(columns=train_cfg["features"].get("drop_columns", [])), y


def split(X, y, train_cfg: dict):
    """Stratified train/test split so both sets keep the 16% attrition rate."""
    d = train_cfg["data"]
    return train_test_split(
        X, y, test_size=d["test_size"], random_state=d["random_state"], stratify=y
    )


def build_preprocessor(X: pd.DataFrame, train_cfg: dict) -> ColumnTransformer:
    """Median imputation and scaling for numeric columns; one-hot encoding for categorical ones."""
    categorical = [c for c in train_cfg["features"]["categorical"] if c in X.columns]
    numeric = [c for c in X.columns if c not in categorical]
    numeric_steps = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)]
    )


def build_pipeline(model_name: str, params: dict, X: pd.DataFrame, train_cfg: dict) -> Pipeline:
    """Preprocessing and classifier chained into a single object."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model name: {model_name}")
    return Pipeline(
        [
            ("preprocess", build_preprocessor(X, train_cfg)),
            ("classifier", MODELS[model_name](**params)),
        ]
    )


def cv_folds(train_cfg: dict) -> StratifiedKFold:
    d = train_cfg["data"]
    return StratifiedKFold(n_splits=d["cv_folds"], shuffle=True, random_state=d["random_state"])


def cross_validate_pipeline(pipeline, X_train, y_train, train_cfg) -> dict:
    """Mean and standard deviation of each metric across the training-set folds."""
    res = cross_validate(pipeline, X_train, y_train, cv=cv_folds(train_cfg), scoring=CV_SCORING)
    out = {}
    for m in CV_SCORING:
        scores = res[f"test_{m}"]
        out[f"cv_{m}_mean"], out[f"cv_{m}_std"] = float(scores.mean()), float(scores.std())
    return out


def oof_threshold(pipeline, X_train, y_train, train_cfg) -> float:
    """Pick a decision threshold from out-of-fold predictions on the training set."""
    prob = cross_val_predict(
        pipeline, X_train, y_train, cv=cv_folds(train_cfg), method="predict_proba"
    )[:, 1]
    start, stop, step = train_cfg["threshold"]["search"]
    candidates = np.arange(start, stop + 1e-9, step)
    f1s = [f1_score(y_train, (prob >= t).astype(int), zero_division=0) for t in candidates]
    return float(round(candidates[int(np.argmax(f1s))], 3))


def evaluate(pipeline, X_test, y_test, threshold: float = 0.5, prefix: str = "") -> dict:
    """Score a fitted pipeline on the held-out test set at one decision threshold."""
    prob = pipeline.predict_proba(X_test)[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    out = {
        "threshold": threshold,
        "test_recall": recall_score(y_test, pred, zero_division=0),
        "test_precision": precision_score(y_test, pred, zero_division=0),
        "test_f1": f1_score(y_test, pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if not prefix:  # ranking metrics do not depend on the threshold, so report them once
        out = {
            "test_roc_auc": roc_auc_score(y_test, prob),
            "test_pr_auc": average_precision_score(y_test, prob),
            **out,
        }
    return {f"{prefix}{k}": v for k, v in out.items()}


def log_experiment(
    log_path: Path,
    run_name: str,
    params: dict,
    metrics: dict,
    train_cfg: dict,
    feature_set: str = "all",
) -> None:
    """Append one row to the CSV experiment log (never overwrites earlier runs)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_name": run_name,
        "feature_set": feature_set,
        "test_size": train_cfg["data"]["test_size"],
        "random_state": train_cfg["data"]["random_state"],
        "cv_folds": train_cfg["data"]["cv_folds"],
    }
    row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})
    # Different models have different parameter names, so keep them in one JSON column.
    row["parameters_json"] = json.dumps(params, sort_keys=True)
    new_file = not log_path.exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Logged %s to %s", run_name, log_path)


def save_model(pipeline, name: str, models_dir: Path) -> Path:
    """Serialise a fitted pipeline. Only ever load .pkl files you created yourself."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info("Saved %s", path)
    return path


def tune(model_name, base_params, grid, X_train, y_train, train_cfg):
    """Grid search over a small set of values, scored by PR-AUC on the same folds."""
    pipe = build_pipeline(model_name, base_params, X_train, train_cfg)
    search = GridSearchCV(
        pipe,
        {f"classifier__{k}": v for k, v in grid.items()},
        scoring="average_precision",
        cv=cv_folds(train_cfg),
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
    logger.info("Best %s params: %s (CV PR-AUC %.4f)", model_name, best, search.best_score_)
    return {**base_params, **best}


def run_one(run_name, model_name, params, drop, X_train, X_test, y_train, y_test, train_cfg):
    """Cross-validate, choose an out-of-fold threshold, fit on all training rows, test."""
    Xtr, Xte = X_train.drop(columns=drop), X_test.drop(columns=drop)
    pipe = build_pipeline(model_name, params, Xtr, train_cfg)
    metrics = cross_validate_pipeline(pipe, Xtr, y_train, train_cfg)
    t_oof = oof_threshold(pipe, Xtr, y_train, train_cfg)
    pipe.fit(Xtr, y_train)  # final fit on the full training set
    metrics.update(evaluate(pipe, Xte, y_test, train_cfg["threshold"]["default"]))
    metrics.update(evaluate(pipe, Xte, y_test, t_oof, prefix="oof_"))
    logger.info(
        "%s: CV PR-AUC %.4f | test PR-AUC %.4f | recall@0.5 %.3f | OOF threshold %.3f",
        run_name,
        metrics["cv_pr_auc_mean"],
        metrics["test_pr_auc"],
        metrics["test_recall"],
        t_oof,
    )
    return pipe, metrics


def main() -> None:
    np.random.seed(load_config()["random_seed"])
    train_cfg = load_train_config()
    X, y = load_xy(train_cfg)
    X_train, X_test, y_train, y_test = split(X, y, train_cfg)
    logger.info(
        "Train %d rows (%d left), test %d rows (%d left)",
        len(X_train),
        y_train.sum(),
        len(X_test),
        y_test.sum(),
    )

    out = train_cfg["output"]
    log_path, models_dir = PROJECT_ROOT / out["log_file"], PROJECT_ROOT / out["models_dir"]
    sel = train_cfg["selection_metric"]
    variant = train_cfg.get("sensitive_variant")

    # Build the run list: (run name, model, params, columns to drop, eligible for selection)
    runs = []
    for model_def in train_cfg["models"]:
        name, params = model_def["name"], model_def.get("params", {})
        runs.append((name, name, params, [], name != "dummy"))
        grid = train_cfg.get("tuning", {}).get(name)
        if grid:
            tuned = tune(name, params, grid, X_train, y_train, train_cfg)
            runs.append((f"{name}_tuned", name, tuned, [], True))
            if variant:  # same tuned settings without the sensitive attributes
                runs.append(
                    (f"{name}_tuned_{variant['name']}", name, tuned, variant["drop"], False)
                )

    # Selection policy (fairness audit, option b): only the no-sensitive variants may be selected.
    if variant and variant.get("select_only_variant"):
        runs = [(n, m, p, d, bool(d) and m != "dummy") for n, m, p, d, _ in runs]

    results = []
    for run_name, model_name, params, drop, eligible in runs:
        pipe, metrics = run_one(
            run_name, model_name, params, drop, X_train, X_test, y_train, y_test, train_cfg
        )
        log_experiment(
            log_path,
            run_name,
            params,
            metrics,
            train_cfg,
            feature_set=f"minus {'/'.join(drop)}" if drop else "all",
        )
        save_model(pipe, run_name, models_dir)
        results.append((run_name, metrics, pipe, eligible, drop))

    # Select on the cross-validated score, not the test score.
    eligible_results = [r for r in results if r[3]]
    best = eligible_results[0]
    for r in eligible_results[1:]:
        if r[1][f"cv_{sel}_mean"] > best[1][f"cv_{sel}_mean"]:
            best = r
    best_name, best_metrics, best_pipe, _, best_drop = best
    logger.info(
        "Best candidate by CV %s: %s (%.4f)", sel, best_name, best_metrics[f"cv_{sel}_mean"]
    )
    save_model(best_pipe, "best_model", models_dir)
    (models_dir / "best_model.json").write_text(
        json.dumps(
            {
                "run_name": best_name,
                "selected_on": f"cv_{sel}_mean",
                "score": round(best_metrics[f"cv_{sel}_mean"], 4),
                "default_threshold": train_cfg["threshold"]["default"],
                "oof_f1_threshold": best_metrics["oof_threshold"],
                "dropped_columns": best_drop,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
