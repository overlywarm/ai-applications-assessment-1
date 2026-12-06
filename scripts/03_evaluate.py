import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attrition.config import PROJECT_ROOT
from attrition.train import build_pipeline, cv_folds, load_train_config, load_xy, split

cfg = load_train_config()
X, y = load_xy(cfg)
X_train, X_test, y_train, y_test = split(X, y, cfg)  # same seed -> same split as training
models_dir = PROJECT_ROOT / cfg["output"]["models_dir"]
fig_dir = PROJECT_ROOT / cfg["output"]["figures_dir"]
fig_dir.mkdir(parents=True, exist_ok=True)
names = ["logistic_regression", "logistic_regression_tuned", "random_forest", "random_forest_tuned"]


def load(name):
    with open(models_dir / f"{name}.pkl", "rb") as f:  # our own artefacts only
        return pickle.load(f)


pipes = {n: load(n) for n in names}
best_info = json.loads((models_dir / "best_model.json").read_text())
best_name = best_info["run_name"]
best_drop = best_info.get("dropped_columns", [])
pipes.setdefault(best_name, load(best_name))
X_test_best, X_train_best = X_test.drop(columns=best_drop), X_train.drop(columns=best_drop)
print(f"Selected model: {best_name} (inputs exclude: {', '.join(best_drop) or 'nothing'})")

# ROC and precision-recall curves
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))


def x_for(n):
    """Test features in the shape each model was trained on."""
    return X_test_best if n == best_name else X_test


for n, p in pipes.items():
    RocCurveDisplay.from_estimator(p, x_for(n), y_test, ax=axes[0], name=n)
    PrecisionRecallDisplay.from_estimator(p, x_for(n), y_test, ax=axes[1], name=n)
axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC 0.5)")
axes[1].axhline(
    y_test.mean(), color="k", ls="--", lw=1, label=f"Random (prevalence {y_test.mean():.2f})"
)
axes[0].set_title("ROC curves (test set)")
axes[1].set_title("Precision-recall curves (test set)")
for ax in axes:
    ax.legend(loc="best", fontsize=9)
fig.tight_layout()
fig.savefig(fig_dir / "fig06_roc_pr_curves.png", dpi=200)
plt.close(fig)

# Confusion matrices at the default 0.5 threshold
fig, axes = plt.subplots(1, len(pipes), figsize=(5 * len(pipes), 4.5))
for ax, (n, p) in zip(axes, pipes.items()):
    cm = confusion_matrix(y_test, p.predict(x_for(n)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["Stayed", "Left"],
        yticklabels=["Stayed", "Left"],
    )
    ax.set_title(n)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.tight_layout()
fig.savefig(fig_dir / "fig07_confusion_matrices.png", dpi=200)
plt.close(fig)

# Threshold trade-off for the selected model
prob = pipes[best_name].predict_proba(X_test_best)[:, 1]
thresholds = np.round(np.arange(0.2, 0.81, 0.05), 2)
rows = []
for t in thresholds:
    pred = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append(
        (
            t,
            recall_score(y_test, pred),
            precision_score(y_test, pred, zero_division=0),
            f1_score(y_test, pred),
            tp,
            fp,
            fn,
        )
    )
fig, ax = plt.subplots(figsize=(8, 5))
ts = [r[0] for r in rows]
for i, label in [(1, "Recall"), (2, "Precision"), (3, "F1")]:
    ax.plot(ts, [r[i] for r in rows], marker="o", label=label)
ax.axvline(0.5, color="grey", ls=":", lw=1)
ax.set_xlabel("Decision threshold (risk score)")
ax.set_ylabel("Score on test set")
ax.set_title(f"Threshold trade-off: {best_name}")
ax.legend()
fig.tight_layout()
fig.savefig(fig_dir / "fig08_threshold_tradeoff.png", dpi=200)
plt.close(fig)

# The table only shows the trade-off; no threshold is chosen from it.
tradeoff = pd.DataFrame(
    rows, columns=["threshold", "recall", "precision", "f1", "tp", "fp", "fn"]
).round(3)
tradeoff.to_csv(PROJECT_ROOT / "reports" / "threshold_tradeoff.csv", index=False)
print(tradeoff)
print(
    f"Threshold from out-of-fold training predictions (max F1): {best_info['oof_f1_threshold']}; "
    f"default: {best_info['default_threshold']}"
)

# Leakage check: scaler fitted on training rows only
pre = pipes[best_name].named_steps["preprocess"]
num_cols = pre.transformers_[0][2]
scaler = pre.named_transformers_["num"].named_steps["scaler"]
train_mean = X_train_best[num_cols].mean().to_numpy()
full_mean = X[num_cols].mean().to_numpy()
checks = [
    ("scaler means equal training-set means", np.allclose(scaler.mean_, train_mean)),
    ("scaler means equal full-dataset means", np.allclose(scaler.mean_, full_mean)),
    ("rows shared by train and test", len(set(X_train.index) & set(X_test.index))),
]

# Leakage checks: (a) shuffled labels
best_params = pipes[best_name].named_steps["classifier"].get_params()
shuffled = y_train.sample(frac=1.0, random_state=cfg["data"]["random_state"]).to_numpy()
shuffle_auc = cross_val_score(
    build_pipeline("logistic_regression", best_params, X_train_best, cfg),
    X_train_best,
    shuffled,
    cv=cv_folds(cfg),
    scoring="roc_auc",
).mean()
real_auc = cross_val_score(
    build_pipeline("logistic_regression", best_params, X_train_best, cfg),
    X_train_best,
    y_train,
    cv=cv_folds(cfg),
    scoring="roc_auc",
).mean()
# (b) No single column should predict the target almost perfectly (a disguised copy of it).
single = {}
for col in X_train.columns:
    pipe1 = build_pipeline("logistic_regression", {"max_iter": 1000}, X_train[[col]], cfg)
    single[col] = cross_val_score(
        pipe1, X_train[[col]], y_train, cv=cv_folds(cfg), scoring="roc_auc"
    ).mean()
ranked = sorted(single, key=single.get, reverse=True)
top = [(col, single[col]) for col in ranked[:3]]
# Shuffled labels should score about 0.5 and no single column close to 1.0.
checks.append(("CV ROC-AUC with shuffled labels", round(shuffle_auc, 3)))
checks.append(("CV ROC-AUC with real labels", round(real_auc, 3)))
for col, auc in top:
    checks.append((f"single-column CV ROC-AUC: {col}", round(auc, 3)))
leakage = pd.DataFrame(checks, columns=["check", "value"])
leakage.to_csv(PROJECT_ROOT / "reports" / "leakage_checks.csv", index=False)
print(leakage)
