import numpy as np

from attrition.train import build_pipeline, evaluate, load_train_config, load_xy, split

CFG = load_train_config()


def _data():
    X, y = load_xy(CFG)
    return split(X, y, CFG)


def test_split_is_stratified_and_reproducible():
    X_tr, X_te, y_tr, y_te = _data()
    X_tr2, _, _, _ = _data()
    assert list(X_tr.index) == list(X_tr2.index)  # same seed -> same split
    assert abs(y_tr.mean() - y_te.mean()) < 0.01  # both keep ~16% leavers
    assert not set(X_tr.index) & set(X_te.index)  # no row in both sets


def test_scaler_is_fitted_on_training_rows_only():
    X_tr, _, y_tr, _ = _data()
    pipe = build_pipeline("logistic_regression", {"max_iter": 1000}, X_tr, CFG).fit(X_tr, y_tr)
    pre = pipe.named_steps["preprocess"]
    num_cols = pre.transformers_[0][2]
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, X_tr[num_cols].mean().to_numpy())


def test_pipeline_handles_unseen_category():
    X_tr, X_te, y_tr, _ = _data()
    pipe = build_pipeline("logistic_regression", {"max_iter": 1000}, X_tr, CFG).fit(X_tr, y_tr)
    row = X_te.iloc[[0]].copy()
    row["JobRole"] = "Brand New Role"
    prob = pipe.predict_proba(row)[0, 1]
    assert 0.0 <= prob <= 1.0


def test_evaluate_returns_consistent_confusion_counts():
    X_tr, X_te, y_tr, y_te = _data()
    pipe = build_pipeline("random_forest", {"n_estimators": 20, "random_state": 42}, X_tr, CFG).fit(
        X_tr, y_tr
    )
    m = evaluate(pipe, X_te, y_te)
    assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == len(y_te)
    assert m["tp"] + m["fn"] == int(y_te.sum())


def test_dummy_baseline_never_flags_anyone():
    X_tr, X_te, y_tr, y_te = _data()
    pipe = build_pipeline("dummy", {"strategy": "prior"}, X_tr, CFG).fit(X_tr, y_tr)
    m = evaluate(pipe, X_te, y_te)
    assert m["tp"] == 0 and m["fp"] == 0
    assert abs(m["test_roc_auc"] - 0.5) < 1e-9


def test_oof_threshold_uses_training_data_only_and_is_in_range():
    from attrition.train import oof_threshold

    X_tr, _, y_tr, _ = _data()
    pipe = build_pipeline(
        "logistic_regression", {"max_iter": 1000, "class_weight": "balanced"}, X_tr, CFG
    )
    t = oof_threshold(pipe, X_tr, y_tr, CFG)
    start, stop, _ = CFG["threshold"]["search"]
    assert start <= t <= stop
