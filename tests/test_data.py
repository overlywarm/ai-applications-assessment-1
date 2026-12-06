from attrition.config import load_config
from attrition.data import clean, load_raw, split_features_target


def test_raw_shape():
    df = load_raw()
    assert df.shape == (1470, 35)


def test_raw_has_no_missing_values():
    assert load_raw().isna().sum().sum() == 0


def test_clean_drops_configured_columns():
    config = load_config()
    cleaned = clean(load_raw(), config)
    for col in config["drop_columns"]:
        assert col not in cleaned.columns


def test_target_is_binary():
    cleaned = clean(load_raw())
    assert set(cleaned["Attrition"].unique()) == {0, 1}
    assert cleaned["Attrition"].sum() == 237


def test_clean_does_not_modify_input():
    raw = load_raw()
    before = raw.copy()
    clean(raw)
    assert raw.equals(before)


def test_split_removes_target_from_features():
    X, y = split_features_target(clean(load_raw()))
    assert "Attrition" not in X.columns
    assert len(X) == len(y)
