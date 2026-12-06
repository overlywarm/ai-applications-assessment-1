from pathlib import Path

import pandas as pd

from attrition.config import PROJECT_ROOT, load_config


def load_raw(config: dict | None = None) -> pd.DataFrame:
    """Load the raw CSV exactly as downloaded from Kaggle."""
    config = config or load_config()
    path = PROJECT_ROOT / config["data"]["raw_path"]
    # utf-8-sig strips the byte-order mark at the start of the Kaggle file.
    return pd.read_csv(Path(path), encoding="utf-8-sig")


def clean(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Drop columns with no predictive value and encode the target as 0/1."""
    config = config or load_config()
    target = config["data"]["target"]
    out = df.drop(columns=list(config["drop_columns"]))
    out[target] = (out[target] == config["data"]["positive_label"]).astype(int)
    return out


def split_features_target(df: pd.DataFrame, config: dict | None = None):
    """Separate the feature matrix X from the target vector y."""
    config = config or load_config()
    target = config["data"]["target"]
    return df.drop(columns=[target]), df[target]
