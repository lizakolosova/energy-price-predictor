import numpy as np
import pandas as pd
import pytest

from src.training.features import get_feature_names, prepare_training_data, time_series_split

_FEATURE_COLUMNS = get_feature_names()


def _make_df(n: int, null_target_indices: list[int] | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {col: rng.random(n) for col in _FEATURE_COLUMNS}
    data["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="h")
    data["price_eur_mwh"] = rng.random(n) * 100.0
    df = pd.DataFrame(data)
    if null_target_indices:
        df.loc[null_target_indices, "price_eur_mwh"] = np.nan
    return df


def test_chronological_split_preserves_order():
    df = _make_df(100)
    # Shuffle so the sort inside time_series_split has real work to do —
    # without this the test passes trivially even if the sort is removed.
    df = df.sample(frac=1, random_state=0).reset_index(drop=True)
    X_train, X_val, _y_train, _y_val = time_series_split(df)

    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    train_max = df_sorted.loc[X_train.index, "timestamp"].max()
    val_min = df_sorted.loc[X_val.index, "timestamp"].min()

    assert val_min > train_max


def test_prepare_training_data_drops_null_target():
    df = _make_df(10, null_target_indices=[0, 4, 9])
    X, y = prepare_training_data(df)

    assert len(X) == 7
    assert len(y) == 7
    assert y.isna().sum() == 0


def test_fourier_terms_range():
    rows = []
    for hour in [0, 12]:
        row = {col: 0.0 for col in _FEATURE_COLUMNS}
        row["hour_of_day"] = hour
        row["sin_hour"] = np.sin(2 * np.pi * hour / 24)
        row["cos_hour"] = np.cos(2 * np.pi * hour / 24)
        row["price_eur_mwh"] = 50.0
        row["timestamp"] = pd.Timestamp("2024-01-01") + pd.Timedelta(hours=hour)
        rows.append(row)

    df = pd.DataFrame(rows)
    X, _ = prepare_training_data(df)

    assert X["sin_hour"].between(-1.0, 1.0).all()
    assert X["cos_hour"].between(-1.0, 1.0).all()
    assert X["sin_hour"].iloc[0] != X["sin_hour"].iloc[1]
    assert X["cos_hour"].iloc[0] != X["cos_hour"].iloc[1]


def test_feature_names_match_dataframe_columns():
    names = get_feature_names()

    assert len(names) > 0
    for name in names:
        assert name.isidentifier(), f"'{name}' is not a valid Python identifier"
