import pandas as pd
from sqlalchemy import create_engine, text

_FEATURE_COLUMNS = [
    "price_lag_1h",
    "price_lag_2h",
    "price_lag_24h",
    "price_lag_48h",
    "price_rolling_mean_6h",
    "price_rolling_std_6h",
    "price_rolling_mean_24h",
    "price_rolling_std_24h",
    "price_rolling_mean_168h",
    "hour_of_day",
    "day_of_week",
    "month",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "sin_weekday",
    "cos_weekday",
    "wind_mw",
    "solar_mw",
    "total_load_mw",
    "nuclear_mw",
]

_TARGET = "price_eur_mwh"


def load_features_from_db(conn_string: str, start_date, end_date) -> pd.DataFrame:
    engine = create_engine(conn_string)
    query = text(
        "SELECT timestamp, price_eur_mwh,"
        " price_lag_1h, price_lag_2h, price_lag_24h, price_lag_48h,"
        " price_rolling_mean_6h, price_rolling_std_6h,"
        " price_rolling_mean_24h, price_rolling_std_24h, price_rolling_mean_168h,"
        " hour_of_day, day_of_week, month, is_weekend,"
        " sin_hour, cos_hour, sin_weekday, cos_weekday,"
        " wind_mw, solar_mw, total_load_mw, nuclear_mw"
        " FROM feature_store.feature_store"
        " WHERE timestamp >= :start AND timestamp < :end"
        " ORDER BY timestamp"
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"start": start_date, "end": end_date})
    return df


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.dropna(subset=[_TARGET])
    X = df[_FEATURE_COLUMNS]
    y = df[_TARGET]
    # Rows where lag/rolling features are NaN (first 48 h of data) are kept
    # intentionally — LightGBM handles NaN natively via its split algorithm.
    return X, y


def time_series_split(
    df: pd.DataFrame, test_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    val = df.iloc[split_idx:]
    X_train, y_train = prepare_training_data(train)
    X_val, y_val = prepare_training_data(val)
    return X_train, X_val, y_train, y_val


def get_feature_names() -> list[str]:
    return list(_FEATURE_COLUMNS)
