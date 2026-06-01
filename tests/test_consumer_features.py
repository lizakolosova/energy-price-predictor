import sys
import os
from unittest.mock import MagicMock

import pandas as pd
import pytest

# confluent_kafka is only available inside the Docker container; stub it so
# the module-level import in main.py doesn't prevent running tests locally.
sys.modules.setdefault("confluent_kafka", MagicMock())

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "consumer"))
from main import _compute_features


def test_rolling_mean_uses_time_window_not_row_count():
    ts = pd.Timestamp("2024-01-10 12:00:00", tz="UTC")

    # Outlier sits 30 h before ts — outside the 6-h window
    # Three valid prices sit 5, 4, 3 h before ts — inside the 6-h window
    index = pd.DatetimeIndex([
        ts - pd.Timedelta(hours=30),  # outlier, excluded from 6h window
        ts - pd.Timedelta(hours=5),
        ts - pd.Timedelta(hours=4),
        ts - pd.Timedelta(hours=3),
    ])
    prices = [9999.0, 10.0, 20.0, 30.0]
    history = pd.Series(prices, index=index, name="price_eur_mwh")

    msg = {"timestamp": ts.isoformat(), "price_eur_mwh": 25.0}
    features = _compute_features(msg, history)

    expected_mean = (10.0 + 20.0 + 30.0) / 3
    assert features["price_rolling_mean_6h"] == pytest.approx(expected_mean), (
        f"Expected mean of in-window prices ({expected_mean}), "
        f"got {features['price_rolling_mean_6h']} — outlier may have been included"
    )
