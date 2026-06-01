_VALID_PAYLOAD = {
    "price_lag_1h": 55.0,
    "price_lag_2h": 53.0,
    "price_lag_24h": 48.0,
    "price_lag_48h": 50.0,
    "price_rolling_mean_6h": 52.0,
    "price_rolling_std_6h": 3.1,
    "price_rolling_mean_24h": 51.0,
    "price_rolling_std_24h": 4.2,
    "price_rolling_mean_168h": 49.5,
    "hour_of_day": 14,
    "day_of_week": 2,
    "month": 5,
    "is_weekend": 0,
    "sin_hour": 0.866,
    "cos_hour": -0.5,
    "sin_weekday": 0.782,
    "cos_weekday": -0.623,
    "wind_mw": 1200.0,
    "solar_mw": 800.0,
    "total_load_mw": 9500.0,
    "nuclear_mw": 3000.0,
}


def test_health_endpoint_returns_200(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert "status" in response.json()


def test_predict_returns_price(client):
    response = client.post("/predict", json=_VALID_PAYLOAD)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_price_eur_mwh" in data
    assert isinstance(data["predicted_price_eur_mwh"], float)


def test_predict_handles_missing_features(client):
    # All fields are Optional in PredictionRequest, so {} is a valid body.
    # Missing values fall back to the feature cache (empty on first call).
    # The model receives a DataFrame of Nones — LightGBM handles NaN natively.
    response = client.post("/predict", json={})

    assert response.status_code == 200
    assert "predicted_price_eur_mwh" in response.json()


def test_model_info_endpoint(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    data = response.json()
    # The endpoint returns "version" (the MLflow registry field name).
    assert "version" in data
    assert "model_name" in data
