import json
import logging
import math
import os
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import psycopg2
from airflow import DAG
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

API_URL = os.environ.get("PREDICTION_API_URL", "http://api:8000/predict")

_FEATURE_COLUMNS = [
    "price_lag_1h", "price_lag_2h", "price_lag_24h", "price_lag_48h",
    "price_rolling_mean_6h", "price_rolling_std_6h",
    "price_rolling_mean_24h", "price_rolling_std_24h",
    "price_rolling_mean_168h",
    "hour_of_day", "day_of_week", "month", "is_weekend",
    "sin_hour", "cos_hour", "sin_weekday", "cos_weekday",
    "wind_mw", "solar_mw", "total_load_mw", "nuclear_mw",
]

_CREATE_PREDICTIONS_TABLE = """
CREATE TABLE IF NOT EXISTS feature_store.predictions (
    timestamp                   TIMESTAMPTZ      NOT NULL,
    prediction_for              TIMESTAMPTZ      NOT NULL,
    predicted_price_eur_mwh     DOUBLE PRECISION NOT NULL,
    model_version               TEXT,
    created_at                  TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (timestamp, model_version)
)
"""


def _connect():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def _ensure_predictions_table():
    try:
        conn = _connect()
        try:
            with conn.cursor() as cur:
                cur.execute(_CREATE_PREDICTIONS_TABLE)
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not ensure predictions table at DAG parse: %s", exc)


_ensure_predictions_table()


def make_prediction(**context):
    # Load latest feature row
    conn = _connect()
    try:
        cols_sql = ", ".join(["timestamp"] + _FEATURE_COLUMNS)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {cols_sql} FROM feature_store.feature_store"
                " ORDER BY timestamp DESC LIMIT 1"
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if row is None:
        raise RuntimeError("feature_store is empty — cannot make a prediction")

    feature_ts = row[0]
    prediction_for = feature_ts + timedelta(hours=1)

    # Non-finite floats (NaN/inf) are invalid JSON; coerce to None so the
    # API treats them as missing and fills from cache.
    def _safe(v):
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    payload = {k: _safe(v) for k, v in zip(_FEATURE_COLUMNS, row[1:])}

    # POST to prediction API — raises on any HTTP error
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Prediction API returned HTTP {exc.code}: {exc.read().decode()[:200]}"
        ) from exc

    predicted_price = body["predicted_price_eur_mwh"]
    model_version = body.get("model_version")
    prediction_ts = datetime.fromisoformat(body["timestamp"])

    logger.info(
        "Prediction for %s: %.2f EUR/MWh (model v%s)",
        prediction_for.isoformat(),
        predicted_price,
        model_version,
    )

    # Persist prediction row
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO feature_store.predictions
                    (timestamp, prediction_for, predicted_price_eur_mwh, model_version)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (timestamp, model_version) DO UPDATE SET
                    prediction_for          = EXCLUDED.prediction_for,
                    predicted_price_eur_mwh = EXCLUDED.predicted_price_eur_mwh
                """,
                (prediction_ts, prediction_for, predicted_price, model_version),
            )
        conn.commit()
    finally:
        conn.close()


with DAG(
    dag_id="hourly_prediction",
    schedule="5 * * * *",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "airflow",
        "retries": 2,
        "retry_delay": timedelta(minutes=10),
        "retry_exponential_backoff": True,
        "max_retry_delay": timedelta(hours=1),
        "sla": timedelta(hours=2),
    },
) as dag:

    t_predict = PythonOperator(
        task_id="make_prediction",
        python_callable=make_prediction,
    )
