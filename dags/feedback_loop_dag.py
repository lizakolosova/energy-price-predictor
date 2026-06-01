import logging
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import psycopg2
from airflow import DAG
from airflow.exceptions import AirflowFailException, AirflowSkipException
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
REGISTERED_MODEL_NAME = "energy-price-predictor"
MAE_DEGRADATION_FACTOR = 2.0

_CREATE_MODEL_PERFORMANCE_TABLE = """
CREATE TABLE IF NOT EXISTS feature_store.model_performance (
    date           DATE             NOT NULL,
    model_version  TEXT             NOT NULL,
    mae            DOUBLE PRECISION,
    rmse           DOUBLE PRECISION,
    mape           DOUBLE PRECISION,
    n_predictions  INTEGER,
    PRIMARY KEY (date, model_version)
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


def _ensure_model_performance_table():
    try:
        conn = _connect()
        try:
            with conn.cursor() as cur:
                cur.execute(_CREATE_MODEL_PERFORMANCE_TABLE)
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        logger.warning("Could not ensure model_performance table at DAG parse: %s", exc)


_ensure_model_performance_table()


def compute_yesterday_mae(**context):
    import mlflow

    perf_date = (datetime.now(tz=timezone.utc) - timedelta(days=1)).date()

    # Join predictions to actuals for the 24–48h window
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT p.predicted_price_eur_mwh,
                       f.price_eur_mwh,
                       p.model_version
                  FROM feature_store.predictions p
                  JOIN feature_store.feature_store f
                    ON f.timestamp = p.prediction_for
                 WHERE p.prediction_for >= NOW() - INTERVAL '48 hours'
                   AND p.prediction_for <  NOW() - INTERVAL '24 hours'
                   AND f.price_eur_mwh IS NOT NULL
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    if not rows:
        raise AirflowSkipException(
            "No matched predictions/actuals in the 24–48h window — skipping."
        )

    # Group by model_version
    by_version = defaultdict(list)
    for pred, actual, version in rows:
        by_version[version].append((pred, actual))

    # Compute metrics per version and upsert
    conn = _connect()
    try:
        with conn.cursor() as cur:
            for version, pairs in by_version.items():
                n = len(pairs)
                mae = sum(abs(a - p) for p, a in pairs) / n
                rmse = math.sqrt(sum((a - p) ** 2 for p, a in pairs) / n)
                # Exclude |price| < 1 from MAPE — matches training-time convention
                stable = [(p, a) for p, a in pairs if abs(a) >= 1.0]
                mape = (
                    sum(abs((a - p) / a) for p, a in stable) / len(stable) * 100
                    if stable else None
                )
                logger.info(
                    "Model v%s — date=%s n=%d MAE=%.4f RMSE=%.4f MAPE=%s",
                    version, perf_date, n, mae, rmse,
                    f"{mape:.2f}%" if mape is not None else "n/a",
                )
                cur.execute(
                    """
                    INSERT INTO feature_store.model_performance
                        (date, model_version, mae, rmse, mape, n_predictions)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (date, model_version) DO UPDATE SET
                        mae           = EXCLUDED.mae,
                        rmse          = EXCLUDED.rmse,
                        mape          = EXCLUDED.mape,
                        n_predictions = EXCLUDED.n_predictions
                    """,
                    (perf_date, version, mae, rmse, mape, n),
                )
        conn.commit()
    finally:
        conn.close()

    # Degradation check: compare champion's live MAE against its training val_mae
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.MlflowClient()
        champion = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
        val_mae = client.get_run(champion.run_id).data.metrics["mae"]
        champion_version = champion.version

        if champion_version in by_version:
            pairs = by_version[champion_version]
            n = len(pairs)
            live_mae = sum(abs(a - p) for p, a in pairs) / n
            if live_mae > MAE_DEGRADATION_FACTOR * val_mae:
                raise AirflowFailException(
                    f"Model performance degraded: champion v{champion_version} "
                    f"yesterday MAE {live_mae:.4f} > "
                    f"{MAE_DEGRADATION_FACTOR}× training val_mae {val_mae:.4f}"
                )
        else:
            logger.info(
                "Champion v%s had no predictions in the window — skipping degradation check",
                champion_version,
            )
    except AirflowFailException:
        raise
    except Exception as exc:
        logger.warning(
            "Could not retrieve champion val_mae from MLflow — skipping degradation check: %s",
            exc,
        )


with DAG(
    dag_id="prediction_feedback_loop",
    schedule="0 6 * * *",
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

    t_feedback = PythonOperator(
        task_id="compute_yesterday_mae",
        python_callable=compute_yesterday_mae,
    )
