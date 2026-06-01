import json
import logging
import math
import os
from datetime import datetime, timedelta, timezone

import psycopg2
from airflow import DAG
from airflow.exceptions import AirflowFailException, AirflowSkipException
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

TRAIN_OUTPUT_PATH = "/tmp/train_output.json"


def check_data_quality(**context):
    conn = psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM feature_store.feature_store"
                " WHERE timestamp >= NOW() - INTERVAL '24 hours'"
            )
            row_count = cur.fetchone()[0]
    finally:
        conn.close()

    if row_count < 20:
        raise AirflowSkipException(
            f"Only {row_count} rows in the last 24 hours (need ≥ 20). Skipping training."
        )


def run_training(**context):
    import subprocess
    import sys

    logger.info("Starting training subprocess")
    result = subprocess.run(
        [sys.executable, "/opt/airflow/src/training/train.py"],
        capture_output=True,
        text=True,
        env={**os.environ, "TRAIN_OUTPUT_PATH": TRAIN_OUTPUT_PATH},
    )
    if result.returncode != 0:
        print("STDOUT:", result.stdout)
        print("STDERR:", result.stderr)
        raise AirflowFailException(
            f"train.py failed with exit code {result.returncode}"
        )
    print("STDOUT:", result.stdout)

    with open(TRAIN_OUTPUT_PATH) as f:
        output = json.load(f)

    run_id = output["run_id"]
    val_mae = float(output["val_mae"])

    if not math.isfinite(val_mae):
        raise AirflowFailException(
            f"Training produced non-finite val_mae={val_mae!r}; aborting."
        )

    context["ti"].xcom_push(key="run_id", value=run_id)
    context["ti"].xcom_push(key="val_mae", value=val_mae)
    logger.info("Training complete: run_id=%s val_mae=%.4f", run_id, val_mae)


def run_promotion(**context):
    import subprocess
    import sys

    ti = context["ti"]
    run_id = ti.xcom_pull(task_ids="run_training", key="run_id")
    val_mae = ti.xcom_pull(task_ids="run_training", key="val_mae")
    logger.info("Starting promotion subprocess: run_id=%s val_mae=%.4f", run_id, val_mae)

    promo_result = subprocess.run(
        [sys.executable, "/opt/airflow/src/training/promote.py",
         "--run-id", run_id, "--val-mae", str(val_mae)],
        capture_output=True,
        text=True,
    )
    if promo_result.stdout:
        logger.info("Promotion stdout:\n%s", promo_result.stdout)
    if promo_result.returncode != 0:
        logger.error("Promotion stderr:\n%s", promo_result.stderr)
        raise AirflowFailException(
            f"promote.py failed with exit code {promo_result.returncode}"
        )


with DAG(
    dag_id="daily_training",
    schedule="0 2 * * *",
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

    check_dq = PythonOperator(
        task_id="check_data_quality",
        python_callable=check_data_quality,
    )

    train_task = PythonOperator(
        task_id="run_training",
        python_callable=run_training,
    )

    promote_task = PythonOperator(
        task_id="run_promotion",
        python_callable=run_promotion,
    )

    check_dq >> train_task >> promote_task
