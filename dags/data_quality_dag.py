import logging
import os
from datetime import datetime, timedelta, timezone

import psycopg2
from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

FRESHNESS_FAIL_H = 6
NULL_FAIL_THRESHOLD = 0.10
ANOMALY_WINDOW_H = 168       # 7 days
ANOMALY_WARN_SIGMA = 3       # log warning; normal for energy markets
ANOMALY_FAIL_SIGMA = 5       # extreme outlier — fail
DRIFT_FAIL_THRESHOLD = 0.5   # fraction of drifted features that triggers a failure

# Columns where nulls in the last 24h are meaningful to monitor.
# Lag/rolling columns are intentionally excluded — they're null for early rows by design.
_MONITORED_COLUMNS = [
    "price_eur_mwh",
    "wind_mw",
    "solar_mw",
    "nuclear_mw",
    "total_load_mw",
]

# Numeric feature columns fed to the model — used for drift detection.
# Excludes timestamp, created_at (non-feature) and is_weekend (boolean).
_DRIFT_COLUMNS = [
    "price_eur_mwh",
    "wind_mw", "solar_mw", "nuclear_mw", "total_load_mw",
    "price_lag_1h", "price_lag_2h", "price_lag_24h", "price_lag_48h",
    "price_rolling_mean_6h", "price_rolling_std_6h",
    "price_rolling_mean_24h", "price_rolling_std_24h",
    "price_rolling_mean_168h",
    "hour_of_day", "day_of_week", "month",
    "sin_hour", "cos_hour", "sin_weekday", "cos_weekday",
]


def _connect():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def check_freshness(**context):
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT MAX(timestamp) FROM feature_store.feature_store"
            )
            latest = cur.fetchone()[0]
    finally:
        conn.close()

    if latest is None:
        detail = "feature_store is empty — no rows found"
        logger.warning("FRESHNESS: %s", detail)
        return {"ok": False, "metric": float("inf"), "detail": detail}

    now = datetime.now(tz=latest.tzinfo)
    age_hours = (now - latest).total_seconds() / 3600
    ok = age_hours <= FRESHNESS_FAIL_H
    detail = (
        f"latest row is {age_hours:.1f}h old (fail threshold: {FRESHNESS_FAIL_H}h)"
    )
    if ok:
        logger.info("FRESHNESS OK: %s", detail)
    else:
        logger.warning(
            "FRESHNESS: %s — possible ENTSO-E API outage or pipeline stall", detail
        )
    return {"ok": ok, "metric": age_hours, "detail": detail}


def check_null_rate(**context):
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM feature_store.feature_store"
                " WHERE timestamp >= NOW() - INTERVAL '24 hours'"
            )
            total = cur.fetchone()[0]

        if total == 0:
            detail = "no rows in the last 24 hours"
            logger.warning("NULL_RATE: %s", detail)
            return {"ok": False, "metric": float("nan"), "detail": detail}

        worst_col = None
        worst_rate = 0.0
        with conn.cursor() as cur:
            for col in _MONITORED_COLUMNS:
                # Column names are hardcoded above — no injection risk.
                cur.execute(
                    f"SELECT COUNT(*) FROM feature_store.feature_store"
                    f" WHERE timestamp >= NOW() - INTERVAL '24 hours'"
                    f" AND {col} IS NULL"
                )
                null_count = cur.fetchone()[0]
                null_rate = null_count / total
                if null_rate > worst_rate:
                    worst_rate = null_rate
                    worst_col = col
                if null_rate > NULL_FAIL_THRESHOLD:
                    logger.warning(
                        "NULL_RATE: column '%s' is %.1f%% null in last 24h (%d/%d rows)",
                        col, null_rate * 100, null_count, total,
                    )
                else:
                    logger.info(
                        "NULL_RATE OK: '%s' %.1f%% null", col, null_rate * 100
                    )
    finally:
        conn.close()

    ok = worst_rate <= NULL_FAIL_THRESHOLD
    detail = (
        f"worst null rate {worst_rate:.1%} on '{worst_col}' in last 24h "
        f"({total} rows, fail threshold: {NULL_FAIL_THRESHOLD:.0%})"
    )
    return {"ok": ok, "metric": worst_rate, "detail": detail}


def check_price_anomaly(**context):
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT AVG(price_eur_mwh), STDDEV(price_eur_mwh)"
                " FROM feature_store.feature_store"
                " WHERE timestamp >= NOW() - INTERVAL '168 hours'"
                " AND price_eur_mwh IS NOT NULL"
            )
            mean, std = cur.fetchone()

            cur.execute(
                "SELECT price_eur_mwh FROM feature_store.feature_store"
                " WHERE price_eur_mwh IS NOT NULL"
                " ORDER BY timestamp DESC LIMIT 1"
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if mean is None or std is None:
        detail = f"insufficient price data in {ANOMALY_WINDOW_H}-hour window"
        logger.warning("PRICE_ANOMALY: %s", detail)
        return {"ok": False, "metric": float("nan"), "detail": detail}

    if row is None:
        detail = "no non-null price rows found"
        logger.warning("PRICE_ANOMALY: %s", detail)
        return {"ok": False, "metric": float("nan"), "detail": detail}

    latest = row[0]

    if std == 0:
        detail = "price std is 0 over 7 days — no variance to check"
        logger.info("PRICE_ANOMALY: %s", detail)
        return {"ok": True, "metric": 0.0, "detail": detail}

    z_score = (latest - mean) / std
    abs_z = abs(z_score)
    ok = abs_z <= ANOMALY_FAIL_SIGMA
    detail = (
        f"latest price {latest:.2f} EUR/MWh, z={z_score:.2f} "
        f"(mean={mean:.2f}, std={std:.2f}, fail threshold: |z|>{ANOMALY_FAIL_SIGMA})"
    )
    if abs_z > ANOMALY_WARN_SIGMA:
        logger.warning(
            "PRICE_ANOMALY: latest price %.2f EUR/MWh is %.2f sigma from 7-day mean "
            "(mean=%.2f, std=%.2f)%s",
            latest, z_score, mean, std,
            " — EXTREME OUTLIER" if not ok else " — possible market event or data error",
        )
    else:
        logger.info(
            "PRICE_ANOMALY OK: latest price %.2f EUR/MWh, z=%.2f (mean=%.2f, std=%.2f)",
            latest, z_score, mean, std,
        )
    return {"ok": ok, "metric": abs_z, "detail": detail}


def check_feature_drift(**context):
    import pandas as pd
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    cols_sql = ", ".join(_DRIFT_COLUMNS)
    conn = _connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {cols_sql} FROM feature_store.feature_store"
                " WHERE timestamp >= NOW() - INTERVAL '7 days'"
                " ORDER BY timestamp"
            )
            cur_rows = cur.fetchall()

            cur.execute(
                f"SELECT {cols_sql} FROM feature_store.feature_store"
                " WHERE timestamp >= NOW() - INTERVAL '60 days'"
                "   AND timestamp <  NOW() - INTERVAL '30 days'"
                " ORDER BY timestamp"
            )
            ref_rows = cur.fetchall()
    finally:
        conn.close()

    if not ref_rows:
        detail = "insufficient reference data (need rows from 30–60 days ago)"
        logger.warning("DRIFT: %s", detail)
        return {"ok": False, "metric": float("nan"), "detail": detail}

    if not cur_rows:
        detail = "no current data in the last 7 days"
        logger.warning("DRIFT: %s", detail)
        return {"ok": False, "metric": float("nan"), "detail": detail}

    ref_df = pd.DataFrame(ref_rows, columns=_DRIFT_COLUMNS)
    cur_df = pd.DataFrame(cur_rows, columns=_DRIFT_COLUMNS)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)

    result = report.as_dict()
    dataset_metric = next(
        m for m in result["metrics"] if m["metric"] == "DatasetDriftMetric"
    )
    drift_share = dataset_metric["result"]["drift_share"]

    report_dir = "/opt/airflow/logs/drift_reports"
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, f"{context['ds']}.html")
    report.save_html(report_path)
    logger.info("Drift report saved to %s", report_path)

    ok = drift_share <= DRIFT_FAIL_THRESHOLD
    detail = (
        f"drift_share={drift_share:.2f} over {len(cur_df)} current rows "
        f"vs {len(ref_df)} reference rows "
        f"(fail threshold: >{DRIFT_FAIL_THRESHOLD})"
    )
    if ok:
        logger.info("DRIFT OK: %s", detail)
    else:
        logger.warning("DRIFT: %s", detail)
    return {"ok": ok, "metric": drift_share, "detail": detail}


def gate_quality(**context):
    ti = context["ti"]
    results = {
        "check_freshness": ti.xcom_pull(task_ids="check_freshness"),
        "check_null_rate": ti.xcom_pull(task_ids="check_null_rate"),
        "check_price_anomaly": ti.xcom_pull(task_ids="check_price_anomaly"),
        "check_feature_drift": ti.xcom_pull(task_ids="check_feature_drift"),
    }

    failures = [
        f"[{task_id}] {r['detail']}"
        for task_id, r in results.items()
        if r is not None and not r["ok"]
    ]

    if failures:
        raise AirflowFailException(
            "Data quality gate failed:\n" + "\n".join(failures)
        )

    logger.info("Data quality gate passed — all checks OK")


with DAG(
    dag_id="data_quality_check",
    schedule="@hourly",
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

    t_freshness = PythonOperator(
        task_id="check_freshness",
        python_callable=check_freshness,
    )

    t_null_rate = PythonOperator(
        task_id="check_null_rate",
        python_callable=check_null_rate,
    )

    t_anomaly = PythonOperator(
        task_id="check_price_anomaly",
        python_callable=check_price_anomaly,
    )

    t_drift = PythonOperator(
        task_id="check_feature_drift",
        python_callable=check_feature_drift,
    )

    t_gate = PythonOperator(
        task_id="gate_quality",
        python_callable=gate_quality,
    )

    [t_freshness, t_null_rate, t_anomaly, t_drift] >> t_gate
