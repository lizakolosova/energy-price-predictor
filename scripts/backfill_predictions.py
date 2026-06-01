#!/usr/bin/env python3
"""
Backfill predictions for all rows in feature_store.feature_store.

Run inside the api container:
    docker compose exec api python /scripts/backfill_predictions.py
"""
import json
import math
import os
import sys
import urllib.error
import urllib.request
from datetime import timedelta

import psycopg2

API_BASE = os.environ.get("PREDICTION_API_URL", "http://localhost:8000")
API_BASE = API_BASE.removesuffix("/predict").removesuffix("/")
PREDICT_URL = f"{API_BASE}/predict"
HEALTH_URL = f"{API_BASE}/health"

FEATURE_COLUMNS = [
    "price_lag_1h", "price_lag_2h", "price_lag_24h", "price_lag_48h",
    "price_rolling_mean_6h", "price_rolling_std_6h",
    "price_rolling_mean_24h", "price_rolling_std_24h",
    "price_rolling_mean_168h",
    "hour_of_day", "day_of_week", "month", "is_weekend",
    "sin_hour", "cos_hour", "sin_weekday", "cos_weekday",
    "wind_mw", "solar_mw", "total_load_mw", "nuclear_mw",
]


def _connect():
    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def _safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _check_api() -> str:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=5) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            print("ERROR: API returned 503 — no model loaded yet. Exiting.")
        else:
            print(f"ERROR: API health check returned HTTP {exc.code}. Exiting.")
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR: Cannot reach API at {HEALTH_URL}: {exc}. Exiting.")
        sys.exit(1)

    if body.get("model_version") is None:
        print("ERROR: API reports no model loaded yet. Exiting.")
        sys.exit(1)

    return body["model_version"]


def main():
    model_version = _check_api()
    print(f"API ready — model version {model_version}")

    conn = _connect()
    try:
        cols_sql = ", ".join(["timestamp"] + FEATURE_COLUMNS)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {cols_sql} FROM feature_store.feature_store ORDER BY timestamp"
            )
            rows = cur.fetchall()

        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT prediction_for FROM feature_store.predictions")
            existing_prediction_fors = {r[0] for r in cur.fetchall()}
    finally:
        conn.close()

    print(
        f"Found {len(rows)} feature rows, "
        f"{len(existing_prediction_fors)} prediction_for timestamps already present — skipping those."
    )

    skipped = backfilled = errors = 0
    write_conn = _connect()
    try:
        for row in rows:
            feature_ts = row[0]
            prediction_for = feature_ts + timedelta(hours=1)

            if prediction_for in existing_prediction_fors:
                skipped += 1
                continue

            payload = {k: _safe(v) for k, v in zip(FEATURE_COLUMNS, row[1:])}

            req = urllib.request.Request(
                PREDICT_URL,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                if exc.code == 503:
                    print("ERROR: API returned 503 — no model loaded. Exiting.")
                    sys.exit(1)
                print(f"  WARN: HTTP {exc.code} for {feature_ts} — skipping row")
                errors += 1
                continue
            except Exception as exc:
                print(f"  WARN: {exc} for {feature_ts} — skipping row")
                errors += 1
                continue

            predicted_price = body["predicted_price_eur_mwh"]
            mv = body.get("model_version")

            # Use feature_ts as the prediction timestamp (= "prediction made at this time").
            # This gives a unique (timestamp, model_version) PK per feature row.
            with write_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO feature_store.predictions
                        (timestamp, prediction_for, predicted_price_eur_mwh, model_version)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (timestamp, model_version) DO UPDATE SET
                        prediction_for          = EXCLUDED.prediction_for,
                        predicted_price_eur_mwh = EXCLUDED.predicted_price_eur_mwh
                    """,
                    (feature_ts, prediction_for, predicted_price, mv),
                )
            write_conn.commit()

            existing_prediction_fors.add(prediction_for)
            backfilled += 1
            print(f"  Backfilled {feature_ts.strftime('%Y-%m-%d %H:%M')} → {predicted_price:.1f} €/MWh")
    finally:
        write_conn.close()

    print(f"\nDone.  backfilled={backfilled}  skipped={skipped}  errors={errors}")


if __name__ == "__main__":
    main()
