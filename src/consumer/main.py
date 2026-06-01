import json
import logging
import math
import os
import signal
import threading

import pandas as pd
from confluent_kafka import Consumer, KafkaError, Producer
from sqlalchemy import create_engine, text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("consumer")

TOPIC = "energy-prices-raw"
DLQ_TOPIC = os.getenv("KAFKA_DLQ_TOPIC", "energy-prices-raw.dlq")
GROUP_ID = "feature-engineering"
HISTORY_DAYS = 8  # 8 days (192 h) ensures the 168-hour window has a buffer for data gaps
POLL_TIMEOUT_S = 1.0

_stop_event = threading.Event()


def _handle_sigterm(signum, frame):
    logger.info("SIGTERM received — will stop after current message")
    _stop_event.set()

_CREATE_SCHEMA = "CREATE SCHEMA IF NOT EXISTS feature_store"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS feature_store.feature_store (
    timestamp               TIMESTAMPTZ      PRIMARY KEY,
    price_eur_mwh           DOUBLE PRECISION,
    wind_mw                 DOUBLE PRECISION,
    solar_mw                DOUBLE PRECISION,
    nuclear_mw              DOUBLE PRECISION,
    total_load_mw           DOUBLE PRECISION,
    price_lag_1h            DOUBLE PRECISION,
    price_lag_2h            DOUBLE PRECISION,
    price_lag_24h           DOUBLE PRECISION,
    price_lag_48h           DOUBLE PRECISION,
    price_rolling_mean_6h   DOUBLE PRECISION,
    price_rolling_std_6h    DOUBLE PRECISION,
    price_rolling_mean_24h  DOUBLE PRECISION,
    price_rolling_std_24h   DOUBLE PRECISION,
    price_rolling_mean_168h DOUBLE PRECISION,
    hour_of_day             SMALLINT,
    day_of_week             SMALLINT,
    month                   SMALLINT,
    is_weekend              BOOLEAN,
    sin_hour                DOUBLE PRECISION,
    cos_hour                DOUBLE PRECISION,
    sin_weekday             DOUBLE PRECISION,
    cos_weekday             DOUBLE PRECISION,
    created_at              TIMESTAMPTZ DEFAULT NOW()
)
"""

_LOAD_HISTORY = text("""
    SELECT timestamp, price_eur_mwh
      FROM feature_store.feature_store
     WHERE timestamp >= :since
       AND timestamp <  :before
     ORDER BY timestamp
""")

_UPSERT = text("""
    INSERT INTO feature_store.feature_store (
        timestamp, price_eur_mwh, wind_mw, solar_mw, nuclear_mw, total_load_mw,
        price_lag_1h, price_lag_2h, price_lag_24h, price_lag_48h,
        price_rolling_mean_6h,  price_rolling_std_6h,
        price_rolling_mean_24h, price_rolling_std_24h,
        price_rolling_mean_168h,
        hour_of_day, day_of_week, month, is_weekend,
        sin_hour, cos_hour, sin_weekday, cos_weekday
    ) VALUES (
        :timestamp, :price_eur_mwh, :wind_mw, :solar_mw, :nuclear_mw, :total_load_mw,
        :price_lag_1h, :price_lag_2h, :price_lag_24h, :price_lag_48h,
        :price_rolling_mean_6h,  :price_rolling_std_6h,
        :price_rolling_mean_24h, :price_rolling_std_24h,
        :price_rolling_mean_168h,
        :hour_of_day, :day_of_week, :month, :is_weekend,
        :sin_hour, :cos_hour, :sin_weekday, :cos_weekday
    )
    ON CONFLICT (timestamp) DO UPDATE SET
        price_eur_mwh           = EXCLUDED.price_eur_mwh,
        wind_mw                 = EXCLUDED.wind_mw,
        solar_mw                = EXCLUDED.solar_mw,
        nuclear_mw              = EXCLUDED.nuclear_mw,
        total_load_mw           = EXCLUDED.total_load_mw,
        price_lag_1h            = EXCLUDED.price_lag_1h,
        price_lag_2h            = EXCLUDED.price_lag_2h,
        price_lag_24h           = EXCLUDED.price_lag_24h,
        price_lag_48h           = EXCLUDED.price_lag_48h,
        price_rolling_mean_6h   = EXCLUDED.price_rolling_mean_6h,
        price_rolling_std_6h    = EXCLUDED.price_rolling_std_6h,
        price_rolling_mean_24h  = EXCLUDED.price_rolling_mean_24h,
        price_rolling_std_24h   = EXCLUDED.price_rolling_std_24h,
        price_rolling_mean_168h = EXCLUDED.price_rolling_mean_168h,
        hour_of_day             = EXCLUDED.hour_of_day,
        day_of_week             = EXCLUDED.day_of_week,
        month                   = EXCLUDED.month,
        is_weekend              = EXCLUDED.is_weekend,
        sin_hour                = EXCLUDED.sin_hour,
        cos_hour                = EXCLUDED.cos_hour,
        sin_weekday             = EXCLUDED.sin_weekday,
        cos_weekday             = EXCLUDED.cos_weekday
""")


def _build_db_url() -> str:
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    host = os.environ.get("POSTGRES_HOST", "postgres")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ["POSTGRES_DB"]
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def ensure_table(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text(_CREATE_SCHEMA))
        conn.execute(text(_CREATE_TABLE))
    logger.info("feature_store schema and table ready")


def _load_history(conn, ts: pd.Timestamp) -> pd.Series:
    since = ts - pd.Timedelta(days=HISTORY_DAYS)
    result = conn.execute(_LOAD_HISTORY, {"since": since, "before": ts})
    rows = result.fetchall()
    if not rows:
        return pd.Series(dtype=float, name="price_eur_mwh")
    df = pd.DataFrame(rows, columns=["timestamp", "price_eur_mwh"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp")["price_eur_mwh"].sort_index()


def _compute_features(msg: dict, history: pd.Series) -> dict:
    ts = pd.Timestamp(msg["timestamp"]).tz_convert("UTC")
    price = msg.get("price_eur_mwh")
    hour = ts.hour
    weekday = ts.dayofweek

    def lag(hours: int) -> float | None:
        lag_ts = ts - pd.Timedelta(hours=hours)
        if lag_ts in history.index:
            v = history.loc[lag_ts]
            return float(v) if pd.notna(v) else None
        return None

    def rolling_mean(hours: int) -> float | None:
        cutoff = ts - pd.Timedelta(hours=hours)
        window = history[(history.index > cutoff) & (history.index <= ts)]
        if window.empty:
            return None
        v = window.mean()
        return float(v) if pd.notna(v) else None

    def rolling_std(hours: int) -> float | None:
        cutoff = ts - pd.Timedelta(hours=hours)
        window = history[(history.index > cutoff) & (history.index <= ts)]
        if len(window) < 2:
            return None
        v = window.std()
        return float(v) if pd.notna(v) else None

    return {
        "timestamp": ts,
        "price_eur_mwh": price,
        "wind_mw": msg.get("wind_mw"),
        "solar_mw": msg.get("solar_mw"),
        "nuclear_mw": msg.get("nuclear_mw"),
        "total_load_mw": msg.get("total_load_mw"),
        "price_lag_1h": lag(1),
        "price_lag_2h": lag(2),
        "price_lag_24h": lag(24),
        "price_lag_48h": lag(48),
        "price_rolling_mean_6h": rolling_mean(6),
        "price_rolling_std_6h": rolling_std(6),
        "price_rolling_mean_24h": rolling_mean(24),
        "price_rolling_std_24h": rolling_std(24),
        "price_rolling_mean_168h": rolling_mean(168),
        "hour_of_day": hour,
        "day_of_week": weekday,
        "month": ts.month,
        "is_weekend": weekday >= 5,
        "sin_hour": math.sin(2 * math.pi * hour / 24),
        "cos_hour": math.cos(2 * math.pi * hour / 24),
        "sin_weekday": math.sin(2 * math.pi * weekday / 7),
        "cos_weekday": math.cos(2 * math.pi * weekday / 7),
    }


def _process_message(engine, msg_data: dict) -> None:
    ts = pd.Timestamp(msg_data["timestamp"]).tz_convert("UTC")
    with engine.begin() as conn:
        history = _load_history(conn, ts)
        features = _compute_features(msg_data, history)
        conn.execute(_UPSERT, features)
    logger.info(
        "Upserted ts=%s lag_1h=%s rolling_mean_6h=%s",
        ts.isoformat(),
        features["price_lag_1h"],
        features["price_rolling_mean_6h"],
    )


def _make_consumer() -> Consumer:
    return Consumer({
        "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP_SERVERS"],
        "group.id": GROUP_ID,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })


def _make_dlq_producer() -> Producer:
    return Producer({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP_SERVERS"]})


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_sigterm)

    engine = create_engine(_build_db_url(), pool_pre_ping=True)
    ensure_table(engine)

    consumer = _make_consumer()
    dlq_producer = _make_dlq_producer()
    consumer.subscribe([TOPIC])
    logger.info("Subscribed to topic=%s group=%s dlq=%s", TOPIC, GROUP_ID, DLQ_TOPIC)

    try:
        while not _stop_event.is_set():
            msg = consumer.poll(timeout=POLL_TIMEOUT_S)
            if msg is None:
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    logger.debug(
                        "Partition EOF: %s[%d] offset=%d",
                        msg.topic(), msg.partition(), msg.offset(),
                    )
                    continue
                logger.error("Kafka consumer error: %s", msg.error())
                continue

            try:
                data = json.loads(msg.value().decode())
                _process_message(engine, data)
                consumer.commit(message=msg, asynchronous=False)
            except Exception as exc:
                try:
                    dlq_producer.produce(
                        DLQ_TOPIC,
                        value=msg.value(),
                        headers=[
                            ("type", type(exc).__name__),
                            ("detail", str(exc)[:500]),
                        ],
                    )
                    dlq_producer.flush()
                    consumer.commit(message=msg, asynchronous=False)
                    logger.error(
                        "Sent offset=%d to DLQ after processing error: %s",
                        msg.offset(),
                        exc,
                        exc_info=True,
                    )
                except Exception as dlq_exc:
                    logger.error(
                        "DLQ produce failed for offset=%d — NOT committing: %s",
                        msg.offset(),
                        dlq_exc,
                        exc_info=True,
                    )
    finally:
        consumer.close()
        logger.info("Consumer closed")


if __name__ == "__main__":
    main()
