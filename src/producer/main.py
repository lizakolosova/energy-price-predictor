import json
import logging
import os
import signal
import threading
import time

import pandas as pd
from confluent_kafka import Producer
from entsoe import EntsoePandasClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("producer")

AREA = "BE"
TOPIC = "energy-prices-raw"
TIMEZONE = "Europe/Brussels"
BACKFILL_DAYS = 30
POLL_INTERVAL_S = 3600
RETRY_DELAY_S = 60
MAX_FETCH_RETRIES = int(os.environ.get("MAX_FETCH_RETRIES", "5"))

_stop_event = threading.Event()


def _handle_sigterm(signum, frame):
    logger.info("SIGTERM received — will stop after current publish cycle")
    _stop_event.set()


def _make_producer() -> Producer:
    return Producer({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP_SERVERS"]})


def _make_client() -> EntsoePandasClient:
    return EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])


def _to_hourly(series_or_df):
    return series_or_df.resample("h").mean()


def _delivery_callback(err, msg):
    if err:
        logger.error("Kafka delivery failed for key=%s: %s", msg.key(), err)
    else:
        logger.debug("Delivered key=%s to %s[%d]", msg.key(), msg.topic(), msg.partition())


def _find_generation(gen_h: pd.DataFrame, ts: pd.Timestamp, keyword: str) -> float | None:
    """Sum MW across all generation sources whose name contains keyword at timestamp ts."""
    if ts not in gen_h.index:
        return None

    row = gen_h.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    if isinstance(gen_h.columns, pd.MultiIndex):
        values = [
            v for (src, agg), v in row.items()
            if keyword.lower() in src.lower()
            and "actual aggregated" in agg.lower()
            and pd.notna(v)
        ]
    else:
        values = [v for col, v in row.items() if keyword.lower() in col.lower() and pd.notna(v)]

    return float(sum(values)) if values else None


def fetch_window(
    client: EntsoePandasClient,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[dict]:
    logger.info("Querying ENTSO-E: %s → %s", start.isoformat(), end.isoformat())

    prices: pd.Series = client.query_day_ahead_prices(AREA, start=start, end=end)
    prices_h = _to_hourly(prices)

    gen_h = None
    try:
        gen_raw: pd.DataFrame = client.query_generation(AREA, start=start, end=end)
        gen_h = _to_hourly(gen_raw)
    except Exception as exc:
        logger.warning("Generation data unavailable: %s", exc)

    load_h = None
    try:
        load_raw = client.query_load(AREA, start=start, end=end)
        if isinstance(load_raw, pd.DataFrame):
            load_raw = load_raw.squeeze()
        load_h = _to_hourly(load_raw)
    except Exception as exc:
        logger.warning("Load data unavailable: %s", exc)

    records: list[dict] = []
    for ts, price in prices_h.items():
        wind_mw = _find_generation(gen_h, ts, "wind") if gen_h is not None else None
        solar_mw = _find_generation(gen_h, ts, "solar") if gen_h is not None else None
        nuclear_mw = _find_generation(gen_h, ts, "nuclear") if gen_h is not None else None

        total_load_mw = None
        if load_h is not None and ts in load_h.index:
            val = load_h.loc[ts]
            total_load_mw = float(val) if pd.notna(val) else None

        records.append({
            "timestamp": ts.isoformat(),
            "price_eur_mwh": float(price) if pd.notna(price) else None,
            "wind_mw": wind_mw,
            "solar_mw": solar_mw,
            "nuclear_mw": nuclear_mw,
            "total_load_mw": total_load_mw,
        })

    logger.info("Fetched %d hourly records", len(records))
    return records


def publish(producer: Producer, records: list[dict]) -> None:
    for record in records:
        producer.produce(
            TOPIC,
            key=record["timestamp"].encode(),
            value=json.dumps(record).encode(),
            callback=_delivery_callback,
        )
    producer.flush()
    logger.info("Published %d records to topic %s", len(records), TOPIC)


def fetch_and_publish_with_retry(
    client: EntsoePandasClient,
    producer: Producer,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> None:
    attempts = 0
    while True:
        try:
            records = fetch_window(client, start, end)
            publish(producer, records)
            return
        except Exception as exc:
            attempts += 1
            if attempts >= MAX_FETCH_RETRIES:
                logger.error(
                    "Fetch/publish failed after %d/%d attempts: %s — giving up",
                    attempts, MAX_FETCH_RETRIES, exc,
                )
                raise
            logger.error(
                "Fetch/publish failed (attempt %d/%d): %s — retrying in %ds",
                attempts, MAX_FETCH_RETRIES, exc, RETRY_DELAY_S,
            )
            time.sleep(RETRY_DELAY_S)


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_sigterm)

    client = _make_client()
    producer = _make_producer()
    now = pd.Timestamp.now(tz=TIMEZONE)

    backfill_start = (now - pd.Timedelta(days=BACKFILL_DAYS)).floor("D")
    logger.info("Starting backfill: %d days from %s", BACKFILL_DAYS, backfill_start.isoformat())
    fetch_and_publish_with_retry(client, producer, backfill_start, now)
    logger.info("Backfill complete — entering hourly loop")

    while not _stop_event.is_set():
        now = pd.Timestamp.now(tz=TIMEZONE)
        window_start = now - pd.Timedelta(hours=48)
        fetch_and_publish_with_retry(client, producer, window_start, now)
        logger.info("Sleeping %ds until next poll", POLL_INTERVAL_S)
        time.sleep(POLL_INTERVAL_S)


if __name__ == "__main__":
    main()
