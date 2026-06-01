# Energy Price Predictor

A real-time pipeline that fetches Belgian day-ahead electricity prices and generation mix from the ENTSO-E Transparency Platform, streams them through Kafka, engineers lag and rolling features, trains a LightGBM regression model daily via Airflow, registers it in MLflow, and serves next-hour price forecasts through a FastAPI endpoint. A Streamlit dashboard visualises live prices, predictions vs actuals, and model performance over time. The full stack runs in Docker Compose.

---

## Architecture

```
                        ┌──────────────────────────────────────────────────────┐
                        │                   Docker Compose                     │
                        │                                                      │
  ENTSO-E API           │  ┌──────────┐    ┌───────┐    ┌──────────────────┐  │
  (day-ahead prices, ───┼─►│ Producer ├───►│ Kafka ├───►│    Consumer      │  │
   generation mix)      │  └──────────┘    └───────┘    │ (feature eng.)   │  │
                        │                               └────────┬─────────┘  │
                        │                                        │ upsert     │
                        │  ┌─────────────────────────┐  ┌───────▼──────────┐ │
                        │  │         Airflow          │  │    PostgreSQL    │ │
                        │  │                          │  │  feature_store  │ │
                        │  │  daily_training ─────────┼──►  predictions    │ │
                        │  │  hourly_prediction ◄──── ┼──┤  model_perf.    │ │
                        │  │  data_quality_check       │  └───────▲──────┬─┘ │
                        │  │  prediction_feedback_loop─┼──────────┘      │   │
                        │  └──────────┬───────────────┘                  │   │
                        │             │ log_model                         │   │
                        │  ┌──────────▼──────┐    ┌────────┐             │   │
                        │  │     MLflow      │    │FastAPI │◄────────────┘   │
                        │  │  (registry +    ├───►│  /pred │  read features  │
                        │  │   artifacts)    │    └───┬────┘                 │
                        │  └─────────────────┘        │ predictions          │
                        │                        ┌────▼──────┐               │
                        │                        │ Dashboard │               │
                        │                        │(Streamlit)│               │
                        └────────────────────────┴───────────┴───────────────┘
```

**Monitoring loop:** `hourly_prediction` writes predictions to PostgreSQL →
`prediction_feedback_loop` (daily at 06:00) joins them against actuals, computes
MAE/RMSE/MAPE, writes to `model_performance`, and fails the DAG if live MAE
exceeds 2× the champion's training MAE.

---

## Tech Stack

| Component | Technology | Why |
|---|---|---|
| Message broker | Kafka (Confluent 7.6.1) | Decouples ingestion from feature engineering; enables replay from offset 0 if the consumer schema changes |
| Feature store | PostgreSQL 16.3 | Single database for features, predictions, and model performance; keeps the dependency count low |
| Orchestration | Apache Airflow 2.9.3 | DAG dependencies, retry logic, and scheduling in one place; LocalExecutor is sufficient for a single-node setup |
| Experiment tracking | MLflow 2.13.2 | Model registry with alias-based promotion (champion/challenger); artifact proxy for multi-container storage |
| Model | LightGBM 4.3.0 | Handles missing values natively; fast to train on tabular time-series data; competitive with neural approaches on structured features |
| Prediction API | FastAPI + Uvicorn | Async request handling; Pydantic schema validation on the prediction payload |
| Dashboard | Streamlit 1.35.0 | Minimal setup for an internal monitoring UI; direct SQLAlchemy connection to PostgreSQL |
| Drift detection | Evidently 0.4.33 | Provides `DataDriftPreset` as a one-call report; integrates with the Airflow data quality DAG |

---

## Prerequisites

- **Docker Desktop** ≥ 4.x with at least **6 GB RAM** allocated (Kafka + Airflow + MLflow are the heavy consumers)
- **GNU Make** (`make --version`)
- **ENTSO-E Transparency Platform API key** — register at [transparency.entsoe.eu](https://transparency.entsoe.eu) → My Account Settings → Security Token

---

## Quick Start

```bash
# 1. Clone the repository
git clone <repo-url>
cd energy-price-predictor

# 2. Create your .env from the example and add your ENTSO-E key
cp .env.example .env
# Edit .env: set ENTSOE_API_KEY=<your-token>
#            set AIRFLOW_ADMIN_PASSWORD=<choose-a-password>

# 3. Start all services
make up

# 4. Wait ~2 minutes for services to become healthy, then open:
#    Airflow:   http://localhost:8085  (admin / <your AIRFLOW_ADMIN_PASSWORD>)
#    MLflow:    http://localhost:5001
#    Kafka UI:  http://localhost:8080
#    API docs:  http://localhost:8000/docs
#    Dashboard: http://localhost:8501

# 5. Trigger the first training run
#    In the Airflow UI → DAGs → daily_training → Trigger DAG
#    (takes ~30s; check MLflow for the registered model)

# 6. Open the dashboard
#    http://localhost:8501
#    Tab 1 shows live prices once the producer has backfilled 30 days of data.
#    Tab 2 shows predictions vs actuals after hourly_prediction has run once.
```

To stop without losing data: `make down`
To reset everything (volumes included): `make down-volumes`

---

## Port Map

| Service | URL | What you see |
|---|---|---|
| Airflow | http://localhost:8085 | DAG runs, task logs, trigger buttons |
| MLflow | http://localhost:5001 | Experiment runs, model registry, artifacts |
| Kafka UI | http://localhost:8080 | Topic list, message browser, consumer group lag |
| API (Swagger) | http://localhost:8000/docs | Interactive `/predict` and `/health` endpoints |
| Dashboard | http://localhost:8501 | Live prices, predictions vs actuals, model performance |

PostgreSQL is exposed on **localhost:5433** (mapped from container port 5432). Connect with: `make shell-postgres`

---

## Project Structure

```
energy-price-predictor/
├── dags/                   # Airflow DAG definitions (4 DAGs)
├── src/
│   ├── producer/           # Kafka producer — fetches ENTSO-E data hourly
│   ├── consumer/           # Kafka consumer — feature engineering, DB upsert
│   ├── training/           # LightGBM training, feature loading, promotion logic
│   ├── api/                # FastAPI prediction service
│   └── dashboard/          # Streamlit monitoring dashboard
├── scripts/
│   ├── backfill_predictions.py   # One-shot: retroactively predict all feature rows
│   └── rollback_model.py         # Roll back champion alias to previous version
├── tests/                  # pytest unit tests (run locally with requirements-dev.txt)
├── Dockerfile.airflow      # Extends apache/airflow to add libgomp1 for LightGBM
├── docker-compose.yml      # Full stack definition
├── Makefile                # Convenience targets (make help for list)
├── .env.example            # Environment variable template
└── requirements-dev.txt    # Local test dependencies
```

---

## DAG Overview

| DAG | Schedule | What it does |
|---|---|---|
| `data_quality_check` | Every hour | Runs 4 parallel checks (freshness, null rate, price anomaly z-score, Evidently feature drift) and fails a gate task if any threshold is breached |
| `daily_training` | 02:00 UTC daily | Checks ≥20 rows exist, runs `train.py` in a subprocess, pushes `run_id` + `val_mae` via XCom, then runs `promote.py` to evaluate the challenger against the champion |
| `hourly_prediction` | Every hour at :05 | Reads the latest feature row from PostgreSQL, POSTs it to the FastAPI `/predict` endpoint, writes the result to `feature_store.predictions` |
| `prediction_feedback_loop` | 06:00 UTC daily | Joins yesterday's predictions against actuals, computes MAE/RMSE/MAPE per model version, writes to `model_performance`, alerts if live MAE > 2× training MAE |

---

## How the Pipeline Works

- The **producer** fetches 30 days of ENTSO-E data on startup (backfill), then polls every hour for the last 48-hour window. Each hourly record — price, wind MW, solar MW, nuclear MW, total load MW — is published as a JSON message to the `energy-prices-raw` Kafka topic.

- The **consumer** reads from that topic with `auto.offset.reset=earliest` and `enable.auto.commit=False`. For each message it loads up to 8 days of price history from PostgreSQL, computes lag features (1h, 2h, 24h, 48h), rolling statistics (6h, 24h, 168h windows), and Fourier-encoded calendar features, then upserts the full feature row. The Kafka offset is committed only after a successful DB write; failed messages are routed to a dead-letter queue (`energy-prices-raw.dlq`).

- The **data_quality_check** DAG runs hourly and checks that the feature store is fresh (< 6 hours old), that key columns have < 10% nulls, that the latest price is within 5 standard deviations of the 7-day mean, and (using Evidently) that feature distributions haven't drifted vs. a 30–60 day reference window.

- The **daily_training** DAG runs at 02:00 UTC. It trains a LightGBM model on the last 90 days of data (80/20 chronological split), logs parameters, metrics, and a feature importance plot to MLflow, registers the model, and tags it as `challenger`. The `promote.py` script then sets the `champion` alias if no champion exists yet, or if the challenger's validation MAE is ≥3% better than the current champion's.

- The **FastAPI service** loads the `champion`-aliased model at startup and reloads it every hour. The `/predict` endpoint accepts a feature payload, fills any missing fields from an in-memory cache of the last seen values, and returns a predicted price with the model version.

- The **hourly_prediction** DAG reads the most recent feature row from PostgreSQL and calls `/predict`. The result is stored in `feature_store.predictions` with the feature timestamp as the key, making it joinable against future actuals.

- The **prediction_feedback_loop** DAG closes the monitoring loop: it joins stored predictions against actuals in the 24–48 hour window, computes live error metrics per model version, and writes them to `feature_store.model_performance`. This table drives Tab 3 of the Streamlit dashboard.

---

## Model Details

**Algorithm:** LightGBM gradient boosting regressor (`lgb.LGBMRegressor`)

**Training window:** 90 days, chronological 80/20 train/validation split

**Hyperparameters:** `n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.8`

**Features (21 total):**

| Group | Features |
|---|---|
| Price lags | `price_lag_1h`, `price_lag_2h`, `price_lag_24h`, `price_lag_48h` |
| Rolling statistics | `price_rolling_mean_6h`, `price_rolling_std_6h`, `price_rolling_mean_24h`, `price_rolling_std_24h`, `price_rolling_mean_168h` |
| Calendar | `hour_of_day`, `day_of_week`, `month`, `is_weekend` |
| Fourier encodings | `sin_hour`, `cos_hour`, `sin_weekday`, `cos_weekday` |
| Generation mix | `wind_mw`, `solar_mw`, `nuclear_mw`, `total_load_mw` |

**Evaluation metrics:** MAE (primary), RMSE, MAPE (prices within €1 of zero excluded from MAPE)

**Promotion rule:** challenger replaces champion only if `challenger_MAE < champion_MAE × 0.97` — a minimum 3% improvement is required.

---

## Key Engineering Decisions

- **Synchronous Kafka commits** (`asynchronous=False` after each DB write): an async commit would advance the offset even if the upsert failed, silently dropping data on consumer restart. Synchronous commits mean at-least-once delivery with the DLQ as the escape hatch for genuinely bad messages.

- **MLflow model aliases instead of stage names**: MLflow deprecated `Production`/`Staging` stages in favour of aliases. Using `champion` and `challenger` as aliases keeps the code forward-compatible and makes the promotion semantics explicit in code rather than depending on MLflow UI state.

- **Fourier encoding for cyclical features**: raw integers for `hour_of_day` give hour 23 a distance of 22 from hour 1, when the real cyclic distance is 2. Sin/cos pairs encode the correct circular geometry, which matters for models that use feature values directly in split decisions.

- **MLflow `--serve-artifacts` proxy**: Airflow containers don't have the `mlflow_artifacts` Docker volume mounted. Without the proxy flag, the MLflow client attempts to write directly to `/mlflow/artifacts` and gets a permission error. The proxy routes all artifact uploads through the MLflow HTTP server, which holds the volume mount.

- **MAPE excludes prices within €1 of zero**: Belgian day-ahead prices go negative during periods of solar and wind oversupply. Dividing by a near-zero actual price produces arbitrarily large percentage errors that dominate the metric and obscure whether the model is otherwise well-calibrated.

- **DLQ rather than infinite retry on consumer errors**: a malformed message or unexpected schema would cause a naive consumer to retry forever and halt processing of all subsequent messages. Routing it to `energy-prices-raw.dlq` with typed error headers lets the rest of the stream continue while preserving the bad message for inspection.

---

## Development

```bash
# Install test dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/ -q

# Tail logs for a specific service
make logs-airflow
make logs-kafka

# Roll back the champion model to the previous version
make rollback

# Open a PostgreSQL shell
make shell-postgres
```
