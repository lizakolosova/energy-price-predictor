import logging
import math
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import mlflow
import mlflow.lightgbm
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "energy-price-predictor")
MODEL_RELOAD_INTERVAL = int(os.getenv("MODEL_RELOAD_INTERVAL", "3600"))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

from features import get_feature_names
FEATURE_COLUMNS = get_feature_names()

_NON_CACHEABLE_FEATURES = {
    "hour_of_day", "day_of_week", "month", "is_weekend",
    "sin_hour", "cos_hour", "sin_weekday", "cos_weekday",
}

_lock = threading.Lock()
_model = None
_model_version: Optional[str] = None
_model_metadata = None
_feature_cache: dict = {}
_reload_timer: Optional[threading.Timer] = None


def _load_production_model() -> None:
    global _model, _model_version, _model_metadata
    try:
        client = mlflow.tracking.MlflowClient()
        try:
            meta = client.get_model_version_by_alias(MODEL_NAME, "champion")
        except mlflow.exceptions.RestException:
            logger.warning("No champion alias in MLflow registry for '%s'", MODEL_NAME)
            with _lock:
                _model = None
            return
        loaded = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}@champion")
        with _lock:
            _model = loaded
            _model_version = meta.version
            _model_metadata = meta
        logger.info("Loaded '%s' version %s from champion alias", MODEL_NAME, meta.version)
    except Exception as exc:
        logger.error("Model reload failed: %s", exc)


def _schedule_reload() -> None:
    global _reload_timer
    try:
        _load_production_model()
    finally:
        # Always reschedule even if the reload raised, so reloads never go silent.
        timer = threading.Timer(MODEL_RELOAD_INTERVAL, _schedule_reload)
        timer.daemon = True
        timer.start()
        with _lock:
            _reload_timer = timer


@asynccontextmanager
async def lifespan(app: FastAPI):
    _schedule_reload()
    yield
    with _lock:
        t = _reload_timer
    if t:
        t.cancel()


app = FastAPI(title="Energy Price Predictor API", lifespan=lifespan)


class PredictionRequest(BaseModel):
    price_lag_1h: Optional[float] = None
    price_lag_2h: Optional[float] = None
    price_lag_24h: Optional[float] = None
    price_lag_48h: Optional[float] = None
    price_rolling_mean_6h: Optional[float] = None
    price_rolling_std_6h: Optional[float] = None
    price_rolling_mean_24h: Optional[float] = None
    price_rolling_std_24h: Optional[float] = None
    price_rolling_mean_168h: Optional[float] = None
    hour_of_day: Optional[int] = None
    day_of_week: Optional[int] = None
    month: Optional[int] = None
    is_weekend: Optional[int] = None
    sin_hour: Optional[float] = None
    cos_hour: Optional[float] = None
    sin_weekday: Optional[float] = None
    cos_weekday: Optional[float] = None
    wind_mw: Optional[float] = None
    solar_mw: Optional[float] = None
    total_load_mw: Optional[float] = None
    nuclear_mw: Optional[float] = None


@app.get("/health")
def health():
    with _lock:
        ver = _model_version
    return {"status": "ok", "model_version": ver}


@app.post("/predict")
def predict(request: PredictionRequest):
    with _lock:
        current_model = _model
        current_version = _model_version
        cache_snapshot = dict(_feature_cache)

    if current_model is None:
        raise HTTPException(status_code=503, detail="No Production model loaded yet")

    now = datetime.now(timezone.utc)
    _temporal_from_now = {
        "hour_of_day": now.hour,
        "day_of_week": now.weekday(),
        "month": now.month,
        "is_weekend": int(now.weekday() >= 5),
        "sin_hour": math.sin(2 * math.pi * now.hour / 24),
        "cos_hour": math.cos(2 * math.pi * now.hour / 24),
        "sin_weekday": math.sin(2 * math.pi * now.weekday() / 7),
        "cos_weekday": math.cos(2 * math.pi * now.weekday() / 7),
    }

    req_dict = request.model_dump()
    row = {}
    updates = {}
    missing_from_cache = []
    for col in FEATURE_COLUMNS:
        val = req_dict.get(col)
        if val is None:
            if col in _NON_CACHEABLE_FEATURES:
                val = _temporal_from_now.get(col)
                if val is None:
                    logger.warning("Temporal feature %r not computable; will be NaN", col)
            else:
                val = cache_snapshot.get(col)
                if val is None:
                    missing_from_cache.append(col)
        else:
            updates[col] = val
        row[col] = val

    if missing_from_cache:
        logger.warning(
            "Predicting with %d features not in request or cache (will be NaN): %s",
            len(missing_from_cache),
            missing_from_cache,
        )

    cacheable_updates = {
        k: v for k, v in updates.items() if k not in _NON_CACHEABLE_FEATURES
    }
    if cacheable_updates:
        with _lock:
            _feature_cache.update(cacheable_updates)

    df = pd.DataFrame([row]).apply(pd.to_numeric, errors="coerce")
    prediction = float(current_model.predict(df)[0])

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_price_eur_mwh": prediction,
        "model_version": current_version,
    }


@app.get("/model-info")
def model_info():
    with _lock:
        meta = _model_metadata

    if meta is None:
        raise HTTPException(status_code=503, detail="No Production model loaded yet")

    return {
        "model_name": MODEL_NAME,
        "version": meta.version,
        "stage": meta.current_stage,
        "run_id": meta.run_id,
        "creation_timestamp": meta.creation_timestamp,
        "last_updated_timestamp": meta.last_updated_timestamp,
        "description": meta.description,
        "tags": meta.tags,
    }
