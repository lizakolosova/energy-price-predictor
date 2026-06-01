import json
import logging
import os
import tempfile
from datetime import datetime, timedelta, timezone

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import load_features_from_db, time_series_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "energy-price-predictor"

PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,  # required for subsample to take effect in LightGBM
    "random_state": 42,
}


def _build_conn_string() -> str:
    user = os.environ["POSTGRES_USER"]
    password = os.environ["POSTGRES_PASSWORD"]
    db = os.environ["POSTGRES_DB"]
    host = os.environ.get("POSTGRES_HOST", "postgres")
    port = os.environ.get("POSTGRES_PORT", "5432")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    # Exclude prices within €1 of zero in either direction: European prices can go
    # negative (oversupply), and dividing by a near-zero value produces extreme MAPE.
    stable = y_true.abs() > 1.0
    mape = float(
        np.mean(np.abs((y_true[stable].values - y_pred[stable]) / y_true[stable].values)) * 100
    )
    return {"mae": mae, "rmse": rmse, "mape": mape}


def _save_feature_importance_plot(model: lgb.LGBMRegressor) -> str:
    names = model.feature_name_
    importances = model.feature_importances_
    order = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh([names[i] for i in order], [importances[i] for i in order])
    ax.set_xlabel("Importance (split count)")
    ax.set_title("LightGBM Feature Importance")
    plt.tight_layout()

    path = os.path.join(tempfile.gettempdir(), "feature_importance.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def train() -> tuple[str, float]:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("energy-price-predictor")

    conn = _build_conn_string()
    end_date = datetime.now(tz=timezone.utc)
    start_date = end_date - timedelta(days=90)

    df = load_features_from_db(conn, start_date, end_date)
    X_train, X_val, y_train, y_val = time_series_split(df)
    logger.info("Dataset split — train: %d rows, val: %d rows", len(X_train), len(X_val))

    model = lgb.LGBMRegressor(**PARAMS)

    with mlflow.start_run() as run:
        run_id = run.info.run_id

        mlflow.set_tags({
            "model_type": "lightgbm",
            "trained_on": datetime.now(tz=timezone.utc).strftime("%Y-%m-%d"),
        })
        mlflow.log_params(PARAMS)
        mlflow.log_params({
            "training_window_start": start_date.isoformat(),
            "training_window_end": end_date.isoformat(),
            "training_window_days": (end_date - start_date).days,
        })

        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        metrics = _compute_metrics(y_val, val_pred)
        mlflow.log_metrics(metrics)

        plot_path = _save_feature_importance_plot(model)
        mlflow.log_artifact(plot_path, artifact_path="plots")

        mlflow.lightgbm.log_model(
            model,
            artifact_path="model",
            input_example=X_val.head(5),
            pip_requirements=[
                "lightgbm==4.3.0",
                "pandas==2.2.2",
                "numpy==1.26.4",
            ],
        )

    version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=REGISTERED_MODEL_NAME,
    )
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="challenger",
        version=version.version,
    )

    return run_id, metrics["mae"]


if __name__ == "__main__":
    run_id, val_mae = train()
    output_path = os.environ.get("TRAIN_OUTPUT_PATH", "/tmp/train_output.json")
    with open(output_path, "w") as f:
        json.dump({"run_id": run_id, "val_mae": val_mae}, f)
    print(f"run_id={run_id} val_mae={val_mae:.4f}")
