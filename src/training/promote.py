import argparse
import logging
import os

import mlflow
from mlflow.tracking import MlflowClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "energy-price-predictor"
PROMOTION_THRESHOLD = 0.97  # challenger MAE must be < champion MAE * 0.97 (≥3% better)


def _get_run_mae(client: MlflowClient, run_id: str) -> float:
    return client.get_run(run_id).data.metrics["mae"]


def promote(run_id: str, val_mae: float) -> bool:
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = MlflowClient()

    challenger = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "challenger")

    try:
        champion = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    except mlflow.exceptions.RestException:
        champion = None

    if champion is None:
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", challenger.version)
        log.info(
            "No existing champion — promoted version %s (MAE %.4f €/MWh) directly.",
            challenger.version,
            val_mae,
        )
        return True

    champion_mae = _get_run_mae(client, champion.run_id)
    improvement_pct = (champion_mae - val_mae) / champion_mae * 100

    if val_mae < champion_mae * PROMOTION_THRESHOLD:
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", challenger.version)
        log.info(
            "Model promoted: new MAE %.4f vs old MAE %.4f, improvement %.2f%%",
            val_mae,
            champion_mae,
            improvement_pct,
        )
        return True

    log.info(
        "Model NOT promoted: new MAE %.4f did not improve on %.4f by ≥3%%",
        val_mae,
        champion_mae,
    )
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--val-mae", required=True, type=float)
    args = parser.parse_args()

    promote(args.run_id, args.val_mae)
