#!/usr/bin/env python3
"""Roll back the 'champion' alias to the most recently created prior version."""
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

MODEL_NAME = "energy-price-predictor"


def _get_mae(client: MlflowClient, version) -> str:
    try:
        mae = client.get_run(version.run_id).data.metrics.get("mae")
        return f"{mae:.4f}" if mae is not None else "n/a"
    except Exception:
        return "n/a"


def main() -> None:
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    client = MlflowClient()

    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except mlflow.exceptions.RestException:
        print("ERROR: no 'champion' alias set for model", MODEL_NAME, file=sys.stderr)
        sys.exit(1)

    # All versions sorted newest-first by creation timestamp
    all_versions = sorted(
        client.search_model_versions(f"name='{MODEL_NAME}'"),
        key=lambda v: v.creation_timestamp,
        reverse=True,
    )

    champion_idx = next(
        (i for i, v in enumerate(all_versions) if v.version == champion.version),
        None,
    )
    if champion_idx is None:
        print("ERROR: champion version not found in model registry", file=sys.stderr)
        sys.exit(1)

    if champion_idx + 1 >= len(all_versions):
        print(
            f"ERROR: no prior version exists before champion v{champion.version} "
            f"— rollback not possible",
            file=sys.stderr,
        )
        sys.exit(1)

    prior = all_versions[champion_idx + 1]

    client.set_registered_model_alias(MODEL_NAME, "champion", prior.version)

    print(
        f"Rollback complete:\n"
        f"  old champion: v{champion.version}  (val_mae={_get_mae(client, champion)})\n"
        f"  new champion: v{prior.version}  (val_mae={_get_mae(client, prior)})"
    )


if __name__ == "__main__":
    main()
