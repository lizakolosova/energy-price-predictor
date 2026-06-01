import os
import sys

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# features.py lives in src/training/ and is copied flat alongside main.py in Docker.
# Add it to the path so `from features import ...` resolves during local test runs.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "training"))


@pytest.fixture
def client():
    mock_model = MagicMock()
    mock_model.predict.return_value = [42.0]

    mock_meta = MagicMock()
    mock_meta.version = "7"
    mock_meta.current_stage = "Production"
    mock_meta.run_id = "abc123def456abc123def456abc12345"
    mock_meta.creation_timestamp = 1_700_000_000_000
    mock_meta.last_updated_timestamp = 1_700_000_001_000
    mock_meta.description = "Test production model"
    mock_meta.tags = {}

    mock_mlflow_client = MagicMock()
    mock_mlflow_client.get_model_version_by_alias.return_value = mock_meta

    with (
        patch("mlflow.tracking.MlflowClient", return_value=mock_mlflow_client),
        patch("mlflow.lightgbm.load_model", return_value=mock_model),
    ):
        import src.api.main as api_module

        # Reset the feature cache so tests don't inherit state from each other.
        api_module._feature_cache.clear()

        with TestClient(api_module.app) as tc:
            # Fail fast if the lifespan didn't load the mocked model.
            assert api_module._model is not None, (
                "Lifespan did not set _model — MLflow patches may not have taken effect"
            )
            yield tc
