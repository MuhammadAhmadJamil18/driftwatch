"""Load champion model from MLflow Model Registry with hot-reload support."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import mlflow.sklearn
from sklearn.pipeline import Pipeline

from config.settings import settings


@dataclass
class ModelState:
    model: Pipeline | None = None
    version: str = "unknown"
    loaded_at: float = 0.0


class ModelLoader:
    def __init__(self, refresh_seconds: int = 60) -> None:
        self._state = ModelState()
        self._lock = threading.Lock()
        self._refresh_seconds = refresh_seconds
        self._last_check = 0.0

    def _uri(self) -> str:
        return f"models:/{settings.mlflow_registered_model_name}@{settings.champion_alias}"

    def load(self, force: bool = False) -> ModelState:
        now = time.time()
        with self._lock:
            fresh = (now - self._last_check) < self._refresh_seconds
            if not force and self._state.model and fresh:
                return self._state
            self._last_check = now
            try:
                model = mlflow.sklearn.load_model(self._uri())
                from mlflow.tracking import MlflowClient

                client = MlflowClient(settings.mlflow_tracking_uri)
                version = client.get_model_version_by_alias(
                    settings.mlflow_registered_model_name, settings.champion_alias
                )
                version_str = version.version if version else "unknown"
                self._state = ModelState(model=model, version=str(version_str), loaded_at=now)
            except Exception as exc:
                if self._state.model is None:
                    raise RuntimeError(f"Failed to load model from {self._uri()}: {exc}") from exc
            return self._state

    @property
    def state(self) -> ModelState:
        return self._state


loader = ModelLoader()
