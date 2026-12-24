"""Exact single-row and batched TreeSHAP on frozen scoring inputs."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import logging
from threading import BoundedSemaphore
from typing import Any, Callable, Optional

import numpy as np
import xgboost as xgb

logger = logging.getLogger(__name__)
Drivers = list[dict[str, Any]]


@dataclass(frozen=True)
class ShapTask:
    booster: xgb.Booster
    names: tuple[str, ...]
    matrix: np.ndarray

    def __call__(self) -> Drivers:
        return self.compute_batch()[0]

    def compute_batch(self) -> list[Drivers]:
        dmat = xgb.DMatrix(self.matrix, nthread=1)
        values = self.booster.predict(dmat, pred_contribs=True, validate_features=False)[:, :-1]
        if values.shape != (len(self.matrix), len(self.names)) or not np.isfinite(values).all():
            raise ValueError("Invalid TreeSHAP contributions")
        output = []
        for row in values:
            ranked = sorted(zip(self.names, row.tolist()), key=lambda pair: abs(pair[1]), reverse=True)
            output.append([{"feature": name, "shap_value": round(value, 4)} for name, value in ranked[:5]])
        return output


class ShapExecutor:
    """Bound running and queued work together. A full queue signals inline fallback."""

    def __init__(self, workers=2, capacity=128):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="detexa-shap")
        self.slots = BoundedSemaphore(capacity)

    def submit(self, task: ShapTask, deliver: Callable[[Optional[Drivers]], None]) -> Optional[Future]:
        if not self.slots.acquire(blocking=False):
            return None
        try:
            future = self.pool.submit(self.run, task, deliver)
        except RuntimeError:
            self.slots.release()
            return None
        future.add_done_callback(lambda _: self.slots.release())
        return future

    @staticmethod
    def run(task, deliver):
        try:
            drivers = task()
        except Exception:
            logger.exception("TreeSHAP generation failed")
            drivers = None
        try:
            deliver(drivers)
        except Exception:
            logger.exception("TreeSHAP delivery failed")
            return False
        return drivers is not None


shap_executor = ShapExecutor()
