"""
stream_worker/operators/fraud_scoring_operator.py
─────────────────────────────────────────────────────────────────────────────
Real-time Machine Learning Scoring Operator for Kafka + Redis stream worker pipelines.
Executes inference on enriched streaming events using FraudInferenceService,
guaranteeing zero training-serving skew and genuine TreeSHAP feature explainability.
"""

import logging
from pathlib import Path
from typing import Callable, Any, Dict, List, Optional, Tuple

from app.features.shared_features import build_streaming_payload_from_event
from app.ml.inference.shap_jobs import ShapTask
from app.ml.inference.service import FraudInferenceService, get_inference_service
from stream_worker.config import worker_config
from stream_worker.models.state_schemas import StreamEnrichedEvent

logger = logging.getLogger("detexa.stream_worker.scoring")


class FraudScoringOperator:
    """
    ML Scoring Operator executing XGBoost pipeline predictions in real-time.
    Reuses FraudInferenceService singleton to share cached Booster and preprocessor.
    """

    def __init__(
        self,
        model_pipeline_path: Optional[str] = None,
        inference_service: Optional[FraudInferenceService] = None,
    ):
        self.model_path = model_pipeline_path or str(
            Path(worker_config.model_path) / worker_config.banking_model_filename
        )
        if inference_service is not None:
            self.inference_service = inference_service
        elif model_pipeline_path:
            p = Path(model_pipeline_path)
            model_dir = str(p.parent) if p.is_file() else str(p)
            self.inference_service = FraudInferenceService(model_dir=model_dir)
        else:
            self.inference_service = get_inference_service()

    @property
    def _pipeline(self):
        """Backward-compatible accessor for underlying ML pipeline."""
        return getattr(self.inference_service, "_pipeline", None)

    def score(
        self,
        event: StreamEnrichedEvent,
        graph_features: Optional[Any] = None,
        *,
        defer_shap: Optional[Callable[[ShapTask], None]] = None,
    ) -> Tuple[float, Optional[List[Dict[str, Any]]]]:
        """
        Runs real-time inference on the enriched stream event.
        Extracts all Indian banking attributes and real-time streaming window metrics,
        guaranteeing parity with offline model training features without data leakage.

        Returns: (fraud_score: float [0.0, 1.0], shap_drivers: List[Dict] | None)
        """
        wm = event.window_metrics if hasattr(event, "window_metrics") and event.window_metrics is not None else None
        payload: Dict[str, Any] = build_streaming_payload_from_event(event)

        # Optional nulls from Kafka must use the same defaults as omitted API fields.
        # Let errors reach the consumer's dead-letter handler instead of inventing a score.
        result = self.inference_service.predict(
            {k: v for k, v in payload.items() if v is not None},
            redis_features=wm.to_dict() if wm else None,
            graph_features=graph_features,
            **({"defer_shap": defer_shap} if defer_shap is not None else {}),
        )
        return float(result.fraud_probability), result.shap_drivers
