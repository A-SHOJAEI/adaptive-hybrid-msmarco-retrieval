"""Cross-encoder teacher for re-ranking and distillation."""
from __future__ import annotations

import numpy as np


class CrossEncoderTeacher:
    """Cross-encoder re-ranker using a pretrained model from sentence-transformers."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name, device=device)

    def score_pairs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """Score (query, passage) pairs."""
        scores = self._model.predict(pairs, show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)
