from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import joblib
import numpy as np

from .config import ML_MODEL_PATH

Landmark = Tuple[float, float, float]


def extract_feature_vector(
    landmarks: Sequence[Landmark],
    handedness: str = "Right",
) -> np.ndarray:
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")

    centered = pts - pts[0]
    if handedness.lower().startswith("left"):
        centered[:, 0] *= -1.0

    max_dist = float(np.max(np.linalg.norm(centered, axis=1)))
    if max_dist > 1e-6:
        centered /= max_dist

    return centered.flatten()


class MLGestureClassifier:
    def __init__(self, model_path: Path = ML_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model = None
        self.classes: List[str] = []
        self.model_type: str = "unknown"
        self.load()

    @property
    def is_ready(self) -> bool:
        return self.model is not None and len(self.classes) > 0

    def load(self) -> bool:
        if not self.model_path.exists():
            self.model = None
            self.classes = []
            return False

        payload = joblib.load(self.model_path)
        if isinstance(payload, dict) and "model" in payload:
            self.model = payload["model"]
            self.classes = list(payload.get("classes", getattr(self.model, "classes_", [])))
            self.model_type = str(payload.get("model_type", type(self.model).__name__))
        else:
            self.model = payload
            self.classes = list(getattr(payload, "classes_", []))
            self.model_type = type(payload).__name__
        return self.is_ready

    def predict(
        self,
        landmarks: Sequence[Landmark],
        handedness: str = "Right",
    ) -> Tuple[Optional[str], float]:
        if not self.is_ready:
            return None, 0.0

        features = extract_feature_vector(landmarks, handedness).reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            best_idx = int(np.argmax(probs))
            return str(self.model.classes_[best_idx]), float(probs[best_idx])

        return str(self.model.predict(features)[0]), 1.0

    def predict_top_k(
        self,
        landmarks: Sequence[Landmark],
        handedness: str = "Right",
        k: int = 3,
    ) -> List[Tuple[str, float]]:
        if not self.is_ready:
            return []

        features = extract_feature_vector(landmarks, handedness).reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            indices = np.argsort(probs)[::-1][:k]
            return [(str(self.model.classes_[i]), float(probs[i])) for i in indices]

        return [(str(self.model.predict(features)[0]), 1.0)]
