from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import List, Optional, Tuple
import urllib.request

import cv2
import numpy as np

from .config import (
    COLOR_BBOX,
    COLOR_CONNECTION,
    COLOR_LANDMARK,
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_URL,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)

logger = logging.getLogger(__name__)
Landmark = Tuple[float, float, float]

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class DetectedHand:
    landmarks: List[Landmark]
    handedness: str
    score: float
    bbox: Tuple[int, int, int, int]


def _ensure_landmarker_model(model_path: Path = HAND_LANDMARKER_MODEL_PATH) -> Path:
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe model to %s", model_path)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    return model_path


class HandTracker:
    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        model_path: Path = HAND_LANDMARKER_MODEL_PATH,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._backend = "unknown"
        self._landmarker = None
        self._solutions_hands = None
        self._last_timestamp_ms = 0

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._solutions_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            self._backend = "tasks"
            resolved_model = _ensure_landmarker_model(Path(model_path))
            base_options = mp_tasks.BaseOptions(model_asset_path=str(resolved_model))
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    @property
    def backend(self) -> str:
        return self._backend

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: Optional[int] = None) -> List[DetectedHand]:
        h, w = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        hands: List[DetectedHand] = []

        if self._backend == "solutions" and self._solutions_hands is not None:
            result = self._solutions_hands.process(rgb_frame)
            if not result.multi_hand_landmarks:
                return hands
            handedness_list = result.multi_handedness or []
            for idx, hand_lms in enumerate(result.multi_hand_landmarks):
                pts = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                label, score = "Right", 1.0
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    cls = handedness_list[idx].classification[0]
                    label, score = cls.label, float(cls.score)
                hands.append(DetectedHand(pts, label, score, _compute_bbox(pts, w, h)))
            return hands

        if self._backend == "tasks" and self._landmarker is not None:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms

            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            if not result.hand_landmarks:
                return hands

            for idx, hand_lms in enumerate(result.hand_landmarks):
                pts = [(lm.x, lm.y, lm.z) for lm in hand_lms]
                label, score = "Right", 1.0
                if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                    cls = result.handedness[idx][0]
                    label, score = cls.category_name, float(cls.score)
                hands.append(DetectedHand(pts, label, score, _compute_bbox(pts, w, h)))

        return hands

    def draw(self, frame: np.ndarray, hand: DetectedHand, label: Optional[str] = None) -> None:
        h, w = frame.shape[:2]
        px_points = [(int(lm[0] * w), int(lm[1] * h)) for lm in hand.landmarks]

        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, px_points[start], px_points[end], COLOR_CONNECTION, 2, cv2.LINE_AA)

        for idx, (px, py) in enumerate(px_points):
            radius = 5 if idx in (4, 8, 12, 16, 20) else 3
            cv2.circle(frame, (px, py), radius, COLOR_LANDMARK, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), radius, COLOR_CONNECTION, 1, cv2.LINE_AA)

        x1, y1, x2, y2 = hand.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BBOX, 1, cv2.LINE_AA)

        header = f"{hand.handedness} | {label}" if label else hand.handedness
        cv2.putText(
            frame,
            header,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COLOR_BBOX,
            2,
            cv2.LINE_AA,
        )

    def close(self) -> None:
        if self._solutions_hands is not None:
            self._solutions_hands.close()
        if self._landmarker is not None:
            self._landmarker.close()


def _compute_bbox(
    landmarks: List[Landmark], width: int, height: int, pad: int = 20
) -> Tuple[int, int, int, int]:
    xs = [lm[0] * width for lm in landmarks]
    ys = [lm[1] * height for lm in landmarks]
    return (
        max(0, int(min(xs)) - pad),
        max(0, int(min(ys)) - pad),
        min(width - 1, int(max(xs)) + pad),
        min(height - 1, int(max(ys)) + pad),
    )
