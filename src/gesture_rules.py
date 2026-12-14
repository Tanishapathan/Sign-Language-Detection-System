import math
from typing import Dict, List, Optional, Sequence, Tuple

Landmark = Tuple[float, float, float]


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _hand_scale(landmarks: Sequence[Landmark]) -> float:
    scale = _dist(landmarks[0], landmarks[9])
    return scale if scale > 1e-6 else 1.0


def get_finger_states(landmarks: Sequence[Landmark]) -> Dict[str, bool]:
    scale = _hand_scale(landmarks)
    wrist = landmarks[0]

    def is_extended(tip_idx: int, pip_idx: int, margin: float = 0.08) -> bool:
        return _dist(landmarks[tip_idx], wrist) > _dist(landmarks[pip_idx], wrist) + margin * scale

    thumb_extended = _dist(landmarks[4], landmarks[17]) > _dist(landmarks[3], landmarks[17]) + 0.12 * scale

    return {
        "thumb": thumb_extended,
        "index": is_extended(8, 6),
        "middle": is_extended(12, 10),
        "ring": is_extended(16, 14),
        "pinky": is_extended(20, 18),
    }


def classify_gesture(landmarks: Sequence[Landmark]) -> Tuple[Optional[str], float]:
    if len(landmarks) != 21:
        return None, 0.0

    scale = _hand_scale(landmarks)
    fingers = get_finger_states(landmarks)
    thumb = fingers["thumb"]
    index = fingers["index"]
    middle = fingers["middle"]
    ring = fingers["ring"]
    pinky = fingers["pinky"]

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    wrist = landmarks[0]

    pinch_dist = _dist(thumb_tip, index_tip) / scale
    middle_pinch_dist = _dist(thumb_tip, middle_tip) / scale
    ring_pinch_dist = _dist(thumb_tip, ring_tip) / scale
    pinky_pinch_dist = _dist(thumb_tip, pinky_tip) / scale
    index_middle_spread = _dist(index_tip, middle_tip) / scale

    if pinch_dist < 0.35 and middle and ring and pinky:
        return "OK", 0.90
    if pinch_dist < 0.35 and not middle and not ring and not pinky:
        return "SMALL", 0.87

    if pinky_pinch_dist < 0.38 and index and middle and ring:
        return "SIX", 0.86
    if ring_pinch_dist < 0.38 and index and middle and pinky:
        return "SEVEN", 0.86
    if middle_pinch_dist < 0.38 and index and ring and pinky:
        return "EIGHT", 0.86

    if thumb and index and not middle and not ring and pinky:
        return "I LOVE YOU", 0.92
    if thumb and not index and not middle and not ring and pinky:
        return "CALL ME", 0.90
    if not thumb and index and not middle and not ring and pinky:
        return "ROCK ON", 0.88
    if not thumb and not index and not middle and not ring and pinky:
        return "PROMISE", 0.88

    if thumb and index and middle and ring and pinky:
        pinky_ring_spread = _dist(landmarks[20], landmarks[16]) / scale
        if index_middle_spread < 0.32 and pinky_ring_spread < 0.30:
            return "STOP", 0.85
        return "HELLO", 0.90

    if not thumb and index and middle and ring and pinky:
        return "FOUR", 0.86
    if thumb and index and middle and ring and not pinky:
        return "ALMOST", 0.84
    if not thumb and index and middle and ring and not pinky:
        return "THREE", 0.86
    if thumb and index and middle and not ring and not pinky:
        return "THREE", 0.85

    if not thumb and index and middle and not ring and not pinky:
        return ("PEACE", 0.90) if index_middle_spread >= 0.30 else ("TWO", 0.82)

    if not thumb and index and not middle and not ring and not pinky:
        dx = index_tip[0] - landmarks[5][0]
        dy = index_tip[1] - landmarks[5][1]
        if abs(dx) > abs(dy) * 1.15 and abs(dx) > 0.25 * scale:
            return ("RIGHT" if dx > 0 else "LEFT"), 0.87
        if dy > 0.25 * scale:
            return "DOWN", 0.87
        return "ONE", 0.88

    if thumb and not index and not middle and not ring and not pinky:
        dy = thumb_tip[1] - landmarks[2][1]
        dx = abs(thumb_tip[0] - landmarks[2][0])
        if dy < -0.25 * scale and abs(dy) > dx * 0.7:
            return "YES", 0.92
        if dy > 0.25 * scale and abs(dy) > dx * 0.7:
            return "NO", 0.92
        return "GOOD", 0.75

    if not thumb and not index and not middle and not ring and not pinky:
        if all(_dist(landmarks[t], wrist) < 1.35 * scale for t in (8, 12, 16, 20)):
            return "WAIT", 0.84

    if thumb and index and not middle and not ring and not pinky:
        return "L", 0.84

    return None, 0.0


def supported_gestures() -> List[str]:
    return [
        "HELLO", "STOP", "YES", "NO", "GOOD", "I LOVE YOU", "PEACE", "OK",
        "SMALL", "CALL ME", "ROCK ON", "PROMISE", "WAIT", "ONE", "TWO",
        "THREE", "FOUR", "ALMOST", "SIX", "SEVEN", "EIGHT", "LEFT", "RIGHT",
        "DOWN", "L",
    ]


def _palm_center(landmarks: Sequence[Landmark]) -> Landmark:
    pts = (landmarks[0], landmarks[5], landmarks[9], landmarks[13], landmarks[17])
    n = len(pts)
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def _is_open_hand(landmarks: Sequence[Landmark]) -> bool:
    f = get_finger_states(landmarks)
    return f["index"] and f["middle"] and f["ring"] and f["pinky"]


def _is_fist(landmarks: Sequence[Landmark]) -> bool:
    f = get_finger_states(landmarks)
    if any(f.values()):
        return False
    scale = _hand_scale(landmarks)
    wrist = landmarks[0]
    return all(_dist(landmarks[t], wrist) < 1.35 * scale for t in (8, 12, 16, 20))


def classify_two_hand_gesture(hands: Sequence[Sequence[Landmark]]) -> Tuple[Optional[str], float]:
    if len(hands) < 2:
        return None, 0.0

    h1, h2 = hands[0], hands[1]
    if len(h1) != 21 or len(h2) != 21:
        return None, 0.0

    g1, _ = classify_gesture(h1)
    g2, _ = classify_gesture(h2)

    scale = max(1e-6, 0.5 * (_hand_scale(h1) + _hand_scale(h2)))
    palm_dist = _dist(_palm_center(h1), _palm_center(h2)) / scale
    tip_dist = _dist(h1[12], h2[12]) / scale

    open1, open2 = _is_open_hand(h1), _is_open_hand(h2)
    fist1, fist2 = _is_fist(h1), _is_fist(h2)

    symmetric_map = {
        "YES": ("GOOD JOB", 0.94),
        "NO": ("NOT GOOD", 0.94),
        "PEACE": ("VICTORY", 0.92),
        "I LOVE YOU": ("LOVE YOU ALL", 0.94),
        "OK": ("PERFECT", 0.92),
        "CALL ME": ("CALL US", 0.90),
        "ROCK ON": ("PARTY", 0.90),
        "PROMISE": ("BEST FRIENDS", 0.90),
        "L": ("PICTURE", 0.89),
    }
    if g1 == g2 and g1 in symmetric_map:
        return symmetric_map[g1]

    if g1 == "SMALL" and g2 == "SMALL":
        return ("MORE" if palm_dist < 1.35 else "TINY"), 0.89
    if g1 == "ONE" and g2 == "ONE":
        return ("FOCUS" if palm_dist < 1.50 else "BOTH"), 0.88

    if (g1 == "ONE" and fist2) or (g2 == "ONE" and fist1):
        if palm_dist < 1.75:
            return "TIME", 0.90
    if (g1 == "ONE" and open2) or (g2 == "ONE" and open1):
        if palm_dist < 1.75:
            return "WAIT PLEASE", 0.89

    if open1 and open2 and palm_dist < 1.10 and tip_dist < 0.95:
        return "NAMASTE", 0.92
    if ((fist1 and open2) or (fist2 and open1)) and palm_dist < 1.65:
        return "HELP", 0.91
    if fist1 and fist2 and palm_dist < 1.35:
        return "TOGETHER", 0.90

    if open1 and open2 and palm_dist > 2.8:
        return "BIG", 0.88
    if open1 and open2 and palm_dist > 1.6:
        return "WELCOME", 0.85
    if fist1 and fist2 and palm_dist > 2.2:
        return "STRONG", 0.87

    return None, 0.0


def supported_two_hand_gestures() -> List[str]:
    return [
        "NAMASTE", "WELCOME", "HELP", "TIME", "WAIT PLEASE", "GOOD JOB",
        "NOT GOOD", "TOGETHER", "STRONG", "BIG", "VICTORY", "PERFECT",
        "LOVE YOU ALL", "CALL US", "PARTY", "BEST FRIENDS", "PICTURE",
        "MORE", "TINY", "FOCUS", "BOTH",
    ]
