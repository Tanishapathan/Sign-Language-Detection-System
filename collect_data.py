import argparse
import csv
import logging
from pathlib import Path
import time

import cv2

from src.config import (
    CAMERA_INDEX,
    COLOR_ACCENT,
    COLOR_ACCENT_ALT,
    COLOR_PANEL,
    COLOR_TEXT,
    COLOR_WARN,
    DATASET_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)
from src.hand_tracker import HandTracker
from src.ml_classifier import extract_feature_vector

logger = logging.getLogger(__name__)


def _ensure_csv_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return
    header = ["label", "handedness"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(header)


def _count_existing_samples(csv_path: Path, label: str) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        return sum(1 for row in reader if row and row[0] == label)


def _append_sample(csv_path: Path, label: str, handedness: str, features) -> None:
    row = [label, handedness] + [f"{float(v):.6f}" for v in features]
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(row)


def _draw_hud(
    frame,
    label: str,
    session_count: int,
    total_count: int,
    target: int,
    recording: bool,
    has_hand: bool,
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 68), COLOR_PANEL, -1)
    cv2.rectangle(overlay, (0, h - 46), (w, h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    status_color = COLOR_WARN if recording else COLOR_ACCENT
    cv2.circle(frame, (26, 34), 8, status_color, -1, cv2.LINE_AA)
    cv2.putText(frame, "REC" if recording else "PAUSED", (42, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)

    info = f"Label: {label}   Session: {session_count}/{target}   Total: {total_count}"
    cv2.putText(frame, info, (160, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_TEXT, 2, cv2.LINE_AA)

    if not has_hand:
        cv2.putText(frame, "No hand detected", (w // 2 - 110, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_ACCENT_ALT, 2, cv2.LINE_AA)

    controls = "[R] Record   [SPACE] Snapshot   [N] Next Label   [Q/ESC] Quit"
    cv2.putText(frame, controls, (20, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT, 1, cv2.LINE_AA)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Collect hand landmark samples")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--samples", type=int, default=150)
    parser.add_argument("--output", type=Path, default=DATASET_PATH)
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--interval", type=float, default=0.06)
    args = parser.parse_args()

    label = args.label.strip().upper()
    csv_path = args.output
    _ensure_csv_header(csv_path)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    tracker = HandTracker(max_num_hands=1)
    recording = False
    session_count = 0
    total_count = _count_existing_samples(csv_path, label)
    last_capture_time = 0.0

    logger.info("Label=%s | existing=%d | csv=%s", label, total_count, csv_path)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame)
            hand = hands[0] if hands else None
            capture_now = False
            now = time.monotonic()

            if hand is not None:
                tracker.draw(frame, hand, label=f"{label} ({session_count})")
                if recording and (now - last_capture_time) >= args.interval:
                    capture_now = True

            _draw_hud(frame, label, session_count, total_count, args.samples, recording, hand is not None)
            cv2.imshow("Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("r"), ord("R")):
                recording = not recording
            elif key == ord(" ") and hand is not None:
                capture_now = True
            elif key in (ord("n"), ord("N")):
                recording = False
                cv2.destroyAllWindows()
                new_label = input("Next label: ").strip().upper()
                if new_label:
                    label = new_label
                    session_count = 0
                    total_count = _count_existing_samples(csv_path, label)

            if capture_now and hand is not None:
                _append_sample(csv_path, label, hand.handedness, extract_feature_vector(hand.landmarks, hand.handedness))
                session_count += 1
                total_count += 1
                last_capture_time = now
                if session_count >= args.samples and recording:
                    recording = False
                    logger.info("Reached %d samples for %s", args.samples, label)
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
