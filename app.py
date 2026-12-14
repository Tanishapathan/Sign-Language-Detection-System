import argparse
import logging
import time
from typing import List, Optional

import cv2
import numpy as np

from src.config import (
    CAMERA_INDEX,
    COLOR_ACCENT,
    COLOR_ACCENT_ALT,
    COLOR_MUTED,
    COLOR_PANEL,
    COLOR_TEXT,
    COLOR_WARN,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    ML_MODEL_PATH,
)
from src.gesture_rules import (
    classify_gesture,
    classify_two_hand_gesture,
    supported_gestures,
    supported_two_hand_gestures,
)
from src.hand_tracker import HandTracker
from src.ml_classifier import MLGestureClassifier
from src.stabilizer import PredictionStabilizer
from src.tts_engine import TTSEngine

logger = logging.getLogger(__name__)


class SentenceBuilder:
    def __init__(self) -> None:
        self.tokens: List[str] = []

    def add_token(self, token: str) -> None:
        token = token.strip()
        if not token:
            return
        if token == "SPACE":
            self.add_space()
        elif token in ("DEL", "DELETE", "BACKSPACE"):
            self.backspace()
        else:
            self.tokens.append(token)

    def add_space(self) -> None:
        if self.tokens and self.tokens[-1] != " ":
            self.tokens.append(" ")

    def backspace(self) -> None:
        if self.tokens:
            self.tokens.pop()

    def clear(self) -> None:
        self.tokens.clear()

    def text(self) -> str:
        parts: List[str] = []
        for tok in self.tokens:
            if tok == " ":
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
            elif len(tok) == 1:
                parts.append(tok)
            else:
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
                parts.append(tok + " ")
        return "".join(parts).strip()


def _draw_rounded_rect(img: np.ndarray, pt1, pt2, color, thickness: int = -1, radius: int = 8) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    radius = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    fps: float,
    hand_count: int,
    raw_label: Optional[str],
    confidence: float,
    stable_label: Optional[str],
    hold_progress: float,
    sentence: str,
    tts_status: str,
    auto_speak: bool,
    status_banner: Optional[str],
    ml_ready: bool,
) -> None:
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 56), COLOR_PANEL, -1)
    cv2.rectangle(overlay, (0, h - 148), (w, h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    cv2.putText(
        frame, "SIGN LANGUAGE TRANSLATOR", (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2, cv2.LINE_AA,
    )

    mode_color = COLOR_ACCENT if mode == "rule" else (COLOR_ACCENT_ALT if ml_ready else COLOR_WARN)
    mode_text = "MODE: BUILT-IN" if mode == "rule" else ("MODE: ML MODEL" if ml_ready else "MODE: ML (NO MODEL)")
    _draw_rounded_rect(frame, (370, 12), (595, 44), mode_color, -1, radius=6)
    cv2.putText(frame, mode_text, (382, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 18, 22), 2, cv2.LINE_AA)

    auto_tag = "AUTO" if auto_speak else "MANUAL"
    cv2.putText(
        frame, f"HANDS: {hand_count}/2", (w - 460, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_ACCENT if hand_count == 2 else COLOR_MUTED, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"TTS: {tts_status} ({auto_tag})", (w - 335, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_MUTED, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"FPS: {fps:4.1f}", (w - 110, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ACCENT, 2, cv2.LINE_AA,
    )

    if status_banner:
        cv2.rectangle(frame, (20, 66), (min(w - 20, 640), 98), (34, 42, 52), -1)
        cv2.putText(frame, status_banner, (32, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_ACCENT_ALT, 1, cv2.LINE_AA)

    pred_display = stable_label or raw_label or "---"
    pred_color = COLOR_ACCENT if stable_label else (COLOR_TEXT if raw_label else COLOR_MUTED)
    cv2.putText(frame, "GESTURE:", (20, h - 112), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_MUTED, 1, cv2.LINE_AA)
    cv2.putText(frame, pred_display, (112, h - 108), cv2.FONT_HERSHEY_SIMPLEX, 0.85, pred_color, 2, cv2.LINE_AA)

    bar_x, bar_y, bar_w, bar_h = 340, h - 122, 180, 14
    cv2.putText(frame, f"CONF {int(confidence * 100):3d}%", (bar_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_MUTED, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (55, 65, 78), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * max(0.0, min(1.0, confidence))), bar_y + bar_h), COLOR_ACCENT, -1)

    hold_x, hold_w = 560, 180
    cv2.putText(frame, f"HOLD {int(hold_progress * 100):3d}%", (hold_x, bar_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_MUTED, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (hold_x, bar_y), (hold_x + hold_w, bar_y + bar_h), (55, 65, 78), -1)
    hold_color = COLOR_ACCENT_ALT if hold_progress < 1.0 else COLOR_ACCENT
    cv2.rectangle(frame, (hold_x, bar_y), (hold_x + int(hold_w * max(0.0, min(1.0, hold_progress))), bar_y + bar_h), hold_color, -1)

    box_top, box_bot = h - 90, h - 42
    cv2.rectangle(frame, (20, box_top), (w - 20, box_bot), (14, 18, 22), -1)
    cv2.rectangle(frame, (20, box_top), (w - 20, box_bot), (60, 72, 85), 1)
    max_chars = max(20, (w - 70) // 13)
    shown_text = sentence[-max_chars:] if len(sentence) > max_chars else sentence
    cv2.putText(
        frame,
        shown_text if shown_text else "Hold a gesture to add text here...",
        (34, box_top + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        COLOR_TEXT if sentence else COLOR_MUTED,
        2,
        cv2.LINE_AA,
    )

    shortcuts = "[M] Mode   [ENTER] Add   [SPACE] Space   [BKSP] Undo   [C] Clear   [S] Speak   [T] Auto-TTS   [Q/ESC] Quit"
    cv2.putText(frame, shortcuts, (20, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COLOR_MUTED, 1, cv2.LINE_AA)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Real-time sign language recognition app")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--mode", choices=["rule", "ml"], default="rule")
    parser.add_argument("--model", default=str(ML_MODEL_PATH))
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--no-auto-speak", action="store_true")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    tracker = HandTracker()
    ml_classifier = MLGestureClassifier(args.model)
    stabilizer = PredictionStabilizer()
    sentence = SentenceBuilder()
    tts: Optional[TTSEngine] = None if args.no_tts else TTSEngine()
    auto_speak = not args.no_auto_speak

    mode = args.mode
    if mode == "ml" and not ml_classifier.is_ready:
        logger.warning("No model at %s; falling back to rule mode", args.model)
        mode = "rule"

    logger.info(
        "Mode=%s | backend=%s | 1-hand=%d | 2-hand=%d",
        mode, tracker.backend, len(supported_gestures()), len(supported_two_hand_gestures()),
    )

    banner_text: Optional[str] = None
    banner_until = 0.0

    def set_banner(msg: str, duration: float = 2.5) -> None:
        nonlocal banner_text, banner_until
        banner_text = msg
        banner_until = time.monotonic() + duration

    prev_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt)

            frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame)

            raw_label: Optional[str] = None
            confidence = 0.0

            if hands:
                if mode == "rule":
                    if len(hands) >= 2:
                        two_label, two_conf = classify_two_hand_gesture(
                            [hands[0].landmarks, hands[1].landmarks]
                        )
                        if two_label is not None:
                            raw_label, confidence = two_label, two_conf
                    if raw_label is None:
                        raw_label, confidence = classify_gesture(hands[0].landmarks)
                elif ml_classifier.is_ready:
                    raw_label, confidence = ml_classifier.predict(hands[0].landmarks, hands[0].handedness)

                for hand in hands:
                    tracker.draw(frame, hand, label=raw_label)

            stable_label, hold_progress, committed = stabilizer.update(raw_label, confidence, now=now)

            if committed:
                sentence.add_token(committed)
                set_banner(f"Added: {committed}", duration=1.5)
                if auto_speak and tts is not None:
                    tts.speak(committed)

            tts_status = "OFF"
            if tts is not None and tts.available:
                tts_status = "ON" if tts.enabled else "MUTED"
            elif tts is not None:
                tts_status = "UNAVAIL"

            _draw_hud(
                frame=frame,
                mode=mode,
                fps=fps,
                hand_count=len(hands),
                raw_label=raw_label,
                confidence=confidence,
                stable_label=stable_label,
                hold_progress=hold_progress,
                sentence=sentence.text(),
                tts_status=tts_status,
                auto_speak=auto_speak,
                status_banner=banner_text if now < banner_until else None,
                ml_ready=ml_classifier.is_ready,
            )

            cv2.imshow("Sign Language Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("m"), ord("M")):
                if mode == "rule":
                    if ml_classifier.load():
                        mode = "ml"
                        stabilizer.reset()
                        set_banner(f"ML mode ({len(ml_classifier.classes)} classes)")
                    else:
                        set_banner("No ML model found")
                else:
                    mode = "rule"
                    stabilizer.reset()
                    set_banner("Built-in rule mode")
            elif key in (13, 10):
                target = stable_label or raw_label
                if target:
                    sentence.add_token(target)
                    set_banner(f"Added: {target}", duration=1.5)
                    if auto_speak and tts is not None:
                        tts.speak(target)
            elif key == ord(" "):
                sentence.add_space()
            elif key in (8, 127):
                sentence.backspace()
            elif key in (ord("c"), ord("C")):
                sentence.clear()
                set_banner("Cleared", duration=1.5)
            elif key in (ord("s"), ord("S")):
                current_text = sentence.text()
                if current_text and tts is not None and tts.available:
                    tts.speak(current_text)
                    set_banner(f"Speaking: {current_text[:40]}")
                elif not current_text:
                    set_banner("Nothing to speak", duration=1.5)
                else:
                    set_banner("TTS unavailable", duration=2.0)
            elif key in (ord("t"), ord("T")):
                auto_speak = not auto_speak
                set_banner(f"Auto-speak {'ON' if auto_speak else 'OFF'}", duration=1.8)
    finally:
        if tts is not None:
            tts.stop()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
