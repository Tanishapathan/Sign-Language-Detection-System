import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from app import SentenceBuilder
from src.gesture_rules import (
    classify_gesture,
    classify_two_hand_gesture,
    supported_gestures,
    supported_two_hand_gestures,
)
from src.ml_classifier import MLGestureClassifier, extract_feature_vector
from src.stabilizer import PredictionStabilizer
from train_model import train_and_save


def _make_hand(
    thumb_up: bool = False,
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    spread: float = 0.08,
    thumb_down: bool = False,
):
    pts = [(0.5, 0.8, 0.0)] * 21
    pts[0] = (0.50, 0.80, 0.0)
    pts[1] = (0.43, 0.72, 0.0)
    pts[2] = (0.39, 0.64, 0.0)
    pts[5] = (0.43, 0.56, 0.0)
    pts[9] = (0.50, 0.54, 0.0)
    pts[13] = (0.57, 0.56, 0.0)
    pts[17] = (0.63, 0.60, 0.0)

    if thumb_down:
        pts[2] = (0.40, 0.56, 0.0)
        pts[3] = (0.34, 0.64, 0.0)
        pts[4] = (0.30, 0.74, 0.0)
    elif thumb_up:
        pts[2] = (0.39, 0.62, 0.0)
        pts[3] = (0.32, 0.53, 0.0)
        pts[4] = (0.28, 0.42, 0.0)
    else:
        pts[3] = (0.49, 0.63, 0.0)
        pts[4] = (0.54, 0.62, 0.0)

    def set_finger(mcp, pip, dip, tip, x_base, x_offset, extended):
        y_mcp = pts[mcp][1]
        if extended:
            pts[pip] = (x_base + x_offset * 0.4, y_mcp - 0.10, 0.0)
            pts[dip] = (x_base + x_offset * 0.7, y_mcp - 0.19, 0.0)
            pts[tip] = (x_base + x_offset, y_mcp - 0.28, 0.0)
        else:
            pts[pip] = (x_base, y_mcp - 0.04, 0.0)
            pts[dip] = (x_base, y_mcp + 0.03, 0.0)
            pts[tip] = (x_base, y_mcp + 0.07, 0.0)

    set_finger(5, 6, 7, 8, 0.43, -spread, index_up)
    set_finger(9, 10, 11, 12, 0.50, 0.0, middle_up)
    set_finger(13, 14, 15, 16, 0.57, spread, ring_up)
    set_finger(17, 18, 19, 20, 0.63, spread * 1.4, pinky_up)
    return pts


class TestGestureRules(unittest.TestCase):
    def test_supported_gestures_unique(self):
        labels = supported_gestures()
        self.assertGreaterEqual(len(labels), 10)
        self.assertEqual(len(labels), len(set(labels)))

    def test_hello(self):
        label, conf = classify_gesture(_make_hand(True, True, True, True, True, spread=0.08))
        self.assertEqual(label, "HELLO")
        self.assertGreater(conf, 0.8)

    def test_stop(self):
        self.assertEqual(classify_gesture(_make_hand(True, True, True, True, True, spread=0.0))[0], "STOP")

    def test_yes_and_no(self):
        self.assertEqual(classify_gesture(_make_hand(thumb_up=True))[0], "YES")
        self.assertEqual(classify_gesture(_make_hand(thumb_down=True))[0], "NO")

    def test_i_love_you(self):
        self.assertEqual(classify_gesture(_make_hand(thumb_up=True, index_up=True, pinky_up=True))[0], "I LOVE YOU")

    def test_peace(self):
        self.assertEqual(classify_gesture(_make_hand(index_up=True, middle_up=True, spread=0.10))[0], "PEACE")

    def test_wait(self):
        self.assertEqual(classify_gesture(_make_hand())[0], "WAIT")

    def test_promise(self):
        self.assertEqual(classify_gesture(_make_hand(pinky_up=True))[0], "PROMISE")

    def test_small(self):
        hand = _make_hand(index_up=False)
        hand[4] = (0.44, 0.54, 0.0)
        hand[8] = (0.45, 0.53, 0.0)
        self.assertEqual(classify_gesture(hand)[0], "SMALL")

    def test_directional_pointing(self):
        hand_r = _make_hand(index_up=True)
        hand_r[6], hand_r[7], hand_r[8] = (0.50, 0.56, 0.0), (0.58, 0.56, 0.0), (0.68, 0.56, 0.0)
        self.assertEqual(classify_gesture(hand_r)[0], "RIGHT")

        hand_l = _make_hand(index_up=True)
        hand_l[6], hand_l[7], hand_l[8] = (0.36, 0.56, 0.0), (0.28, 0.56, 0.0), (0.18, 0.56, 0.0)
        self.assertEqual(classify_gesture(hand_l)[0], "LEFT")


class TestTwoHandGestureRules(unittest.TestCase):
    @staticmethod
    def _shift(hand, dx: float, dy: float = 0.0):
        return [(x + dx, y + dy, z) for (x, y, z) in hand]

    def test_supported_two_hand_gestures_unique(self):
        labels = supported_two_hand_gestures()
        self.assertGreaterEqual(len(labels), 8)
        self.assertEqual(len(labels), len(set(labels)))

    def test_good_job(self):
        h1 = _make_hand(thumb_up=True)
        h2 = self._shift(_make_hand(thumb_up=True), 0.30)
        label, conf = classify_two_hand_gesture([h1, h2])
        self.assertEqual(label, "GOOD JOB")
        self.assertGreater(conf, 0.85)

    def test_namaste(self):
        h1 = _make_hand(True, True, True, True, True, spread=0.04)
        h2 = self._shift(_make_hand(True, True, True, True, True, spread=0.04), 0.12)
        self.assertEqual(classify_two_hand_gesture([h1, h2])[0], "NAMASTE")

    def test_help(self):
        fist = _make_hand()
        open_hand = self._shift(_make_hand(True, True, True, True, True), 0.22)
        self.assertEqual(classify_two_hand_gesture([fist, open_hand])[0], "HELP")

    def test_together(self):
        h1 = _make_hand()
        h2 = self._shift(_make_hand(), 0.20)
        self.assertEqual(classify_two_hand_gesture([h1, h2])[0], "TOGETHER")

    def test_victory(self):
        h1 = _make_hand(index_up=True, middle_up=True, spread=0.10)
        h2 = self._shift(_make_hand(index_up=True, middle_up=True, spread=0.10), 0.35)
        self.assertEqual(classify_two_hand_gesture([h1, h2])[0], "VICTORY")

    def test_big(self):
        h1 = self._shift(_make_hand(True, True, True, True, True), -0.45)
        h2 = self._shift(_make_hand(True, True, True, True, True), 0.45)
        self.assertEqual(classify_two_hand_gesture([h1, h2])[0], "BIG")

    def test_party_and_best_friends(self):
        r1 = _make_hand(index_up=True, pinky_up=True)
        r2 = self._shift(_make_hand(index_up=True, pinky_up=True), 0.35)
        self.assertEqual(classify_two_hand_gesture([r1, r2])[0], "PARTY")

        p1 = _make_hand(pinky_up=True)
        p2 = self._shift(_make_hand(pinky_up=True), 0.30)
        self.assertEqual(classify_two_hand_gesture([p1, p2])[0], "BEST FRIENDS")

    def test_time(self):
        one = _make_hand(index_up=True)
        fist = self._shift(_make_hand(), 0.25)
        self.assertEqual(classify_two_hand_gesture([one, fist])[0], "TIME")


class TestFeatureExtraction(unittest.TestCase):
    def test_invariance(self):
        hand = _make_hand(index_up=True, middle_up=True)
        feat = extract_feature_vector(hand, handedness="Right")
        self.assertEqual(feat.shape, (63,))
        self.assertTrue(np.allclose(feat[:3], 0.0, atol=1e-6))

        shifted = [(x * 2.0 + 0.3, y * 2.0 - 0.1, z * 2.0) for (x, y, z) in hand]
        self.assertTrue(np.allclose(feat, extract_feature_vector(shifted, "Right"), atol=1e-5))

    def test_left_hand_mirroring(self):
        hand = _make_hand(thumb_up=True, index_up=True)
        mirrored = [(-x, y, z) for (x, y, z) in hand]
        self.assertTrue(
            np.allclose(
                extract_feature_vector(hand, "Right"),
                extract_feature_vector(mirrored, "Left"),
                atol=1e-5,
            )
        )


class TestStabilizerAndSentence(unittest.TestCase):
    def test_hold_to_commit(self):
        stab = PredictionStabilizer(
            window_size=5,
            min_stable_ratio=0.6,
            min_confidence=0.5,
            hold_seconds=1.0,
            cooldown_seconds=0.5,
        )
        t = 10.0
        for _ in range(3):
            stable, _, committed = stab.update("HELLO", 0.9, now=t)
            self.assertIsNone(committed)
            t += 0.1
        self.assertEqual(stable, "HELLO")

        _, progress, committed = stab.update("HELLO", 0.9, now=11.3)
        self.assertEqual(committed, "HELLO")
        self.assertAlmostEqual(progress, 1.0)
        self.assertIsNone(stab.update("HELLO", 0.9, now=12.0)[2])

    def test_sentence_builder(self):
        sb = SentenceBuilder()
        sb.add_token("H")
        sb.add_token("I")
        sb.add_token("HELLO")
        sb.add_token("YES")
        self.assertEqual(sb.text(), "HI HELLO YES")
        sb.backspace()
        self.assertEqual(sb.text(), "HI HELLO")


class TestMLPipeline(unittest.TestCase):
    def test_train_save_load_predict(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "landmarks.csv"
            model_path = tmp_path / "model.joblib"

            header = ["label", "handedness"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
            base_a = extract_feature_vector(_make_hand(index_up=True), "Right")
            base_b = extract_feature_vector(_make_hand(index_up=True, middle_up=True), "Right")

            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                for _ in range(15):
                    writer.writerow(["A", "Right"] + [f"{v:.6f}" for v in (base_a + rng.normal(0, 0.01, 63))])
                    writer.writerow(["B", "Right"] + [f"{v:.6f}" for v in (base_b + rng.normal(0, 0.01, 63))])

            payload = train_and_save(csv_path, model_path, model_type="rf", test_size=0.25)
            self.assertGreaterEqual(payload["holdout_accuracy"], 0.95)

            clf = MLGestureClassifier(model_path)
            self.assertTrue(clf.is_ready)
            pred_a, conf_a = clf.predict(_make_hand(index_up=True), "Right")
            pred_b, conf_b = clf.predict(_make_hand(index_up=True, middle_up=True), "Right")
            self.assertEqual((pred_a, pred_b), ("A", "B"))
            self.assertGreater(min(conf_a, conf_b), 0.6)


if __name__ == "__main__":
    unittest.main()
