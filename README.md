# Real-Time Sign Language Recognition System

Real-time computer vision system that detects hand gestures from a webcam stream, translates them into readable text, and converts recognized output into speech to support accessible communication.

## Architecture

- **Hand Tracking (`src/hand_tracker.py`)**: Extracts 21 3D landmarks per hand (up to 2 hands simultaneously) using MediaPipe's Tasks API (`HandLandmarker`) with automatic fallback to legacy `mp.solutions.hands`.
- **Rule-Based Classifier (`src/gesture_rules.py`)**: Distance- and scale-invariant geometric classifier supporting 25 single-hand gestures and 21 two-hand words out of the box.
- **ML Pipeline (`src/ml_classifier.py`, `collect_data.py`, `train_model.py`)**: Collects custom landmark datasets (wrist-centered, L2-normalized, left-hand mirrored 63-D vectors) and trains either a `RandomForest` or `MLP` classifier with hold-out and 5-fold stratified cross-validation.
- **Temporal Stabilization (`src/stabilizer.py`)**: Majority-voting window with hold-to-commit debouncing to suppress frame jitter and duplicate outputs.
- **Speech Synthesis (`src/tts_engine.py`)**: Asynchronous background worker using native Windows SAPI5 (with `pyttsx3` fallback on macOS/Linux) to speak recognized gestures without blocking video capture.

## Project Structure

```text
.
├── app.py                # Real-time webcam translator and HUD
├── collect_data.py       # Interactive landmark dataset collector
├── train_model.py        # Model training and evaluation CLI (RF / MLP)
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── config.py
│   ├── gesture_rules.py
│   ├── hand_tracker.py
│   ├── ml_classifier.py
│   ├── stabilizer.py
│   └── tts_engine.py
└── tests/
    └── test_core.py
```

## Setup

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

On first launch, `HandLandmarker` automatically downloads `hand_landmarker.task` into `models/`.

## Usage

### Run the Real-Time App

```bash
python app.py
```

Flags:
- `--mode {rule,ml}` — Initial recognition mode (default: `rule`)
- `--camera INT` — Webcam device index (default: `0`)
- `--model PATH` — Path to trained `.joblib` model
- `--no-tts` — Disable speech synthesis
- `--no-auto-speak` — Speak only when pressing `S`

### Keyboard Shortcuts

| Key | Action |
| --- | --- |
| `M` | Toggle between built-in rule mode and trained ML mode |
| `Enter` | Manually commit the current gesture |
| `Space` | Append a space |
| `Backspace` | Delete the last token |
| `C` | Clear the sentence |
| `S` | Speak the full sentence |
| `T` | Toggle auto-speak |
| `Q` / `Esc` | Quit |

### Train Custom Signs

```bash
# Collect landmark samples per label
python collect_data.py --label A --samples 150
python collect_data.py --label B --samples 150

# Train classifier (rf or mlp)
python train_model.py --model rf

# Run with the trained model
python app.py --mode ml
```

## Built-In Gesture Set

- **Single-hand (25):** `HELLO`, `STOP`, `YES`, `NO`, `GOOD`, `I LOVE YOU`, `PEACE`, `OK`, `SMALL`, `CALL ME`, `ROCK ON`, `PROMISE`, `WAIT`, `ONE`, `TWO`, `THREE`, `FOUR`, `ALMOST`, `SIX`, `SEVEN`, `EIGHT`, `LEFT`, `RIGHT`, `DOWN`, `L`
- **Two-hand (21):** `NAMASTE`, `WELCOME`, `HELP`, `TIME`, `WAIT PLEASE`, `GOOD JOB`, `NOT GOOD`, `TOGETHER`, `STRONG`, `BIG`, `VICTORY`, `PERFECT`, `LOVE YOU ALL`, `CALL US`, `PARTY`, `BEST FRIENDS`, `PICTURE`, `MORE`, `TINY`, `FOCUS`, `BOTH`

## Tests

```bash
python -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
