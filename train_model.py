import argparse
from collections import Counter
import csv
import logging
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATASET_PATH, ML_MODEL_PATH

logger = logging.getLogger(__name__)


def load_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    features: List[List[float]] = []
    labels: List[str] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 65:
            raise ValueError(f"Invalid CSV header in {csv_path}")
        for row in reader:
            if len(row) < 65:
                continue
            labels.append(row[0].strip())
            features.append([float(v) for v in row[2:65]])

    if not features:
        raise ValueError(f"No samples found in {csv_path}")

    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def build_estimator(model_type: str, random_state: int = 42):
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    if model_type == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        max_iter=500,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def train_and_save(
    data_path: Path = DATASET_PATH,
    output_path: Path = ML_MODEL_PATH,
    model_type: str = "rf",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    X, y = load_dataset(data_path)
    counts = Counter(y)
    classes = sorted(counts.keys())
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes, found: {classes}")

    min_count = min(counts.values())
    stratify = y if min_count >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    model = build_estimator(model_type=model_type, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    logger.info("Samples=%d | classes=%d | holdout_acc=%.2f%%", len(y), len(classes), acc * 100)
    print(classification_report(y_test, y_pred, zero_division=0))

    cv_mean = None
    if min_count >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(build_estimator(model_type, random_state), X, y, cv=cv)
        cv_mean = float(cv_scores.mean())
        logger.info("5-fold CV=%.2f%% (+/- %.2f%%)", cv_mean * 100, cv_scores.std() * 100)

    final_model = build_estimator(model_type=model_type, random_state=random_state)
    final_model.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": final_model,
        "classes": classes,
        "model_type": model_type,
        "num_samples": int(len(y)),
        "holdout_accuracy": acc,
        "cv_accuracy": cv_mean,
    }
    joblib.dump(payload, output_path)
    logger.info("Saved model to %s", output_path)
    return payload


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Train gesture classifier")
    parser.add_argument("--data", type=Path, default=DATASET_PATH)
    parser.add_argument("--output", type=Path, default=ML_MODEL_PATH)
    parser.add_argument("--model", choices=["rf", "mlp"], default="rf")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    train_and_save(
        data_path=args.data,
        output_path=args.output,
        model_type=args.model,
        test_size=args.test_size,
    )


if __name__ == "__main__":
    main()
