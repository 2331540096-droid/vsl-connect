"""Train and evaluate a reproducible temporal-statistics logistic baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def summarize_sequences(sequences: np.ndarray) -> np.ndarray:
    """Turn each temporal sequence into mean/std/min/max statistics."""
    return np.concatenate(
        (
            sequences.mean(axis=1),
            sequences.std(axis=1),
            sequences.min(axis=1),
            sequences.max(axis=1),
        ),
        axis=1,
    )


def evaluate(model: Pipeline, features: np.ndarray, labels: np.ndarray) -> dict:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "top3_accuracy": float(
            np.mean(
                [
                    target in row.argsort()[-3:]
                    for target, row in zip(labels, probabilities, strict=True)
                ]
            )
        ),
        "classification_report": classification_report(
            labels, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }


def run(features_path: Path, output_dir: Path) -> None:
    artifact = np.load(features_path)
    x = summarize_sequences(artifact["X"])
    text_labels = artifact["labels"]
    splits = artifact["splits"]
    encoder = LabelEncoder()
    y = encoder.fit_transform(text_labels)

    model = Pipeline(
        (
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=0.25,
                    random_state=42,
                ),
            ),
        )
    )
    model.fit(x[splits == "train"], y[splits == "train"])

    metrics = {
        "model": "temporal_statistics_logistic_regression",
        "features": str(features_path),
        "warning": "Preliminary sparse-data baseline; not a production accuracy claim.",
        "splits": {
            split: evaluate(model, x[splits == split], y[splits == split])
            for split in ("train", "val", "test")
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "label_encoder": encoder}, output_dir / "baseline.joblib")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "labels.json").write_text(
        json.dumps(encoder.classes_.tolist(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        split: {
            key: round(value, 4)
            for key, value in values.items()
            if key in {"accuracy", "macro_f1", "top3_accuracy"}
        }
        for split, values in metrics["splits"].items()
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.features, args.output_dir)
