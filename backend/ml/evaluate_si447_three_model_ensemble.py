"""Tune an ensemble of the two SI447 Transformers and BiLSTM on validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from ml.evaluate_si447_ensemble import ARTIFACTS, AUX, BASELINE, DATA, load_benchmark, probabilities
from ml.extract_si447_landmarks import VERSION
from ml.train_si447_lstm import CLASSES, add_local_hands
from ml.train_viesign import metrics

MEMBERS = ("scratch", "pretrained", "bilstm")
REFERENCE = ARTIFACTS / "si447_transformer_ensemble" / "metrics.json"
BILSTM = ARTIFACTS / "si447_lstm_v1"
OUTPUT = ARTIFACTS / "si447_three_model_ensemble" / "metrics.json"


def blend(scores: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(weights[key] * scores[key] for key in MEMBERS if weights[key])


def ranking(row: dict) -> tuple:
    weights = row["weights"]
    return row["top1"], row["macro_f1"], -weights["bilstm"], -weights["pretrained"]


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(2)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    recurrent = json.loads((args.bilstm / "metrics.json").read_text(encoding="utf-8"))
    checkpoint_paths = {
        "scratch": args.scratch / "random_encoder.pt",
        "pretrained": args.aux / "model.pt",
        "bilstm": args.bilstm / "model.pt",
    }
    checkpoints = {
        key: torch.load(path, map_location="cpu", weights_only=True)
        for key, path in checkpoint_paths.items()
    }
    vocab = checkpoints["scratch"]["labels"]
    if len(vocab) != CLASSES or any(cp["labels"] != vocab for cp in checkpoints.values()):
        raise ValueError("Expected the same 447 output labels in all checkpoints")
    if any(checkpoints[key]["feature_version"] != VERSION for key in MEMBERS[:2]):
        raise ValueError("Transformer feature versions do not match")
    preprocessing = json.loads((args.bilstm / "preprocessing.json").read_text(encoding="utf-8"))
    if preprocessing["feature_version"] != VERSION:
        raise ValueError("BiLSTM feature version does not match")
    split, names, raw, digest = load_benchmark(
        args.features,
        (
            reference["manifest_sha256"],
            recurrent["manifest_sha256"],
            checkpoints["pretrained"]["manifest_sha256"],
        ),
    )
    label_index = {label: i for i, label in enumerate(vocab)}
    reference_weights = {**reference["weights"], "bilstm": 0.0}

    def partition(name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        mask = split == name
        y = np.array([label_index[label] for label in names[mask]], dtype=np.int64)
        if len(set(y)) != CLASSES:
            raise ValueError(f"Missing classes in {name}")
        x = add_local_hands(raw[mask])
        return y, {
            key: probabilities(cp, x, recurrent=key == "bilstm") for key, cp in checkpoints.items()
        }

    val_y, val_scores = partition("val")
    trials = []
    for scratch_steps in range(21):
        for extra_steps in range(21 - scratch_steps):
            recurrent_steps = 20 - scratch_steps - extra_steps
            weights = dict(
                zip(
                    MEMBERS,
                    (scratch_steps / 20, extra_steps / 20, recurrent_steps / 20),
                    strict=True,
                )
            )
            predictions = blend(val_scores, weights).argmax(axis=1)
            trials.append(
                {
                    "weights": weights,
                    "top1": float(np.mean(predictions == val_y)),
                    "macro_f1": float(
                        f1_score(val_y, predictions, average="macro", zero_division=0)
                    ),
                }
            )
    selected = max(trials, key=ranking)
    selected_with_bilstm = max((row for row in trials if row["weights"]["bilstm"] > 0), key=ranking)
    lock = {"selected": selected, "selected_with_bilstm": selected_with_bilstm}

    test_y, test_scores = partition("test")
    old_scores = blend(test_scores, reference_weights)
    reference_test = metrics(old_scores, test_y)
    if not np.isclose(reference_test["top1"], reference["test"]["ensemble"]["top1"]):
        raise ValueError("The original two-Transformer Top-1 score did not reproduce")
    if not np.isclose(
        metrics(test_scores["bilstm"], test_y)["top1"], recurrent["splits"]["test"]["top1"]
    ):
        raise ValueError("The original BiLSTM Top-1 score did not reproduce")
    old_correct = old_scores.argmax(axis=1) == test_y
    comparisons = {}
    for key, row in lock.items():
        scores = blend(test_scores, row["weights"])
        predicted = scores.argmax(axis=1)
        correct = predicted == test_y
        result = metrics(scores, test_y)
        comparisons[key] = {
            "weights": row["weights"],
            "test": result,
            "delta_pp": {
                metric: 100 * (result[metric] - reference_test[metric])
                for metric in ("top1", "top5", "top10", "macro_f1")
            },
            "correct": int(correct.sum()),
            "gained": int((correct & ~old_correct).sum()),
            "lost": int((~correct & old_correct).sum()),
        }
    selected_predictions = blend(test_scores, selected["weights"]).argmax(axis=1)
    report = {
        "benchmark": "VieSign-SI447",
        "manifest_sha256": digest,
        "models": {key: str(path) for key, path in checkpoint_paths.items()},
        "selection": "validation top1, macro-F1, less BiLSTM, more scratch",
        "blend": "weighted arithmetic mean of class probabilities",
        "reference": {
            "weights": reference_weights,
            "validation": metrics(blend(val_scores, reference_weights), val_y),
            "test": reference_test,
            "correct": int(old_correct.sum()),
        },
        "validation": {**lock, "grid": trials},
        "comparisons": comparisons,
        "test_confusion_matrix": confusion_matrix(
            test_y, selected_predictions, labels=np.arange(CLASSES)
        ).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"reference": report["reference"], **comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DATA)
    parser.add_argument("--scratch", type=Path, default=BASELINE)
    parser.add_argument("--aux", type=Path, default=AUX)
    parser.add_argument("--bilstm", type=Path, default=BILSTM)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    print(json.dumps(run(parser.parse_args()), indent=2))
