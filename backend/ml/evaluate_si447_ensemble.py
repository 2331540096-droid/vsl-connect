"""Select a two-model probability blend on official SI447 validation, then score test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from ml.extract_si447_landmarks import VERSION
from ml.train_si447_lstm import CLASSES, EXPECTED, SPLITS, LandmarkBiLSTM, add_local_hands
from ml.train_si447_signbert_transfer import LandmarkTransformer
from ml.train_viesign import metrics

DATA = Path("data/processed/viesign_full/si447_landmarks.npz")
ARTIFACTS = Path("models/artifacts")
BASELINE = ARTIFACTS / "si447_signbert_hands17"
AUX = ARTIFACTS / "si447_aux_transformer_v1"
COARSE_REPORT = ARTIFACTS / "si447_transformer_ensemble" / "metrics.json"
REFINED_REPORT = ARTIFACTS / "si447_transformer_ensemble_refined" / "metrics.json"


@torch.inference_mode()
def probabilities(checkpoint: dict, features: np.ndarray, *, recurrent: bool = False) -> np.ndarray:
    model_type = LandmarkBiLSTM if recurrent else LandmarkTransformer
    model = model_type(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    x = torch.from_numpy(features)
    mean, std = checkpoint["mean"], checkpoint["std"]
    return torch.cat(
        [model(((batch - mean) / std).clamp(-8, 8)).softmax(1) for batch in x.split(128)]
    ).numpy()


def load_benchmark(features: Path, digests: tuple[str, ...]) -> tuple:
    with np.load(features, allow_pickle=False) as data:
        split = data["splits"]
        ids, names = data["video_ids"], data["labels"]
        digest = str(data["manifest_sha256"])
        if (
            str(data["feature_version"]) != VERSION
            or any(digest != expected for expected in digests)
            or tuple(int((split == name).sum()) for name in SPLITS) != EXPECTED
            or len(set(ids)) != sum(EXPECTED)
        ):
            raise ValueError("Landmarks and checkpoints do not match the official SI447 split")
        return split, names, data["X"], digest


def run(features: Path, baseline: Path, aux: Path, output: Path, *, refine: bool = False) -> dict:
    torch.set_num_threads(2)
    reference_report = json.loads((baseline / "metrics.json").read_text(encoding="utf-8"))
    aux_report = json.loads((aux / "metrics.json").read_text(encoding="utf-8"))
    scratch = torch.load(baseline / "random_encoder.pt", weights_only=True, map_location="cpu")
    pretrained = torch.load(aux / "model.pt", weights_only=True, map_location="cpu")
    if scratch["labels"] != pretrained["labels"] or len(scratch["labels"]) != CLASSES:
        raise ValueError("Checkpoints do not use the same 447-label order")
    checkpoints = {"scratch": scratch, "pretrained": pretrained}
    if any(item["feature_version"] != VERSION for item in checkpoints.values()):
        raise ValueError("Expected the same landmark preprocessing in both checkpoints")
    label_index = {label: index for index, label in enumerate(scratch["labels"])}

    split, names, raw, digest = load_benchmark(
        features,
        (
            reference_report["manifest_sha256"],
            aux_report["manifest_sha256"],
            pretrained["manifest_sha256"],
        ),
    )

    def partition(name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        mask = split == name
        targets = np.array([label_index[label] for label in names[mask]], dtype=np.int64)
        if len(set(targets)) != CLASSES:
            raise ValueError(f"Missing classes in {name}")
        x = add_local_hands(raw[mask])
        return targets, {key: probabilities(cp, x) for key, cp in checkpoints.items()}

    def blend(scores: dict[str, np.ndarray], pretrained_weight: float) -> np.ndarray:
        return (1 - pretrained_weight) * scores["scratch"] + pretrained_weight * scores[
            "pretrained"
        ]

    val_targets, val_scores = partition("val")
    weights = (
        [step / 1000 for step in range(300, 501)] if refine else [step / 20 for step in range(21)]
    )
    trials = [
        {"pretrained_weight": weight, **metrics(blend(val_scores, weight), val_targets)}
        for weight in weights
    ]
    selected = max(
        trials,
        key=lambda row: (
            row["top1"],
            row["macro_f1"],
            -abs(round(row["pretrained_weight"] - 0.4, 3)) if refine else 0,
            -row["pretrained_weight"],
        ),
    )

    test_targets, test_scores = partition("test")
    weight = selected["pretrained_weight"]
    test_blend = blend(test_scores, weight)
    predictions = test_blend.argmax(axis=1)
    correct = predictions == test_targets
    scratch_correct = test_scores["scratch"].argmax(axis=1) == test_targets
    test = {name: metrics(values, test_targets) for name, values in test_scores.items()}
    test["ensemble"] = metrics(test_blend, test_targets)
    reference = reference_report["experiments"]["random_encoder"]["splits"]["test"]
    if not np.isclose(test["scratch"]["top1"], reference["top1"]) or not np.isclose(
        test["pretrained"]["top1"], aux_report["splits"]["test"]["top1"]
    ):
        raise ValueError("Re-evaluation did not reproduce both published Top-1 scores")
    report = {
        "benchmark": "VieSign-SI447",
        "manifest_sha256": digest,
        "models": {
            "scratch": str(baseline / "random_encoder.pt"),
            "pretrained": str(aux / "model.pt"),
        },
        "blend": "weighted arithmetic mean of class probabilities",
        "selection": (
            "validation Top-1, then validation macro-F1, then nearest to 60/40, then prefer scratch"
            if refine
            else "validation Top-1, then validation macro-F1, then prefer scratch"
        ),
        "weights": {"scratch": round(1 - weight, 3), "pretrained": weight},
        "validation": {
            "scratch": {"pretrained_weight": 0, **metrics(val_scores["scratch"], val_targets)},
            "pretrained": {
                "pretrained_weight": 1,
                **metrics(val_scores["pretrained"], val_targets),
            },
            "ensemble": selected,
            "grid": trials,
        },
        "test": test,
        "test_delta_pp_vs_scratch": {
            key: 100 * (test["ensemble"][key] - test["scratch"][key])
            for key in ("top1", "top5", "top10", "macro_f1")
        },
        "test_correct_counts": {
            "scratch": int(scratch_correct.sum()),
            "pretrained": int((test_scores["pretrained"].argmax(1) == test_targets).sum()),
            "ensemble": int(correct.sum()),
            "gained": int((correct & ~scratch_correct).sum()),
            "lost": int((~correct & scratch_correct).sum()),
        },
        "test_confusion_matrix": confusion_matrix(
            test_targets, predictions, labels=np.arange(CLASSES)
        ).tolist(),
    }
    summary_keys = ["weights", "test", "test_delta_pp_vs_scratch", "test_correct_counts"]
    if refine:
        prior = json.loads(COARSE_REPORT.read_text(encoding="utf-8"))
        old_val = metrics(blend(val_scores, 0.4), val_targets)
        old_scores = blend(test_scores, 0.4)
        old_test = metrics(old_scores, test_targets)
        if (
            prior["manifest_sha256"] != digest
            or prior["weights"] != {"scratch": 0.6, "pretrained": 0.4}
            or not np.isclose(old_test["top1"], prior["test"]["ensemble"]["top1"])
        ):
            raise ValueError("Re-evaluation did not reproduce the original 60/40 ensemble")
        old_correct = old_scores.argmax(axis=1) == test_targets
        report["comparison_60_40"] = {
            "validation": old_val,
            "test": old_test,
            "correct": int(old_correct.sum()),
            "gained": int((correct & ~old_correct).sum()),
            "lost": int((~correct & old_correct).sum()),
            "delta_pp": {
                key: 100 * (test["ensemble"][key] - old_test[key])
                for key in ("top1", "top5", "top10", "macro_f1")
            },
        }
        summary_keys.append("comparison_60_40")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {key: report[key] for key in summary_keys}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DATA)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--aux", type=Path, default=AUX)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    output = args.output or (REFINED_REPORT if args.refine else COARSE_REPORT)
    if args.refine and output.resolve() == COARSE_REPORT.resolve():
        parser.error("Use a separate output path for the refined experiment")
    print(
        json.dumps(
            run(args.features, args.baseline, args.aux, output, refine=args.refine), indent=2
        )
    )
