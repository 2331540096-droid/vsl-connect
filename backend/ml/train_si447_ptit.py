"""Measure the effect of adding vetted PTIT clips to SI447 Transformer training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from ml.inventory_dataset import read_csv
from ml.train_lstm import seed_everything
from ml.train_si447_aux_transfer import loader, read_features, save_checkpoint
from ml.train_si447_lstm import CLASSES, EXPECTED, SEED, SPLITS, add_local_hands, score
from ml.train_si447_signbert_transfer import LandmarkTransformer, fit
from ml.train_viesign import metrics

FRAMES = 32
LEARNING_RATE_SCALE = 0.25


def probabilities(model, dataset) -> np.ndarray:
    return torch.from_numpy(score(model, dataset)).softmax(1).numpy()


def blend(scratch: np.ndarray, tuned: np.ndarray, weight: float) -> np.ndarray:
    return (1 - weight) * scratch + weight * tuned


def pick_weight(scratch: np.ndarray, tuned: np.ndarray, y: np.ndarray, original: float) -> float:
    def ranking(weight: float) -> tuple:
        scores = metrics(blend(scratch, tuned, weight), y)
        return scores["top1"], scores["macro_f1"], -round(abs(weight - original), 2), -weight

    return max((i / 100 for i in range(101)), key=ranking)


def correct(scores: np.ndarray, target: np.ndarray) -> dict:
    return {"correct": int((scores.argmax(axis=1) == target).sum()), **metrics(scores, target)}


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    official = read_features(args.features, FRAMES)
    external = read_features(args.ptit / "train_landmarks_32.npz", FRAMES)
    prepared = json.loads((args.ptit / "candidates.json").read_text(encoding="utf-8"))
    audit = json.loads((args.ptit / "audit.json").read_text(encoding="utf-8"))
    external_path = args.ptit / "train.csv"
    external_rows = read_csv(external_path)
    if (
        hashlib.sha256(external_path.read_bytes()).hexdigest() != str(external["manifest_sha256"])
        or external["video_ids"].tolist() != [r["ID_video"] for r in external_rows]
        or external["labels"].tolist() != [r["Meaning"] for r in external_rows]
        or any(r["split"] != "train" for r in external_rows)
        or len({r["group_id"] for r in external_rows}) != len(external_rows)
        or set(official["video_ids"]) & set(external["video_ids"])
    ):
        raise ValueError("PTIT landmarks must match a deduplicated training-only manifest")
    train, val, test = (official["splits"] == split for split in SPLITS)
    if tuple(int(mask.sum()) for mask in (train, val, test)) != EXPECTED:
        raise ValueError("Expected the original SI447 splits")
    classes = LabelEncoder().fit(official["labels"][train])
    y = classes.transform(official["labels"]).astype(np.int64)
    external_y = classes.transform(external["labels"]).astype(np.int64)
    checkpoint = torch.load(args.reference / "model.pt", weights_only=True, map_location="cpu")
    scratch_checkpoint = torch.load(
        args.reference / "random_encoder.pt", weights_only=True, map_location="cpu"
    )
    reference = json.loads((args.reference / "metrics.json").read_text(encoding="utf-8"))
    config = checkpoint["config"]
    checksum = str(official["manifest_sha256"])
    for state in (checkpoint, scratch_checkpoint):
        if (
            state["manifest_sha256"] != checksum
            or state["labels"] != classes.classes_.tolist()
            or state["feature_version"] != str(official["feature_version"])
            or state["config"] != config
            or not torch.equal(state["mean"], checkpoint["mean"])
            or not torch.equal(state["std"], checkpoint["std"])
        ):
            raise ValueError("Reference checkpoints do not match the original preprocessing")
    if checksum != prepared["official_manifest_sha256"] or checksum != reference["manifest_sha256"]:
        raise ValueError("Reports and features do not share the same SI447 manifest")

    mean, std = checkpoint["mean"].numpy(), checkpoint["std"].numpy()
    x = np.clip((add_local_hands(official["X"]) - mean) / std, -8, 8)
    extra_x = np.clip((add_local_hands(external["X"]) - mean) / std, -8, 8)
    if not np.isfinite(x).all() or not np.isfinite(extra_x).all():
        raise ValueError("Expected finite SI447 and PTIT landmarks")
    validation = loader(x[val], y[val], batch_size=128)
    scratch = LandmarkTransformer(**config)
    scratch.load_state_dict(scratch_checkpoint["model"], strict=True)
    starting = LandmarkTransformer(**config)
    starting.load_state_dict(checkpoint["model"], strict=True)
    original_weight = reference["frame_ensemble_comparison"]["weights"]["pretrained"]
    starting_val = probabilities(starting, validation)
    scratch_val = probabilities(scratch, validation)
    args.output.mkdir(parents=True, exist_ok=True)
    variants = {}
    report = {
        "benchmark": "VieSign-SI447",
        "manifest_sha256": checksum,
        "ptit_manifest_sha256": str(external["manifest_sha256"]),
        "ptit_preparation": prepared,
        "ptit_clips": len(external_y),
        "ptit_classes": len(set(external_y)),
        "ptit_clips_per_label": audit["admitted_by_label"],
        "ptit_signer_metadata": audit["signer_metadata"],
        "seed": SEED,
        "finetune_learning_rate_scale": LEARNING_RATE_SCALE,
        "checkpoint_selection": "Original SI447 validation macro-F1",
        "ensemble_weight_selection": (
            "Original SI447 validation Top-1, macro-F1, then proximity to original weight"
        ),
        "variants": {},
    }
    for name, train_x, train_y in (
        ("continuation_si447", x[train], y[train]),
        (
            "continuation_si447_plus_ptit",
            np.concatenate((x[train], extra_x)),
            np.concatenate((y[train], external_y)),
        ),
    ):
        model = LandmarkTransformer(**config)
        model.load_state_dict(checkpoint["model"], strict=True)
        seed_everything(SEED)
        state, history, epoch = fit(
            model,
            loader(train_x, train_y, shuffle=True),
            validation,
            y[val],
            np.bincount(train_y, minlength=CLASSES),
            args.epochs,
            args.patience,
            name,
            lr_scale=LEARNING_RATE_SCALE,
        )
        model.load_state_dict(state, strict=True)
        individual = probabilities(model, validation)
        weight = pick_weight(scratch_val, individual, y[val], original_weight)
        variants[name] = (model, weight)
        report["variants"][name] = {
            "training_samples": len(train_y),
            "best_epoch": epoch,
            "history": history,
            "pretrained_weight": weight,
            "validation_single": correct(individual, y[val]),
            "validation_ensemble": correct(blend(scratch_val, individual, weight), y[val]),
        }
        save_checkpoint(
            args.output / f"{name}.pt", {**checkpoint, "model": state, "best_epoch": epoch}
        )

    # Evaluate the official test set after fixing both epochs and ensemble weights.
    test_data = loader(x[test], y[test], batch_size=128)
    test_y = y[test]
    enriched = np.isin(test_y, np.unique(external_y))
    initial = probabilities(starting, test_data)
    scratch_scores = probabilities(scratch, test_data)
    reference_scores = blend(scratch_scores, initial, original_weight)
    official_top1 = reference["frame_ensemble_comparison"]["test"]["ensemble_32"]["top1"]
    if not np.isclose(correct(reference_scores, test_y)["top1"], official_top1):
        raise ValueError("The reference ensemble does not reproduce its saved official result")
    report["reference"] = {
        "pretrained_weight": original_weight,
        "validation_ensemble": correct(blend(scratch_val, starting_val, original_weight), y[val]),
        "test_single": correct(initial, test_y),
        "test_ensemble": correct(reference_scores, test_y),
        "test_enriched_labels": correct(reference_scores[enriched], test_y[enriched]),
    }
    comparisons = {"reference": reference_scores}
    for name, (model, weight) in variants.items():
        single = probabilities(model, test_data)
        ensemble = blend(scratch_scores, single, weight)
        report["variants"][name].update(
            {
                "test_single": correct(single, test_y),
                "test_ensemble": correct(ensemble, test_y),
                "test_enriched_labels": correct(ensemble[enriched], test_y[enriched]),
                "test_other_labels": correct(ensemble[~enriched], test_y[~enriched]),
                "test_original_weight": correct(
                    blend(scratch_scores, single, original_weight), test_y
                ),
            }
        )
        comparisons[name] = ensemble
    correct_by_model = {name: scores.argmax(1) == test_y for name, scores in comparisons.items()}
    report["test_enriched_by_label"] = {
        label: {
            "samples": int((test_y == idx).sum()),
            "correct": {
                name: int(good[test_y == idx].sum()) for name, good in correct_by_model.items()
            },
        }
        for idx, label in enumerate(classes.classes_)
        if label in audit["admitted_by_label"]
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({name: correct(values, test_y) for name, values in comparisons.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--ptit", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error("epochs, patience and threads must be positive")
    run(args)
