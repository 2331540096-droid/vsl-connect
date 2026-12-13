"""Pretrain on 963 VieSign classes from train signers, then fine-tune on SI447."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.extract_si447_landmarks import FRAMES, feature_version
from ml.prepare_si447_aux import AUX_CLASSES, AUX_CLIPS
from ml.train_lstm import seed_everything
from ml.train_si447_lstm import CLASSES, EXPECTED, SEED, SPLITS, add_local_hands, score
from ml.train_si447_signbert_transfer import LandmarkTransformer, fit, train_epoch
from ml.train_viesign import metrics


def read_features(path: Path, frames: int = FRAMES) -> dict:
    with np.load(path, allow_pickle=False) as file:
        if str(file["feature_version"]) != feature_version(frames) or file["X"].shape[1] != frames:
            raise ValueError(f"Unexpected preprocessing version in {path}")
        return {key: file[key] for key in file.files}


def loader(features, labels, *, shuffle=False, batch_size=64) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.from_numpy(features), torch.from_numpy(labels)),
        shuffle=shuffle,
        batch_size=batch_size,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None,
    )


def save_checkpoint(path: Path, contents: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def compare_frame_ensemble(
    args: argparse.Namespace,
    reference: dict,
    pretrained: LandmarkTransformer,
    metadata: dict,
    x: np.ndarray,
    y: np.ndarray,
    partitions: dict[str, np.ndarray],
    counts: np.ndarray,
) -> dict:
    seed_everything(SEED)
    scratch = LandmarkTransformer(**metadata["config"])
    scratch.position.copy_(pretrained.position)
    train, val, test = (partitions[name] for name in SPLITS)
    val_loader = loader(x[val], y[val], batch_size=128)
    state, history, epoch = fit(
        scratch,
        loader(x[train], y[train], shuffle=True),
        val_loader,
        y[val],
        counts,
        args.epochs,
        args.patience,
        "scratch_32_frames",
    )
    scratch.load_state_dict(state, strict=True)
    save_checkpoint(
        args.output / "random_encoder.pt",
        {
            **metadata,
            "model": state,
            "best_epoch": epoch,
        },
    )

    def probabilities(model: LandmarkTransformer, batches: DataLoader) -> np.ndarray:
        return torch.from_numpy(score(model, batches)).softmax(1).numpy()

    val_scratch = probabilities(scratch, val_loader)
    val_pretrained = probabilities(pretrained, val_loader)
    # Search the full 0–100% range and lock the winner before inference on test.
    trials = []
    for step in range(101):
        weight = step / 100
        mixed = (1 - weight) * val_scratch + weight * val_pretrained
        trials.append({"pretrained_weight": weight, **metrics(mixed, y[val])})
    selected = max(
        trials,
        key=lambda row: (
            row["top1"],
            row["macro_f1"],
            -round(abs(row["pretrained_weight"] - 0.4), 2),
            -row["pretrained_weight"],
        ),
    )
    weight = selected["pretrained_weight"]
    test_loader = loader(x[test], y[test], batch_size=128)
    test_scratch = probabilities(scratch, test_loader)
    test_pretrained = probabilities(pretrained, test_loader)
    mixed = (1 - weight) * test_scratch + weight * test_pretrained
    prior = reference["test"]["ensemble"]
    if prior["samples"] != len(y[test]) or prior["classes_present"] != CLASSES:
        raise ValueError("16-frame reference does not cover the official SI447 test set")
    tests = {
        "scratch_32": metrics(test_scratch, y[test]),
        "pretrained_32": metrics(test_pretrained, y[test]),
        "ensemble_32": metrics(mixed, y[test]),
        "ensemble_16_reference": prior,
    }
    return {
        "weights": {"scratch": round(1 - weight, 2), "pretrained": weight},
        "selection": "validation Top-1, then macro-F1, then nearest to 60/40",
        "validation": {"selected": selected, "grid": trials},
        "scratch_best_epoch": epoch,
        "scratch_training_history": history,
        "test": tests,
        "delta_pp_vs_16": {
            k: 100 * (tests["ensemble_32"][k] - prior[k])
            for k in ("top1", "top5", "top10", "macro_f1")
        },
        "test_confusion_matrix": confusion_matrix(
            y[test], mixed.argmax(axis=1), labels=np.arange(CLASSES)
        ).tolist(),
    }


def pretrain(x: np.ndarray, labels: np.ndarray, config: dict, epochs: int) -> tuple:
    seed_everything(SEED)
    model = LandmarkTransformer(**config)
    # Same fixed sinusoidal position encoding as in the scratch reference.
    t = torch.arange(config["frames"], dtype=torch.float32).unsqueeze(1)
    inv_frequency = torch.exp(torch.arange(0, 144, 2) * (-math.log(10000.0) / 144))
    model.position[0, :, 0::2] = (t * inv_frequency).sin()
    model.position[0, :, 1::2] = (t * inv_frequency).cos()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(np.bincount(labels) ** -0.35, dtype=torch.float32),
        label_smoothing=0.05,
    )
    batches = loader(x, labels, shuffle=True)
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, batches, optimizer, loss_fn)
        scheduler.step()
        entry = {"epoch": epoch, "loss": loss}
        history.append(entry)
        print(json.dumps({"phase": "pretrain", **entry}), flush=True)
    return model, history


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    main = read_features(args.features, args.frames)
    aux = read_features(args.aux_features, args.frames)
    version = feature_version(args.frames)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    digest = str(main["manifest_sha256"])
    if digest != baseline["manifest_sha256"] or digest != audit["official_manifest_sha256"]:
        raise ValueError("Reference and official manifests do not match")
    if str(aux["manifest_sha256"]) != audit["aux_manifest_sha256"]:
        raise ValueError("Auxiliary features and audited manifest do not match")
    ensemble_reference = (
        json.loads(args.ensemble_reference.read_text(encoding="utf-8"))
        if args.ensemble_reference
        else None
    )
    if ensemble_reference and (
        ensemble_reference["manifest_sha256"] != digest
        or ensemble_reference["weights"] != {"scratch": 0.6, "pretrained": 0.4}
    ):
        raise ValueError("Expected the original SI447 16-frame 60/40 ensemble report")
    partitions = {name: main["splits"] == name for name in SPLITS}
    if tuple(int(p.sum()) for p in partitions.values()) != EXPECTED:
        raise ValueError("Unexpected official split sizes")
    train = partitions["train"]
    groups = [set(main["signers"][p]) for p in partitions.values()]
    if list(map(len, groups)) != [25, 13, 12] or len(set.union(*groups)) != 50:
        raise ValueError("Expected a signer-independent split")
    aux_ids = set(aux["video_ids"])
    if (
        len(aux["video_ids"]) != AUX_CLIPS
        or len(aux_ids) != AUX_CLIPS
        or aux_ids & set(main["video_ids"])
        or not np.all(aux["splits"] == "train")
        or not set(aux["signers"]).issubset(groups[0])
    ):
        raise ValueError("Invalid or overlapping auxiliary IDs, signers, or split")

    train_labels = main["labels"][train]
    vocab = LabelEncoder().fit(train_labels)
    if len(vocab.classes_) != CLASSES or any(
        set(main["labels"][p]) != set(vocab.classes_) for p in partitions.values()
    ):
        raise ValueError("SI447 class coverage changed")
    if len(set(aux["labels"])) != AUX_CLASSES or set(aux["labels"]) & set(train_labels):
        raise ValueError("Expected 516 additional classes distinct from SI447")
    pretrain_names = np.concatenate((train_labels, aux["labels"]))
    pre_vocab = LabelEncoder().fit(pretrain_names)
    pre_labels = pre_vocab.transform(pretrain_names).astype(np.int64, copy=False)
    y = vocab.transform(main["labels"]).astype(np.int64, copy=False)
    x = add_local_hands(main["X"])
    extra = add_local_hands(aux["X"])
    mean, std = x[train].mean(axis=(0, 1)), x[train].std(axis=(0, 1))
    std[std < 1e-5] = 1
    x = np.clip((x - mean) / std, -8, 8)
    extra = np.clip((extra - mean) / std, -8, 8)
    if not np.isfinite(x).all() or not np.isfinite(extra).all():
        raise ValueError("Non-finite features")

    config = {"input_dim": x.shape[2], "frames": x.shape[1], "classes": CLASSES}
    pre_config = {**config, "classes": len(pre_vocab.classes_)}
    args.output.mkdir(parents=True, exist_ok=True)
    pretrained, pre_history = pretrain(
        np.concatenate((x[train], extra)), pre_labels, pre_config, args.pretrain_epochs
    )
    save_checkpoint(
        args.output / "pretrain_963.pt",
        {
            "model": pretrained.state_dict(),
            "config": pre_config,
            "labels": pre_vocab.classes_.tolist(),
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
            "official_manifest_sha256": digest,
            "aux_manifest_sha256": audit["aux_manifest_sha256"],
        },
    )

    seed_everything(SEED)
    model = LandmarkTransformer(**config)
    model.encoder.load_state_dict(pretrained.encoder.state_dict(), strict=True)
    model.adapter.load_state_dict(pretrained.adapter.state_dict(), strict=True)
    model.position.copy_(pretrained.position)
    val_mask = partitions["val"]
    train_counts = np.bincount(y[train], minlength=CLASSES)
    validation = loader(x[val_mask], y[val_mask], batch_size=128)
    state, history, best_epoch = fit(
        model,
        loader(x[train], y[train], shuffle=True),
        validation,
        y[val_mask],
        train_counts,
        args.epochs,
        args.patience,
        "auxiliary_pretrain_finetune",
    )
    model.load_state_dict(state, strict=True)
    metadata = {
        "config": config,
        "labels": vocab.classes_.tolist(),
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "feature_version": version,
        "manifest_sha256": digest,
    }
    save_checkpoint(
        args.output / "model.pt", {**metadata, "model": state, "best_epoch": best_epoch}
    )
    comparison = (
        compare_frame_ensemble(
            args, ensemble_reference, model, metadata, x, y, partitions, train_counts
        )
        if ensemble_reference
        else None
    )
    test = partitions["test"]
    targets = y[test]
    scores = score(model, loader(x[test], targets, batch_size=128))
    test_metrics = metrics(scores, targets)
    reference = baseline["experiments"]["random_encoder"]["splits"]["test"]
    if reference["samples"] != len(targets) or reference["classes_present"] != CLASSES:
        raise ValueError("Reference does not cover the complete SI447 test set")
    frequency_bins = {
        "head": train_counts >= 6,
        "medium": (train_counts >= 3) & (train_counts <= 5),
        "tail": train_counts <= 2,
    }
    report = {
        "benchmark": "VieSign-SI447",
        "model": "Transformer pretrained on expanded VieSign train",
        "manifest_sha256": digest,
        "auxiliary_audit": audit,
        "seed": SEED,
        "preprocess_version": version,
        "pretrain_clips": len(pre_labels),
        "pretrain_classes": len(pre_vocab.classes_),
        "pretrain_history": pre_history,
        "best_epoch": best_epoch,
        "selection_metric": "validation_macro_f1",
        "finetune_history": history,
        "splits": {"val": metrics(score(model, validation), y[val_mask]), "test": test_metrics},
        "reference_test": reference,
        "test_delta_percentage_points": {
            key: (test_metrics[key] - reference[key]) * 100
            for key in ("top1", "top5", "top10", "macro_f1")
        },
        "test_by_training_frequency": {},
        "test_confusion_matrix": confusion_matrix(
            targets, scores.argmax(axis=1), labels=np.arange(CLASSES)
        ).tolist(),
    }
    for name, classes in frequency_bins.items():
        keep = classes[targets]
        report["test_by_training_frequency"][name] = metrics(scores[keep], targets[keep])
    if comparison:
        report["frame_ensemble_comparison"] = comparison
        print(
            json.dumps({k: comparison[k] for k in ("weights", "test", "delta_pp_vs_16")}),
            flush=True,
        )
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "test": test_metrics,
                "delta_pp": report["test_delta_percentage_points"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "aux-features", "audit", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--pretrain-epochs", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--frames", type=int, choices=(16, 32), default=FRAMES)
    parser.add_argument("--ensemble-reference", type=Path)
    opts = parser.parse_args()
    if min(opts.pretrain_epochs, opts.epochs, opts.patience, opts.threads) < 1:
        parser.error("epochs, patience and threads must be positive")
    if opts.frames == 32 and opts.ensemble_reference is None:
        parser.error("Supply the 16-frame ensemble report for the frame comparison")
    run(opts)
