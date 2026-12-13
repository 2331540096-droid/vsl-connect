"""Train on all PTIT training clips and predict both original test splits."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch import nn

from ml.inventory_dataset import read_csv, write_csv
from ml.prepare_ptit_full import SPLITS, VERSION, nfc
from ml.train_lstm import SEED, seed_everything
from ml.train_si447_aux_transfer import loader, save_checkpoint
from ml.train_si447_lstm import add_local_hands, score
from ml.train_si447_signbert_transfer import LandmarkTransformer, train_epoch
from ml.train_viesign import metrics


def load_split(data: Path, split: str) -> dict:
    with np.load(data / f"{split}.npz", allow_pickle=False) as file:
        batch = {name: file[name] for name in file.files}
    if str(batch["feature_version"]) != VERSION or len(set(batch["keys"])) != SPLITS[split]:
        raise ValueError(f"Expected the original PTIT {split} rows and feature version")
    if split != "train" and (batch["y"] != -1).any():
        raise ValueError(f"Expected an unlabeled {split} split")
    return batch


def development_split(train: dict, grouping: Path) -> tuple[np.ndarray, np.ndarray, int]:
    # Use the PTIT duplicate groups only; official ZIP names supply all labels and splits.
    approximate = {nfc(row["src_path"]): row["group_id"] for row in read_csv(grouping)}
    approximate_by_digest = defaultdict(set)
    for key, digest in zip(train["keys"], train["groups"], strict=True):
        if key in approximate:
            approximate_by_digest[digest].add(approximate[key])
    if any(len(values) > 1 for values in approximate_by_digest.values()):
        raise ValueError("PTIT duplicate manifest assigns identical videos to different groups")
    groups = defaultdict(list)
    for index, digest in enumerate(train["groups"]):
        group = next(iter(approximate_by_digest[digest]), f"exact:{digest}")
        groups[group].append(index)
    unique_by_class = defaultdict(list)
    mixed = 0
    for group, indices in groups.items():
        labels = set(train["y"][indices])
        if len(labels) == 1:
            unique_by_class[labels.pop()].append(group)
        else:
            mixed += 1
    rng = np.random.default_rng(SEED)
    validation_groups = set()
    for label in range(100):
        choices = sorted(unique_by_class[label])
        if len(choices) < 2:
            raise ValueError(f"Class {label} cannot be split by group")
        count = max(1, round(len(choices) * 0.2))
        validation_groups.update(rng.choice(choices, size=count, replace=False))
    fit_indices, val_indices = [], []
    for group, indices in groups.items():
        if group in validation_groups:
            val_indices.append(indices[0])
        else:
            fit_indices.extend(indices)
    return np.asarray(sorted(fit_indices)), np.asarray(sorted(val_indices)), mixed


def scaling(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=(0, 1))
    std = features.std(axis=(0, 1))
    std[std < 1e-5] = 1
    return mean, std


def standardize(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((features - mean) / std, -8, 8)


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    config: dict,
    epochs: int,
    schedule_epochs: int,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[LandmarkTransformer, list[dict], int]:
    seed_everything(SEED)
    model = LandmarkTransformer(**config)
    width = model.position.shape[2]
    positions = torch.arange(config["frames"], dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10_000) / width))
    model.position[0, :, 0::2] = (positions * frequencies).sin()
    model.position[0, :, 1::2] = (positions * frequencies).cos()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=schedule_epochs)
    counts = np.bincount(y, minlength=config["classes"])
    if np.any(counts == 0):
        raise ValueError("Training has to include all 100 PTIT classes")
    objective = nn.CrossEntropyLoss(
        weight=torch.as_tensor(counts**-0.35, dtype=torch.float32), label_smoothing=0.05
    )
    batches = loader(x, y, shuffle=True)
    val_batches = loader(*validation, batch_size=128) if validation else None
    best, best_epoch = -1.0, 0
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, batches, optimizer, objective)
        scheduler.step()
        entry = {"epoch": epoch, "loss": loss}
        if validation and val_batches:
            entry.update(metrics(score(model, val_batches), validation[1]))
            if entry["macro_f1"] > best:
                best, best_epoch = entry["macro_f1"], epoch
        history.append(entry)
        print(
            json.dumps({"phase": "development" if validation else "full_train", **entry}),
            flush=True,
        )
    return model, history, best_epoch or epochs


def predict_split(
    model: LandmarkTransformer,
    batch: dict,
    labels: list[str],
    output: Path,
    mean: np.ndarray,
    std: np.ndarray,
) -> None:
    features = standardize(add_local_hands(batch["X"]), mean, std)
    predictions = score(model, loader(features, batch["y"], batch_size=128)).argmax(axis=1)
    if len(predictions) != len(set(batch["names"])) or not np.all(predictions < len(labels)):
        raise ValueError("Prediction coverage or label vocabulary is invalid")
    output.mkdir(parents=True, exist_ok=True)
    rows = [
        {"video_name": name, "label": labels[prediction]}
        for name, prediction in zip(batch["names"], predictions, strict=True)
    ]
    csv_path = output / "submission.csv"
    # Use plain UTF-8 and retain the exact class names from the original ZIP.
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_name", "label"])
        writer.writeheader()
        writer.writerows(rows)
    staged = output / "submission.tmp"
    with ZipFile(staged, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(csv_path, arcname="submission.csv")
    staged.replace(output / "submission.zip")


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    train = load_split(args.data, "train")
    labels = json.loads((args.data / "labels.json").read_text(encoding="utf-8"))
    if len(set(train["y"])) != len(labels) or len(labels) != 100:
        raise ValueError("Expected all 100 training labels")
    x = add_local_hands(train["X"])
    y = train["y"].astype(np.int64, copy=False)
    config = {"input_dim": x.shape[2], "frames": x.shape[1], "classes": len(labels)}
    fit, val, mixed = development_split(train, args.group_manifest)
    mean, std = scaling(x[fit])
    _, development, best_epoch = train_model(
        standardize(x[fit], mean, std),
        y[fit],
        config,
        args.epochs,
        args.epochs,
        (standardize(x[val], mean, std), y[val]),
    )
    write_csv(
        args.output / "development_validation.csv",
        [{"video_path": train["keys"][idx], "label": labels[y[idx]]} for idx in val],
        ["video_path", "label"],
    )
    mean, std = scaling(x)
    model, final, _ = train_model(standardize(x, mean, std), y, config, best_epoch, args.epochs)
    save_checkpoint(
        args.output / "model.pt",
        {
            "model": model.state_dict(),
            "config": config,
            "labels": labels,
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
            "feature_version": VERSION,
            "train_samples": len(y),
            "epochs": best_epoch,
        },
    )
    (args.output / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    test_splits = {}
    train_groups = set(train["groups"])
    for split in ("public_test", "private_test"):
        batch = load_split(args.data, split)
        predict_split(model, batch, labels, args.output / split, mean, std)
        overlapping = train_groups & set(batch["groups"])
        test_splits[split] = {
            "predicted": len(batch["y"]),
            "has_ground_truth": False,
            "clips_with_no_landmarks": int((~batch["tracked"]).sum()),
            "train_exact_duplicate_groups": len(overlapping),
            "rows_with_train_size_crc_match": int(
                np.isin(batch["groups"], list(overlapping)).sum()
            ),
        }
        print(f"{split}: {len(batch['y'])} predictions saved", flush=True)
    report = {
        "dataset": "PTIT AI Challenge / ViSignLanguage-Video",
        "preparation": json.loads((args.data / "prepare.json").read_text(encoding="utf-8")),
        "seed": SEED,
        "development": {
            "train_rows": len(fit),
            "validation_rows": len(val),
            "mixed_label_groups_kept_in_training": mixed,
            "selection_metric": "macro_f1",
            "selected": development[best_epoch - 1],
            "history": development,
        },
        "final_train": {
            "rows": len(y),
            "epochs": best_epoch,
            "history": final,
            "initialization": "random",
        },
        "official_test_splits": test_splits,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["development"]["selected"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--group-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    run(args)
