"""Train a landmark BiLSTM and evaluate the original signer-independent SI447 split."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.extract_features import HAND_VALUES, POSE_VALUES
from ml.extract_si447_landmarks import HOLISTIC_CONFIG, MAX_EDGE, VERSION
from ml.train_lstm import seed_everything
from ml.train_viesign import metrics

SPLITS = ("train", "val", "test")
EXPECTED = (2344, 1021, 887)
CLASSES = 447
SEED = 42


def add_local_hands(x: np.ndarray) -> np.ndarray:
    """Keep shoulder-relative motion and add palm-relative finger shapes."""
    hands = x[:, :, POSE_VALUES : POSE_VALUES + 2 * HAND_VALUES].reshape(*x.shape[:2], 2, 21, 3)
    centered = hands - hands[:, :, :, :1]
    palm_width = np.linalg.norm(hands[:, :, :, 5, :2] - hands[:, :, :, 17, :2], axis=-1)
    palm_length = np.linalg.norm(centered[:, :, :, 9, :2], axis=-1)
    scale = np.maximum((palm_width + palm_length) / 2, 0.02)
    local = np.clip(centered / scale[..., None, None], -6, 6)
    local *= x[:, :, -2:][..., None, None]
    return np.concatenate((np.clip(x, -6, 6), local.reshape(*x.shape[:2], -1)), axis=2)


class LandmarkBiLSTM(nn.Module):
    def __init__(self, input_dim: int, classes: int, width: int = 128, dropout: float = 0.3):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout / 2)
        )
        self.lstm = nn.LSTM(width, width, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.LayerNorm(width * 4), nn.Dropout(dropout), nn.Linear(width * 4, classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.lstm(self.project(features))
        return self.head(torch.cat((sequence.mean(dim=1), sequence.amax(dim=1)), dim=1))


@torch.inference_mode()
def score(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    return np.concatenate([model(features).numpy() for features, _ in loader])


def run(features_path: Path, output: Path, epochs: int, patience: int, threads: int) -> None:
    torch.set_num_threads(threads)
    seed_everything(SEED)
    with np.load(features_path, allow_pickle=False) as dataset:
        if str(dataset["feature_version"]) != VERSION:
            raise ValueError("Unexpected feature version")
        raw = dataset["X"]
        split = dataset["splits"]
        names = dataset["labels"]
        signers = dataset["signers"]
        clip_ids = dataset["video_ids"]
        manifest_sha256 = str(dataset["manifest_sha256"])
    if not np.isfinite(raw).all() or len(set(clip_ids)) != sum(EXPECTED):
        raise ValueError("Non-finite landmarks or repeated/missing clip IDs")
    if tuple(int((split == name).sum()) for name in SPLITS) != EXPECTED:
        raise ValueError("Split counts differ from the official benchmark")
    signer_sets = [set(signers[split == name]) for name in SPLITS]
    if [len(group) for group in signer_sets] != [25, 13, 12] or len(set.union(*signer_sets)) != 50:
        raise ValueError("Signer assignment differs from the official benchmark")
    encoder = LabelEncoder().fit(names[split == "train"])
    if len(encoder.classes_) != CLASSES or any(
        set(names[split == name]) != set(encoder.classes_) for name in SPLITS
    ):
        raise ValueError("Class coverage differs from the official benchmark")
    labels = encoder.transform(names).astype(np.int64, copy=False)

    x = add_local_hands(raw)
    train = split == "train"
    mean = x[train].mean(axis=(0, 1))
    std = x[train].std(axis=(0, 1))
    std[std < 1e-5] = 1
    x = np.clip((x - mean) / std, -8, 8)
    loaders = {}
    for name in SPLITS:
        use = split == name
        loaders[name] = DataLoader(
            TensorDataset(torch.from_numpy(x[use]), torch.from_numpy(labels[use])),
            batch_size=64,
            shuffle=False,
        )
    train_loader = DataLoader(
        loaders["train"].dataset,
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    config = {"input_dim": x.shape[2], "classes": CLASSES, "width": 128, "dropout": 0.3}
    model = LandmarkBiLSTM(**config)
    train_counts = np.bincount(labels[train], minlength=CLASSES)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(train_counts**-0.35, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=4)
    history = []
    best_epoch = 0
    best_f1 = -1.0
    output.mkdir(parents=True, exist_ok=True)
    best_path = output / "model.pt"
    val_targets = labels[split == "val"]
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for features, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features), target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(target)
        val_scores = score(model, loaders["val"])
        val_f1 = float(
            f1_score(val_targets, val_scores.argmax(axis=1), average="macro", zero_division=0)
        )
        scheduler.step(val_f1)
        entry = {
            "epoch": epoch,
            "loss": loss_sum / EXPECTED[0],
            "val_macro_f1": val_f1,
            "val_top1": float(np.mean(val_scores.argmax(axis=1) == val_targets)),
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if val_f1 > best_f1 + 1e-7:
            best_epoch, best_f1 = epoch, val_f1
            staged = best_path.with_suffix(".tmp")
            torch.save(
                {
                    "model": copy.deepcopy(model.state_dict()),
                    "config": config,
                    "mean": torch.from_numpy(mean),
                    "std": torch.from_numpy(std),
                    "labels": encoder.classes_.tolist(),
                    "epoch": epoch,
                },
                staged,
            )
            staged.replace(best_path)
        elif epoch - best_epoch >= patience:
            break

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    scores = {name: score(model, loaders[name]) for name in SPLITS}
    test_labels = labels[split == "test"]
    groups = {
        "head": train_counts >= 6,
        "medium": (train_counts >= 3) & (train_counts <= 5),
        "tail": train_counts <= 2,
    }
    breakdown = {}
    for name, group in groups.items():
        mask = group[test_labels]
        breakdown[name] = metrics(scores["test"][mask], test_labels[mask])
    report = {
        "protocol": "VieSign-SI447",
        "model": "MediaPipe Holistic + landmark BiLSTM",
        "seed": SEED,
        "manifest_sha256": manifest_sha256,
        "best_epoch": best_epoch,
        "validation_selection": "macro_f1",
        "config": config,
        "splits": {name: metrics(scores[name], labels[split == name]) for name in SPLITS},
        "test_by_training_frequency": breakdown,
        "test_confusion_matrix": confusion_matrix(
            test_labels, scores["test"].argmax(axis=1), labels=np.arange(CLASSES)
        ).tolist(),
        "training_history": history,
    }
    preprocessing = {
        "feature_version": VERSION,
        "sequence_length": raw.shape[1],
        "max_frame_edge": MAX_EDGE,
        "holistic": HOLISTIC_CONFIG,
        "normalization": "shoulder coordinates and palm-local shapes; train mean/std",
    }
    for filename, value in {
        "metrics.json": report,
        "labels.json": encoder.classes_.tolist(),
        "preprocessing.json": preprocessing,
        "manifest.json": {
            "version": "si447_lstm_v1",
            "status": "experimental_not_active",
            "model_type": "landmark_bilstm",
            "best_epoch": best_epoch,
        },
    }.items():
        (output / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps({"best_epoch": best_epoch, **report["splits"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error("epochs, patience and threads must be positive")
    run(args.features, args.output, args.epochs, args.patience, args.threads)
