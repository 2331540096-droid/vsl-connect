"""Train an early-stopped bidirectional LSTM on signer-independent splits."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, Dataset

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


@dataclass
class ModelConfig:
    input_dim: int
    hidden_dim: int = 64
    layers: int = 1
    bidirectional: bool = True
    dropout: float = 0.3


class SequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.features = torch.from_numpy(features.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.features[index].clone()
        if self.augment:
            shift = random.randint(-2, 2)
            sequence = torch.roll(sequence, shifts=shift, dims=0)
            sequence[:, :-3] += torch.randn_like(sequence[:, :-3]) * 0.01
        return sequence, self.labels[index]


class SignLSTM(nn.Module):
    def __init__(self, config: ModelConfig, classes: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=config.input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.layers,
            batch_first=True,
            bidirectional=config.bidirectional,
        )
        output_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Dropout(config.dropout),
            nn.Linear(output_dim, classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(features)
        if self.lstm.bidirectional:
            representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            representation = hidden[-1]
        return self.head(representation)


def predict(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions, probabilities = [], [], []
    with torch.no_grad():
        for features, labels in loader:
            logits = model(features)
            targets.extend(labels.numpy())
            predictions.extend(logits.argmax(dim=1).numpy())
            probabilities.extend(torch.softmax(logits, dim=1).numpy())
    return np.asarray(targets), np.asarray(predictions), np.asarray(probabilities)


def metrics(model: nn.Module, loader: DataLoader) -> dict:
    targets, predictions, probabilities = predict(model, loader)
    return {
        "samples": int(len(targets)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "top3_accuracy": float(
            np.mean(
                [
                    target in row.argsort()[-3:]
                    for target, row in zip(targets, probabilities, strict=True)
                ]
            )
        ),
        "classification_report": classification_report(
            targets, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }


def run(features_path: Path, output_dir: Path, max_epochs: int, patience: int) -> None:
    seed_everything()
    artifact = np.load(features_path)
    raw_features = artifact["X"].astype(np.float32)
    text_labels = artifact["labels"]
    splits = artifact["splits"]
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(text_labels)

    train_mask = splits == "train"
    mean = raw_features[train_mask].mean(axis=(0, 1), keepdims=True)
    std = raw_features[train_mask].std(axis=(0, 1), keepdims=True)
    std[std < 1e-5] = 1.0
    features = (raw_features - mean) / std

    loaders = {}
    for split in ("train", "val", "test"):
        mask = splits == split
        dataset = SequenceDataset(features[mask], encoded_labels[mask], augment=split == "train")
        loaders[split] = DataLoader(
            dataset,
            batch_size=16,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(SEED),
        )

    config = ModelConfig(input_dim=features.shape[-1])
    model = SignLSTM(config, len(encoder.classes_))
    counts = np.bincount(encoded_labels[train_mask], minlength=len(encoder.classes_))
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1))
    loss_function = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=7
    )

    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        losses = []
        for batch_features, batch_labels in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_function(model(batch_features), batch_labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        val_metrics = metrics(model, loaders["val"])
        scheduler.step(val_metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch={epoch:03d} loss={np.mean(losses):.4f} val_f1={val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_val_f1 + 1e-6:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    all_metrics = {split: metrics(model, loaders[split]) for split in ("train", "val", "test")}
    report = {
        "model": "bidirectional_lstm",
        "best_epoch": best_epoch,
        "selection_metric": "validation_macro_f1",
        "warning": "Preliminary sparse-data model; not approved for production inference.",
        "config": asdict(config),
        "splits": all_metrics,
        "history": history,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": asdict(config),
            "mean": mean.squeeze().astype(np.float32),
            "std": std.squeeze().astype(np.float32),
            "labels": encoder.classes_.tolist(),
        },
        output_dir / "model.pt",
    )
    (output_dir / "labels.json").write_text(
        json.dumps(encoder.classes_.tolist(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    preprocessing = {
        "feature_version": str(artifact["feature_version"]),
        "sequence_length": int(raw_features.shape[1]),
        "normalization": "training_feature_mean_std",
    }
    (output_dir / "preprocessing.json").write_text(
        json.dumps(preprocessing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "version": "lstm_v0",
        "status": "experimental_not_active",
        "model_type": "bidirectional_lstm",
        "best_epoch": best_epoch,
        "validation_macro_f1": all_metrics["val"]["macro_f1"],
        "test_macro_f1": all_metrics["test"]["macro_f1"],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"best_epoch": best_epoch, "splits": all_metrics}, ensure_ascii=False)[:2000])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.features, args.output_dir, args.max_epochs, args.patience)
