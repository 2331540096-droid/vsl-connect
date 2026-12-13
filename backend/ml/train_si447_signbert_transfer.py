"""Compare partial HANDS17 SignBERT+ transfer with a matched random encoder."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.extract_si447_landmarks import VERSION
from ml.train_lstm import seed_everything
from ml.train_si447_lstm import CLASSES, EXPECTED, SEED, SPLITS, add_local_hands, score
from ml.train_viesign import metrics

SOURCE_COMMIT = "8850e43b67ad42d66c9cbb7f194b8776b788a3f6"
SOURCE_FILE = "checkpoints/HANDS17/ckpts/epoch=epoch=4806-step=step=28842-val_PCK_20=0.9101.ckpt"
SOURCE_URL = f"https://github.com/joshuasv/signbert_unofficial/blob/{SOURCE_COMMIT}/{SOURCE_FILE}"
SOURCE_SHA256 = "5552654c421ab4e52ba0dc7e1ad0d88abbfa25bd0c4835d5f4104f9240588112"


class LandmarkTransformer(nn.Module):
    """Project SI447 landmarks to the HANDS17 encoder's frame-token width."""

    def __init__(self, input_dim: int, frames: int, classes: int = CLASSES):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(input_dim, 144), nn.LayerNorm(144), nn.GELU(), nn.Dropout(0.15)
        )
        self.register_buffer("position", torch.zeros(1, frames, 144))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=144, nhead=4, dim_feedforward=2048, batch_first=True, dropout=0.25
            ),
            num_layers=1,
        )
        self.head = nn.Sequential(nn.LayerNorm(288), nn.Dropout(0.3), nn.Linear(288, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(self.adapter(x) + self.position)
        return self.head(torch.cat((tokens.mean(dim=1), tokens.amax(dim=1)), dim=1))


def load_source(path: Path, frames: int) -> tuple[dict, torch.Tensor]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("HANDS17 checkpoint SHA-256 mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    encoder = {
        name.removeprefix("te."): tensor for name, tensor in state.items() if name.startswith("te.")
    }
    position = state["pe.pe"][:frames].transpose(0, 1)
    return encoder, position


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, loss_fn: nn.Module
) -> float:
    model.train()
    batch_loss = 0.0
    for x, target in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), target)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        batch_loss += float(loss.detach()) * len(target)
    return batch_loss / len(loader.dataset)


def fit(
    model: LandmarkTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_targets: np.ndarray,
    counts: np.ndarray,
    epochs: int,
    patience: int,
    name: str,
    *,
    lr_scale: float = 1.0,
) -> tuple[dict, list[dict], int]:
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 0.0004 * lr_scale},
            {"params": model.adapter.parameters(), "lr": 0.001 * lr_scale},
            {"params": model.head.parameters(), "lr": 0.001 * lr_scale},
        ],
        weight_decay=0.001,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=4)
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.as_tensor(counts**-0.35, dtype=torch.float32), label_smoothing=0.05
    )
    best = -1.0
    best_epoch = 0
    checkpoint = {}
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, loss_fn)
        validation = metrics(score(model, val_loader), val_targets)
        macro_f1 = validation["macro_f1"]
        scheduler.step(macro_f1)
        entry = {"epoch": epoch, "loss": loss, **validation}
        history.append(entry)
        print(json.dumps({"condition": name, **entry}), flush=True)
        if macro_f1 > best + 1e-7:
            best, best_epoch = macro_f1, epoch
            checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    return checkpoint, history, best_epoch


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    with np.load(args.features, allow_pickle=False) as data:
        raw = data["X"]
        split = data["splits"]
        labels = data["labels"]
        signers = data["signers"]
        ids = data["video_ids"]
        checksum = str(data["manifest_sha256"])
        if str(data["feature_version"]) != VERSION:
            raise ValueError("Unexpected landmarks preprocessing version")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    if checksum != baseline["manifest_sha256"] or len(set(ids)) != sum(EXPECTED):
        raise ValueError("Landmarks and original BiLSTM manifest do not match")
    partitions = {name: split == name for name in SPLITS}
    if tuple(int(p.sum()) for p in partitions.values()) != EXPECTED:
        raise ValueError("Unexpected official split sizes")
    groups = [set(signers[p]) for p in partitions.values()]
    if list(map(len, groups)) != [25, 13, 12] or len(set.union(*groups)) != 50:
        raise ValueError("Expected a signer-independent split")
    vocab = LabelEncoder().fit(labels[partitions["train"]])
    if len(vocab.classes_) != CLASSES or any(
        set(labels[p]) != set(vocab.classes_) for p in partitions.values()
    ):
        raise ValueError("Expected the same 447 labels in every split")
    y = vocab.transform(labels).astype(np.int64, copy=False)
    x = add_local_hands(raw)
    mean = x[partitions["train"]].mean(axis=(0, 1))
    std = x[partitions["train"]].std(axis=(0, 1))
    std[std < 1e-5] = 1
    x = np.clip((x - mean) / std, -8, 8)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite landmark features")
    datasets = {
        name: TensorDataset(torch.from_numpy(x[mask]), torch.from_numpy(y[mask]))
        for name, mask in partitions.items()
    }
    evaluation = {name: DataLoader(ds, batch_size=128) for name, ds in datasets.items()}
    counts = np.bincount(y[partitions["train"]], minlength=CLASSES)
    test_targets = y[partitions["test"]]
    encoder, position = load_source(args.source, x.shape[1])
    config = {"input_dim": x.shape[2], "frames": x.shape[1], "classes": CLASSES}
    report = {
        "benchmark": "VieSign-SI447",
        "manifest_sha256": checksum,
        "seed": SEED,
        "preprocessing_version": VERSION,
        "selection_metric": "validation_macro_f1",
        "source": {
            "url": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "transferred": "HANDS17 temporal Transformer encoder; no gesture extractor",
            "learned_parameters": sum(t.numel() for t in encoder.values()),
        },
        "bilstm_test": baseline["splits"]["test"],
        "experiments": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    selections = {}
    for name in ("hands17_transfer", "random_encoder"):
        seed_everything(SEED)
        model = LandmarkTransformer(**config)
        model.position.copy_(position)
        if name == "hands17_transfer":
            model.encoder.load_state_dict(encoder, strict=True)
        train_loader = DataLoader(
            datasets["train"],
            batch_size=64,
            shuffle=True,
            generator=torch.Generator().manual_seed(SEED),
        )
        state, history, best_epoch = fit(
            model,
            train_loader,
            evaluation["val"],
            y[partitions["val"]],
            counts,
            args.epochs,
            args.patience,
            name,
        )
        selections[name] = (state, history, best_epoch)

    for name, (state, history, best_epoch) in selections.items():
        model = LandmarkTransformer(**config)
        model.load_state_dict(state)
        test_scores = score(model, evaluation["test"])
        report["experiments"][name] = {
            "best_epoch": best_epoch,
            "history": history,
            "splits": {
                "val": metrics(score(model, evaluation["val"]), y[partitions["val"]]),
                "test": metrics(test_scores, test_targets),
            },
            "test_confusion_matrix": confusion_matrix(
                test_targets, test_scores.argmax(axis=1), labels=np.arange(CLASSES)
            ).tolist(),
        }
        target = args.output / f"{name}.pt"
        staged = target.with_suffix(".tmp")
        torch.save(
            {
                "model": state,
                "config": config,
                "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std),
                "labels": vocab.classes_.tolist(),
                "feature_version": VERSION,
                "best_epoch": best_epoch,
            },
            staged,
        )
        staged.replace(target)
        print(
            json.dumps(
                {
                    "condition": name,
                    "best_epoch": best_epoch,
                    "test": report["experiments"][name]["splits"]["test"],
                }
            ),
            flush=True,
        )
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    if min(options.epochs, options.patience, options.threads) < 1:
        parser.error("epochs, patience and threads must be positive")
    run(options)
