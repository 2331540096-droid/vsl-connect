"""Fit independent full-benchmark CPU models and report official VieSign metrics."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer, StandardScaler
from threadpoolctl import threadpool_limits

from ml.extract_motion import BATCH_SIZE, FEATURE_VERSION
from ml.inventory_dataset import SPLITS, read_csv

ALPHAS = (0.05, 0.5, 5.0)


def motion_statistics(clip_sequences: np.ndarray) -> np.ndarray:
    thirds = np.split(clip_sequences, 3, axis=1)
    return np.concatenate(
        [clip_sequences.std(axis=1), clip_sequences.max(axis=1)]
        + [third.mean(axis=1) for third in thirds],
        axis=1,
    )


def load_features(path: Path, rows: list[dict]) -> tuple[np.ndarray, set[str]]:
    key = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    cache = path.parent / f"{FEATURE_VERSION}-{key}"
    batches = []
    failed_ids = set()
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start : start + BATCH_SIZE]
        with np.load(cache / f"batch-{start:05d}-{len(batch)}.npz", allow_pickle=False) as chunk:
            ids = chunk["video_ids"].tolist()
            if ids != [row["ID_video"] for row in batch]:
                raise ValueError("Extracted features and official manifest are out of sync")
            batches.append(motion_statistics(chunk["X"]))
            failed_ids.update(np.asarray(ids)[~chunk["valid"]].tolist())
    return np.concatenate(batches), failed_ids


def metrics(scores: np.ndarray, target: np.ndarray) -> dict:
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    predictions = order[:, 0]
    return {
        "samples": len(target),
        "classes_present": len(np.unique(target)),
        "top1": float(np.mean(predictions == target)),
        "top5": float(np.mean((order[:, :5] == target[:, None]).any(axis=1))),
        "top10": float(np.mean((order == target[:, None]).any(axis=1))),
        "macro_f1": float(
            f1_score(
                target, predictions, labels=np.unique(target), average="macro", zero_division=0
            )
        ),
    }


def run(directory: Path, output: Path) -> None:
    full_path = directory / "viesign1182.csv"
    full_rows = read_csv(full_path)
    features, failed_ids = load_features(full_path, full_rows)
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    index = {row["ID_video"]: i for i, row in enumerate(full_rows)}
    for protocol in ("si447", "viesign1182"):
        official_rows = read_csv(directory / f"{protocol}.csv")
        rows = [row for row in official_rows if row["ID_video"] not in failed_ids]
        x = features[[index[row["ID_video"]] for row in rows]]
        splits = np.asarray([row["split"] for row in rows])
        labels = np.asarray([row["Meaning"] for row in rows])
        train, val, test = (splits == name for name in SPLITS)
        encoder = LabelEncoder().fit(labels[train])
        if any(set(labels[splits == name]) != set(encoder.classes_) for name in SPLITS) or (
            len(encoder.classes_) != audit["protocols"][protocol]["labels"]
        ):
            raise ValueError(f"Decode failures changed official class coverage for {protocol}")
        y = encoder.transform(labels)
        contaminated = {
            video_id
            for group in audit["protocols"][protocol]["exact_duplicate_groups_crossing_split"]
            for video_id in group
        }
        clean = np.asarray([row["ID_video"] not in contaminated for row in rows])
        candidates = []
        best_model = None
        best_f1 = -1.0
        best_alpha = None
        for alpha in ALPHAS:
            model = make_pipeline(StandardScaler(), Normalizer(), RidgeClassifier(alpha=alpha))
            model.fit(x[train], y[train])
            dev_scores = model.decision_function(x[val & clean])
            dev = metrics(dev_scores, y[val & clean])
            candidates.append({"alpha": alpha, **dev})
            if dev["macro_f1"] > best_f1:
                best_f1, best_alpha, best_model = dev["macro_f1"], alpha, model
        assert best_model is not None
        scores = {name: best_model.decision_function(x[splits == name]) for name in SPLITS}
        report = {
            "protocol": protocol,
            "preprocessing": FEATURE_VERSION,
            "model": "ridge_classifier_over_temporal_motion_statistics",
            "alpha": best_alpha,
            "validation_selection": candidates,
            "splits": {name: metrics(scores[name], y[splits == name]) for name in SPLITS},
            "decode_failures": sorted({r["ID_video"] for r in official_rows} & failed_ids),
            "test_confusion_matrix": confusion_matrix(
                y[test], scores["test"].argmax(axis=1), labels=np.arange(len(encoder.classes_))
            ).tolist(),
        }
        if contaminated:
            report["test_without_cross_split_exact_duplicates"] = metrics(
                scores["test"][clean[test]], y[test & clean]
            )
        counts = np.bincount(y[train], minlength=len(encoder.classes_))
        groups = {"head": counts >= 6, "medium": (counts >= 3) & (counts <= 5), "tail": counts <= 2}
        report["test_by_training_frequency"] = {}
        for name, frequency in groups.items():
            group = frequency[y[test]]
            if group.any():
                report["test_by_training_frequency"][name] = metrics(
                    scores["test"][group], y[test][group]
                )
        target = output / protocol
        target.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": best_model,
                "labels": encoder.classes_.tolist(),
                "feature_version": FEATURE_VERSION,
            },
            target / "model.joblib",
        )
        (target / "labels.json").write_text(
            json.dumps(encoder.classes_.tolist(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (target / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            json.dumps({"protocol": protocol, "alpha": best_alpha, **report["splits"]}), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        run(args.data, args.output)
