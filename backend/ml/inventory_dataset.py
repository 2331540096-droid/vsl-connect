"""Validate VieSign-SI447 and create reproducible inventory files.

This tool does not alter the source dataset. It resolves both MP4 and WebM files,
checks the signer-independent split, and emits a selected-label manifest.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

VIDEO_EXTENSIONS = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
SPLITS = ("train", "val", "test")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_video_index(video_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in video_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if path.stem in index:
            duplicates.append(path.stem)
        index[path.stem] = path
    if duplicates:
        raise ValueError(f"Duplicate video IDs: {duplicates[:10]}")
    return index


def label_statistics(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"counts": Counter(), "signers": set(), "duration": 0.0}
    )
    for row in rows:
        item = grouped[row["Meaning"]]
        item["counts"][row["split"]] += 1
        item["signers"].add(row["Signer"])
        item["duration"] += float(row["Duration (s)"])

    result = []
    for label, item in grouped.items():
        counts = item["counts"]
        total = sum(counts.values())
        result.append(
            {
                "label": label,
                "total": total,
                "train": counts["train"],
                "val": counts["val"],
                "test": counts["test"],
                "signers": len(item["signers"]),
                "min_split": min(counts[name] for name in SPLITS),
                "avg_duration_seconds": round(item["duration"] / total, 3),
            }
        )
    return sorted(
        result,
        key=lambda row: (row["min_split"], row["total"], row["signers"]),
        reverse=True,
    )


def inventory(dataset_root: Path, output_dir: Path, selection_path: Path) -> dict[str, Any]:
    manifest_path = dataset_root / "ISLR_447classes_4252videos.csv"
    video_dir = dataset_root / "video_raw"
    rows = read_csv(manifest_path)
    video_index = build_video_index(video_dir)

    required_columns = {"ID_video", "Meaning", "Duration (s)", "split", "Signer"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError("Manifest is empty or missing required columns")
    if len({row["ID_video"] for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs found in benchmark manifest")

    missing = sorted({row["ID_video"] for row in rows} - set(video_index))
    invalid_splits = sorted({row["split"] for row in rows} - set(SPLITS))
    if missing or invalid_splits:
        raise ValueError(f"Missing videos={missing[:10]}, invalid splits={invalid_splits}")

    signer_sets = {
        split: {row["Signer"] for row in rows if row["split"] == split} for split in SPLITS
    }
    signer_overlap = {
        "train_val": sorted(signer_sets["train"] & signer_sets["val"]),
        "train_test": sorted(signer_sets["train"] & signer_sets["test"]),
        "val_test": sorted(signer_sets["val"] & signer_sets["test"]),
    }
    if any(signer_overlap.values()):
        raise ValueError(f"Signer leakage detected: {signer_overlap}")

    stats = label_statistics(rows)
    stats_by_label = {row["label"]: row for row in stats}
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_labels = selection["labels"]
    unknown = sorted(set(selected_labels) - set(stats_by_label))
    if unknown:
        raise ValueError(f"Selected labels not present: {unknown}")

    resolved_rows = []
    for row in rows:
        resolved_rows.append(
            {
                **row,
                "video_path": str(video_index[row["ID_video"]].resolve()),
                "video_format": video_index[row["ID_video"]].suffix.lower().lstrip("."),
            }
        )
    selected_rows = [row for row in resolved_rows if row["Meaning"] in selected_labels]
    selected_stats = [stats_by_label[label] for label in selected_labels]

    stat_fields = [
        "label",
        "total",
        "train",
        "val",
        "test",
        "signers",
        "min_split",
        "avg_duration_seconds",
    ]
    manifest_fields = list(resolved_rows[0])
    write_csv(output_dir / "label_stats.csv", stats, stat_fields)
    write_csv(output_dir / "selected_label_stats.csv", selected_stats, stat_fields)
    write_csv(output_dir / "selected_manifest.csv", selected_rows, manifest_fields)

    summary = {
        "dataset": "VieSign-SI447",
        "manifest_rows": len(rows),
        "labels": len(stats),
        "signers": len(set().union(*signer_sets.values())),
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "available_video_files": len(video_index),
        "video_formats": dict(Counter(path.suffix.lower() for path in video_index.values())),
        "missing_videos": len(missing),
        "signer_overlap": signer_overlap,
        "selection_version": selection["version"],
        "selected_labels": len(selected_labels),
        "selected_videos": len(selected_rows),
        "selected_split_counts": dict(Counter(row["split"] for row in selected_rows)),
        "warning": (
            "The selected classes remain sparse. Collect additional signer-diverse clips "
            "before treating model metrics as representative of real usage."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selection",
        type=Path,
        default=Path(__file__).parent / "configs" / "selected_labels_v0.json",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = inventory(args.dataset_root, args.output_dir, args.selection)
    print(json.dumps(result, ensure_ascii=False, indent=2))
