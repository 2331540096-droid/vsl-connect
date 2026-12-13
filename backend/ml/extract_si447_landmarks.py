"""Extract resumable CPU MediaPipe batches for SI447 or its auxiliary train set."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from ml.extract_features import extract_video, read_manifest

FRAMES = 16
MAX_EDGE = 384
BATCH_SIZE = 48


def feature_version(frames: int) -> str:
    return f"holistic-upper-body-hands-{frames}x{MAX_EDGE}-v1"


VERSION = feature_version(FRAMES)
HOLISTIC_CONFIG = {
    "static_image_mode": False,
    "model_complexity": 0,
    "smooth_landmarks": True,
    "refine_face_landmarks": False,
    "min_detection_confidence": 0.4,
    "min_tracking_confidence": 0.4,
}
_holistic = None


def worker_init() -> None:
    global _holistic
    cv2.setNumThreads(1)
    _holistic = mp.solutions.holistic.Holistic(**HOLISTIC_CONFIG)


def one_video(row: dict, *, frames: int) -> tuple[np.ndarray, dict]:
    sequence, quality = extract_video(
        Path(row["video_path"]), row["ID_video"], _holistic, frames, max_edge=MAX_EDGE
    )
    return sequence, asdict(quality)


def run(
    manifest: Path,
    output: Path,
    workers: int,
    auxiliary_train: bool = False,
    *,
    frames: int = FRAMES,
) -> None:
    rows = read_manifest(manifest)
    split_counts = {
        split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")
    }
    expected = (
        {"train": 1890, "val": 0, "test": 0}
        if auxiliary_train
        else {"train": 2344, "val": 1021, "test": 887}
    )
    if len(rows) != sum(expected.values()) or split_counts != expected:
        raise ValueError(f"Expected split counts {expected}, got {split_counts}")
    checksum = hashlib.sha256(manifest.read_bytes()).hexdigest()
    version = feature_version(frames)
    cache = output.parent / f"{version}-{checksum[:16]}"
    cache.mkdir(parents=True, exist_ok=True)
    sequences = []
    qualities = []
    extract = partial(one_video, frames=frames)
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]
            ids = [row["ID_video"] for row in batch]
            checkpoint = cache / f"batch-{start:05d}.npz"
            if not checkpoint.exists():
                features, quality = zip(*pool.map(extract, batch, chunksize=2), strict=True)
                staged = checkpoint.with_suffix(".tmp")
                with staged.open("wb") as handle:
                    np.savez_compressed(
                        handle,
                        X=np.stack(features),
                        video_ids=ids,
                        quality=np.asarray([json.dumps(value) for value in quality]),
                    )
                os.replace(staged, checkpoint)
            with np.load(checkpoint, allow_pickle=False) as files:
                if files["video_ids"].tolist() != ids:
                    raise ValueError(f"Checkpoint does not match manifest: {checkpoint}")
                sequences.append(files["X"])
                qualities.extend(json.loads(row) for row in files["quality"])
            print(f"{start + len(batch)}/{len(rows)} landmarks extracted", flush=True)

    (output.with_suffix(".quality.json")).write_text(
        json.dumps(qualities, indent=2), encoding="utf-8"
    )
    if any(row["status"] != "ok" for row in qualities):
        raise ValueError("Some clips could not be decoded. See the quality report.")
    staged = output.with_suffix(".tmp")
    with staged.open("wb") as handle:
        np.savez_compressed(
            handle,
            X=np.concatenate(sequences),
            video_ids=[r["ID_video"] for r in rows],
            labels=[r["Meaning"] for r in rows],
            splits=[r["split"] for r in rows],
            signers=[r["Signer"] for r in rows],
            feature_version=version,
            manifest_sha256=checksum,
        )
    os.replace(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--auxiliary-train", action="store_true")
    parser.add_argument("--frames", type=int, choices=(16, 32), default=FRAMES)
    args = parser.parse_args()
    run(args.manifest, args.output, args.workers, args.auxiliary_train, frames=args.frames)
