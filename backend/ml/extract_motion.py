"""CPU baseline features from short grayscale clips, with resumable batches."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ml.inventory_dataset import read_csv

FRAMES = 16
SIDE = 80
GRID = 6
CHANNELS = 6
FEATURE_VERSION = "v1-farneback-16x80-grid6"
BATCH_SIZE = 128


def read_frames(path: str) -> list[np.ndarray]:
    capture = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        selected = set(np.linspace(0, frame_count - 1, min(FRAMES, frame_count), dtype=int))
        frames = []
        index = 0
        stride = 1
        while capture.grab():
            if index in selected or (not selected and index % stride == 0):
                ok, frame = capture.retrieve()
                if ok:
                    small = cv2.resize(frame, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
                    frames.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
                    if not selected and len(frames) >= FRAMES * 4:
                        frames = frames[::2]
                        stride *= 2
            index += 1
        if not frames:
            return []
        return [frames[i] for i in np.linspace(0, len(frames) - 1, FRAMES, dtype=int)]
    finally:
        capture.release()


def extract(path: str) -> tuple[np.ndarray, bool]:
    frames = read_frames(path)
    output = np.zeros((FRAMES - 1, GRID * GRID * CHANNELS), dtype=np.float32)
    if not frames:
        return output, False
    for index, (before, after) in enumerate(zip(frames[:-1], frames[1:], strict=True)):
        flow = cv2.calcOpticalFlowFarneback(before, after, None, 0.5, 2, 15, 2, 5, 1.2, 0)
        x, y = flow[:, :, 0], flow[:, :, 1]
        diff = cv2.absdiff(before, after).astype(np.float32) / 32
        channels = (x.clip(0), (-x).clip(0), y.clip(0), (-y).clip(0), np.hypot(x, y), diff)
        pooled = [
            cv2.resize(channel, (GRID, GRID), interpolation=cv2.INTER_AREA) for channel in channels
        ]
        output[index] = np.log1p(np.stack(pooled, axis=-1)).ravel()
    return output, True


def worker_init() -> None:
    cv2.setNumThreads(1)


def run(manifest: Path, directory: Path, workers: int, limit: int | None) -> None:
    rows = read_csv(manifest)
    if limit is not None:
        rows = rows[:limit]
    key = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    cache = directory / f"{FEATURE_VERSION}-{key}"
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        failures = 0
        for start in range(0, len(rows), BATCH_SIZE):
            batch = rows[start : start + BATCH_SIZE]
            ids = [row["ID_video"] for row in batch]
            checkpoint = cache / f"batch-{start:05d}-{len(batch)}.npz"
            if not checkpoint.exists():
                features, valid = zip(
                    *pool.map(extract, (row["video_path"] for row in batch), chunksize=4),
                    strict=True,
                )
                staged = checkpoint.with_suffix(".tmp")
                with staged.open("wb") as handle:
                    np.savez(handle, X=np.stack(features), valid=valid, video_ids=ids)
                os.replace(staged, checkpoint)
            with np.load(checkpoint, allow_pickle=False) as data:
                if data["video_ids"].tolist() != ids:
                    raise ValueError(f"Checkpoint order mismatch: {checkpoint}")
                failures += int((~data["valid"]).sum())
            print(
                f"{start + len(batch)}/{len(rows)} processed, {failures} decode failures",
                flush=True,
            )
    print(f"Feature cache: {cache}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    run(args.manifest, args.output, args.workers, args.limit)
