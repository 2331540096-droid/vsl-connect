"""Retry PTIT test clips that have no landmarks in the published features."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

from ml.extract_features import extract_video, temporal_resample
from ml.extract_si447_landmarks import HOLISTIC_CONFIG
from ml.prepare_ptit_full import FRAMES, nfc

_detector = None


def initialize() -> None:
    global _detector
    cv2.setNumThreads(1)
    config = {**HOLISTIC_CONFIG, "min_detection_confidence": 0.25, "min_tracking_confidence": 0.3}
    _detector = mp.solutions.holistic.Holistic(**config)


def retry(path: Path) -> tuple[np.ndarray, bool]:
    features, quality = extract_video(path, path.stem, _detector, FRAMES, max_edge=384)
    usable = (
        quality.status == "ok"
        and quality.any_hand_ratio * quality.sampled_frames >= 4
        and quality.pose_ratio * quality.sampled_frames >= 4
    )
    if usable:
        active = np.flatnonzero(features[:, -3:].any(axis=1))
        if len(active):
            features = temporal_resample(features[active[0] : active[-1] + 1], FRAMES)
    return features, usable


def recover(raw: Path, data: Path, workers: int) -> None:
    audit_path = data / "prepare.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    with ZipFile(raw / "dataset.zip") as archive:
        paths = {
            nfc(member.filename.removeprefix("dataset/")): member for member in archive.infolist()
        }
        for split in ("public_test", "private_test"):
            target = data / f"{split}.npz"
            with np.load(target, allow_pickle=False) as file:
                arrays = {name: file[name] for name in file.files}
            missing = np.flatnonzero(~arrays["tracked"])
            recovered = 0
            if len(missing):
                with TemporaryDirectory() as scratch:
                    clips = []
                    for idx in missing:
                        clip = Path(scratch) / f"{idx}.mp4"
                        clip.write_bytes(archive.read(paths[arrays["keys"][idx]]))
                        clips.append(clip)
                    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
                        for idx, (features, usable) in zip(
                            missing, pool.map(retry, clips, chunksize=2), strict=True
                        ):
                            if usable:
                                arrays["X"][idx] = features
                                arrays["tracked"][idx] = True
                                recovered += 1
            if recovered:
                staged = target.with_suffix(".tmp")
                with staged.open("wb") as handle:
                    np.savez_compressed(handle, **arrays)
                staged.replace(target)
            info = audit["splits"][split]
            previous = info.get("recovered_by_local_mediapipe", 0)
            info["recovered_by_local_mediapipe"] = previous + recovered
            info["clips_with_no_landmarks"] = int((~arrays["tracked"]).sum())
            print(f"{split}: recovered {recovered}/{len(missing)} clips", flush=True)
    staged_audit = audit_path.with_suffix(".tmp")
    staged_audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    staged_audit.replace(audit_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    recover(args.raw, args.data, args.workers)
