"""Extract normalized upper-body and two-hand MediaPipe sequences from videos."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

POSE_INDICES = (0, 11, 12, 13, 14, 15, 16, 23, 24)
POSE_VALUES = len(POSE_INDICES) * 4
HAND_VALUES = 21 * 3
FEATURE_DIM = POSE_VALUES + HAND_VALUES * 2 + 3


@dataclass
class Quality:
    video_id: str
    decoded_frames: int
    sampled_frames: int
    pose_ratio: float
    left_hand_ratio: float
    right_hand_ratio: float
    any_hand_ratio: float
    extraction_ms: int
    status: str = "ok"


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sample_indices(frame_count: int, sequence_length: int) -> set[int]:
    if frame_count <= 0:
        return set()
    count = min(frame_count, sequence_length)
    return set(np.linspace(0, frame_count - 1, num=count, dtype=np.int32).tolist())


def hand_values(landmarks: Any, center: np.ndarray, scale: float) -> np.ndarray:
    if landmarks is None:
        return np.zeros(HAND_VALUES, dtype=np.float32)
    values = []
    for landmark in landmarks.landmark:
        values.extend(
            (
                (landmark.x - center[0]) / scale,
                (landmark.y - center[1]) / scale,
                landmark.z / scale,
            )
        )
    return np.asarray(values, dtype=np.float32)


def frame_features(results: Any) -> tuple[np.ndarray, tuple[bool, bool, bool]]:
    pose_present = results.pose_landmarks is not None
    left_present = results.left_hand_landmarks is not None
    right_present = results.right_hand_landmarks is not None

    center = np.asarray([0.5, 0.5], dtype=np.float32)
    scale = 1.0
    pose_vector = np.zeros(POSE_VALUES, dtype=np.float32)
    if pose_present:
        landmarks = results.pose_landmarks.landmark
        left_shoulder = np.asarray([landmarks[11].x, landmarks[11].y], dtype=np.float32)
        right_shoulder = np.asarray([landmarks[12].x, landmarks[12].y], dtype=np.float32)
        center = (left_shoulder + right_shoulder) / 2
        scale = max(float(np.linalg.norm(left_shoulder - right_shoulder)), 1e-3)
        values = []
        for index in POSE_INDICES:
            landmark = landmarks[index]
            values.extend(
                (
                    (landmark.x - center[0]) / scale,
                    (landmark.y - center[1]) / scale,
                    landmark.z / scale,
                    landmark.visibility,
                )
            )
        pose_vector = np.asarray(values, dtype=np.float32)

    masks = np.asarray([pose_present, left_present, right_present], dtype=np.float32)
    vector = np.concatenate(
        (
            pose_vector,
            hand_values(results.left_hand_landmarks, center, scale),
            hand_values(results.right_hand_landmarks, center, scale),
            masks,
        )
    )
    return vector, (pose_present, left_present, right_present)


def temporal_resample(sequence: np.ndarray, target_length: int) -> np.ndarray:
    if len(sequence) == 0:
        return np.zeros((target_length, FEATURE_DIM), dtype=np.float32)
    if len(sequence) == 1:
        return np.repeat(sequence, target_length, axis=0)
    old_axis = np.linspace(0.0, 1.0, num=len(sequence))
    new_axis = np.linspace(0.0, 1.0, num=target_length)
    output = np.empty((target_length, sequence.shape[1]), dtype=np.float32)
    for column in range(sequence.shape[1]):
        output[:, column] = np.interp(new_axis, old_axis, sequence[:, column])
    return output


def extract_video(
    video_path: Path,
    video_id: str,
    holistic: Any,
    sequence_length: int,
    *,
    max_edge: int | None = None,
    content_frame_indices: list[int] | None = None,
) -> tuple[np.ndarray, Quality]:
    started = perf_counter()
    capture = (
        cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if max_edge is not None
        else cv2.VideoCapture(str(video_path))
    )
    reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    frame_count = int(reported_count) if np.isfinite(reported_count) else 0
    if content_frame_indices is None:
        selected = sample_indices(frame_count, sequence_length)
    else:
        selected = {
            content_frame_indices[index]
            for index in sample_indices(len(content_frame_indices), sequence_length)
        }
    sequence = []
    detections = []
    decoded = 0
    frame_index = 0
    holistic.reset()
    try:
        while capture.grab():
            decoded += 1
            if frame_index in selected or (not selected and content_frame_indices is None):
                ok, frame = capture.retrieve()
                if not ok:
                    frame_index += 1
                    continue
                if max_edge and max(frame.shape[:2]) > max_edge:
                    height, width = frame.shape[:2]
                    factor = max_edge / max(height, width)
                    frame = cv2.resize(
                        frame,
                        (max(1, round(width * factor)), max(1, round(height * factor))),
                        interpolation=cv2.INTER_AREA,
                    )
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                values, present = frame_features(results)
                sequence.append(values)
                detections.append(present)
            frame_index += 1
    finally:
        capture.release()

    if not sequence:
        quality = Quality(
            video_id=video_id,
            decoded_frames=decoded,
            sampled_frames=0,
            pose_ratio=0,
            left_hand_ratio=0,
            right_hand_ratio=0,
            any_hand_ratio=0,
            extraction_ms=round((perf_counter() - started) * 1000),
            status="decode_error",
        )
        return temporal_resample(np.empty((0, FEATURE_DIM)), sequence_length), quality

    detection_array = np.asarray(detections, dtype=bool)
    quality = Quality(
        video_id=video_id,
        decoded_frames=decoded,
        sampled_frames=len(sequence),
        pose_ratio=round(float(detection_array[:, 0].mean()), 4),
        left_hand_ratio=round(float(detection_array[:, 1].mean()), 4),
        right_hand_ratio=round(float(detection_array[:, 2].mean()), 4),
        any_hand_ratio=round(float(detection_array[:, 1:].any(axis=1).mean()), 4),
        extraction_ms=round((perf_counter() - started) * 1000),
    )
    return temporal_resample(np.asarray(sequence), sequence_length), quality


def run(manifest_path: Path, output_path: Path, sequence_length: int, limit: int | None) -> None:
    rows = read_manifest(manifest_path)
    if limit:
        rows = rows[:limit]
    sequences = []
    qualities = []
    holistic_module = mp.solutions.holistic
    with holistic_module.Holistic(
        static_image_mode=False,
        model_complexity=0,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    ) as holistic:
        for position, row in enumerate(rows, start=1):
            sequence, quality = extract_video(
                Path(row["video_path"]), row["ID_video"], holistic, sequence_length
            )
            sequences.append(sequence)
            qualities.append(asdict(quality))
            print(
                f"[{position}/{len(rows)}] {row['ID_video']} "
                f"hands={quality.any_hand_ratio:.0%} {quality.extraction_ms}ms",
                flush=True,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=np.asarray(sequences, dtype=np.float32),
        video_ids=np.asarray([row["ID_video"] for row in rows]),
        labels=np.asarray([row["Meaning"] for row in rows]),
        splits=np.asarray([row["split"] for row in rows]),
        signers=np.asarray([row["Signer"] for row in rows]),
        feature_version=np.asarray("holistic-upper-body-hands-v1"),
    )
    quality_path = output_path.with_suffix(".quality.json")
    quality_path.write_text(json.dumps(qualities, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "samples": len(rows),
        "sequence_length": sequence_length,
        "feature_dim": FEATURE_DIM,
        "pose_indices": POSE_INDICES,
        "normalization": "shoulder_center_and_width_per_frame",
        "quality_file": str(quality_path),
    }
    output_path.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=48)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.manifest, args.output, args.sequence_length, args.limit)
