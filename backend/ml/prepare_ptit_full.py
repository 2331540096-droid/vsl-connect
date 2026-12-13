"""Convert all original PTIT splits to fixed-length MediaPipe features."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from ml.extract_features import POSE_INDICES, temporal_resample

SPLITS = {"train": 3875, "public_test": 1630, "private_test": 2859}
ARCHIVE_SHA256 = "cdfec1080e8b75cf10a972a4d7cf54fcfa4bf1b874002d28eae8405188a2a308"
LANDMARK_REVISION = "5d1afd8c1bb38a09d1e104f947a55b3b8d39b23e"
FRAMES = 32
VERSION = "ptit-task-holistic-shoulder-hands-32-v1"
JOINT_COLUMNS = (
    "pose_pts",
    "pose_conf",
    "left_hand_pts",
    "left_hand_conf",
    "right_hand_pts",
    "right_hand_conf",
)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def unpack_landmarks(row: dict) -> tuple[np.ndarray, bool]:
    pose = np.asarray(row["pose_pts"], dtype=np.float32)
    visible = np.asarray(row["pose_conf"], dtype=np.float32)
    pose_present = np.any(pose[:, :, :2] != 0, axis=(1, 2))
    shoulders = pose[:, (11, 12), :2]
    center = np.where(pose_present[:, None], shoulders.mean(axis=1), 0.5)
    width = np.maximum(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1), 1e-3)
    scale = np.where(pose_present, width, 1)
    origin = np.pad(center, ((0, 0), (0, 1)))
    pose_values = (pose[:, POSE_INDICES] - origin[:, None]) / scale[:, None, None]
    body = np.concatenate((pose_values, visible[:, POSE_INDICES, None]), axis=2)
    body *= pose_present[:, None, None]
    arrays = [body.reshape(len(pose), -1)]
    masks = [pose_present]
    for side in ("left", "right"):
        raw = np.asarray(row[f"{side}_hand_pts"], dtype=np.float32)
        detected = np.asarray(row[f"{side}_hand_conf"])[:, 0] > 0
        hand = (raw - origin[:, None]) / scale[:, None, None]
        hand *= detected[:, None, None]
        arrays.append(hand.reshape(len(pose), -1))
        masks.append(detected)
    flags = np.stack(masks, axis=1)
    active = np.flatnonzero(flags.any(axis=1))
    combined = np.column_stack([*arrays, flags]).astype(np.float32)
    if len(active):
        combined = combined[active[0] : active[-1] + 1]
    return temporal_resample(combined, FRAMES), bool(len(active))


def prepare(raw: Path, output: Path) -> None:
    archive_path = raw / "dataset.zip"
    with archive_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Archive does not match the pinned PTIT dataset")
    output.mkdir(parents=True, exist_ok=True)
    published = json.loads((raw / "landmarks" / "label_mapping.json").read_text(encoding="utf-8"))
    label_ids = {nfc(label): idx for label, idx in published.items()}
    if sorted(label_ids.values()) != list(range(100)):
        raise ValueError("Expected the published 100-label vocabulary")
    audit = {
        "archive_sha256": ARCHIVE_SHA256,
        "landmarks_revision": LANDMARK_REVISION,
        "feature_version": VERSION,
        "splits": {},
    }
    label_names = {}
    with ZipFile(archive_path) as archive:
        inventory = {
            nfc(item.filename.removeprefix("dataset/")): item
            for item in archive.infolist()
            if item.filename.endswith(".mp4")
        }
        for split, expected in SPLITS.items():
            original = {k: v for k, v in inventory.items() if k.startswith(f"{split}/")}
            if len(original) != expected:
                raise ValueError(f"Unexpected {split} inventory: {len(original)}")
            sequences = {}
            for shard in sorted((raw / "landmarks").glob(f"shard_*-{split}.parquet")):
                columns = ["key", "transcript", *JOINT_COLUMNS]
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=columns):
                    for row in batch.to_pylist():
                        key = nfc(row["key"])
                        if key not in original or key in sequences:
                            raise ValueError(f"Unexpected or repeated {split} key: {key}")
                        source_label = key.split("/")[1] if split == "train" else ""
                        if source_label != nfc(row["transcript"]):
                            raise ValueError(f"Label disagrees with the original path for {key}")
                        sequences[key] = unpack_landmarks(row)
                print(f"{split}: {len(sequences)} landmark rows", flush=True)

            ids, inputs, validity, labels, groups, names = [], [], [], [], [], []
            reused = 0
            for key, item in sorted(original.items()):
                source = key
                if source not in sequences:
                    source = re.sub(r"_\d+\.mp4$", ".mp4", key)
                    if (
                        split != "train"
                        or source not in sequences
                        or (item.CRC, item.file_size)
                        != (original[source].CRC, original[source].file_size)
                        or archive.read(item) != archive.read(original[source])
                    ):
                        raise ValueError(f"Missing landmarks for an original video: {key}")
                    reused += 1
                x, detected = sequences[source]
                if split == "train":
                    folder = item.filename.split("/")[-2]
                    idx = label_ids[nfc(folder)]
                    label_names[idx] = folder
                else:
                    idx = -1
                ids.append(key)
                inputs.append(x)
                validity.append(detected)
                labels.append(idx)
                groups.append(f"{item.CRC:08x}-{item.file_size}")
                names.append(item.filename.rsplit("/", 1)[1])
            values = np.stack(inputs)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite landmarks in {split}")
            target = output / f"{split}.npz"
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    X=values,
                    keys=ids,
                    y=np.asarray(labels, dtype=np.int64),
                    names=names,
                    groups=groups,
                    tracked=validity,
                    feature_version=VERSION,
                )
            temporary.replace(target)
            audit["splits"][split] = {
                "clips": len(ids),
                "byte_identical_train_copies_reused": reused,
                "clips_with_no_landmarks": validity.count(False),
                "unique_exact_video_groups": len(set(groups)),
                "public_labels": split == "train",
            }

    if len(label_names) != 100:
        raise ValueError("Train archive does not cover all mapped labels")
    audit["label_counts"] = {label_names[i]: n for i, n in Counter(labels_in(output)).items()}
    (output / "labels.json").write_text(
        json.dumps([label_names[i] for i in range(100)], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output / "prepare.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit["splits"], ensure_ascii=False), flush=True)


def labels_in(output: Path) -> list[int]:
    with np.load(output / "train.npz", allow_pickle=False) as data:
        return data["y"].tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.output)
