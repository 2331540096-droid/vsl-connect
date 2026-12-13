"""Export the reviewed camera corpus with one explicit split per participant."""

import argparse
import hashlib
import json
from pathlib import Path

from app.api.collection import COLLECTION_ROOT, records, selection
from ml.inventory_dataset import SPLITS, write_csv

CAPTURE_FIELDS = ("session", "device", "lighting", "distance", "kind", "sha256")
FIELDS = [
    "ID_video",
    "Meaning",
    "Duration (s)",
    "split",
    "Signer",
    "video_path",
    *CAPTURE_FIELDS,
]


def export(root: Path, splits_path: Path, output: Path) -> None:
    clips = list(records(root))
    if not clips:
        raise ValueError("No saved camera clips found.")
    mapping = json.loads(splits_path.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict) or any(split not in SPLITS for split in mapping.values()):
        raise ValueError("The signer mapping must contain train, val or test per signer.")
    missing = {clip["signer"] for clip in clips} - mapping.keys()
    if missing:
        raise ValueError(f"Missing signer assignments: {', '.join(sorted(missing))}")
    labels = set(selection()["labels"])
    groups = {"signs": [], "no_sign": [], "out_of_vocabulary": []}
    seen = set()
    for clip in clips:
        path = root / clip["clip_id"] / clip["filename"]
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != clip["sha256"]:
            raise ValueError(f"Changed video: {clip['clip_id']}")
        if checksum in seen:
            raise ValueError(f"Duplicate recording: {clip['clip_id']}")
        seen.add(checksum)
        group = "signs" if clip["kind"] == "in_vocab" else clip["kind"]
        label = clip["label"]
        if group == "signs" and label not in labels:
            raise ValueError(f"Label absent from current vocabulary: {label}")
        groups[group].append(
            {
                "ID_video": f"camera-{clip['clip_id']}",
                "Meaning": label,
                "Duration (s)": clip["duration_seconds"],
                "split": mapping[clip["signer"]],
                "Signer": f"camera:{clip['signer']}",
                "video_path": str(path.resolve()),
                **{key: clip[key] for key in CAPTURE_FIELDS},
            }
        )
    for name, rows in groups.items():
        write_csv(output / f"{name}.csv", rows, FIELDS)
        print(f"{name}: {len(rows)} clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=COLLECTION_ROOT)
    parser.add_argument("--signer-splits", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.root, args.signer_splits, args.output_dir)
