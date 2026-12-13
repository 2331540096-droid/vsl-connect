"""Select extra VieSign clips exclusively from the official SI447 training signers."""

import argparse
import hashlib
import json
from pathlib import Path

from ml.inventory_dataset import read_csv, write_csv
from ml.prepare_viesign import SI, file_groups

AUX_CLIPS = 1890
AUX_CLASSES = 516


def prepare(directory: Path, archive: Path) -> None:
    official_path = directory / "si447.csv"
    original_path = directory / "viesign1182.csv"
    official, original = read_csv(official_path), read_csv(original_path)
    train_signers = {row["Signer"] for row in official if row["split"] == "train"}
    held_out = {row["ID_video"] for row in official if row["split"] != "train"}
    held_out_signers = {row["Signer"] for row in official if row["ID_video"] in held_out}
    if len(train_signers) != 25 or len(held_out) != 1908 or train_signers & held_out_signers:
        raise ValueError("Expected the original signer-independent SI447 partitions")

    candidates = [
        row for row in original if row[SI] == "excluded" and row["Signer"] in train_signers
    ]
    candidate_ids = {row["ID_video"] for row in candidates}
    official_ids = {row["ID_video"] for row in official}
    if len(candidate_ids) != len(candidates) or candidate_ids & official_ids:
        raise ValueError("Auxiliary selection contains duplicate or official SI447 IDs")
    videos = {row["ID_video"]: Path(row["video_path"]) for row in original}
    duplicate_groups = file_groups(archive, videos, candidate_ids | held_out)
    leaked = {vid for group in duplicate_groups if held_out.intersection(group) for vid in group}
    rows = [{**row, "split": "train"} for row in candidates if row["ID_video"] not in leaked]
    labels = {row["Meaning"] for row in rows}
    if (
        len(rows) != AUX_CLIPS
        or len(labels) != AUX_CLASSES
        or labels & {row["Meaning"] for row in official}
    ):
        raise ValueError("Auxiliary selection differs from the audited 1,890 clips / 516 labels")

    output = directory / "si447_aux_train.csv"
    write_csv(output, rows, list(rows[0]))
    audit = {
        "official_manifest_sha256": hashlib.sha256(official_path.read_bytes()).hexdigest(),
        "aux_manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "aux_clips": len(rows),
        "aux_classes": len(labels),
        "aux_signers": len({row["Signer"] for row in rows}),
        "removed_exact_duplicates_with_held_out": len(candidate_ids & leaked),
    }
    (directory / "si447_aux_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data, args.archive)
