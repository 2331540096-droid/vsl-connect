"""Reconcile official VieSign protocols without assigning labels to raw-only videos."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ml.inventory_dataset import SPLITS, build_video_index, read_csv, write_csv

SI = "split_signer_independent"
OFFICIAL = {
    "si447": (447, (2344, 1021, 887)),
    "viesign1182": (1182, (4154, 1755, 1755)),
}


def file_groups(archive: Path, videos: dict[str, Path], ids: set[str]) -> list[list[str]]:
    candidates = defaultdict(list)
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = Path(entry.filename)
            if path.stem in ids and path.suffix.lower() == videos[path.stem].suffix.lower():
                candidates[entry.CRC, entry.file_size].append(path.stem)
    groups = []
    for ids_with_same_crc in candidates.values():
        if len(ids_with_same_crc) < 2:
            continue
        hashes = defaultdict(list)
        for video_id in ids_with_same_crc:
            checksum = hashlib.sha256(videos[video_id].read_bytes()).hexdigest()
            hashes[checksum].append(video_id)
        groups.extend(group for group in hashes.values() if len(group) > 1)
    return groups


def check_protocol(name: str, rows: list[dict], duplicates: list[list[str]]) -> dict:
    label_count, expected = OFFICIAL[name]
    by_id = {row["ID_video"]: row["split"] for row in rows}
    distribution = Counter(by_id.values())
    labels = {row["Meaning"] for row in rows}
    if len(labels) != label_count or tuple(distribution[s] for s in SPLITS) != expected:
        raise ValueError(f"Unexpected full benchmark size for {name}: {distribution}")
    signers = {}
    label_coverage = {}
    for split in SPLITS:
        partition = [r for r in rows if r["split"] == split]
        signers[split] = {r["Signer"] for r in partition}
        label_coverage[split] = len({r["Meaning"] for r in partition})
    overlaps = {f"{a}_{b}": len(signers[a] & signers[b]) for a, b in combinations(SPLITS, 2)}
    if name == "si447" and (any(overlaps.values()) or set(label_coverage.values()) != {447}):
        raise ValueError("VieSign-SI447 fails signer separation or label coverage")
    cross_split = [
        {video_id: by_id[video_id] for video_id in group if video_id in by_id}
        for group in duplicates
        if len({by_id[video_id] for video_id in group if video_id in by_id}) > 1
    ]
    return {
        "videos": len(rows),
        "labels": len(labels),
        "split_counts": dict(distribution),
        "signers_per_split": {split: len(ids) for split, ids in signers.items()},
        "labels_per_split": label_coverage,
        "signer_overlap": overlaps,
        "exact_duplicate_groups_crossing_split": cross_split,
    }


def prepare(root: Path, archive: Path, output: Path) -> dict:
    index = build_video_index(root / "video_raw")
    rows = read_csv(root / "ISLR_447_all_rows.csv")
    filtered = read_csv(root / "ISLR_447classes_4252videos.csv")
    ids = {r["ID_video"] for r in rows}
    if len(ids) != len(rows) or ids - index.keys() or any(not r["Signer"].strip() for r in rows):
        raise ValueError("Duplicate/missing IDs or missing signers in labeled manifest")
    projection = {
        (r["ID_video"], r["Meaning"], r["Signer"], r[SI]) for r in rows if r[SI] != "excluded"
    }
    filtered_projection = {
        (r["ID_video"], r["Meaning"], r["Signer"], r.get(SI) or r["split"]) for r in filtered
    }
    if len(filtered) != len(filtered_projection) or projection != filtered_projection:
        raise ValueError("Filtered manifest differs from canonical signer-independent split")

    combined = [
        {
            "ID_video": row["ID_video"],
            "Meaning": row["Meaning"],
            "Signer": row["Signer"],
            "Duration (s)": row["Duration (s)"],
            "split": "val" if row["split"] == "valid" else row["split"],
            SI: row[SI],
            "video_path": str(index[row["ID_video"]].resolve()),
        }
        for row in rows
    ]
    si_rows = [{**r, "split": r[SI]} for r in combined if r[SI] in SPLITS]
    duplicates = file_groups(archive, index, ids)
    summary = {
        "raw_video_files": len(index),
        "raw_videos_without_label_manifest_row": len(index.keys() - ids),
        "exact_duplicate_groups": len(duplicates),
        "protocols": {
            "si447": check_protocol("si447", si_rows, duplicates),
            "viesign1182": check_protocol("viesign1182", combined, duplicates),
        },
    }
    for name, manifest in (("viesign1182", combined), ("si447", si_rows)):
        write_csv(output / f"{name}.csv", manifest, list(combined[0]))
    (output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.dataset_root, args.archive, args.output)
    for protocol in result["protocols"].values():
        groups = protocol["exact_duplicate_groups_crossing_split"]
        protocol["exact_duplicate_groups_crossing_split"] = len(groups)
    print(json.dumps(result, indent=2))
