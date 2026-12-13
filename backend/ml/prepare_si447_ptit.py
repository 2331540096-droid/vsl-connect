"""Download one representative per PTIT group whose label name matches SI447."""

import argparse
import hashlib
import json
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from ml.inventory_dataset import read_csv, write_csv

REVISION = "0d9b9f8beca8240140eaf1209e96f2f0c29790ca"
SOURCE = f"https://huggingface.co/datasets/Ytyx1994/vsl-islr-data/resolve/{REVISION}"


def normalized_label(label: str) -> str:
    return unicodedata.normalize("NFC", " ".join(label.casefold().replace("_", " ").split()))


def fetch(name: str, destination: Path, checksum: str | None = None) -> Path:
    if destination.exists() and (
        checksum is None or hashlib.md5(destination.read_bytes()).hexdigest() == checksum
    ):
        return destination
    for attempt in range(3):
        try:
            with urlopen(f"{SOURCE}/{quote(name)}", timeout=25) as response:
                content = response.read()
            if checksum and hashlib.md5(content).hexdigest() != checksum:
                raise ValueError(f"PTIT checksum mismatch for {name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = destination.with_suffix(".tmp")
            staged.write_bytes(content)
            staged.replace(destination)
            return destination
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise AssertionError("Download retry loop exited unexpectedly")


def run(official_path: Path, raw: Path, output: Path) -> None:
    official = read_csv(official_path)
    train_labels = {row["Meaning"] for row in official if row["split"] == "train"}
    label_map = {normalized_label(label): label for label in train_labels}
    if len(label_map) != 447:
        raise ValueError("Expected 447 unambiguous SI447 labels")
    source_rows = read_csv(fetch("manifest.csv", raw / "manifest.csv"))
    matches = [row for row in source_rows if normalized_label(row["label"]) in label_map]
    representatives = {}
    for row in sorted(matches, key=lambda item: (item["has_dup"] == "True", int(item["idx"]))):
        previous = representatives.setdefault(row["group_id"], row)
        if row["label_id"] != previous["label_id"]:
            raise ValueError(f"Conflicting labels in group {row['group_id']}")

    def download(row: dict) -> dict:
        uid = f"ptit_{row['idx']}"
        video = fetch(row["path"], raw / "videos" / f"{uid}.mp4", row["md5"])
        return {
            "ID_video": uid,
            "Meaning": label_map[normalized_label(row["label"])],
            "split": "train",
            "video_path": str(video.resolve()),
            "ptit_path": row["path"],
            "group_id": row["group_id"],
            "md5": row["md5"],
            "content_frame_indices": row["content_frame_indices"],
        }

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, row in enumerate(pool.map(download, representatives.values()), 1):
            rows.append(row)
            if done % 25 == 0 or done == len(representatives):
                print(f"{done}/{len(representatives)} PTIT videos retrieved", flush=True)
    write_csv(output / "candidates.csv", rows, list(rows[0]))
    summary = {
        "source_revision": REVISION,
        "official_manifest_sha256": hashlib.sha256(official_path.read_bytes()).hexdigest(),
        "rows_with_same_name": len(matches),
        "review_candidates": len(rows),
        "candidate_counts_by_label": dict(Counter(row["Meaning"] for row in rows)),
    }
    (output / "candidates.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.official, args.raw, args.output)
