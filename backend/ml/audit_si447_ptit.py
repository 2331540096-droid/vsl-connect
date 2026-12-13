"""Review PTIT/SI447 label pairs and extract vetted training-only clips."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ml import extract_si447_landmarks as landmarks
from ml.extract_features import extract_video, sample_indices
from ml.inventory_dataset import read_csv, write_csv

FRAMES = 32
MIN_DETECTION = 0.5


def frames_at(row: dict, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(row["video_path"], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    content = row.get("content_frame_indices")
    indices = json.loads(content) if content else range(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    marks = {indices[index] for index in sample_indices(len(indices), count)}
    frames = []
    try:
        index = 0
        while marks and capture.grab():
            if index in marks:
                ok, frame = capture.retrieve()
                if ok:
                    frames.append(frame)
                marks.remove(index)
            index += 1
    finally:
        capture.release()
    return frames


def grouped(rows: list[dict]) -> dict[str, list[dict]]:
    result = defaultdict(list)
    for row in rows:
        result[row["Meaning"]].append(row)
    return result


def review_sheets(official: list[dict], candidates: list[dict], output: Path) -> None:
    references = grouped([row for row in official if row["split"] == "train"])
    output.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("arial.ttf", 18)
    for index, (label, clips) in enumerate(sorted(grouped(candidates).items()), 1):
        by_signer = {}
        for row in references[label]:
            by_signer.setdefault(row["Signer"], row)
        reference = list(by_signer.values())[:3]
        examples = [clips[i] for i in sorted(sample_indices(len(clips), 5))]
        rows = [*reference, *examples]
        sheet = Image.new("RGB", (1080, 44 + len(rows) * 119), "#f1f5f9")
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (12, 10),
            f"{index:02d} · {label}   |   PTIT: {len(clips)} nhóm",
            fill="#0f172a",
            font=font,
        )
        for offset, row in enumerate(rows):
            y = 44 + offset * 119
            name = ("SI447 " if offset < len(reference) else "PTIT ") + row["ID_video"]
            draw.text((10, y + 42), name, fill="#0f172a", font=font)
            for frame_index, frame in enumerate(frames_at(row, 6)):
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                thumb = ImageOps.contain(rgb, (150, 114))
                left = 150 + frame_index * 153 + (150 - thumb.width) // 2
                sheet.paste(thumb, (left, y + (114 - thumb.height) // 2))
        sheet.save(output / f"{index:02d}.jpg", quality=88)
        print(f"{index:02d} {label}: {len(reference)} SI447 + {len(examples)} PTIT", flush=True)


def digest(row: dict) -> str:
    with Path(row["video_path"]).open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def fingerprints(row: dict) -> tuple[str, np.ndarray]:
    signatures = []
    for frame in frames_at(row, 6):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        values = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
        signatures.append(values > np.median(values))
    return row["ID_video"], np.asarray(signatures, dtype=bool)


def similar(left: np.ndarray, right: np.ndarray) -> bool:
    # A six-frame whole-image pHash comparison flags re-encoded clips
    # with matching framing and timing. Per-source variants are deduped earlier.
    return left.shape == right.shape == (6, 63) and bool(
        (np.count_nonzero(left != right, axis=1) <= 5).all()
    )


def extract(row: dict) -> tuple[np.ndarray, dict]:
    sequence, quality = extract_video(
        Path(row["video_path"]),
        row["ID_video"],
        landmarks._holistic,
        FRAMES,
        max_edge=landmarks.MAX_EDGE,
        content_frame_indices=json.loads(row["content_frame_indices"]),
    )
    return sequence, asdict(quality)


def audit_and_extract(
    official: list[dict], candidates: list[dict], output: Path, review: dict, workers: int
) -> None:
    approved = {label for label, status in review.items() if status == "include"}
    if set(review) != {row["Meaning"] for row in candidates} or not approved:
        raise ValueError("Each candidate label needs an explicit decision")
    if set(review.values()) - {"include", "exclude"}:
        raise ValueError("Expected review decisions include or exclude")
    selected = [row for row in candidates if row["Meaning"] in approved]
    scope = [row for row in official if row["Meaning"] in approved]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        official_digests = set(pool.map(digest, official))
        official_signatures = dict(pool.map(fingerprints, scope))
        candidate_signatures = dict(pool.map(fingerprints, selected))
    official_per_label = {
        label: [(row["ID_video"], official_signatures[row["ID_video"]]) for row in rows]
        for label, rows in grouped(scope).items()
    }
    chosen = []
    rejected = []
    seen = set(official_digests)
    for row in selected:
        uid = row["ID_video"]
        if row["md5"] in seen:
            rejected.append({"id": uid, "reason": "identical_file"})
            continue
        signature = candidate_signatures[uid]
        match = next(
            (
                other_id
                for other_id, other in official_per_label[row["Meaning"]]
                if similar(signature, other)
            ),
            None,
        )
        if match:
            rejected.append({"id": uid, "reason": "similar_frames", "match": match})
            continue
        seen.add(row["md5"])
        chosen.append(row)
    print(f"{len(chosen)}/{len(selected)} PTIT clips passed duplicate screening", flush=True)
    rows, sequences, quality_rows = [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=landmarks.worker_init) as pool:
        for done, (row, result) in enumerate(
            zip(chosen, pool.map(extract, chosen, chunksize=2), strict=True), 1
        ):
            sequence, quality = result
            quality_rows.append(quality)
            if (
                quality["status"] == "ok"
                and quality["any_hand_ratio"] >= MIN_DETECTION
                and quality["pose_ratio"] >= MIN_DETECTION
            ):
                rows.append(row)
                sequences.append(sequence)
            else:
                rejected.append({"id": row["ID_video"], "reason": "landmark_quality"})
            if done % 16 == 0 or done == len(chosen):
                print(f"{done}/{len(chosen)} PTIT clips processed, {len(rows)} usable", flush=True)
    if not rows:
        raise ValueError("No PTIT clips passed feature extraction")
    write_csv(output / "train.csv", rows, list(rows[0]))
    report = {
        "review": review,
        "review_type": "Visual spot check of SI447 train and five PTIT representatives per label",
        "exact_check_official_clips": len(official),
        "phash_check_official_clips_in_matched_labels": len(scope),
        "signer_metadata": "Not provided by PTIT",
        "minimum_pose_and_any_hand_ratio": MIN_DETECTION,
        "rejected_after_review": rejected,
        "admitted_by_label": dict(Counter(row["Meaning"] for row in rows)),
        "quality": quality_rows,
    }
    (output / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    target = output / "train_landmarks_32.npz"
    staged = target.with_suffix(".tmp")
    with staged.open("wb") as handle:
        np.savez_compressed(
            handle,
            X=np.stack(sequences),
            labels=[row["Meaning"] for row in rows],
            video_ids=[row["ID_video"] for row in rows],
            feature_version=landmarks.feature_version(FRAMES),
            manifest_sha256=hashlib.sha256((output / "train.csv").read_bytes()).hexdigest(),
        )
    staged.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sheets", action="store_true")
    mode.add_argument("--review", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    official = read_csv(args.official)
    candidates = read_csv(args.work / "candidates.csv")
    if args.sheets:
        review_sheets(official, candidates, args.work / "review")
    else:
        review = json.loads(args.review.read_text(encoding="utf-8-sig"))
        audit_and_extract(official, candidates, args.work, review, args.workers)
