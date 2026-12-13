"""Prepare one attributed PTIT training example per dictionary entry."""

import hashlib
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from sqlalchemy import select

from app.api.vocabulary import DICTIONARY_MEDIA
from app.core.config import BACKEND_DIR
from app.core.database import Base, SessionLocal, engine
from app.models import Vocabulary
from ml.inventory_dataset import read_csv
from ml.prepare_ptit_full import ARCHIVE_SHA256, nfc

DATA = BACKEND_DIR / "data"
RAW = DATA / "raw" / "ptit_challenge"
PROCESSED = DATA / "processed" / "ptit_full"
SOURCE = (
    "https://huggingface.co/datasets/star092304/ViSignLanguage-Video"
    "/tree/906306d7cc9c684b034bc8e96494ce9a99bc1bfc"
)
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def candidate_lists(labels: list[str], metadata: dict) -> dict:
    ranked = defaultdict(list)
    with np.load(PROCESSED / "train.npz", allow_pickle=False) as data:
        for key, idx, frames in zip(data["keys"], data["y"], data["X"], strict=True):
            row = metadata.get(key)
            if row is None or re.search(r"_\d+\.mp4$", key):
                continue
            if nfc(row["label"]) != labels[idx] or int(row["n_content_frames"]) < 14:
                continue
            pose = frames[:, -3].mean()
            hands = frames[:, -2:].any(axis=1).mean()
            duration = int(row["n_content_frames"]) / max(1.0, float(row["fps"]))
            duration_penalty = min(2, abs(duration - 2.3))
            quality = 3 * hands + pose - 0.18 * duration_penalty
            ranked[int(idx)].append((float(quality), key))
    return {
        idx: [key for _, key in sorted(entries, reverse=True)] for idx, entries in ranked.items()
    }


def previous_sources(catalog_path: Path) -> dict[str, str]:
    if not catalog_path.exists():
        return {}
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    return {entry["label"]: entry["original_clip"] for entry in catalog["entries"]}


def render(
    archive: ZipFile, item, indices: list[int], fps: float, out_dir: Path, stem: str
) -> None:
    with TemporaryDirectory() as scratch:
        source = Path(scratch) / "source.mp4"
        source.write_bytes(archive.read(item))
        capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        selected = set(indices)
        frames = []
        try:
            frame_index = 0
            while capture.grab():
                if frame_index in selected:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"Could not decode frame {frame_index}")
                    frames.append(frame)
                frame_index += 1
        finally:
            capture.release()
    if len(frames) != len(indices):
        raise ValueError("Video and content frame indices disagree")
    height, width = frames[0].shape[:2]
    video = out_dir / f"{stem}.mp4"
    staged = video.with_name(f"{stem}.tmp.mp4")
    rate = float(np.clip(fps, 7, 26))
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            str(rate),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ],
        input=b"".join(frame.tobytes() for frame in frames),
        check=True,
    )
    poster = out_dir / f"{stem}.jpg"
    staged_poster = out_dir / f"{stem}.tmp.jpg"
    if not cv2.imwrite(str(staged_poster), frames[len(frames) // 2]):
        raise OSError(f"Could not write poster for {stem}")
    staged.replace(video)
    staged_poster.replace(poster)


def load_entries(labels: list[str], metadata: dict, previous: dict[str, str]) -> list[dict]:
    archive_path = RAW / "dataset.zip"
    with archive_path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("The archive does not match the attributed PTIT release")
    options = candidate_lists(labels, metadata)
    DICTIONARY_MEDIA.mkdir(parents=True, exist_ok=True)
    entries = []
    with ZipFile(archive_path) as archive:
        originals = {
            nfc(info.filename.removeprefix("dataset/")): info for info in archive.infolist()
        }
        for idx, label in enumerate(labels):
            candidates = options.get(idx, [])
            if not candidates:
                raise ValueError(f"No video for {label}")
            key = previous.get(label)
            if key not in candidates:
                key = candidates[0]
            stem = f"ptit-{idx:03d}"
            render(
                archive,
                originals[key],
                json.loads(metadata[key]["content_frame_indices"]),
                float(metadata[key]["fps"]),
                DICTIONARY_MEDIA,
                stem,
            )
            entries.append(
                {
                    "label": label,
                    "model_label_id": idx,
                    "original_clip": key,
                    "media": f"{stem}.mp4",
                }
            )
            if (idx + 1) % 10 == 0:
                print(f"{idx + 1}/{len(labels)} clips prepared", flush=True)
    return entries


def main() -> None:
    cv2.setNumThreads(1)
    labels = [
        nfc(label) for label in json.loads((PROCESSED / "labels.json").read_text(encoding="utf-8"))
    ]
    if len(labels) != 100 or len(set(labels)) != 100:
        raise ValueError("Expected the 100 unique PTIT model labels")
    manifest = DATA / "raw" / "ptit_vsl_islr" / "manifest.csv"
    metadata = {nfc(row["src_path"]): row for row in read_csv(manifest)}
    catalog_path = DICTIONARY_MEDIA / "catalog.json"
    entries = load_entries(labels, metadata, previous_sources(catalog_path))
    catalog = {
        "dataset": "PTIT AI Challenge / ViSignLanguage-Video",
        "source": SOURCE,
        "declared_license": LICENSE,
        "changes": ["removed blank frames", "removed audio", "MP4 H.264"],
        "entries": entries,
    }
    staged_catalog = catalog_path.with_suffix(".tmp")
    staged_catalog.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    staged_catalog.replace(catalog_path)
    Base.metadata.create_all(bind=engine)
    with SessionLocal.begin() as db:
        known = {nfc(item.label): item for item in db.scalars(select(Vocabulary))}
        for entry in entries:
            label = entry["label"]
            item = known.get(label)
            url = f"/vocabulary/media/{entry['media']}"
            if item is None:
                db.add(Vocabulary(label=label, display_text=label, video_url=url))
            elif item.is_quick_phrase:
                raise ValueError(f"The sign label collides with a quick phrase: {label}")
            elif not item.video_url or item.video_url.startswith("/vocabulary/media/ptit-"):
                item.video_url = url
    print("Imported 100 PTIT signs with dictionary media.", flush=True)


if __name__ == "__main__":
    main()
