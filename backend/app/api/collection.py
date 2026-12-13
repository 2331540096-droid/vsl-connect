"""Private camera research collection. The metadata file commits each clip."""

import hashlib
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.api.dependencies import AdminUser
from app.core.config import BACKEND_DIR

router = APIRouter(prefix="/collection", tags=["collection"])
COLLECTION_ROOT = BACKEND_DIR / "data" / "collection"
LABEL_CONFIG = BACKEND_DIR / "ml" / "configs" / "selected_labels_v0.json"
MAX_BYTES = 12 * 1024 * 1024
MIN_SECONDS = 1
MAX_SECONDS = 8
MIME_EXTENSIONS = {"video/webm": "webm", "video/mp4": "mp4"}
CODE = r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$"
SampleKind = Literal["in_vocab", "no_sign", "out_of_vocabulary"]


class Capture(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    clip_id: UUID
    kind: SampleKind
    label: str = Field(max_length=100)
    signer: str = Field(min_length=2, max_length=32, pattern=CODE)
    session: str = Field(min_length=2, max_length=32, pattern=CODE)
    device: Literal["laptop", "phone", "other"]
    lighting: Literal["normal", "dim", "bright"]
    distance: Literal["near", "normal", "far"]
    duration_seconds: float = Field(ge=MIN_SECONDS, le=MAX_SECONDS, allow_inf_nan=False)
    consent: Literal[True]


def selection() -> dict:
    return json.loads(LABEL_CONFIG.read_text(encoding="utf-8"))


def records(root: Path):
    for path in sorted(root.glob("*/metadata.json")):
        yield json.loads(path.read_text(encoding="utf-8"))


def label_key(value: str) -> str:
    value = unicodedata.normalize("NFC", value).casefold()
    return " ".join(value.replace("_", " ").split())


@router.get("")
def collection_status(_admin: AdminUser) -> dict:
    counts = dict.fromkeys(selection()["labels"], 0)
    negatives = {"no_sign": 0, "out_of_vocabulary": 0}
    for record in records(COLLECTION_ROOT):
        if record["kind"] == "in_vocab":
            label = record["label"]
            if label in counts:
                counts[label] += 1
        else:
            negatives[record["kind"]] += 1
    return {
        "counts": counts,
        "negatives": negatives,
        "max_bytes": MAX_BYTES,
        "min_seconds": MIN_SECONDS,
        "max_seconds": MAX_SECONDS,
    }


@router.post("/clips", status_code=201)
def save_clip(
    _admin: AdminUser,
    metadata: Annotated[str, Form(max_length=2048)],
    video: Annotated[UploadFile, File()],
) -> dict:
    try:
        capture = Capture.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(422, "Thông tin clip chưa hợp lệ hoặc chưa có đồng ý.") from exc

    selected = selection()
    known = {label_key(label): label for label in selected["labels"]}
    key = label_key(capture.label)
    if capture.kind == "in_vocab" and key in known:
        capture.label = known[key]
    elif capture.kind == "no_sign" and not key:
        capture.label = "no_sign"
    elif capture.kind != "out_of_vocabulary" or not key or key in known:
        raise HTTPException(422, "Nhãn không phù hợp với nhóm clip đã chọn.")

    capture.signer = capture.signer.upper()
    capture.session = capture.session.upper()
    mime = (video.content_type or "").partition(";")[0].lower()
    extension = MIME_EXTENSIONS.get(mime)
    if extension is None:
        raise HTTPException(415, "Camera cần ghi ở định dạng WebM hoặc MP4.")
    data = video.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Clip vượt quá 12 MiB.")
    valid_header = (
        data.startswith(b"\x1a\x45\xdf\xa3") if extension == "webm" else data[4:8] == b"ftyp"
    )
    if not valid_header:
        raise HTTPException(422, "Clip rỗng hoặc sai định dạng. Hãy quay lại.")

    folder = COLLECTION_ROOT / str(capture.clip_id)
    video_file = folder / f"clip.{extension}"
    metadata_file = folder / "metadata.json"
    record = {
        **capture.model_dump(mode="json"),
        "consent_version": "camera-research-v1",
        "vocabulary_version": selected["version"],
        "recorded_at": datetime.now(UTC).isoformat(),
        "filename": video_file.name,
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    COLLECTION_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError as exc:
        if metadata_file.is_file():
            saved = json.loads(metadata_file.read_text(encoding="utf-8"))
            comparable = {key: value for key, value in record.items() if key != "recorded_at"}
            if all(saved.get(key) == value for key, value in comparable.items()):
                return {"clip_id": str(capture.clip_id)}
        raise HTTPException(409, "Mã clip đang được dùng. Hãy thử lại hoặc quay clip mới.") from exc

    temporary_metadata = folder / "metadata.tmp"
    try:
        video_file.write_bytes(data)
        temporary_metadata.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary_metadata.replace(metadata_file)
    except OSError:
        temporary_metadata.unlink(missing_ok=True)
        video_file.unlink(missing_ok=True)
        folder.rmdir()
        raise
    return {"clip_id": str(capture.clip_id)}
