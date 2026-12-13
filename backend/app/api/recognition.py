import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.schemas import PracticeResponse, RecognitionResponse
from app.services.practice import practice_service
from app.services.recognition import recognition_service

router = APIRouter(prefix="/recognition", tags=["recognition"])
ALLOWED_CONTENT_TYPES = {"video/webm", "video/mp4", "video/quicktime"}
ALLOWED_SUFFIXES = {".webm", ".mp4", ".mov"}


@asynccontextmanager
async def temporary_clip(video: UploadFile, duration_seconds: float | None):
    settings = get_settings()
    suffix = Path(video.filename or "").suffix.lower()
    content_type = (video.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES or suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ video WebM, MP4 hoặc MOV.")
    if duration_seconds is not None and not 0 < duration_seconds <= settings.max_video_seconds:
        raise HTTPException(
            status_code=422,
            detail=f"Clip phải dài tối đa {settings.max_video_seconds:g} giây.",
        )

    max_bytes = settings.max_video_mb * 1024 * 1024
    tmp_path: Path | None = None
    size = 0
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video vượt quá giới hạn {settings.max_video_mb} MB.",
                    )
                tmp.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="Video rỗng.")
        yield tmp_path
    finally:
        await video.close()
        if tmp_path and tmp_path.exists():
            os.unlink(tmp_path)


@router.post("/predict", response_model=RecognitionResponse)
async def predict(
    video: Annotated[UploadFile, File(description="Một clip chứa một ký hiệu")],
    duration_seconds: Annotated[float | None, Form()] = None,
) -> RecognitionResponse:
    async with temporary_clip(video, duration_seconds) as path:
        return await run_in_threadpool(recognition_service.predict, path)


@router.post("/practice", response_model=PracticeResponse)
async def practice(
    video: Annotated[UploadFile, File(description="Một lần tập ký hiệu")],
    target_label: Annotated[str, Form(min_length=1, max_length=100)],
    duration_seconds: Annotated[float | None, Form()] = None,
) -> PracticeResponse:
    async with temporary_clip(video, duration_seconds) as path:
        return await run_in_threadpool(practice_service.evaluate, path, target_label)
