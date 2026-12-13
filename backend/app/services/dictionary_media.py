import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import HTTPException, UploadFile
from imageio_ffmpeg import get_ffmpeg_exe
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings

MEDIA_PREFIX = "/vocabulary/media/"
MEDIA_NAME = re.compile(r"(?:ptit-\d{3}|upload-[a-f0-9]{32})\.(?:mp4|jpg)")
VIDEO_FORMATS = {".mp4": "mov", ".mov": "mov", ".webm": "matroska"}


def encode_video(source: Path, demuxer: str, video: Path, poster: Path) -> None:
    command = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    try:
        subprocess.run(
            [
                *command,
                "-protocol_whitelist",
                "file,pipe",
                "-f",
                demuxer,
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-map_metadata",
                "-1",
                "-vf",
                "scale='min(720,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:"
                "force_divisible_by=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-threads",
                "1",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        subprocess.run(
            [*command, "-i", str(video), "-frames:v", "1", str(poster)],
            check=True,
            capture_output=True,
            timeout=15,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(
            status_code=422, detail="Không đọc được video. Hãy thử tệp MP4 hoặc WebM khác."
        ) from exc
    if not video.is_file() or not poster.is_file():
        raise HTTPException(status_code=422, detail="Tệp gửi lên không có khung hình video.")


async def save_dictionary_video(upload: UploadFile, directory: Path) -> tuple[Path, Path]:
    try:
        suffix = Path(upload.filename or "").suffix.lower()
        demuxer = VIDEO_FORMATS.get(suffix)
        if not demuxer:
            raise HTTPException(status_code=415, detail="Chỉ nhận video MP4, WebM hoặc MOV.")
        limit_mb = get_settings().max_video_mb
        limit = limit_mb * 1024 * 1024
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="pending-", dir=directory) as scratch:
            source = Path(scratch) / f"source{suffix}"
            size = 0
            with source.open("wb") as handle:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(status_code=413, detail=f"Video tối đa {limit_mb} MB.")
                    handle.write(chunk)
            if not size:
                raise HTTPException(status_code=422, detail="Tệp video rỗng.")
            with source.open("rb") as handle:
                header = handle.read(12)
            valid = (
                header.startswith(b"\x1a\x45\xdf\xa3")
                if demuxer == "matroska"
                else (header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"})
            )
            if not valid:
                raise HTTPException(status_code=422, detail="Tệp không đúng định dạng video.")

            staged_video = Path(scratch) / "sample.mp4"
            staged_poster = Path(scratch) / "sample.jpg"
            await run_in_threadpool(encode_video, source, demuxer, staged_video, staged_poster)
            video = directory / f"upload-{uuid4().hex}.mp4"
            poster = video.with_suffix(".jpg")
            staged_video.replace(video)
            try:
                staged_poster.replace(poster)
            except OSError:
                video.unlink(missing_ok=True)
                raise
            return video, poster
    finally:
        await upload.close()
