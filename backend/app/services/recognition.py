import json
from pathlib import Path
from time import perf_counter

from app.core.config import get_settings
from app.schemas import RecognitionResponse


class RecognitionService:
    """Loads only complete, explicitly versioned model artifacts.

    Expected artifact directory: manifest.json, model.pt, labels.json and
    preprocessing.json. Incomplete artifacts are never treated as a model.
    """

    def __init__(self) -> None:
        self.artifact_dir = Path(get_settings().model_artifact_path)

    def manifest(self) -> dict | None:
        manifest_path = self.artifact_dir / "manifest.json"
        required = ["model.pt", "labels.json", "preprocessing.json"]
        if not manifest_path.is_file() or any(
            not (self.artifact_dir / name).is_file() for name in required
        ):
            return None
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def predict(self, _video_path: Path) -> RecognitionResponse:
        started = perf_counter()
        manifest = self.manifest()
        if manifest is None:
            return RecognitionResponse(
                status="model_unavailable",
                message=(
                    "Mô hình nhận diện thật chưa được cài đặt. "
                    "Bạn vẫn có thể nhập nội dung bằng bàn phím."
                ),
                inference_ms=round((perf_counter() - started) * 1000),
            )

        # Giai đoạn 2 sẽ thay nhánh này bằng MediaPipe + PyTorch loader.
        # Không trả dự đoán ngẫu nhiên khi artifact chưa được tích hợp đầy đủ.
        return RecognitionResponse(
            status="model_unavailable",
            model_version=str(manifest.get("version", "unknown")),
            message="Artifact đã được phát hiện nhưng bộ chạy inference chưa được kích hoạt.",
            inference_ms=round((perf_counter() - started) * 1000),
        )


recognition_service = RecognitionService()
