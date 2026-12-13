"""Evaluate one practice attempt with the PTIT checkpoint."""

import logging
import math
from pathlib import Path
from threading import Lock
from unicodedata import normalize

from app.core.config import get_settings
from app.schemas import PracticeResponse

logger = logging.getLogger(__name__)
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.12


class ClipError(ValueError):
    pass


def label_key(text: str) -> str:
    return normalize("NFC", text).strip().casefold()


def classify(scores, labels: list[str], target: str) -> PracticeResponse:
    winner, runner = sorted(range(len(scores)), key=lambda index: -scores[index])[:2]
    if scores[winner] < MIN_CONFIDENCE or scores[winner] - scores[runner] < MIN_MARGIN:
        return PracticeResponse(
            status="retry",
            target_label=target,
            message="Model chưa chắc. Hãy xem lại video mẫu rồi thử thêm một lần.",
        )
    recognized = labels[winner]
    correct = label_key(recognized) == label_key(target)
    return PracticeResponse(
        status="correct" if correct else "incorrect",
        target_label=target,
        recognized_label=recognized,
        message=(
            f"Đúng rồi! Model nhận ra ký hiệu “{target}”."
            if correct
            else f"Chưa khớp. Model nhận ra “{recognized}” trong lượt này."
        ),
    )


def clip_frames(path: Path, maximum_seconds: float) -> list:
    import cv2

    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if math.isfinite(fps) and 1 <= fps <= 120 else 30
    frames = []
    # Decode at most the configured duration and keep only bounded-size frames in memory.
    frame_limit = math.ceil(maximum_seconds * fps) + 2
    try:
        for _ in range(frame_limit + 1):
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            ratio = 224 / max(height, width)
            resized = cv2.resize(
                frame, (max(1, round(width * ratio)), max(1, round(height * ratio)))
            )
            gap_y, gap_x = 224 - resized.shape[0], 224 - resized.shape[1]
            frames.append(
                cv2.copyMakeBorder(
                    resized,
                    gap_y // 2,
                    gap_y - gap_y // 2,
                    gap_x // 2,
                    gap_x - gap_x // 2,
                    cv2.BORDER_CONSTANT,
                )
            )
    finally:
        capture.release()
    if len(frames) > frame_limit:
        raise ClipError("Clip quá dài. Hãy thử với một ký hiệu trong vài giây.")
    if len(frames) < 6:
        raise ClipError("Clip quá ngắn hoặc không đọc được. Hãy quay lại.")
    return frames


def extract_landmarks(path: Path, detector_path: Path, maximum_seconds: float):
    import cv2
    import mediapipe as mp
    import numpy as np

    from ml.prepare_ptit_full import FRAMES, unpack_landmarks

    frames = clip_frames(path, maximum_seconds)
    selected = np.linspace(0, len(frames) - 1, min(FRAMES, len(frames)), dtype=int)
    columns = {}
    for name, size in (("pose", 33), ("left_hand", 21), ("right_hand", 21)):
        columns[f"{name}_pts"] = np.zeros((len(selected), size, 3), dtype=np.float32)
        columns[f"{name}_conf"] = np.zeros((len(selected), size), dtype=np.float32)
    options = mp.tasks.vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(detector_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
    )
    with mp.tasks.vision.HolisticLandmarker.create_from_options(options) as detector:
        for index, frame_index in enumerate(selected):
            rgb = cv2.cvtColor(frames[frame_index], cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # MediaPipe 0.10.21's result builder can abort the process on empty hand packets.
            # Inspect their presence before reading the graph outputs.
            packets = detector._process_video_data(
                {"image_in": mp.packet_creator.create_image(image).at(index * 33_000)}
            )
            for name in ("pose", "left_hand", "right_hand"):
                packet = packets.get(f"{name}_landmarks")
                if packet is None or packet.is_empty():
                    continue
                points = mp.packet_getter.get_proto(packet).landmark
                columns[f"{name}_pts"][index] = [(p.x, p.y, p.z) for p in points]
                columns[f"{name}_conf"][index] = (
                    [p.visibility for p in points] if name == "pose" else 1
                )
    visible_hands = (columns["left_hand_conf"][:, 0] > 0) | (columns["right_hand_conf"][:, 0] > 0)
    if visible_hands.sum() < 4 or not columns["pose_conf"].any():
        raise ClipError("Chưa thấy rõ tay và vai. Đặt phần thân trên trong khung rồi quay lại.")
    features, _ = unpack_landmarks(columns)
    return features


class PracticeService:
    def __init__(self) -> None:
        self._lock = Lock()
        self._checkpoint = None

    def _model(self, path: Path):
        import torch

        from ml.prepare_ptit_full import VERSION
        from ml.train_si447_signbert_transfer import LandmarkTransformer

        stamp = (path, path.stat().st_mtime_ns)
        with self._lock:
            if self._checkpoint is None or self._checkpoint[0] != stamp:
                torch.set_num_threads(min(torch.get_num_threads(), 4))
                state = torch.load(path, map_location="cpu", weights_only=True)
                if state["feature_version"] != VERSION:
                    raise ValueError("PTIT checkpoint preprocessing version mismatch")
                model = LandmarkTransformer(**state["config"])
                model.load_state_dict(state["model"], strict=True)
                labels = [normalize("NFC", label) for label in state["labels"]]
                self._checkpoint = (stamp, model.eval(), labels, state["mean"], state["std"])
            return self._checkpoint[1:]

    def evaluate(self, path: Path, target_label: str) -> PracticeResponse:
        settings = get_settings()
        directory = Path(settings.practice_model_path)
        detector = directory / "holistic_landmarker.task"
        checkpoint = directory / "model.pt"
        if not detector.is_file() or not checkpoint.is_file():
            return PracticeResponse(
                status="model_unavailable",
                target_label=target_label,
                message="Model luyện ký hiệu chưa sẵn sàng.",
            )
        try:
            import numpy as np
            import torch

            from ml.train_si447_lstm import add_local_hands

            model, labels, mean, std = self._model(checkpoint)
            target = next(
                (label for label in labels if label_key(label) == label_key(target_label)), None
            )
            if target is None:
                raise ClipError("Ký hiệu này chưa có trong bộ luyện tập PTIT.")
            sequence = extract_landmarks(path, detector, settings.max_video_seconds)
            features = add_local_hands(sequence[None])
            inputs = np.clip((features - mean.numpy()) / std.numpy(), -8, 8)
            with torch.inference_mode():
                scores = model(torch.from_numpy(inputs)).softmax(dim=1)[0].tolist()
            return classify(scores, labels, target)
        except ClipError as exc:
            return PracticeResponse(status="retry", target_label=target_label, message=str(exc))
        except (OSError, ValueError, RuntimeError, KeyError, ImportError):
            logger.exception("PTIT practice inference failed")
            return PracticeResponse(
                status="model_unavailable",
                target_label=target_label,
                message="Model luyện ký hiệu chưa xử lý được clip. Hãy thử lại sau.",
            )


practice_service = PracticeService()
