from datetime import datetime
from typing import Annotated, Literal
from unicodedata import normalize
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.services.dictionary_media import MEDIA_NAME, MEDIA_PREFIX


class UserCreate(BaseModel):
    email: EmailStr
    display_name: str = Field(min_length=2, max_length=100)
    password: str = Field(min_length=8, max_length=128)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    email: EmailStr
    display_name: str
    role: str
    is_active: bool


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserRead


class VocabularyCreate(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    display_text: str = Field(min_length=1, max_length=255)
    description: str = ""
    region: str | None = Field(default=None, max_length=50)
    video_url: str | None = Field(default=None, max_length=500)
    is_quick_phrase: bool = False
    is_active: bool = True


class VocabularyRead(VocabularyCreate):
    model_config = ConfigDict(from_attributes=True)
    id: int
    practice_steps: list[str] = Field(default_factory=list)
    practice_supported: bool = False


class VocabularyWrite(VocabularyCreate):
    model_config = ConfigDict(str_strip_whitespace=True)
    description: str = Field(default="", max_length=4000)
    practice_steps: list[Annotated[str, Field(min_length=1, max_length=500)]] | None = Field(
        default=None, max_length=20
    )

    @field_validator("label", "display_text")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        return normalize("NFC", value)

    @field_validator("video_url")
    @classmethod
    def validate_video_url(cls, value: str | None) -> str | None:
        if not value:
            return None
        if value.startswith(MEDIA_PREFIX):
            if MEDIA_NAME.fullmatch(value.removeprefix(MEDIA_PREFIX)) and value.endswith(".mp4"):
                return value
            raise ValueError("Đường dẫn video nội bộ không hợp lệ.")
        url = urlsplit(value)
        if url.scheme not in {"https", "http"} or not url.hostname:
            raise ValueError("Đường dẫn video phải bắt đầu bằng https:// hoặc http://.")
        return value


class VocabularyVisibility(BaseModel):
    is_active: bool


class ConversationCreate(BaseModel):
    title: str = Field(default="Cuộc hội thoại", min_length=1, max_length=150)
    save_enabled: bool = True


class TurnCreate(BaseModel):
    source: Literal["sign", "speech", "typed", "quick_phrase"]
    raw_text: str = ""
    final_text: str = Field(min_length=1, max_length=2000)
    confidence: float | None = Field(default=None, ge=0, le=1)
    model_version: str | None = Field(default=None, max_length=100)
    latency_ms: int | None = Field(default=None, ge=0)


class TurnRead(TurnCreate):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    save_enabled: bool
    created_at: datetime
    updated_at: datetime
    turns: list[TurnRead] = []


class FeedbackCreate(BaseModel):
    turn_id: int | None = None
    predicted_label: str = Field(min_length=1, max_length=100)
    corrected_label: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=1000)
    video_consent: bool = False


class FeedbackRead(FeedbackCreate):
    model_config = ConfigDict(from_attributes=True)
    id: int
    status: str
    video_path: str | None
    created_at: datetime


class RecognitionResponse(BaseModel):
    status: Literal["recognized", "uncertain", "rejected", "model_unavailable"]
    label: str | None = None
    display_text: str | None = None
    confidence: float | None = None
    alternatives: list[dict[str, str | float]] = []
    model_version: str | None = None
    inference_ms: int | None = None
    message: str


class PracticeResponse(BaseModel):
    status: Literal["correct", "incorrect", "retry", "model_unavailable"]
    target_label: str
    recognized_label: str | None = None
    message: str


class AdminStats(BaseModel):
    users: int
    conversations: int
    turns: int
    feedback_pending: int
    vocabulary_active: int
    active_model: str | None
