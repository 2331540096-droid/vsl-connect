from typing import Annotated
from unicodedata import normalize

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.api import vocabulary
from app.api.dependencies import AdminUser, DbSession
from app.models import (
    Conversation,
    ConversationTurn,
    Feedback,
    ModelVersion,
    User,
    Vocabulary,
    VocabularyGuide,
)
from app.schemas import (
    AdminStats,
    FeedbackRead,
    VocabularyRead,
    VocabularyVisibility,
    VocabularyWrite,
)
from app.services.dictionary_media import MEDIA_PREFIX, save_dictionary_video

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/stats", response_model=AdminStats)
def stats(db: DbSession, _admin: AdminUser) -> AdminStats:
    active_model = db.scalar(select(ModelVersion.version).where(ModelVersion.is_active.is_(True)))
    return AdminStats(
        users=db.scalar(select(func.count(User.id))) or 0,
        conversations=db.scalar(select(func.count(Conversation.id))) or 0,
        turns=db.scalar(select(func.count(ConversationTurn.id))) or 0,
        feedback_pending=db.scalar(
            select(func.count(Feedback.id)).where(Feedback.status == "pending")
        )
        or 0,
        vocabulary_active=db.scalar(
            select(func.count(Vocabulary.id)).where(Vocabulary.is_active.is_(True))
        )
        or 0,
        active_model=active_model,
    )


@router.get("/vocabulary", response_model=list[VocabularyRead])
def admin_vocabulary(db: DbSession, _admin: AdminUser) -> list[Vocabulary]:
    return list(db.scalars(select(Vocabulary).order_by(Vocabulary.display_text)).all())


def require_vocabulary(db: DbSession, item_id: int) -> Vocabulary:
    item = db.get(Vocabulary, item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Không tìm thấy mục từ.")
    return item


def write_vocabulary(
    db: DbSession,
    payload: VocabularyWrite,
    item_id: int | None = None,
    *,
    uploaded_url: str | None = None,
) -> Vocabulary:
    item = require_vocabulary(db, item_id) if item_id is not None else Vocabulary()
    if (
        item_id is not None
        and item.practice_supported
        and (normalize("NFC", item.label) != payload.label or payload.is_quick_phrase)
    ):
        raise HTTPException(status_code=422, detail="Nhãn của mục luyện tập PTIT được giữ cố định.")
    if any(
        other_id != item_id and normalize("NFC", label).casefold() == payload.label.casefold()
        for other_id, label in db.execute(select(Vocabulary.id, Vocabulary.label))
    ):
        raise HTTPException(status_code=409, detail="Nhãn đã tồn tại.")
    values = payload.model_dump(exclude={"practice_steps"})
    if uploaded_url is not None:
        values["video_url"] = uploaded_url
    for key, value in values.items():
        setattr(item, key, value)
    if "practice_steps" in payload.model_fields_set:
        if payload.practice_steps is None:
            item.guide = None
        elif item.guide is None:
            item.guide = VocabularyGuide(steps=payload.practice_steps)
        else:
            item.guide.steps = payload.practice_steps
    db.add(item)
    try:
        db.flush()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail="Nhãn đã tồn tại.") from exc
    return item


@router.post("/vocabulary", response_model=VocabularyRead, status_code=status.HTTP_201_CREATED)
def create_vocabulary(payload: VocabularyWrite, db: DbSession, _admin: AdminUser) -> Vocabulary:
    item = write_vocabulary(db, payload)
    db.commit()
    return item


@router.put("/vocabulary/{item_id}", response_model=VocabularyRead)
def update_vocabulary(
    item_id: int, payload: VocabularyWrite, db: DbSession, _admin: AdminUser
) -> Vocabulary:
    item = write_vocabulary(db, payload, item_id)
    db.commit()
    return item


@router.post("/vocabulary/save", response_model=VocabularyRead)
async def save_vocabulary(
    db: DbSession,
    _admin: AdminUser,
    metadata: Annotated[str, Form(max_length=20000)],
    item_id: Annotated[int | None, Form(ge=1)] = None,
    video: Annotated[UploadFile | None, File()] = None,
) -> Vocabulary:
    try:
        payload = VocabularyWrite.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()[0]["msg"]) from exc

    files = None
    if video is not None:
        files = await save_dictionary_video(video, vocabulary.DICTIONARY_MEDIA)
    try:
        url = f"{MEDIA_PREFIX}{files[0].name}" if files else None
        item = write_vocabulary(db, payload, item_id, uploaded_url=url)
        db.commit()
    except Exception:
        db.rollback()
        if files:
            for file in files:
                file.unlink(missing_ok=True)
        raise
    return item


@router.patch("/vocabulary/{item_id}/visibility", response_model=VocabularyRead)
def change_visibility(
    item_id: int, payload: VocabularyVisibility, db: DbSession, _admin: AdminUser
) -> Vocabulary:
    item = require_vocabulary(db, item_id)
    item.is_active = payload.is_active
    db.commit()
    return item


@router.get("/feedback", response_model=list[FeedbackRead])
def list_feedback(db: DbSession, _admin: AdminUser) -> list[Feedback]:
    return list(db.scalars(select(Feedback).order_by(Feedback.created_at.desc())).all())


@router.patch("/feedback/{feedback_id}/{decision}", response_model=FeedbackRead)
def review_feedback(feedback_id: int, decision: str, db: DbSession, _admin: AdminUser) -> Feedback:
    if decision not in {"approved", "rejected"}:
        raise HTTPException(status_code=422, detail="Quyết định phải là approved hoặc rejected.")
    item = db.get(Feedback, feedback_id)
    if not item:
        raise HTTPException(status_code=404, detail="Không tìm thấy góp ý.")
    item.status = decision
    db.commit()
    db.refresh(item)
    return item
