from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from sqlalchemy import or_, select

from app.api.dependencies import DbSession
from app.core.config import BACKEND_DIR
from app.models import Vocabulary
from app.schemas import VocabularyRead
from app.services.dictionary_media import MEDIA_NAME, MEDIA_PREFIX

router = APIRouter(prefix="/vocabulary", tags=["vocabulary"])
DICTIONARY_MEDIA = BACKEND_DIR / "data" / "dictionary"


@router.get("", response_model=list[VocabularyRead])
def list_vocabulary(
    db: DbSession,
    q: str = Query(default="", max_length=100),
    quick_only: bool = False,
    kind: Literal["sign", "quick_phrase"] | None = None,
) -> list[Vocabulary]:
    statement = select(Vocabulary).where(Vocabulary.is_active.is_(True))
    if q.strip():
        pattern = f"%{q.strip()}%"
        statement = statement.where(
            or_(Vocabulary.display_text.ilike(pattern), Vocabulary.label.ilike(pattern))
        )
    if quick_only or kind == "quick_phrase":
        statement = statement.where(Vocabulary.is_quick_phrase.is_(True))
    elif kind == "sign":
        statement = statement.where(Vocabulary.is_quick_phrase.is_(False))
    return list(db.scalars(statement.order_by(Vocabulary.display_text)).all())


@router.get("/media/{filename}", response_class=FileResponse)
def get_dictionary_media(filename: str, db: DbSession) -> FileResponse:
    if not MEDIA_NAME.fullmatch(filename):
        raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu.")
    if filename.startswith("upload-"):
        video_url = f"{MEDIA_PREFIX}{filename.rsplit('.', 1)[0]}.mp4"
        if db.scalar(select(Vocabulary.id).where(Vocabulary.video_url == video_url)) is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu.")
    path = DICTIONARY_MEDIA / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy video mẫu.")
    return FileResponse(path)


@router.get("/{item_id}", response_model=VocabularyRead)
def get_vocabulary(item_id: int, db: DbSession) -> Vocabulary:
    item = db.get(Vocabulary, item_id)
    if not item or not item.is_active:
        raise HTTPException(status_code=404, detail="Không tìm thấy mục từ.")
    return item
