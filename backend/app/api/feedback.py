from fastapi import APIRouter, status
from sqlalchemy import select

from app.api.dependencies import CurrentUser, DbSession
from app.models import Feedback
from app.schemas import FeedbackCreate, FeedbackRead

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackRead, status_code=status.HTTP_201_CREATED)
def create_feedback(payload: FeedbackCreate, db: DbSession, user: CurrentUser) -> Feedback:
    # Video is deliberately absent from this JSON endpoint. A later upload endpoint
    # must require video_consent=true and store outside the training set.
    item = Feedback(user_id=user.id, **payload.model_dump())
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@router.get("/mine", response_model=list[FeedbackRead])
def mine(db: DbSession, user: CurrentUser) -> list[Feedback]:
    return list(
        db.scalars(
            select(Feedback).where(Feedback.user_id == user.id).order_by(Feedback.created_at.desc())
        ).all()
    )
