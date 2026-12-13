from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.dependencies import CurrentUser, DbSession
from app.models import Conversation, ConversationTurn
from app.schemas import ConversationCreate, ConversationRead, TurnCreate, TurnRead

router = APIRouter(prefix="/conversations", tags=["conversations"])


def owned_conversation(db: DbSession, conversation_id: int, user_id: int) -> Conversation:
    item = db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id, Conversation.user_id == user_id
        )
    )
    if not item:
        raise HTTPException(status_code=404, detail="Không tìm thấy cuộc hội thoại.")
    return item


@router.post("", response_model=ConversationRead, status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: ConversationCreate, db: DbSession, user: CurrentUser
) -> Conversation:
    item = Conversation(user_id=user.id, **payload.model_dump())
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


@router.get("", response_model=list[ConversationRead])
def list_conversations(db: DbSession, user: CurrentUser) -> list[Conversation]:
    return list(
        db.scalars(
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.created_at.desc())
        )
        .unique()
        .all()
    )


@router.get("/{conversation_id}", response_model=ConversationRead)
def get_conversation(conversation_id: int, db: DbSession, user: CurrentUser) -> Conversation:
    return owned_conversation(db, conversation_id, user.id)


@router.post("/{conversation_id}/turns", response_model=TurnRead, status_code=201)
def add_turn(
    conversation_id: int, payload: TurnCreate, db: DbSession, user: CurrentUser
) -> ConversationTurn:
    conversation = owned_conversation(db, conversation_id, user.id)
    if not conversation.save_enabled:
        raise HTTPException(status_code=409, detail="Cuộc hội thoại này không bật lưu lịch sử.")
    turn = ConversationTurn(conversation_id=conversation.id, **payload.model_dump())
    db.add(turn)
    db.commit()
    db.refresh(turn)
    return turn


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: int, db: DbSession, user: CurrentUser) -> None:
    item = owned_conversation(db, conversation_id, user.id)
    db.delete(item)
    db.commit()
