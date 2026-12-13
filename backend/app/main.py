from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, auth, collection, conversations, feedback, recognition, vocabulary
from app.core.config import get_settings
from app.core.database import Base, engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="API đồ án giao tiếp hai chiều Việt ngữ ký hiệu.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get(f"{settings.api_prefix}/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.app_name, "version": "0.1.0"}


for router in (
    auth.router,
    vocabulary.router,
    conversations.router,
    recognition.router,
    feedback.router,
    collection.router,
    admin.router,
):
    app.include_router(router, prefix=settings.api_prefix)
