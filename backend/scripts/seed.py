import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import select

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import Base, SessionLocal, engine  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.models import User, Vocabulary  # noqa: E402

QUICK_PHRASES = [
    ("quick_help", "Tôi cần hỗ trợ"),
    ("quick_slow", "Vui lòng nói chậm"),
    ("quick_payment", "Tôi muốn thanh toán"),
    ("quick_repeat", "Vui lòng nói lại"),
    ("quick_thanks", "Cảm ơn bạn"),
    ("quick_emergency", "Tôi cần trợ giúp khẩn cấp"),
]


def main() -> None:
    load_dotenv(BACKEND_DIR.parent / ".env")
    load_dotenv(BACKEND_DIR / ".env")
    Base.metadata.create_all(bind=engine)
    email = os.getenv("ADMIN_EMAIL", "admin@example.com").lower()
    with SessionLocal() as db:
        if not db.scalar(select(User).where(User.email == email)):
            password = os.getenv("ADMIN_PASSWORD", "")
            if not 8 <= len(password) <= 128:
                raise SystemExit("Set ADMIN_PASSWORD to 8–128 characters to create the admin.")
            db.add(
                User(
                    email=email,
                    display_name="Quản trị viên",
                    password_hash=hash_password(password),
                    role="admin",
                )
            )
        existing = set(db.scalars(select(Vocabulary.label)).all())
        for label, text in QUICK_PHRASES:
            if label not in existing:
                db.add(
                    Vocabulary(
                        label=label,
                        display_text=text,
                        description="Câu giao tiếp nhanh mẫu",
                        is_quick_phrase=True,
                    )
                )
        db.commit()
    print(f"Database and admin account are ready: {email}")


if __name__ == "__main__":
    main()
