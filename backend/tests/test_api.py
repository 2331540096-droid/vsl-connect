import json
import subprocess
from io import BytesIO

from imageio_ffmpeg import get_ffmpeg_exe

from app.api import vocabulary
from app.api.dependencies import get_admin_user
from app.main import app
from app.services.practice import classify


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_register_login_and_me(client):
    payload = {"email": "test@example.com", "display_name": "Bạn Test", "password": "Password123!"}
    created = client.post("/api/v1/auth/register", json=payload)
    assert created.status_code == 201
    token = created.json()["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == payload["email"]

    login = client.post(
        "/api/v1/auth/token",
        data={"username": payload["email"], "password": payload["password"]},
    )
    assert login.status_code == 200


def test_conversation_is_private_and_can_be_deleted(client, auth_headers):
    created = client.post(
        "/api/v1/conversations",
        json={"title": "Buổi thử", "save_enabled": True},
        headers=auth_headers,
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    turn = client.post(
        f"/api/v1/conversations/{conversation_id}/turns",
        json={"source": "typed", "final_text": "Xin chào"},
        headers=auth_headers,
    )
    assert turn.status_code == 201
    assert (
        client.delete(f"/api/v1/conversations/{conversation_id}", headers=auth_headers).status_code
        == 204
    )


def test_recognition_never_returns_fake_prediction(client):
    response = client.post(
        "/api/v1/recognition/predict",
        files={"video": ("sign.webm", BytesIO(b"real-video-placeholder"), "video/webm")},
        data={"duration_seconds": "2.5"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "model_unavailable"
    assert body["label"] is None


def test_video_validation(client):
    response = client.post(
        "/api/v1/recognition/predict",
        files={"video": ("bad.txt", BytesIO(b"bad"), "text/plain")},
    )
    assert response.status_code == 415


def test_dictionary_signs_and_quick_phrases_are_separate(client, monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_admin_user, lambda: None)
    for label, quick in (("Xe đạp", False), ("Tôi cần hỗ trợ", True)):
        response = client.post(
            "/api/v1/admin/vocabulary",
            json={"label": label, "display_text": label, "is_quick_phrase": quick},
        )
        assert response.status_code == 201
    signs = client.get("/api/v1/vocabulary", params={"kind": "sign"}).json()
    assert [item["label"] for item in signs] == ["Xe đạp"]
    assert len(signs[0]["practice_steps"]) == 3
    assert [
        item["label"]
        for item in client.get("/api/v1/vocabulary", params={"quick_only": True}).json()
    ] == ["Tôi cần hỗ trợ"]


def test_dictionary_media_supports_byte_ranges_and_never_serves_catalog(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(vocabulary, "DICTIONARY_MEDIA", tmp_path)
    (tmp_path / "ptit-001.mp4").write_bytes(b"0123456789")
    (tmp_path / "catalog.json").write_text("{}", encoding="utf-8")
    url = "/api/v1/vocabulary/media"
    sample = client.get(f"{url}/ptit-001.mp4", headers={"Range": "bytes=0-3"})
    assert sample.status_code == 206
    assert sample.headers["content-type"] == "video/mp4"
    assert sample.content == b"0123"
    assert client.get(f"{url}/catalog.json").status_code == 404


def test_practice_requires_a_confident_match_or_requests_another_attempt():
    labels = ["Xe đạp", "Cảm ơn"]
    assert classify([0.95, 0.05], labels, "Xe đạp").status == "correct"
    assert classify([0.95, 0.05], labels, "Cảm ơn").status == "incorrect"
    assert classify([0.52, 0.48], labels, "Xe đạp").status == "retry"


def test_admin_can_edit_guides_upload_and_hide_entries(client, auth_headers, monkeypatch, tmp_path):
    assert client.get("/api/v1/admin/vocabulary").status_code == 401
    assert client.get("/api/v1/admin/vocabulary", headers=auth_headers).status_code == 403
    monkeypatch.setitem(app.dependency_overrides, get_admin_user, lambda: None)
    media = tmp_path / "dictionary"
    monkeypatch.setattr(vocabulary, "DICTIONARY_MEDIA", media)
    payload = {"label": "Xe đạp", "display_text": "Xe đạp"}
    created = client.post("/api/v1/admin/vocabulary", json=payload)
    assert created.status_code == 201
    item_id = created.json()["id"]
    assert created.json()["practice_supported"]
    assert len(created.json()["practice_steps"]) == 3

    source = tmp_path / "source.webm"
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=green:s=64x64:d=1:r=12",
            "-c:v",
            "libvpx",
            str(source),
        ],
        check=True,
        timeout=15,
    )
    changes = {
        **payload,
        "description": "Video mẫu từ máy của quản trị viên.",
        "practice_steps": ["Nắm hai bàn tay.", "Đưa hai tay luân phiên lên xuống."],
    }
    pending = {"item_id": str(item_id), "metadata": json.dumps(changes)}
    invalid = client.post(
        "/api/v1/admin/vocabulary/save",
        data=pending,
        files={"video": ("invalid.mp4", b"not a video", "video/mp4")},
    )
    assert invalid.status_code == 422
    assert client.get(f"/api/v1/vocabulary/{item_id}").json()["description"] == ""
    assert not list(media.glob("upload-*"))

    saved = client.post(
        "/api/v1/admin/vocabulary/save",
        data=pending,
        files={"video": ("sample.webm", source.read_bytes(), "video/webm")},
    )
    assert saved.status_code == 200, saved.text
    item = saved.json()
    assert item["description"] == changes["description"]
    assert item["practice_steps"] == changes["practice_steps"]
    media_url = f"/api/v1{item['video_url']}"
    assert client.get(media_url, headers={"Range": "bytes=0-15"}).status_code == 206
    assert client.get(f"{media_url[:-4]}.jpg").headers["content-type"] == "image/jpeg"

    visibility = f"/api/v1/admin/vocabulary/{item_id}/visibility"
    assert client.patch(visibility, json={"is_active": False}).status_code == 200
    assert client.get(f"/api/v1/vocabulary/{item_id}").status_code == 404
    assert not client.get("/api/v1/vocabulary?kind=sign").json()
    assert not client.get("/api/v1/admin/vocabulary").json()[0]["is_active"]
    assert client.patch(visibility, json={"is_active": True}).status_code == 200
    assert (
        client.get(f"/api/v1/vocabulary/{item_id}").json()["practice_steps"]
        == (changes["practice_steps"])
    )
