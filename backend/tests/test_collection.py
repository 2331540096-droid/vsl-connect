import csv
import json
from uuid import uuid4

import pytest

from app.api import collection
from app.api.dependencies import get_admin_user
from app.main import app
from ml.export_collection import export


def test_camera_collection_consent_labels_retry_and_export(
    client, auth_headers, monkeypatch, tmp_path
):
    root = tmp_path / "clips"
    monkeypatch.setattr(collection, "COLLECTION_ROOT", root)
    assert client.get("/api/v1/collection").status_code == 401
    assert client.get("/api/v1/collection", headers=auth_headers).status_code == 403

    # The app validates the container header. Browser decoding is checked separately.
    def submit(**changes):
        metadata = {
            "clip_id": str(uuid4()),
            "kind": "in_vocab",
            "label": "giúp_đỡ",
            "signer": "p01",
            "session": "s01",
            "device": "laptop",
            "lighting": "normal",
            "distance": "normal",
            "duration_seconds": 3.0,
            "consent": True,
            **changes,
        }
        data = b"\x1a\x45\xdf\xa3" + metadata["clip_id"].encode()
        return client.post(
            "/api/v1/collection/clips",
            data={"metadata": json.dumps(metadata)},
            files={"video": ("clip.webm", data, "video/webm")},
        )

    monkeypatch.setitem(app.dependency_overrides, get_admin_user, lambda: None)
    assert submit(consent=False).status_code == 422
    assert submit(kind="out_of_vocabulary", label="GIÚP ĐỠ").status_code == 422
    assert submit(duration_seconds=10).status_code == 422
    assert not root.exists()

    clip_id = str(uuid4())
    assert submit(clip_id=clip_id).status_code == 201
    assert submit(clip_id=clip_id).status_code == 201
    assert submit(clip_id=clip_id, label="chăm_sóc").status_code == 409
    assert submit(kind="no_sign", label="").status_code == 201
    assert submit(kind="out_of_vocabulary", label="xe đạp", signer="p02").status_code == 201

    status = client.get("/api/v1/collection").json()
    assert status["counts"]["giúp_đỡ"] == 1
    assert status["negatives"] == {"no_sign": 1, "out_of_vocabulary": 1}
    splits = tmp_path / "splits.json"
    splits.write_text('{"P01":"train"}')
    with pytest.raises(ValueError, match="P02"):
        export(root, splits, tmp_path / "output")
    splits.write_text('{"P01":"train","P02":"test"}')
    export(root, splits, tmp_path / "output")
    for group, split in [("signs", "train"), ("no_sign", "train"), ("out_of_vocabulary", "test")]:
        with (tmp_path / "output" / f"{group}.csv").open(encoding="utf-8-sig") as handle:
            [row] = list(csv.DictReader(handle))
            assert row["split"] == split
