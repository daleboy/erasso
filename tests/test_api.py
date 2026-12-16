"""Tests for the FastAPI backend."""

import io
import uuid
import zipfile

import pytest
from PIL import Image


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from erasso.api import app

    return TestClient(app)


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data
    assert 1 <= data["max_concurrency"] <= 4


def test_download_sized_preserves_aspect_ratio(client):
    from erasso.api import OUTPUT_DIR

    job_id = uuid.uuid4().hex[:8]
    output = OUTPUT_DIR / f"{job_id}_clean.png"
    Image.new("RGB", (400, 100), color=(10, 20, 30)).save(output)
    try:
        response = client.get(f"/api/download-sized/{job_id}.png?size=88x31")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
        image = Image.open(io.BytesIO(response.content))
        assert image.size == (88, 22)
    finally:
        output.unlink(missing_ok=True)


def test_download_sized_rejects_unknown_size(client):
    from erasso.api import OUTPUT_DIR

    job_id = uuid.uuid4().hex[:8]
    output = OUTPUT_DIR / f"{job_id}_clean.png"
    Image.new("RGB", (40, 40)).save(output)
    try:
        response = client.get(f"/api/download-sized/{job_id}.png?size=9999x9999")
        assert response.status_code == 400
    finally:
        output.unlink(missing_ok=True)


def test_download_batch_includes_preset_sizes(client):
    from erasso.api import OUTPUT_DIR

    job_id = uuid.uuid4().hex[:8]
    output = OUTPUT_DIR / f"{job_id}_clean.png"
    Image.new("RGB", (400, 100), color=(10, 20, 30)).save(output)
    try:
        response = client.post(
            "/api/download-batch",
            json={
                "items": [{"job_id": job_id, "filename": "logo.png"}],
                "sizes": ["original", "88x31", "120x60"],
            },
        )
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
            names = bundle.namelist()
            assert "clean_logo.png" in names
            assert "clean_logo_88x22.png" in names
            assert "clean_logo_120x30.png" in names
    finally:
        output.unlink(missing_ok=True)


def test_download_batch_rejects_unknown_size(client):
    response = client.post(
        "/api/download-batch",
        json={
            "items": [{"job_id": "not-a-job", "filename": "image.png"}],
            "sizes": ["9999x9999"],
        },
    )
    assert response.status_code == 400


def test_retention_purges_old_outputs(tmp_path):
    import os
    import time

    from erasso import api

    old = tmp_path / "old_clean.png"
    fresh = tmp_path / "fresh_clean.png"
    Image.new("RGB", (8, 8)).save(old)
    Image.new("RGB", (8, 8)).save(fresh)
    stale = time.time() - 25 * 3600
    os.utime(old, (stale, stale))

    removed = api._purge_expired_files(tmp_path)

    assert removed == 1
    assert not old.exists()
    assert fresh.exists()
