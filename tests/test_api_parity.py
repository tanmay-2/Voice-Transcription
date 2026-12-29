from __future__ import annotations

from tests.conftest import make_wav_bytes


def test_ui_root_and_static_assets(test_client):
    resp = test_client.get("/")
    assert resp.status_code == 200
    assert "Voice Transcription" in resp.text

    js_resp = test_client.get("/static/app.js")
    assert js_resp.status_code == 200


def test_health_endpoint(test_client):
    resp = test_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["jobBackend"] == "memory"
    assert body["ragBackend"] == "local"


def test_v1_upload_parity_schema(test_client):
    wav_bytes = make_wav_bytes()
    resp = test_client.post(
        "/api/transcription/upload",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["message"] == "Transcription completed successfully"
    assert set(body["data"].keys()) == {"fileName", "transcriptionText", "processingTimeMs"}
    assert body["data"]["fileName"] == "sample.wav"
    assert "GPU deployment" in body["data"]["transcriptionText"]
    assert isinstance(body["data"]["processingTimeMs"], int)


def test_v1_upload_rejects_unsupported_extension(test_client):
    resp = test_client.post(
        "/api/transcription/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400
    assert "Unsupported file type" in resp.json()["detail"]


def test_v1_upload_rejects_empty_file(test_client):
    resp = test_client.post(
        "/api/transcription/upload",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()
