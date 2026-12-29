from __future__ import annotations

import time

import numpy as np

from tests.conftest import make_wav_bytes


def test_v2_upload_segments_diarization_summary_and_rag(test_client):
    wav_bytes = make_wav_bytes()
    resp = test_client.post(
        "/api/v2/transcription/upload",
        params={"task": "translate", "diarize": True, "summarize": True, "index_rag": True},
        files={"file": ("meeting_call.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["task"] == "translate"
    assert data["language"] == "en"
    assert data["indexedForRag"] is True
    assert len(data["segments"]) == 2
    assert data["segments"][0]["speaker"] == "SPEAKER_00"
    assert data["segments"][1]["speaker"] == "SPEAKER_01"
    assert len(data["segments"][0]["words"]) == 2
    assert data["insights"] is not None
    assert len(data["insights"]["actionItems"]) >= 1

    # RAG search & ask against the indexed recording
    search_resp = test_client.post("/api/v2/rag/search", json={"query": "Redis queue", "topK": 3})
    assert search_resp.status_code == 200
    matches = search_resp.json()["data"]
    assert len(matches) >= 1
    assert matches[0]["fileName"] == "meeting_call.wav"

    ask_resp = test_client.post("/api/v2/rag/ask", json={"question": "Who handles the Redis queue?"})
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()["data"]
    assert "Redis queue" in ask_data["answer"]
    assert len(ask_data["sources"]) >= 1


def test_async_job_queue_and_polling(test_client):
    wav_bytes = make_wav_bytes()
    create_resp = test_client.post(
        "/api/v2/jobs",
        params={"summarize": True},
        files={"file": ("long_recording.wav", wav_bytes, "audio/wav")},
    )
    assert create_resp.status_code == 202
    job_id = create_resp.json()["data"]["jobId"]

    final_job = None
    for _ in range(40):
        poll_resp = test_client.get(f"/api/v2/jobs/{job_id}")
        assert poll_resp.status_code == 200
        final_job = poll_resp.json()["data"]
        if final_job["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["progress"] == 100
    assert final_job["result"]["fileName"] == "long_recording.wav"
    assert final_job["result"]["insights"] is not None

    # Verify SSE endpoint emits final completed payload
    with test_client.stream("GET", f"/api/v2/jobs/{job_id}/events") as sse_resp:
        assert sse_resp.status_code == 200
        events = [line for line in sse_resp.iter_lines() if line.startswith("data: ")]
        assert len(events) >= 1
        assert '"status":"completed"' in events[-1]


def test_live_websocket_streaming(test_client):
    with test_client.websocket_connect("/live-transcription") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_json({"type": "config", "task": "transcribe", "language": "en"})
        cfg = ws.receive_json()
        assert cfg["type"] == "configured"
        assert cfg["task"] == "transcribe"

        # Send 1.3s of speech-like tone + flush
        t = np.linspace(0, 1.3, int(16000 * 1.3), endpoint=False)
        pcm = (np.sin(2 * np.pi * 440.0 * t) * 10000).astype(np.int16).tobytes()
        ws.send_bytes(pcm)
        ws.send_json({"type": "flush"})

        msg = ws.receive_json()
        assert msg["type"] == "final"
        assert msg["text"] == "Live chunk transcribed"
