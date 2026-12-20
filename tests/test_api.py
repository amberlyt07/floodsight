from fastapi.testclient import TestClient
import importlib
import json
import numpy as np
import pytest

from src.monitoring import AnalysisManager
from src.utils.config import load_config
from test_assessment import FakePipeline, await_done


@pytest.fixture
def api_client(tmp_path, monkeypatch):
    module = importlib.import_module("src.api.app")
    manager = AnalysisManager(load_config(), tmp_path, lambda c: FakePipeline())
    monkeypatch.setattr(module, "manager", manager)
    frame = np.zeros((8,8,3),dtype=np.uint8)
    monkeypatch.setattr("src.monitoring.iter_video_samples", lambda *a: iter([(0,frame,0.)]))
    with TestClient(module.app) as client:
        yield client, manager


def payload(**meta):
    return {"metadata":json.dumps({"name":"Test clip", "source_type":"sample", **meta}),
            "thresholds":json.dumps(load_config()["risk_thresholds"]), "sample_id":"2022111804.mp4", "max_frames":"1"}


def test_api_analysis_images_download_and_unknown_location(api_client):
    client, manager = api_client
    response = client.post("/api/analyses",data=payload())
    assert response.status_code == 202, response.text
    jid = response.json()["id"]
    job = await_done(manager,jid)
    assert job["rows"][0]["rainfall_mm_per_hr"] is None
    assert client.get(f"/api/analyses/{jid}/image/overlay").status_code == 200
    assert "rainfall_mm_per_hr" in client.get(f"/api/analyses/{jid}/download/csv").text
    assert client.get("/api/analyses/no-such-id").status_code == 404
    with client.websocket_connect(f"/api/analyses/{jid}/ws") as ws:
        assert ws.receive_json()["status"] == "completed"


def test_api_rejects_bad_metadata_paths_and_cross_origin(api_client):
    client, _ = api_client
    assert client.post("/api/analyses",data=payload(latitude=200,longitude=0)).status_code == 400
    data = payload();data["sample_id"]="../../config.yaml"
    assert client.post("/api/analyses",data=data).status_code == 400
    assert client.post("/api/analyses",data=payload(),headers={"origin":"https://unrelated.example"}).status_code == 403
    data=payload();data["thresholds"]='{"coverage_pct":{"medium":99,"high":1}}'
    assert client.post("/api/analyses",data=data).status_code == 400


def test_upload_and_empty_upload(api_client):
    client, manager = api_client
    data=payload(source_type="upload");data.pop("sample_id")
    response=client.post("/api/analyses",data=data,files={"file":("test.mp4",b"fake-video","video/mp4")})
    assert response.status_code == 202
    await_done(manager,response.json()["id"])
    assert client.post("/api/analyses",data=data,files={"file":("empty.mp4",b"","video/mp4")}).status_code == 400


def test_configuration_exposes_research_status_without_relabelling_legacy_scores(api_client, monkeypatch):
    client, _ = api_client
    module = importlib.import_module("src.api.app")
    monkeypatch.setattr(module, "latest_summary", lambda cfg: {"status": "partial", "pending": ["verified recording metadata"]})
    response = client.get("/api/config")
    assert response.status_code == 200
    assert response.json()["research_run"]["status"] == "partial"
    assert "proxy weather" in response.json()["model_note"]


def test_national_overview_does_not_require_an_uploaded_video(api_client, monkeypatch):
    client, manager = api_client
    module = importlib.import_module("src.api.app")
    from types import SimpleNamespace
    monkeypatch.setattr(module, "malaysia", SimpleNamespace(get=lambda: {"status": "unavailable", "counts": None, "stations": []}))
    response = client.get("/api/malaysia/river-stations")
    assert response.status_code == 200 and response.json()["counts"] is None
    assert manager.list_jobs() == []
