"""Run: python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8501"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.classifier.labels import validate_thresholds
from src.classifier.deploy import classifier_info
from src.research.run import latest_summary, latest_external_summary
from src.monitoring import AnalysisManager
from src.malaysia import MalaysiaMonitor
from src.sources import SourceMetadata
from src.utils.config import load_config, resolve_path, REPO_ROOT

cfg = load_config()
state_dir = Path(os.environ.get("FLOODSIGHT_STATE_DIR", str(REPO_ROOT / "data" / "monitoring")))
manager = AnalysisManager(cfg, state_dir / "analyses")
malaysia = MalaysiaMonitor(state_dir / "malaysia" / "stations.json")


@asynccontextmanager
async def lifespan(app):
    yield
    manager.shutdown()


app = FastAPI(title="FloodSight", lifespan=lifespan)


@app.middleware("http")
async def local_origin(request, call_next):
    # The service is local, unauthenticated, and intentionally has no CORS wildcard.
    origin = request.headers.get("origin")
    if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
        if urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin requests are disabled."}, status_code=403)
    return await call_next(request)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/malaysia/river-stations")
def malaysia_stations():
    return malaysia.get()


@app.get("/api/config")
def configuration():
    metrics_path = resolve_path(cfg["paths"]["reports_dir"]) / "phase2_segmentation/metrics.json"
    classifier_path = resolve_path(cfg["paths"]["reports_dir"]) / "phase4_classifier/metrics.json"
    try:
        selected = classifier_info(cfg)
    except (OSError, ValueError, KeyError) as error:
        selected = {"status": "error", "model_note": f"Active classifier requires attention: {error}"}
    return {"thresholds": cfg["risk_thresholds"], "max_frames": cfg["dashboard"]["max_frames_to_process"],
            "segmentation_metrics": json.loads(metrics_path.read_text()) if metrics_path.exists() else {},
            "classification_metrics": json.loads(classifier_path.read_text()) if classifier_path.exists() else {},
            "model_note": selected["model_note"], "classifier_status": selected["status"],
            "research_run": latest_summary(cfg),
            "external_baseline": latest_external_summary(cfg),
            "evaluation_protocol": "New experiment results use grouped cross-validation and the same held-out frames for all feature variants. The older saved metrics below predate this protocol.",
            "baseline_note": "Saved segmentation experiment compares random initialisation against COCO initialisation, both trained on flood data. It is not an untouched pretrained flood baseline."}


@app.get("/api/samples")
def samples():
    directory = resolve_path(cfg["paths"]["raw_dataset_dir"]) / "video"
    return [{"id": p.name, "name": f"Dataset clip {p.stem}", "location": "Parepare dataset; exact site unknown",
             "recorded_at": None} for p in sorted(directory.glob("*.mp4"))]


@app.get("/api/analyses")
def analyses():
    return manager.list_jobs()


@app.post("/api/analyses", status_code=202)
async def start_analysis(metadata: str = Form(...), thresholds: str = Form(...),
                         max_frames: int = Form(60), alert_level: str = Form("high"),
                         sample_id: str | None = Form(None), stream_url: str | None = Form(None),
                         file: UploadFile | None = File(None)):
    upload_path = None
    try:
        source_meta = SourceMetadata(**json.loads(metadata)).validate()
        rules = json.loads(thresholds)
        validate_thresholds(rules)
        if sum(bool(x) for x in (file, sample_id, stream_url)) != 1:
            raise ValueError("Select exactly one uploaded video, sample, or stream.")
        if source_meta.source_type == "stream":
            parts = urlsplit(stream_url or "")
            if parts.scheme not in {"rtsp", "http", "https"} or not parts.hostname:
                raise ValueError("Provide an RTSP, HTTP or HTTPS stream address.")
            source = stream_url
        elif sample_id:
            if source_meta.source_type != "sample" or sample_id not in {s["id"] for s in samples()}:
                raise ValueError("Unknown sample video.")
            source = str(resolve_path(cfg["paths"]["raw_dataset_dir"]) / "video" / sample_id)
        elif file and source_meta.source_type == "upload":
            suffix = Path(file.filename or "").suffix.lower()
            if suffix not in {".mp4", ".mov", ".avi"}:
                raise ValueError("Upload an MP4, MOV or AVI video.")
            directory = state_dir / "uploads"
            directory.mkdir(parents=True, exist_ok=True)
            upload_path = directory / f"{uuid.uuid4().hex}{suffix}"
            total = 0
            with upload_path.open("wb") as destination:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > 200 * 1024 * 1024:
                        raise ValueError("Upload exceeds the 200 MB limit.")
                    destination.write(chunk)
            if not total:
                raise ValueError("Video upload is empty.")
            source = str(upload_path)
        else:
            raise ValueError("Source type does not match the supplied video.")
        jid = manager.start(source, source_meta, rules, max_frames, alert_level)
        return manager.snapshot(jid)
    except RuntimeError as exc:
        if upload_path:
            upload_path.unlink(missing_ok=True)
        raise HTTPException(409, str(exc)) from exc
    except (TypeError, ValueError, KeyError) as exc:
        if upload_path:
            upload_path.unlink(missing_ok=True)
        raise HTTPException(400, str(exc)) from exc
    finally:
        if file:
            await file.close()


@app.get("/api/analyses/{jid}")
def analysis(jid: str):
    try:
        return manager.snapshot(jid)
    except KeyError as exc:
        raise HTTPException(404, "Analysis not found.") from exc


@app.post("/api/analyses/{jid}/stop")
def stop(jid: str):
    analysis(jid)
    return manager.stop(jid)


@app.get("/api/analyses/{jid}/image/{kind}")
def image(jid: str, kind: str):
    analysis(jid)
    if kind not in {"original", "overlay"}:
        raise HTTPException(404)
    path = manager.root / jid / f"{kind}.jpg"
    if not path.exists():
        raise HTTPException(404, "No preview frame yet.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/analyses/{jid}/download/{kind}")
def download(jid: str, kind: str):
    job = analysis(jid)
    if kind == "metadata":
        return job
    if kind != "csv":
        raise HTTPException(404)
    path = manager.root / jid / "timeline.csv"
    if not path.exists():
        raise HTTPException(409, "CSV is available when analysis stops or completes.")
    return FileResponse(path, filename=f"floodsight-{jid[:8]}.csv", media_type="text/csv")


@app.websocket("/api/analyses/{jid}/ws")
async def updates(websocket: WebSocket, jid: str):
    origin = websocket.headers.get("origin")
    if origin and urlsplit(origin).netloc != websocket.headers.get("host"):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while True:
            job = manager.snapshot(jid)
            await websocket.send_json(job)
            if job["status"] not in {"queued", "running", "stopping"}:
                break
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, KeyError):
        pass
    finally:
        try:
            await websocket.close()
        except RuntimeError:
            pass


frontend = REPO_ROOT / "frontend" / "dist"
if frontend.exists():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
