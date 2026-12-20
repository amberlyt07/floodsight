"""Start the local FastAPI + React application: python -m src.serve"""
import os
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".cache" / "ultralytics"))
    if not (root / "frontend" / "dist" / "index.html").exists():
        raise SystemExit("Build the dashboard first: cd frontend && npm ci && npm run build")
    import uvicorn
    uvicorn.run("src.api.app:app", host="127.0.0.1", port=8501)


if __name__ == "__main__":
    main()
