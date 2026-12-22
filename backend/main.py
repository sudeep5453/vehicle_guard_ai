"""FastAPI entry point for VEHICLE GUARD AI backend and WebSocket channels."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import config_manager
from backend.database import init_db
from backend.routes import alerts, datasets, detection, health, metrics_settings, training
from backend.services.detection_service import detection_service
from backend.services.ws_manager import ws_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("vehicle_guard_api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ws_manager.set_loop(asyncio.get_running_loop())
    logger.info("VEHICLE GUARD AI Backend initialized on %s:%s", config_manager.host, config_manager.port)
    yield
    try:
        detection_service.stop_live()
    except Exception:
        pass
    try:
        await ws_manager.close_all()
    except Exception:
        pass
    logger.info("VEHICLE GUARD AI Backend shutting down cleanly.")


app = FastAPI(
    title="VEHICLE GUARD AI API",
    description=(
        "Real-Time Vehicle Theft and Vandalism Detection Using Computer Vision "
        "(VVIT - Dept. of AI & Data Science, Batch A9)"
    ),
    version="1.1.0",
    lifespan=lifespan,
)

origins = {
    config_manager.frontend_origin,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
}
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register REST API routers
app.include_router(health.router)
app.include_router(detection.router)
app.include_router(alerts.router)
app.include_router(datasets.router)
app.include_router(training.router)
app.include_router(metrics_settings.router)


@app.get("/", tags=["Root"])
def root_info() -> dict:
    return {
        "app": "VEHICLE GUARD AI",
        "status": "running",
        "docs": "/docs",
        "health": "/api/health",
        "frontend_dev_url": config_manager.frontend_origin,
    }


# Static mounts for evidence snapshots/clips, results charts/videos, uploads, and demo media
for dir_path, mount_url, name in (
    (config_manager.evidence_dir, "/evidence", "evidence"),
    (config_manager.results_dir, "/results", "results"),
    (config_manager.uploads_dir, "/uploads", "uploads"),
    (config_manager.datasets_dir / "demo", "/datasets/demo", "demo_datasets"),
    (config_manager.datasets_dir / "processed", "/datasets/processed", "processed_datasets"),
):
    dir_path.mkdir(parents=True, exist_ok=True)
    app.mount(mount_url, StaticFiles(directory=str(dir_path)), name=name)


async def _ws_loop(channel: str, websocket: WebSocket, encoding: str = "json") -> None:
    ws_manager.set_loop(asyncio.get_running_loop())
    await ws_manager.connect(channel, websocket, encoding=encoding)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=20.0)
                if msg == "ping":
                    ws_manager.send_heartbeat(channel, websocket, text_only="pong")
            except asyncio.TimeoutError:
                ws_manager.send_heartbeat(channel, websocket)
    except WebSocketDisconnect:
        ws_manager.disconnect(channel, websocket)
    except Exception:
        ws_manager.disconnect(channel, websocket)


@app.websocket("/ws/video")
async def ws_video(websocket: WebSocket, encoding: str = Query(default="json")) -> None:
    enc = "binary" if encoding.lower() == "binary" else "json"
    await _ws_loop("video", websocket, encoding=enc)


@app.websocket("/ws/detections")
async def ws_detections(websocket: WebSocket) -> None:
    await _ws_loop("detections", websocket)


@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket) -> None:
    await _ws_loop("alerts", websocket)


@app.websocket("/ws/stats")
async def ws_stats(websocket: WebSocket) -> None:
    await _ws_loop("stats", websocket)


@app.websocket("/ws/training")
async def ws_training(websocket: WebSocket) -> None:
    await _ws_loop("training", websocket)
