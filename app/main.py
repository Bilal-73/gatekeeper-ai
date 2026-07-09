"""
app/main.py

GateKeeper AI — a contactless, multi-factor identity verification kiosk
for secure pickup counters and restricted access points (parcel lockers,
prescription pickup, lab/server-room entry, co-working access, etc.).

A single POST /verify endpoint runs three checks in sequence against one
uploaded frame, for a claimed member_id:

    1. Face verification — does this frame contain the enrolled person?
    2. Liveness — is this a live camera feed, not a photo/screen replay?
    3. Gesture confirmation — did the person actively raise an open palm,
       proving live, deliberate, on-the-spot consent (not just a face
       that happened to walk past the camera)?

State machine / HTTP status:

    200  ACCESS_GRANTED             — all three checks passed
    200  AWAITING_GESTURE           — face + liveness passed, waiting on gesture
    202  WAITING                    — no face in frame yet
    401  FACE_MISMATCH              — a face was found but doesn't match member_id
    403  LIVENESS_FAILED (spoof)    — probable screen/photo replay
    202  LIVENESS_FAILED (retry)    — ambiguous liveness result, ask to retry
    404  UNKNOWN_MEMBER             — member_id has no enrolled face data

Every request gets a short request_id (app/core/request_context.py) that
tags every log line produced while handling it — across every service
module, even though the ML work runs in a worker thread. Grep
`req=<id>` in logs/gatekeeper.log to replay one call end to end. Every
outcome (granted or denied) is additionally written to the SQLite audit
log (app/services/audit_log.py) and exposed via GET /logs/recent.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import ACCESS_POINT_ID, configure_logging
from app.core.request_context import new_request_id, run_blocking
from app.responses import build_verify_response
from app.services.audit_log import fetch_recent_events, init_audit_log
from app.services.face_recognition import verify_member_face
from app.services.gesture_confirmation import confirm_presence_gesture
from app.services.liveness_detection import check_liveness
from app.services.vector_store import is_member_registered

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="GateKeeper AI", version="1.0.0")
app.mount("/static", StaticFiles(directory="web"), name="static")

_executor = ThreadPoolExecutor(max_workers=2)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("GateKeeper AI starting up | access_point_id=%s | version=%s",
                ACCESS_POINT_ID, app.version)
    init_audit_log()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    logger.info("GateKeeper AI shutting down — draining thread pool ...")
    _executor.shutdown(wait=True)


@app.get("/")
async def demo_ui():
    """Serves the webcam demo kiosk UI at the root path."""
    return FileResponse("web/index.html")


@app.get("/logs/recent")
async def recent_logs(limit: int = 25):
    """
    Recent verification attempts, granted and denied, newest first.

    NOTE: unauthenticated by design for the demo. A real deployment
    should put this behind admin auth before exposing it.
    """
    events = await run_blocking(_executor, fetch_recent_events, limit)
    return {"count": len(events), "events": events}


@app.post("/verify")
async def verify(file: UploadFile = File(...), member_id: str = Form(...)):
    request_id = new_request_id()
    request_start = time.perf_counter()
    logger.info("Incoming /verify request | member_id=%s | filename=%s",
                member_id, file.filename)

    # ── 0. Member must be enrolled ──────────────────────────────────────
    known = await run_blocking(_executor, is_member_registered, member_id)
    if not known:
        logger.info("Rejected: member_id=%s has no enrolled face data.", member_id)
        return build_verify_response(
            "UNKNOWN_MEMBER", member_id, "Unknown", False, False, False, 0.0,
            f"No enrollment found for member id {member_id}.",
            http_status=404,
        )

    # ── 1. Decode the uploaded frame ────────────────────────────────────
    try:
        raw_bytes = await file.read()
        np_buffer = np.frombuffer(raw_bytes, np.uint8)
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.error("Frame decode failed for member_id=%s: %s", member_id, exc, exc_info=True)
        raise HTTPException(status_code=400, detail="Invalid image data.")

    if frame is None or frame.size == 0:
        logger.warning("Decoded frame is empty for member_id=%s (bad upload?).", member_id)
        return build_verify_response(
            "WAITING", member_id, "Unknown", False, False, False, 0.0,
            "No frame received.", http_status=202,
        )

    logger.debug("Decoded frame shape=%s for member_id=%s.", frame.shape, member_id)

    # ── 2. Face verification, scoped to the claimed member_id ──────────
    face_ok, name, score, face_bbox = await run_blocking(
        _executor, verify_member_face, frame, member_id
    )

    if not face_ok and score == 0.0:
        logger.info("member_id=%s -> WAITING (no face detected).", member_id)
        return build_verify_response(
            "WAITING", member_id, "Unknown", False, False, False, score,
            "No face detected. Please face the camera.", http_status=202,
        )

    if not face_ok:
        logger.info("member_id=%s -> FACE_MISMATCH (score=%.4f).", member_id, score)
        return build_verify_response(
            "FACE_MISMATCH", member_id, "Unknown", False, False, False, score,
            "Face does not match the provided member id.",
            http_status=401,
        )

    # ── 3. Liveness — single-frame screen/photo replay check ───────────
    # face_bbox is passed through so check_liveness() analyzes the exact
    # face verify_member_face() just matched.
    live_ok, live_reason = await run_blocking(_executor, check_liveness, frame, face_bbox)

    if not live_ok:
        spoof_suspected = "screen" in live_reason
        logger.info("member_id=%s (%s) -> LIVENESS_FAILED (%s).", member_id, name, live_reason)
        return build_verify_response(
            "LIVENESS_FAILED", member_id, name, True, False, False, score,
            f"Hi {name}, {live_reason}. Please try again with the live camera.",
            http_status=403 if spoof_suspected else 202,
        )

    # ── 4. Gesture confirmation — proof of live, on-the-spot consent ───
    gesture_ok = await run_blocking(_executor, confirm_presence_gesture, frame)

    total_elapsed_ms = (time.perf_counter() - request_start) * 1000

    if not gesture_ok:
        logger.info("member_id=%s (%s) -> AWAITING_GESTURE. took=%.1fms",
                    member_id, name, total_elapsed_ms)
        return build_verify_response(
            "AWAITING_GESTURE", member_id, name, True, True, False, score,
            f"Hi {name}! Please raise an open palm to confirm and complete verification.",
            http_status=200,
        )

    logger.info("member_id=%s (%s) -> ACCESS_GRANTED. total_pipeline_time=%.1fms",
                member_id, name, total_elapsed_ms)
    return build_verify_response(
        "ACCESS_GRANTED", member_id, name, True, True, True, score,
        f"Welcome, {name}. Access granted.", http_status=200,
    )
