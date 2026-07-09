"""
app/responses.py

Builds the standard JSON response for /verify and writes the matching
audit-log row in one place, so every code path in main.py is guaranteed
to log its outcome — there's no way to add a new response branch later
and forget to record it.
"""

import logging

from fastapi.responses import JSONResponse

from app.core.config import ACCESS_POINT_ID
from app.services.audit_log import log_verification_event

logger = logging.getLogger(__name__)


def build_verify_response(
    state: str,
    member_id: str,
    member_name: str,
    face_verified: bool,
    liveness_verified: bool,
    gesture_confirmed: bool,
    score: float,
    message: str,
    http_status: int = 200,
) -> JSONResponse:
    granted = state == "ACCESS_GRANTED"

    logger.info(
        "RESULT state=%-24s member_id=%-10s score=%.4f granted=%s http=%d",
        state, member_id, score, granted, http_status,
    )

    log_verification_event(
        access_point_id=ACCESS_POINT_ID,
        member_id=member_id,
        member_name=member_name,
        state=state,
        face_score=score,
        granted=granted,
        message=message,
    )

    return JSONResponse(
        status_code=http_status,
        content={
            "state": state,
            "member_id": member_id,
            "member_name": member_name,
            "face_verified": face_verified,
            "liveness_verified": liveness_verified,
            "gesture_confirmed": gesture_confirmed,
            "score": round(score, 4),
            "granted": granted,
            "message": message,
        },
    )
