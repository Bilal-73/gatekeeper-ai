"""
app/services/face_recognition.py

Identity confirmation, not open-set search: the kiosk always sends a
claimed member_id along with the frame, so the question is narrow —
"does this frame contain THIS specific enrolled member?" — not "who is
this, out of everyone we've ever enrolled?".

Flow:
  1. Detect ALL faces in the frame (more than one person could be in view
     of a pickup counter or lobby camera).
  2. For each detected face, query Qdrant filtered to just that member_id.
     A member can have several enrollment photos, so Qdrant's top-1 result
     under that filter is automatically their best-matching embedding.
  3. Across all detected faces, keep the highest score — so if the
     claimed member is standing next to someone else, the stranger's face
     scores low against THIS member's embeddings and can't verify by
     mistake.
  4. The matched face's bounding box is translated back into the ORIGINAL
     frame's coordinates and returned, so liveness_detection.check_liveness()
     analyzes that exact same face region instead of re-detecting on its own.
"""

import logging
import time

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.core.config import (
    FACE_DETECT_SIZE,
    FACE_PROCESS_HEIGHT,
    FACE_PROCESS_WIDTH,
    FACE_SCORE_THRESHOLD,
    QDRANT_COLLECTION,
)
from app.services.vector_store import client, init_collection

logger = logging.getLogger(__name__)

logger.info("Initializing face verification service ...")
init_collection()

logger.info("Loading InsightFace model 'buffalo_l' (det_size=%s) ...", FACE_DETECT_SIZE)
_face_app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
_face_app.prepare(ctx_id=0, det_size=FACE_DETECT_SIZE)
logger.info("Face verification service ready. score_threshold=%.2f", FACE_SCORE_THRESHOLD)


def _detect_faces_in_frame(frame: np.ndarray):
    small = cv2.resize(frame, (FACE_PROCESS_WIDTH, FACE_PROCESS_HEIGHT))
    faces = _face_app.get(small)
    logger.debug("Detected %d face(s) on %dx%d resized frame.",
                 len(faces), FACE_PROCESS_WIDTH, FACE_PROCESS_HEIGHT)
    return faces


def verify_member_face(frame: np.ndarray, member_id: str) -> tuple[bool, str, float, tuple | None]:
    """
    Verify that *frame* contains the face enrolled against *member_id*.

    Returns (verified, name, score, bbox):
        - score: 0.0 means "no face detected at all"; a low but nonzero
          score means "a face was found but it doesn't match this member".
          main.py uses this distinction to tell WAITING apart from
          FACE_MISMATCH.
        - bbox: matched face's (x1, y1, x2, y2) in the ORIGINAL frame's
          coordinate space. None if not verified.
    """
    start = time.perf_counter()

    if frame is None or frame.size == 0:
        logger.warning("verify_member_face called with an empty/None frame.")
        return False, "Unknown", 0.0, None

    faces = _detect_faces_in_frame(frame)

    if not faces:
        logger.info("No face detected in frame for member_id=%s.", member_id)
        return False, "Unknown", 0.0, None

    scale_x = frame.shape[1] / FACE_PROCESS_WIDTH
    scale_y = frame.shape[0] / FACE_PROCESS_HEIGHT

    member_filter = Filter(must=[FieldCondition(key="member_id", match=MatchValue(value=str(member_id)))])
    logger.debug("Querying Qdrant collection '%s' filtered to member_id=%s.",
                 QDRANT_COLLECTION, member_id)

    best_score = 0.0
    best_name = "Unknown"
    best_bbox = None

    for face_index, face in enumerate(faces):
        embedding = face.embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        result = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=embedding.tolist(),
            query_filter=member_filter,
            limit=1,
            with_payload=True,
        )

        if not result.points:
            logger.debug("Face #%d: no enrolled embeddings at all for member_id=%s.",
                         face_index, member_id)
            continue

        point = result.points[0]
        score = float(point.score)
        logger.debug("Face #%d: score=%.4f against member_id=%s (best photo: %s).",
                     face_index, score, member_id, point.payload.get("enrollment_photo"))

        if score > best_score:
            best_score = score
            best_name = point.payload.get("name", "Unknown")
            fx1, fy1, fx2, fy2 = face.bbox
            best_bbox = (
                int(fx1 * scale_x), int(fy1 * scale_y),
                int(fx2 * scale_x), int(fy2 * scale_y),
            )

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "verify_member_face: member_id=%s faces_seen=%d best_match=%s "
        "best_score=%.4f threshold=%.2f took=%.1fms",
        member_id, len(faces), best_name, best_score, FACE_SCORE_THRESHOLD, elapsed_ms,
    )

    if best_score < FACE_SCORE_THRESHOLD:
        logger.info("Face for member_id=%s did NOT clear threshold (score=%.4f < %.2f).",
                    member_id, best_score, FACE_SCORE_THRESHOLD)
        return False, "Unknown", best_score, None

    logger.info("Face for member_id=%s VERIFIED as '%s' (score=%.4f).",
                member_id, best_name, best_score)
    return True, best_name, best_score, best_bbox
