"""
app/core/config.py

Single source of truth for every tunable constant in GateKeeper AI, plus
the shared logging setup. Every value is overridable via environment
variable so the same codebase can run multiple kiosks with different
thresholds without a code change.
"""

import logging
import os
import sys

from app.core.request_context import RequestIdFilter

# ── Identity of this kiosk (useful once you have more than one deployed) ──
ACCESS_POINT_ID = os.getenv("ACCESS_POINT_ID", "kiosk-01")

# ── Qdrant (vector store for enrolled member face embeddings) ────────────
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "MemberFace")
FACE_VECTOR_SIZE = 512

# ── Face verification ──────────────────────────────────────────────────
FACE_SCORE_THRESHOLD = float(os.getenv("FACE_SCORE_THRESHOLD", "0.6"))
FACE_PROCESS_WIDTH = int(os.getenv("FACE_PROCESS_WIDTH", "320"))
FACE_PROCESS_HEIGHT = int(os.getenv("FACE_PROCESS_HEIGHT", "240"))
FACE_DETECT_SIZE = (320, 320)

# ── Liveness / anti-spoof (screen replay detection) ───────────────────────
LIVENESS_SUSPICION_THRESHOLD = float(os.getenv("LIVENESS_SUSPICION_THRESHOLD", "0.6"))

# ── Gesture confirmation (proof of live, consenting presence) ─────────────
GESTURE_PROCESS_WIDTH = int(os.getenv("GESTURE_PROCESS_WIDTH", "320"))
GESTURE_PROCESS_HEIGHT = int(os.getenv("GESTURE_PROCESS_HEIGHT", "240"))
GESTURE_MIN_DETECTION_CONFIDENCE = float(os.getenv("GESTURE_MIN_DETECTION_CONFIDENCE", "0.6"))
GESTURE_MIN_TRACKING_CONFIDENCE = float(os.getenv("GESTURE_MIN_TRACKING_CONFIDENCE", "0.5"))

# ── Enrollment ──────────────────────────────────────────────────────────
ENROLLED_MEMBERS_DIR = os.getenv("ENROLLED_MEMBERS_DIR", "enrolled_members")

# ── Audit trail (SQLite — swap for Postgres/MySQL in a multi-kiosk deployment) ──
DATA_DIR = os.getenv("DATA_DIR", "data")
DB_PATH = os.path.join(DATA_DIR, "gatekeeper.db")

# ── Logging ─────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR = os.getenv("LOG_DIR", "logs")
LOG_FILE = os.path.join(LOG_DIR, "gatekeeper.log")

_LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | req=%(request_id)s | "
    "%(name)-30s | %(message)s"
)


def configure_logging() -> None:
    """
    Call once at process startup. Tags every log line with a short
    request_id (see request_context.py) and writes to both stdout and a
    log file, so a single verification attempt can be traced end to end
    with `grep "req=<id>" logs/gatekeeper.log`.
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    formatter = logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    request_id_filter = RequestIdFilter()

    root_logger = logging.getLogger()
    root_logger.setLevel(LOG_LEVEL)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(request_id_filter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(request_id_filter)
    root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging configured | level=%s | file=%s | access_point_id=%s",
        LOG_LEVEL, LOG_FILE, ACCESS_POINT_ID,
    )
