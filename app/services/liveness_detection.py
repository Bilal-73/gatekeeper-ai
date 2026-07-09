"""
app/services/liveness_detection.py

Single job: given ONE captured photo, decide whether it looks like it was
taken of a phone/tablet/monitor screen rather than a real face directly in
front of the camera — the classic "hold a photo of the enrolled person up
to the camera" attack against an unmanned kiosk.

Three screen-specific signals, combined (worst score wins — one strong
tell is enough to flag it):

    1. Screen bezel — phones/tablets/monitors have a straight rectangular
       edge. Canny edges + Hough line detection look for long, straight,
       axis-aligned lines a real face + background doesn't produce.

    2. Moire pattern — screens create fine periodic patterns from the
       pixel grid interacting with the camera sensor, visible as energy
       in a specific band of the image's frequency spectrum (FFT).

    3. Specular glare — screens reflect ambient light, producing small,
       fully blown-out, low-saturation highlight clusters that skin
       doesn't.

HONEST LIMIT: this is a deterrent against a casual phone-photo replay
attack, not a certified anti-spoofing system. A borderless, glare-free,
high-res printed photo can still pass. A production deployment protecting
something high-value should swap this for a trained passive anti-spoofing
model (e.g. MiniFASNet / Silent-Face-Anti-Spoofing) behind this same
function signature.
"""

import logging
import time

import cv2
import numpy as np
import mediapipe as mp

from app.core.config import LIVENESS_SUSPICION_THRESHOLD

logger = logging.getLogger(__name__)

logger.info("Loading MediaPipe FaceMesh for liveness fallback detection ...")
_mp_face_mesh = mp.solutions.face_mesh
_face_mesh = _mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
)
logger.info("Liveness detection service ready. suspicion_threshold=%.2f", LIVENESS_SUSPICION_THRESHOLD)


def _face_bbox_from_landmarks(frame: np.ndarray, landmarks) -> tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
    y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
    return x1, y1, x2, y2


def _moire_pattern_suspicion(face_crop: np.ndarray) -> float:
    if face_crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128))
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log(np.abs(f) + 1)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    ring = mag[cy - 40:cy + 40, cx - 40:cx + 40]
    high_freq_energy = float(np.mean(ring)) if ring.size else 0.0
    return min(1.0, max(0.0, (high_freq_energy - 6.0) / 4.0))


def _screen_bezel_suspicion(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    h, w = gray.shape
    min_len = int(min(h, w) * 0.5)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=120,
                             minLineLength=min_len, maxLineGap=10)
    if lines is None:
        return 0.0

    strong_axis_aligned = 0
    for x1, y1, x2, y2 in lines[:, 0]:
        length = np.hypot(x2 - x1, y2 - y1)
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        axis_aligned = angle < 5 or abs(angle - 90) < 5 or abs(angle - 180) < 5
        if axis_aligned and length > min_len:
            strong_axis_aligned += 1

    return min(1.0, strong_axis_aligned / 4.0)


def _specular_glare_suspicion(face_crop: np.ndarray) -> float:
    if face_crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    blown_out = ((v > 240) & (s < 30)).sum()
    ratio = blown_out / v.size
    return min(1.0, ratio / 0.03)


def check_liveness(frame: np.ndarray, face_bbox: tuple | None = None) -> tuple[bool, str]:
    """
    Returns (is_live, reason). is_live is False if the frame looks like it
    was taken of a screen.

    face_bbox: (x1, y1, x2, y2) of the face already matched by
    verify_member_face(), in this frame's coordinate space. Pass this
    whenever available — it guarantees the crop analyzed here is the exact
    face that was just verified, not whichever face MediaPipe's own
    detector happens to find. Falls back to independent detection if not
    provided.
    """
    start = time.perf_counter()

    if frame is None or frame.size == 0:
        logger.warning("check_liveness called with an empty/None frame.")
        return False, "no frame"

    if face_bbox is not None:
        logger.debug("Using face_bbox=%s passed from face verification (no re-detection).", face_bbox)
        x1, y1, x2, y2 = face_bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            logger.warning("face_bbox=%s produced an empty crop on frame shape=%s.",
                           face_bbox, frame.shape)
            return False, "invalid face region"
    else:
        logger.debug("No face_bbox provided — running independent FaceMesh detection.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = _face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            logger.info("Liveness check found no face via fallback FaceMesh detection.")
            return False, "no face for liveness check"
        x1, y1, x2, y2 = _face_bbox_from_landmarks(frame, results.multi_face_landmarks[0].landmark)
        face_crop = frame[y1:y2, x1:x2]

    scores = {
        "bezel": _screen_bezel_suspicion(frame),
        "moire": _moire_pattern_suspicion(face_crop),
        "glare": _specular_glare_suspicion(face_crop),
    }
    worst_check, worst_score = max(scores.items(), key=lambda kv: kv[1])

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "check_liveness: scores=%s worst_check=%s worst_score=%.2f threshold=%.2f took=%.1fms",
        {k: round(v, 2) for k, v in scores.items()}, worst_check, worst_score,
        LIVENESS_SUSPICION_THRESHOLD, elapsed_ms,
    )

    if worst_score >= LIVENESS_SUSPICION_THRESHOLD:
        logger.info("Liveness check FAILED — suspected screen replay via '%s' signal.", worst_check)
        return False, f"photo appears to be taken from a screen ({worst_check})"

    logger.info("Liveness check PASSED.")
    return True, "passed screen-replay check"
