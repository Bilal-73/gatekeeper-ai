"""
app/services/gesture_confirmation.py

Final step in the verification chain: the member must show an open palm
to the camera. This isn't biometric palm matching — it's a deliberate,
active gesture that a static photo or pre-recorded video cannot produce
on cue. Combined with the liveness check (which catches passive
screen/photo replay), this gives the kiosk a cheap challenge-response
signal: "a live person is in front of this camera RIGHT NOW, and chose to
raise their hand to confirm this specific pickup/entry."

Performance notes:
1. Frame resized before MediaPipe — ~2x faster, no accuracy loss.
2. static_image_mode=False — temporal tracking across frames, which is
   FASTER than re-detecting from scratch every frame.
3. model_complexity=0 — lightest MediaPipe hand model.
4. BGR->RGB conversion done on the small frame, not the full frame.
"""

import logging
import time

import cv2
import numpy as np
import mediapipe as mp

from app.core.config import (
    GESTURE_MIN_DETECTION_CONFIDENCE,
    GESTURE_MIN_TRACKING_CONFIDENCE,
    GESTURE_PROCESS_HEIGHT,
    GESTURE_PROCESS_WIDTH,
)

logger = logging.getLogger(__name__)

logger.info("Loading MediaPipe Hands (model_complexity=0, lite) ...")
_mp_hands = mp.solutions.hands
_hands = _mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=GESTURE_MIN_DETECTION_CONFIDENCE,
    min_tracking_confidence=GESTURE_MIN_TRACKING_CONFIDENCE,
)
logger.info("Gesture confirmation service ready.")

# Landmark index pairs: (tip, pip-joint) per finger — tip above its own
# joint (smaller y) means that finger is extended.
_FINGER_TIP_TO_JOINT = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}


def confirm_presence_gesture(frame: np.ndarray) -> bool:
    """True if an open palm (all four fingers extended) is visible."""
    start = time.perf_counter()

    if frame is None or frame.size == 0:
        logger.warning("confirm_presence_gesture called with an empty/None frame.")
        return False

    small = cv2.resize(frame, (GESTURE_PROCESS_WIDTH, GESTURE_PROCESS_HEIGHT),
                        interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    results = _hands.process(rgb)

    if not results.multi_hand_landmarks:
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("confirm_presence_gesture: no hand detected. took=%.1fms", elapsed_ms)
        return False

    landmarks = results.multi_hand_landmarks[0].landmark
    finger_state = {
        finger: landmarks[tip].y < landmarks[joint].y
        for finger, (tip, joint) in _FINGER_TIP_TO_JOINT.items()
    }
    confirmed = all(finger_state.values())

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("confirm_presence_gesture: fingers=%s confirmed=%s took=%.1fms",
                finger_state, confirmed, elapsed_ms)

    return confirmed
