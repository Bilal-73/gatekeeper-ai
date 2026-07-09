"""
scripts/enroll_members.py

Reads enrolled_members/<Name>(<id>)/*.jpg and upserts one Qdrant point
per photo, payload = {"name": ..., "member_id": ..., "enrollment_photo": ...}
— matching what app/services/face_recognition.py filters on.

A member can have multiple enrollment photos; verify_member_face() picks
whichever one scores highest against the live frame at verification time.

Run from the project root:
    python -m scripts.enroll_members               # incremental
    python -m scripts.enroll_members --recreate     # wipe + rebuild collection
"""

import logging
import os
import re
import sys
import time
from uuid import uuid4

import cv2
from insightface.app import FaceAnalysis
from qdrant_client.models import PointStruct

from app.core.config import ENROLLED_MEMBERS_DIR, configure_logging
from app.services.vector_store import client, QDRANT_COLLECTION, init_collection, recreate_collection

configure_logging()
logger = logging.getLogger(__name__)

FOLDER_NAME_PATTERN = re.compile(r"^(.*?)\((.*?)\)$")  # e.g. "Jane Doe(1042)"


def _load_face_model() -> FaceAnalysis:
    logger.info("Loading InsightFace model 'buffalo_l' for enrollment ...")
    model = FaceAnalysis(name="buffalo_l")
    model.prepare(ctx_id=0, det_size=(320, 320))
    logger.info("Enrollment face model ready.")
    return model


def enroll_all_members(recreate: bool = False) -> None:
    if recreate:
        logger.warning("Recreate flag set — wiping and rebuilding the Qdrant collection.")
        recreate_collection()
    else:
        init_collection()

    if not os.path.isdir(ENROLLED_MEMBERS_DIR):
        logger.error("Enrollment folder '%s' not found — nothing to enroll.", ENROLLED_MEMBERS_DIR)
        sys.exit(1)

    face_app = _load_face_model()

    total_enrolled = 0
    total_skipped_images = 0
    skipped_folders = 0
    start = time.perf_counter()

    member_folders = sorted(os.listdir(ENROLLED_MEMBERS_DIR))
    logger.info("Found %d entries in '%s'.", len(member_folders), ENROLLED_MEMBERS_DIR)

    for folder_name in member_folders:
        member_path = os.path.join(ENROLLED_MEMBERS_DIR, folder_name)
        if not os.path.isdir(member_path):
            continue

        match = FOLDER_NAME_PATTERN.match(folder_name)
        if not match:
            logger.warning(
                "Folder '%s' does not match 'Name(id)' — skipping. "
                "A member_id is required for per-member lookup at verify time.",
                folder_name,
            )
            skipped_folders += 1
            continue

        name = match.group(1).strip()
        member_id = match.group(2).strip()
        logger.info("Enrolling member: %s (member_id=%s) ...", name, member_id)

        image_files = [
            f for f in sorted(os.listdir(member_path))
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        logger.debug("Found %d candidate image(s) for %s (member_id=%s).", len(image_files), name, member_id)

        enrolled_for_member = 0

        for image_name in image_files:
            image_path = os.path.join(member_path, image_name)
            image = cv2.imread(image_path)
            if image is None:
                logger.warning("Cannot read image '%s' — skipping.", image_path)
                total_skipped_images += 1
                continue

            faces = face_app.get(image)
            if not faces:
                logger.warning("No face detected in '%s' — skipping.", image_path)
                total_skipped_images += 1
                continue

            best_face = max(faces, key=lambda f: f.det_score)
            if len(faces) > 1:
                logger.debug("'%s' contains %d faces — using the highest-confidence one (det_score=%.3f).",
                             image_path, len(faces), best_face.det_score)

            point = PointStruct(
                id=str(uuid4()),
                vector=best_face.embedding.tolist(),
                payload={
                    "name": name,
                    "member_id": member_id,
                    "enrollment_photo": image_name,
                },
            )
            client.upsert(collection_name=QDRANT_COLLECTION, points=[point])
            logger.info("  + enrolled %-15s (member_id=%s) <- %s", name, member_id, image_name)
            total_enrolled += 1
            enrolled_for_member += 1

        if enrolled_for_member == 0:
            logger.warning("No usable photos found for %s (member_id=%s) — ZERO embeddings enrolled.",
                           name, member_id)

    elapsed = time.perf_counter() - start
    logger.info(
        "DONE — %d embeddings enrolled, %d images skipped (no/failed face detection), "
        "%d folders skipped (bad naming). took=%.1fs",
        total_enrolled, total_skipped_images, skipped_folders, elapsed,
    )


if __name__ == "__main__":
    recreate_flag = "--recreate" in sys.argv
    enroll_all_members(recreate=recreate_flag)
