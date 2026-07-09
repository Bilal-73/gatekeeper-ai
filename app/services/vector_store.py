"""
app/services/vector_store.py

Single source of truth for the Qdrant client + the enrolled-member face
collection. QdrantClient is instantiated exactly once here — every other
module imports `client` from here rather than creating its own.
"""

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    VectorParams,
)

from app.core.config import (
    FACE_VECTOR_SIZE,
    QDRANT_COLLECTION,
    QDRANT_HOST,
    QDRANT_PORT,
)

logger = logging.getLogger(__name__)

logger.info("Connecting to Qdrant at %s:%s ...", QDRANT_HOST, QDRANT_PORT)
client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
logger.info("Qdrant client ready (collection target: '%s').", QDRANT_COLLECTION)


def _ensure_member_id_index() -> None:
    try:
        client.create_payload_index(
            collection_name=QDRANT_COLLECTION,
            field_name="member_id",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        logger.info("Payload index on 'member_id' ensured for '%s'.", QDRANT_COLLECTION)
    except Exception as exc:
        logger.debug("create_payload_index('member_id') skipped (likely already exists): %s", exc)


def init_collection() -> None:
    existing = [c.name for c in client.get_collections().collections]
    logger.debug("Existing Qdrant collections: %s", existing)

    if QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=FACE_VECTOR_SIZE, distance=Distance.COSINE),
        )
        logger.info("Collection '%s' created (vector_size=%d, distance=COSINE).",
                    QDRANT_COLLECTION, FACE_VECTOR_SIZE)
    else:
        logger.info("Collection '%s' already exists — skipping creation.", QDRANT_COLLECTION)

    _ensure_member_id_index()


def recreate_collection() -> None:
    """Destructive — drops and rebuilds the collection. Used by `--recreate`."""
    existing = [c.name for c in client.get_collections().collections]

    if QDRANT_COLLECTION in existing:
        client.delete_collection(QDRANT_COLLECTION)
        logger.warning("Collection '%s' DELETED (recreate requested).", QDRANT_COLLECTION)

    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=VectorParams(size=FACE_VECTOR_SIZE, distance=Distance.COSINE),
    )
    logger.info("Collection '%s' recreated from scratch.", QDRANT_COLLECTION)

    _ensure_member_id_index()


def is_member_registered(member_id: str) -> bool:
    """True if at least one face embedding is enrolled for this member_id.
    Used to fail fast (404) before running any ML inference on an unknown id."""
    points, _ = client.scroll(
        collection_name=QDRANT_COLLECTION,
        scroll_filter=Filter(must=[FieldCondition(key="member_id", match=MatchValue(value=str(member_id)))]),
        limit=1,
    )
    found = len(points) > 0
    logger.debug("is_member_registered(member_id=%s) -> %s", member_id, found)
    return found
