"""Upload helpers that preserve animated WebP bytes."""

from __future__ import annotations

import base64
from typing import Protocol

from loguru import logger

from horde_worker_regen.video.models import ANIMATED_WEBP_CONTENT_TYPE
from horde_worker_regen.video.timeouts import VideoTimeoutConfig


class UploadSession(Protocol):
    """The subset of an HTTP session used for animated WebP uploads."""

    def put(self, url: str, **kwargs: object) -> object:
        """Send an HTTP PUT request."""


def looks_like_animated_webp(payload: bytes) -> bool:
    """Return whether ``payload`` is a WebP container that carries an ANIM chunk.

    The check reads container markers only. It does not decode frames.
    """
    if len(payload) < 16 or payload[0:4] != b"RIFF" or payload[8:12] != b"WEBP":
        return False
    return b"ANIM" in payload


def encode_raw_webp_base64(raw_bytes: bytes) -> str:
    """Encode untouched animated WebP bytes as base64 for the submit fallback."""
    return base64.b64encode(raw_bytes).decode("ascii")


def upload_raw_animated_webp(
    *,
    session: UploadSession,
    r2_upload_url: str,
    raw_bytes: bytes,
    timeouts: VideoTimeoutConfig,
) -> bool:
    """PUT the untouched animated WebP to the presigned upload URL.

    The bytes are sent as-is with ``Content-Type: image/webp``. They are never opened
    with PIL, because that would drop every frame after the first.

    Args:
        session: An HTTP session with a ``put`` method.
        r2_upload_url: The presigned upload URL from the pop response.
        raw_bytes: The animated WebP produced by hordelib.
        timeouts: Upload timeout configuration.

    Returns:
        ``True`` when the object store accepted the upload.
    """
    if not raw_bytes:
        logger.error("Refusing to upload an empty video payload")
        return False
    if not looks_like_animated_webp(raw_bytes):
        logger.warning("Video payload is missing an ANIM chunk; uploading the submitted bytes unchanged")

    response = session.put(
        r2_upload_url,
        data=raw_bytes,
        headers={"Content-Type": ANIMATED_WEBP_CONTENT_TYPE},
        timeout=timeouts.upload_timeout_seconds,
    )
    status_code = getattr(response, "status_code", None)
    if status_code != 200:
        logger.error(f"Failed to upload animated WebP to R2: HTTP {status_code}")
        return False
    return True


def prepare_video_generation_payload(
    *,
    session: UploadSession,
    raw_bytes: bytes,
    r2_upload_url: str | None,
    timeouts: VideoTimeoutConfig,
) -> str | None:
    """Return the submit ``generation`` value for a completed video.

    When ``r2_upload`` is present, upload the raw bytes and submit ``R2``. Otherwise
    fall back to a base64 encoding of the same untouched bytes.

    Args:
        session: An HTTP session with a ``put`` method.
        raw_bytes: The animated WebP produced by hordelib.
        r2_upload_url: The presigned upload URL, if the Horde provided one.
        timeouts: Upload timeout configuration.

    Returns:
        ``R2``, a base64 payload, or ``None`` when the R2 upload failed.
    """
    if r2_upload_url:
        uploaded = upload_raw_animated_webp(
            session=session,
            r2_upload_url=r2_upload_url,
            raw_bytes=raw_bytes,
            timeouts=timeouts,
        )
        if not uploaded:
            return None
        return "R2"
    logger.info("No r2_upload URL was provided; submitting the animated WebP as base64")
    return encode_raw_webp_base64(raw_bytes)
