"""Helpers for resolving the custom Horde API base URL used by video workers."""

from __future__ import annotations

import os
from urllib.parse import urljoin

DEFAULT_HORDE_URL = "https://aihorde.net/api/"


def normalize_horde_url(horde_url: str | None) -> str:
    """Return a Horde API base URL that always ends with ``/api/``.

    Args:
        horde_url: A configured Horde URL, with or without a trailing slash.

    Returns:
        The normalized API base URL.
    """
    url = (horde_url or DEFAULT_HORDE_URL).strip()
    if not url:
        url = DEFAULT_HORDE_URL
    if not url.endswith("/"):
        url += "/"
    if url.endswith("/api/"):
        return url
    if url.endswith("/api"):
        return url + "/"
    return urljoin(url, "api/")


def resolve_horde_url(configured_horde_url: str | None = None) -> str:
    """Resolve the Horde URL from ``AI_HORDE_URL``, then config, then the public default.

    Args:
        configured_horde_url: The ``horde_url`` value from bridge data, if any.

    Returns:
        The normalized API base URL.
    """
    env_url = os.getenv("AI_HORDE_URL") or os.getenv("AI_HORDE_DEV_URL")
    return normalize_horde_url(env_url or configured_horde_url)


def video_pop_url(horde_url: str) -> str:
    """Return the ``POST /v2/generate/video/pop`` URL for ``horde_url``."""
    return urljoin(normalize_horde_url(horde_url), "v2/generate/video/pop")


def video_submit_url(horde_url: str) -> str:
    """Return the ``POST /v2/generate/video/submit`` URL for ``horde_url``."""
    return urljoin(normalize_horde_url(horde_url), "v2/generate/video/submit")
