"""HTTP client for the AI-Horde video pop and submit endpoints."""

from __future__ import annotations

from typing import Any, Protocol

import requests
from loguru import logger

from horde_worker_regen.video.models import (
    VideoJob,
    build_video_pop_request,
    build_video_submit_request,
    parse_video_job_pop_response,
)
from horde_worker_regen.video.timeouts import VideoTimeoutConfig
from horde_worker_regen.video.urls import video_pop_url, video_submit_url


class HttpSession(Protocol):
    """The subset of ``requests.Session`` used by the video worker."""

    def post(self, url: str, **kwargs: object) -> object:
        """Send an HTTP POST request."""

    def put(self, url: str, **kwargs: object) -> object:
        """Send an HTTP PUT request."""


class VideoHordeClient:
    """Talks to a custom or public Horde using the video worker contract."""

    def __init__(
        self,
        *,
        horde_url: str,
        api_key: str,
        client_agent: str,
        timeouts: VideoTimeoutConfig,
        session: HttpSession | None = None,
    ) -> None:
        """Initialise the client.

        Args:
            horde_url: The Horde API base URL, typically ending in ``/api/``.
            api_key: The worker owner's API key.
            client_agent: The ``Client-Agent`` header value.
            timeouts: Timeout configuration for pop, submit, and upload.
            session: Optional HTTP session, used by tests.
        """
        self.horde_url = horde_url
        self.api_key = api_key
        self.client_agent = client_agent
        self.timeouts = timeouts
        self.session = session or requests.Session()

    def _headers(self) -> dict[str, str]:
        """Return the API key and client-agent headers."""
        return {
            "apikey": self.api_key,
            "Client-Agent": self.client_agent,
            "Content-Type": "application/json",
        }

    def pop_job(self, request_body: dict[str, Any]) -> VideoJob | None:
        """Pop one video job from ``POST /v2/generate/video/pop``.

        Args:
            request_body: The job-pop JSON body.

        Returns:
            The assigned job, or ``None`` when no job is available.

        Raises:
            requests.HTTPError: If the Horde returns an unexpected error status.
        """
        url = video_pop_url(self.horde_url)
        response = self.session.post(
            url,
            json=request_body,
            headers=self._headers(),
            timeout=self.timeouts.submit_timeout_seconds,
        )
        if response.status_code in {401, 403}:
            logger.error(f"Video job pop rejected ({response.status_code}): {response.text}")
            response.raise_for_status()
        if response.status_code >= 400:
            logger.warning(f"Video job pop failed ({response.status_code}): {response.text}")
            return None
        try:
            data = response.json()
        except ValueError:
            logger.error("Video job pop returned a non-JSON body")
            return None
        if not isinstance(data, dict):
            logger.error("Video job pop returned a non-object JSON body")
            return None
        return parse_video_job_pop_response(data)

    def submit_job(self, request_body: dict[str, Any]) -> dict[str, Any]:
        """Submit a completed video job to ``POST /v2/generate/video/submit``.

        Args:
            request_body: The job-submit JSON body.

        Returns:
            The decoded submit response.

        Raises:
            requests.HTTPError: If the Horde rejects the submit.
        """
        url = video_submit_url(self.horde_url)
        response = self.session.post(
            url,
            json=request_body,
            headers=self._headers(),
            timeout=self.timeouts.submit_timeout_seconds,
        )
        if response.status_code >= 400:
            logger.error(f"Video job submit failed ({response.status_code}): {response.text}")
            response.raise_for_status()
        try:
            data = response.json()
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}


def pop_request_from_bridge_data(bridge_data: object, *, bridge_agent: str) -> dict[str, Any]:
    """Build a video pop body from reGen bridge data."""
    models = list(getattr(bridge_data, "video_models_to_load", None) or ["Wan 2.1 14B Alpha"])
    worker_name = (
        getattr(bridge_data, "video_worker_name", None)
        or getattr(bridge_data, "dreamer_worker_name", None)
        or "An Awesome Video Worker"
    )
    return build_video_pop_request(
        name=str(worker_name),
        models=models,
        nsfw=bool(getattr(bridge_data, "nsfw", True)),
        bridge_agent=bridge_agent,
        threads=int(getattr(bridge_data, "max_threads", 1) or 1),
        require_upfront_kudos=bool(getattr(bridge_data, "require_upfront_kudos", False)),
        extra_slow_worker=bool(getattr(bridge_data, "extra_slow_worker", False)),
        priority_usernames=list(getattr(bridge_data, "priority_usernames", None) or []),
        blacklist=list(getattr(bridge_data, "blacklist", None) or []),
        amount=1,
    )


# Re-export submit builder so callers can import it from the API module.
build_submit_request = build_video_submit_request
