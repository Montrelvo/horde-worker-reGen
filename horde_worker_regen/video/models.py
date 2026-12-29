"""Request and response models for the video job pop/submit contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_VIDEO_MODEL = "Wan 2.1 14B Alpha"
ANIMATED_WEBP_CONTENT_TYPE = "image/webp"
ANIMATED_WEBP_OUTPUT_FORMAT = "animated_webp"


@dataclass
class VideoJob:
    """A video generation job returned by ``POST /v2/generate/video/pop``."""

    id: str
    payload: dict[str, Any]
    model: str
    ttl: int | None = None
    r2_upload: str | None = None
    r2_uploads: list[str] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)
    output_format: str = ANIMATED_WEBP_OUTPUT_FORMAT
    source_processing: str = "txt2vid"
    skipped: Any = None
    messages: list[Any] = field(default_factory=list)

    @property
    def prompt(self) -> str:
        """Return the job prompt, or an empty string when absent."""
        prompt = self.payload.get("prompt", "")
        return prompt if isinstance(prompt, str) else str(prompt)

    @property
    def seed(self) -> int:
        """Return the job seed, defaulting to 0."""
        seed = self.payload.get("seed", 0)
        try:
            return int(seed)
        except (TypeError, ValueError):
            return 0


def parse_video_job_pop_response(data: dict[str, Any] | None) -> VideoJob | None:
    """Parse a video pop response.

    An empty body, a missing ``id``, or a skipped-only payload means no job was assigned.

    Args:
        data: The decoded JSON object from the pop endpoint.

    Returns:
        The assigned job, or ``None`` when the worker should poll again.
    """
    if not data:
        return None
    job_id = data.get("id")
    if not job_id:
        return None
    payload = data.get("payload") or {}
    if not isinstance(payload, dict):
        payload = {}
    r2_uploads = data.get("r2_uploads") or []
    if not isinstance(r2_uploads, list):
        r2_uploads = []
    ids = data.get("ids") or []
    if not isinstance(ids, list):
        ids = []
    r2_upload = data.get("r2_upload")
    if not r2_upload and r2_uploads:
        r2_upload = r2_uploads[0]
    return VideoJob(
        id=str(job_id),
        payload=payload,
        model=str(data.get("model") or DEFAULT_VIDEO_MODEL),
        ttl=data.get("ttl"),
        r2_upload=str(r2_upload) if r2_upload else None,
        r2_uploads=[str(item) for item in r2_uploads],
        ids=[str(item) for item in ids],
        output_format=str(data.get("output_format") or ANIMATED_WEBP_OUTPUT_FORMAT),
        source_processing=str(data.get("source_processing") or "txt2vid"),
        skipped=data.get("skipped"),
        messages=list(data.get("messages") or []),
    )


def build_video_pop_request(
    *,
    name: str,
    models: list[str],
    nsfw: bool,
    bridge_agent: str,
    threads: int = 1,
    require_upfront_kudos: bool = False,
    extra_slow_worker: bool = False,
    priority_usernames: list[str] | None = None,
    blacklist: list[str] | None = None,
    amount: int = 1,
) -> dict[str, Any]:
    """Build the JSON body for ``POST /v2/generate/video/pop``.

    The field names match ``VideoJobPop`` / the shared job-pop parser in AI-Horde.
    """
    body: dict[str, Any] = {
        "name": name,
        "models": models,
        "nsfw": nsfw,
        "bridge_agent": bridge_agent,
        "threads": threads,
        "require_upfront_kudos": require_upfront_kudos,
        "extra_slow_worker": extra_slow_worker,
        "amount": amount,
    }
    if priority_usernames:
        body["priority_usernames"] = priority_usernames
    if blacklist:
        body["blacklist"] = blacklist
    return body


def build_video_submit_request(
    *,
    job_id: str,
    generation: str,
    state: str = "ok",
    seed: int = 0,
    gen_metadata: list[Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON body for ``POST /v2/generate/video/submit``."""
    body: dict[str, Any] = {
        "id": job_id,
        "generation": generation,
        "state": state,
        "seed": seed,
    }
    if gen_metadata:
        body["gen_metadata"] = gen_metadata
    return body
