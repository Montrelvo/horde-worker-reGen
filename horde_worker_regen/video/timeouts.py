"""Configurable timeouts for multi-minute Wan video jobs."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_VIDEO_UPLOAD_TIMEOUT_SECONDS = 120
DEFAULT_VIDEO_PROCESS_TIMEOUT_SECONDS = 1800
DEFAULT_VIDEO_HEARTBEAT_TIMEOUT_SECONDS = 300
DEFAULT_VIDEO_POP_INTERVAL_SECONDS = 2.0
DEFAULT_VIDEO_SUBMIT_TIMEOUT_SECONDS = 60


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class VideoTimeoutConfig:
    """Timeouts used by the video worker job path."""

    upload_timeout_seconds: int = DEFAULT_VIDEO_UPLOAD_TIMEOUT_SECONDS
    process_timeout_seconds: int = DEFAULT_VIDEO_PROCESS_TIMEOUT_SECONDS
    heartbeat_timeout_seconds: int = DEFAULT_VIDEO_HEARTBEAT_TIMEOUT_SECONDS
    pop_interval_seconds: float = DEFAULT_VIDEO_POP_INTERVAL_SECONDS
    submit_timeout_seconds: int = DEFAULT_VIDEO_SUBMIT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        """Reject non-positive timeout values."""
        if self.upload_timeout_seconds < 1:
            raise ValueError("upload_timeout_seconds must be at least 1")
        if self.process_timeout_seconds < 1:
            raise ValueError("process_timeout_seconds must be at least 1")
        if self.heartbeat_timeout_seconds < 1:
            raise ValueError("heartbeat_timeout_seconds must be at least 1")
        if self.pop_interval_seconds <= 0:
            raise ValueError("pop_interval_seconds must be greater than 0")
        if self.submit_timeout_seconds < 1:
            raise ValueError("submit_timeout_seconds must be at least 1")


def video_timeouts_from_bridge_data(bridge_data: object | None = None) -> VideoTimeoutConfig:
    """Build timeout config from bridge data, with environment variable overrides.

    Environment variables take precedence so RunPod pods can raise timeouts without
    rewriting ``bridgeData.yaml``.

    Args:
        bridge_data: Optional config object with video timeout attributes.

    Returns:
        The resolved timeout configuration.
    """
    upload = DEFAULT_VIDEO_UPLOAD_TIMEOUT_SECONDS
    process = DEFAULT_VIDEO_PROCESS_TIMEOUT_SECONDS
    heartbeat = DEFAULT_VIDEO_HEARTBEAT_TIMEOUT_SECONDS
    pop_interval = DEFAULT_VIDEO_POP_INTERVAL_SECONDS
    submit = DEFAULT_VIDEO_SUBMIT_TIMEOUT_SECONDS

    if bridge_data is not None:
        upload = int(getattr(bridge_data, "video_upload_timeout", upload))
        process = int(getattr(bridge_data, "video_process_timeout", process))
        heartbeat = int(getattr(bridge_data, "video_heartbeat_timeout", heartbeat))
        pop_interval = float(getattr(bridge_data, "video_job_pop_interval", pop_interval))
        submit = int(getattr(bridge_data, "video_submit_timeout", submit))

    return VideoTimeoutConfig(
        upload_timeout_seconds=_env_int("AIWORKER_VIDEO_UPLOAD_TIMEOUT", upload),
        process_timeout_seconds=_env_int("AIWORKER_VIDEO_PROCESS_TIMEOUT", process),
        heartbeat_timeout_seconds=_env_int("AIWORKER_VIDEO_HEARTBEAT_TIMEOUT", heartbeat),
        pop_interval_seconds=_env_float("AIWORKER_VIDEO_JOB_POP_INTERVAL", pop_interval),
        submit_timeout_seconds=_env_int("AIWORKER_VIDEO_SUBMIT_TIMEOUT", submit),
    )
