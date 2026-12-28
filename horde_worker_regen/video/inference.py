"""Handoff from a popped video job to ``HordeLib.basic_inference_video``."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from horde_worker_regen.video.hordelib_compat import build_video_payload, create_horde_lib
from horde_worker_regen.video.models import VideoJob
from horde_worker_regen.video.timeouts import VideoTimeoutConfig


@dataclass
class VideoInferenceResult:
    """A GPU-free view of ``ResultingVideoReturn`` used by the worker and tests."""

    raw_bytes: bytes
    mime_type: str = "image/webp"
    output_format: str = "animated_webp"
    frame_count: int = 0
    fps: float = 16.0
    keyframes: list[object] = field(default_factory=list)
    faults: list[object] = field(default_factory=list)
    seed: int = 0


def payload_dict_from_job(job: VideoJob) -> dict[str, Any]:
    """Return the inference payload for a popped video job."""
    payload = dict(job.payload)
    payload.setdefault("prompt", job.prompt)
    if "frames" not in payload and "length" in payload:
        payload["frames"] = payload["length"]
    if "steps" not in payload and "ddim_steps" in payload:
        payload["steps"] = payload["ddim_steps"]
    return payload


def result_from_hordelib(result: object, *, seed: int = 0) -> VideoInferenceResult:
    """Convert a hordelib ``ResultingVideoReturn`` into the worker result type."""
    raw_bytes = getattr(result, "raw_bytes", None)
    if not isinstance(raw_bytes, bytes | bytearray):
        raise TypeError("Video inference result is missing raw_bytes")
    keyframes = list(getattr(result, "keyframes", None) or [])
    return VideoInferenceResult(
        raw_bytes=bytes(raw_bytes),
        mime_type=str(getattr(result, "mime_type", "image/webp")),
        output_format=str(getattr(result, "output_format", "animated_webp")),
        frame_count=int(getattr(result, "frame_count", 0) or 0),
        fps=float(getattr(result, "fps", 16.0) or 16.0),
        keyframes=keyframes,
        faults=list(getattr(result, "faults", None) or []),
        seed=seed,
    )


class HordeLibVideoInferencer:
    """Runs Wan video inference through Montrelvo/hordelib."""

    def __init__(self, horde_lib: object | None = None) -> None:
        """Initialise the inferencer.

        Args:
            horde_lib: Optional pre-built HordeLib instance, used by tests.
        """
        self._horde_lib = horde_lib

    def _lib(self) -> object:
        """Return the HordeLib instance, creating it on first use."""
        if self._horde_lib is None:
            self._horde_lib = create_horde_lib()
        return self._horde_lib

    def infer(self, job: VideoJob) -> VideoInferenceResult:
        """Invoke ``HordeLib.basic_inference_video`` for ``job``."""
        payload = payload_dict_from_job(job)
        typed_payload = build_video_payload(payload)
        logger.info(
            f"Starting video inference for job {job.id} "
            f"({payload.get('width')}x{payload.get('height')}, "
            f"{payload.get('frames', payload.get('length'))} frames)",
        )
        horde_lib = self._lib()
        result = horde_lib.basic_inference_video(typed_payload)  # type: ignore[attr-defined]
        return result_from_hordelib(result, seed=job.seed)


def run_video_inference_with_timeout(
    inferencer: Callable[[VideoJob], VideoInferenceResult],
    job: VideoJob,
    timeouts: VideoTimeoutConfig,
    *,
    heartbeat_callback: Callable[[float], None] | None = None,
) -> VideoInferenceResult:
    """Run video inference with a process timeout and periodic heartbeat logs.

    Args:
        inferencer: Callable that performs the actual inference.
        job: The popped video job.
        timeouts: Timeout configuration.
        heartbeat_callback: Optional callback invoked while waiting.

    Returns:
        The inference result.

    Raises:
        TimeoutError: If inference exceeds ``process_timeout_seconds``.
    """
    started = time.monotonic()
    heartbeat_interval = min(30.0, float(timeouts.heartbeat_timeout_seconds))
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(inferencer, job)
        while True:
            elapsed = time.monotonic() - started
            remaining = timeouts.process_timeout_seconds - elapsed
            if remaining <= 0:
                future.cancel()
                raise TimeoutError(
                    f"Video inference for job {job.id} exceeded " f"{timeouts.process_timeout_seconds} seconds",
                )
            wait_for = min(heartbeat_interval, remaining)
            try:
                return future.result(timeout=wait_for)
            except FuturesTimeoutError:
                if heartbeat_callback is not None:
                    heartbeat_callback(elapsed)
                else:
                    logger.info(
                        f"Video inference heartbeat for job {job.id}: "
                        f"{elapsed:.0f}s elapsed "
                        f"(timeout {timeouts.process_timeout_seconds}s, "
                        f"heartbeat window {timeouts.heartbeat_timeout_seconds}s)",
                    )
                if elapsed >= timeouts.heartbeat_timeout_seconds:
                    logger.warning(
                        f"Video job {job.id} has been running for {elapsed:.0f}s, "
                        "which is past the configured heartbeat timeout. "
                        "The process timeout still applies.",
                    )
