"""Run horde-safety on sampled video keyframes rather than the animated WebP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from loguru import logger


class SafetyChecker(Protocol):
    """The subset of ``NSFWChecker`` used by the video worker."""

    def check_for_nsfw(self, image: object, prompt: str, model_info: object = None) -> object:
        """Evaluate one still frame."""


@dataclass
class VideoSafetyResult:
    """Aggregated safety outcome for a clip's sampled keyframes."""

    is_nsfw: bool = False
    is_csam: bool = False
    failed: bool = False
    censored: bool = False
    frames_checked: int = 0


def _default_checker(*, cpu_only: bool = True) -> SafetyChecker:
    """Load the default horde-safety checker."""
    from horde_safety.deep_danbooru_model import get_deep_danbooru_model
    from horde_safety.interrogate import get_interrogator_no_blip
    from horde_safety.nsfw_checker_class import NSFWChecker

    device = "cpu" if cpu_only else "cuda"
    interrogator = get_interrogator_no_blip(device=device)
    deep_danbooru_model = get_deep_danbooru_model(device=device)
    return NSFWChecker(interrogator, deep_danbooru_model)


def check_video_keyframes(
    keyframes: list[object],
    *,
    prompt: str,
    nsfw_worker: bool,
    censor_nsfw: bool,
    checker: SafetyChecker | None = None,
    cpu_only: bool = True,
) -> VideoSafetyResult:
    """Evaluate first/middle/last PIL keyframes with horde-safety.

    The animated WebP is never opened as a still image. Callers must pass the
    sampled PIL frames from ``ResultingVideoReturn.keyframes``.

    Args:
        keyframes: Sampled PIL frames.
        prompt: The job prompt, forwarded to horde-safety.
        nsfw_worker: Whether this worker is allowed to serve NSFW.
        censor_nsfw: Whether NSFW frames should be treated as censored.
        checker: Optional injected safety checker.
        cpu_only: Whether to load horde-safety on CPU.

    Returns:
        The aggregated safety result.
    """
    if not keyframes:
        logger.error("Video safety check received no keyframes")
        return VideoSafetyResult(failed=True, censored=True)

    safety_checker = checker or _default_checker(cpu_only=cpu_only)
    result = VideoSafetyResult()

    for index, frame in enumerate(keyframes):
        if frame is None:
            logger.error(f"Video keyframe {index} is missing")
            result.failed = True
            result.censored = True
            continue
        try:
            nsfw_result = safety_checker.check_for_nsfw(image=frame, prompt=prompt, model_info=None)
        except Exception as exc:
            logger.error(f"Video keyframe {index} safety check failed: {type(exc).__name__}: {exc}")
            result.failed = True
            result.censored = True
            continue

        result.frames_checked += 1
        is_nsfw = bool(getattr(nsfw_result, "is_nsfw", False))
        is_csam = bool(getattr(nsfw_result, "is_csam", False))
        if is_csam:
            result.is_csam = True
            result.censored = True
            logger.warning(f"CSAM detected in video keyframe {index}")
        if is_nsfw:
            result.is_nsfw = True
            if (not nsfw_worker) or censor_nsfw:
                result.censored = True
                logger.info(f"NSFW detected in video keyframe {index}")

    if result.failed:
        result.censored = True
    return result
