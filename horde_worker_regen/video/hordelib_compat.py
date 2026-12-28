"""Compatibility helpers for running against Montrelvo/hordelib main."""

from __future__ import annotations

from typing import Any

from loguru import logger

MONTRELVO_HORDELIB_GIT_URL = "git+https://github.com/Montrelvo/hordelib.git@main"


def hordelib_supports_video_inference() -> bool:
    """Return whether the installed hordelib exposes ``HordeLib.basic_inference_video``."""
    try:
        from hordelib.horde import HordeLib
    except Exception as exc:
        logger.debug(f"hordelib is not importable: {type(exc).__name__}: {exc}")
        return False
    return hasattr(HordeLib, "basic_inference_video")


def require_video_hordelib() -> None:
    """Raise a clear error when the installed engine cannot run Wan video jobs."""
    if hordelib_supports_video_inference():
        return
    raise RuntimeError(
        "Video worker mode requires Montrelvo/hordelib main, which provides "
        "HordeLib.basic_inference_video and ResultingVideoReturn. Install it with "
        f"`pip install '{MONTRELVO_HORDELIB_GIT_URL}'` or `pip install -r requirements.video.txt`.",
    )


def initialise_hordelib() -> None:
    """Initialise hordelib/ComfyUI for video inference."""
    require_video_hordelib()
    import hordelib

    if hasattr(hordelib, "is_initialised") and hordelib.is_initialised():
        return
    hordelib.initialise()


def create_horde_lib() -> object:
    """Create a HordeLib instance after ensuring video inference is available."""
    initialise_hordelib()
    from hordelib.horde import HordeLib

    return HordeLib()


def build_video_payload(payload: dict[str, Any]) -> object:
    """Build a hordelib video payload from a Horde job payload dict.

    Prefers ``VideoGenPayload.from_horde_dict`` when Montrelvo/hordelib is installed.
    Falls back to the raw dict so tests can run without that package.
    """
    try:
        from hordelib.api import VideoGenPayload
    except Exception:
        try:
            from hordelib.pipeline.payload_video import VideoGenPayload
        except Exception:
            return dict(payload)
    return VideoGenPayload.from_horde_dict(payload)
