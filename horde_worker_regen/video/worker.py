"""Video worker loop: pop, infer, safety-check keyframes, upload, and submit."""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable
from typing import Any

from loguru import logger

import horde_worker_regen
from horde_worker_regen.video.api import VideoHordeClient, pop_request_from_bridge_data
from horde_worker_regen.video.hordelib_compat import require_video_hordelib
from horde_worker_regen.video.inference import (
    HordeLibVideoInferencer,
    VideoInferenceResult,
    run_video_inference_with_timeout,
)
from horde_worker_regen.video.models import VideoJob, build_video_submit_request
from horde_worker_regen.video.safety import SafetyChecker, VideoSafetyResult, check_video_keyframes
from horde_worker_regen.video.timeouts import VideoTimeoutConfig, video_timeouts_from_bridge_data
from horde_worker_regen.video.upload import prepare_video_generation_payload
from horde_worker_regen.video.urls import resolve_horde_url

Inferencer = Callable[[VideoJob], VideoInferenceResult]


def is_video_worker_mode(bridge_data: object | None = None) -> bool:
    """Return whether this process should run the video worker path."""
    env_mode = (os.getenv("AIWORKER_WORKER_TYPE") or os.getenv("AIWORKER_WORKER_MODE") or "").strip().lower()
    if env_mode in {"video", "vid", "wan"}:
        return True
    if env_mode in {"image", "img", "dreamer"}:
        return False
    if bridge_data is None:
        return False
    configured = str(getattr(bridge_data, "worker_type", "image") or "image").strip().lower()
    return configured in {"video", "vid", "wan"}


def video_bridge_agent() -> str:
    """Return the Client-Agent / bridge_agent string for this worker."""
    return f"AI Horde Worker reGen:{horde_worker_regen.__version__}:" "https://github.com/Montrelvo/horde-worker-reGen"


class VideoWorker:
    """A single-threaded Wan video worker."""

    def __init__(
        self,
        bridge_data: object,
        *,
        client: VideoHordeClient | None = None,
        inferencer: Inferencer | None = None,
        safety_checker: SafetyChecker | None = None,
        timeouts: VideoTimeoutConfig | None = None,
    ) -> None:
        """Initialise the video worker.

        Args:
            bridge_data: Loaded reGen bridge data.
            client: Optional Horde client, used by tests.
            inferencer: Optional inference callable, used by tests.
            safety_checker: Optional horde-safety checker, used by tests.
            timeouts: Optional timeout configuration.
        """
        self.bridge_data = bridge_data
        self.timeouts = timeouts or video_timeouts_from_bridge_data(bridge_data)
        horde_url = resolve_horde_url(getattr(bridge_data, "horde_url", None))
        self.client = client or VideoHordeClient(
            horde_url=horde_url,
            api_key=str(getattr(bridge_data, "api_key", "")),
            client_agent=video_bridge_agent(),
            timeouts=self.timeouts,
        )
        self.inferencer = inferencer
        self.safety_checker = safety_checker
        self._stop = False

    def request_stop(self) -> None:
        """Ask the worker loop to exit after the current job."""
        self._stop = True

    def _ensure_inferencer(self) -> Inferencer:
        """Return the configured inferencer, creating the hordelib one if needed."""
        if self.inferencer is None:
            require_video_hordelib()
            self.inferencer = HordeLibVideoInferencer().infer
        return self.inferencer

    def process_job(self, job: VideoJob) -> dict[str, Any]:
        """Run inference, keyframe safety, upload, and submit for one job.

        Args:
            job: The popped video job.

        Returns:
            The Horde submit response, or an empty dict when submit was skipped.
        """
        logger.info(f"Processing video job {job.id} with model {job.model}")
        try:
            inference_result = run_video_inference_with_timeout(
                self._ensure_inferencer(),
                job,
                self.timeouts,
            )
        except TimeoutError as exc:
            logger.error(str(exc))
            return self._submit(job, generation="R2", state="faulted")
        except Exception as exc:
            logger.exception(f"Video inference failed for job {job.id}: {type(exc).__name__}: {exc}")
            return self._submit(job, generation="R2", state="faulted")

        safety = check_video_keyframes(
            inference_result.keyframes,
            prompt=job.prompt,
            nsfw_worker=bool(getattr(self.bridge_data, "nsfw", True)),
            censor_nsfw=bool(getattr(self.bridge_data, "censor_nsfw", False)),
            checker=self.safety_checker,
            cpu_only=not bool(getattr(self.bridge_data, "safety_on_gpu", False)),
        )
        if safety.failed or safety.is_csam or safety.censored:
            return self._submit_unsafe(job, safety)

        generation = prepare_video_generation_payload(
            session=self.client.session,
            raw_bytes=inference_result.raw_bytes,
            r2_upload_url=job.r2_upload,
            timeouts=self.timeouts,
        )
        if generation is None:
            return self._submit(job, generation="R2", state="faulted")
        return self._submit(job, generation=generation, state="ok", seed=inference_result.seed or job.seed)

    def _submit_unsafe(self, job: VideoJob, safety: VideoSafetyResult) -> dict[str, Any]:
        """Submit a safety-rejected job without uploading the original clip."""
        if safety.is_csam:
            state = "csam"
        elif safety.failed:
            state = "faulted"
        else:
            state = "censored"
        logger.warning(f"Video job {job.id} failed safety checks; submitting state={state}")
        # Do not upload the original animated WebP when any sampled keyframe is unsafe.
        return self._submit(job, generation="R2", state=state)

    def _submit(
        self,
        job: VideoJob,
        *,
        generation: str,
        state: str,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Submit one video job result to the Horde."""
        body = build_video_submit_request(
            job_id=job.id,
            generation=generation,
            state=state,
            seed=job.seed if seed is None else seed,
        )
        try:
            response = self.client.submit_job(body)
        except Exception as exc:
            logger.error(f"Failed to submit video job {job.id}: {type(exc).__name__}: {exc}")
            return {}
        logger.info(f"Submitted video job {job.id} with state={state}")
        return response

    def pop_once(self) -> VideoJob | None:
        """Pop a single video job using the current bridge data."""
        request_body = pop_request_from_bridge_data(self.bridge_data, bridge_agent=video_bridge_agent())
        return self.client.pop_job(request_body)

    def run(self, *, max_jobs: int | None = None) -> None:
        """Poll for video jobs until stopped.

        Args:
            max_jobs: Optional cap used by tests.
        """
        processed = 0
        logger.info(
            f"Starting video worker against {self.client.horde_url} "
            f"(upload timeout {self.timeouts.upload_timeout_seconds}s, "
            f"process timeout {self.timeouts.process_timeout_seconds}s)",
        )
        while not self._stop:
            try:
                job = self.pop_once()
            except Exception as exc:
                logger.error(f"Video job pop failed: {type(exc).__name__}: {exc}")
                time.sleep(self.timeouts.pop_interval_seconds)
                continue
            if job is None:
                time.sleep(self.timeouts.pop_interval_seconds)
                if max_jobs is not None and processed >= max_jobs:
                    break
                continue
            self.process_job(job)
            processed += 1
            if max_jobs is not None and processed >= max_jobs:
                break


def start_video_worker(bridge_data: object) -> None:
    """Start the video worker loop from loaded bridge data."""
    worker = VideoWorker(bridge_data)

    def _handle_signal(sig: int, _frame: object) -> None:
        logger.warning(f"Caught signal {sig}; stopping video worker after the current job")
        worker.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    worker.run()
