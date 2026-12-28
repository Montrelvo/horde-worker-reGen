"""GPU-free tests for the Wan video worker path."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from horde_worker_regen.bridge_data.data_model import reGenBridgeData
from horde_worker_regen.download_wan_models import WAN_MODEL_FILES, destination_for, download_wan_models
from horde_worker_regen.video.api import VideoHordeClient, pop_request_from_bridge_data
from horde_worker_regen.video.inference import (
    VideoInferenceResult,
    payload_dict_from_job,
    result_from_hordelib,
    run_video_inference_with_timeout,
)
from horde_worker_regen.video.models import parse_video_job_pop_response
from horde_worker_regen.video.safety import check_video_keyframes
from horde_worker_regen.video.timeouts import video_timeouts_from_bridge_data
from horde_worker_regen.video.upload import (
    encode_raw_webp_base64,
    looks_like_animated_webp,
    prepare_video_generation_payload,
    upload_raw_animated_webp,
)
from horde_worker_regen.video.urls import resolve_horde_url, video_pop_url, video_submit_url
from horde_worker_regen.video.worker import VideoWorker, is_video_worker_mode

ANIMATED_WEBP_BYTES = b"RIFF" + (32).to_bytes(4, "little") + b"WEBP" + b"ANIM" + b"\x00" * 16


class FakeResponse:
    """Minimal HTTP response used by the video worker tests."""

    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None, text: str = "") -> None:
        """Store a fake status code and JSON payload."""
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or str(payload)

    def json(self) -> dict[str, Any]:
        """Return the fake JSON payload."""
        return self._payload

    def raise_for_status(self) -> None:
        """Raise when the fake status code is an error."""
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Records POST/PUT calls without touching the network."""

    def __init__(self) -> None:
        """Initialise empty request logs and a default pop payload."""
        self.posts: list[dict[str, Any]] = []
        self.puts: list[dict[str, Any]] = []
        self.pop_payload: dict[str, Any] = {
            "id": "job-1",
            "ids": ["job-1"],
            "model": "Wan 2.1 14B Alpha",
            "ttl": 600,
            "r2_upload": "https://storage.example/upload/job-1.webp",
            "r2_uploads": ["https://storage.example/upload/job-1.webp"],
            "output_format": "animated_webp",
            "source_processing": "txt2vid",
            "payload": {
                "prompt": "a paper boat drifting on a pond",
                "width": 832,
                "height": 480,
                "frames": 33,
                "fps": 16,
                "steps": 20,
                "seed": 7,
            },
        }
        self.submit_payload: dict[str, Any] = {"reward": 10}

    def post(self, url: str, **kwargs: object) -> FakeResponse:
        """Record a POST and return the matching fake Horde response."""
        self.posts.append({"url": url, **kwargs})
        if url.endswith("/v2/generate/video/pop"):
            return FakeResponse(payload=self.pop_payload)
        if url.endswith("/v2/generate/video/submit"):
            return FakeResponse(payload=self.submit_payload)
        return FakeResponse(status_code=404, text="not found")

    def put(self, url: str, **kwargs: object) -> FakeResponse:
        """Record a PUT and report success."""
        self.puts.append({"url": url, **kwargs})
        return FakeResponse(status_code=200)


class FakeSafetyResult:
    """Stand-in for a horde-safety NSFW result."""

    def __init__(self, *, is_nsfw: bool = False, is_csam: bool = False) -> None:
        """Store the fake NSFW and CSAM flags."""
        self.is_nsfw = is_nsfw
        self.is_csam = is_csam


class FakeSafetyChecker:
    """Records keyframes passed to the safety checker."""

    def __init__(self, *, is_nsfw: bool = False, is_csam: bool = False) -> None:
        """Initialise the fake checker with fixed safety flags."""
        self.images: list[object] = []
        self.is_nsfw = is_nsfw
        self.is_csam = is_csam

    def check_for_nsfw(self, image: object, prompt: str, model_info: object = None) -> FakeSafetyResult:
        """Record the inspected frame and return the configured flags."""
        self.images.append(image)
        return FakeSafetyResult(is_nsfw=self.is_nsfw, is_csam=self.is_csam)


def _bridge_data(**overrides: object) -> SimpleNamespace:
    """Return a video-worker bridge-data stand-in."""
    data = {
        "api_key": "test-api-key",
        "horde_url": "https://horde.example/api/",
        "dreamer_worker_name": "Video Dreamer",
        "video_worker_name": "Video Worker",
        "video_models_to_load": ["Wan 2.1 14B Alpha"],
        "nsfw": True,
        "censor_nsfw": False,
        "safety_on_gpu": False,
        "max_threads": 1,
        "require_upfront_kudos": False,
        "extra_slow_worker": False,
        "priority_usernames": [],
        "blacklist": [],
        "worker_type": "video",
        "video_upload_timeout": 120,
        "video_process_timeout": 1800,
        "video_heartbeat_timeout": 300,
        "video_job_pop_interval": 0.01,
        "video_submit_timeout": 60,
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def test_custom_horde_url_pop_and_submit_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test custom horde url pop and submit paths."""
    monkeypatch.setenv("AI_HORDE_URL", "https://isolated.example/api/")
    assert resolve_horde_url("https://aihorde.net/api/") == "https://isolated.example/api/"
    assert video_pop_url("https://isolated.example/api") == "https://isolated.example/api/v2/generate/video/pop"
    assert video_submit_url("https://isolated.example") == "https://isolated.example/api/v2/generate/video/submit"


def test_video_job_pop_uses_custom_horde_url() -> None:
    """Test video job pop uses custom horde url."""
    session = FakeSession()
    timeouts = video_timeouts_from_bridge_data(_bridge_data())
    client = VideoHordeClient(
        horde_url="https://isolated.example/api/",
        api_key="test-api-key",
        client_agent="test-agent",
        timeouts=timeouts,
        session=session,
    )
    job = client.pop_job(pop_request_from_bridge_data(_bridge_data(), bridge_agent="test-agent"))
    assert job is not None
    assert job.id == "job-1"
    assert session.posts[0]["url"] == "https://isolated.example/api/v2/generate/video/pop"
    assert session.posts[0]["headers"]["apikey"] == "test-api-key"
    assert session.posts[0]["json"]["models"] == ["Wan 2.1 14B Alpha"]
    assert session.posts[0]["json"]["name"] == "Video Worker"


def test_parse_empty_pop_response() -> None:
    """Test parse empty pop response."""
    assert parse_video_job_pop_response({}) is None
    assert parse_video_job_pop_response({"skipped": {"nsfw": 1}}) is None


def test_inference_handoff_uses_job_payload() -> None:
    """Test inference handoff uses job payload."""
    job = parse_video_job_pop_response(FakeSession().pop_payload)
    assert job is not None
    payload = payload_dict_from_job(job)
    assert payload["prompt"] == "a paper boat drifting on a pond"
    assert payload["frames"] == 33
    assert payload["seed"] == 7

    seen: dict[str, Any] = {}

    class FakeHordeLib:
        """Stand-in for hordelib video inference."""

        def basic_inference_video(self, typed_payload: object) -> object:
            """Record the payload and return a fake animated WebP result."""
            seen["payload"] = typed_payload
            return SimpleNamespace(
                raw_bytes=ANIMATED_WEBP_BYTES,
                mime_type="image/webp",
                output_format="animated_webp",
                frame_count=33,
                fps=16,
                keyframes=["first", "middle", "last"],
                faults=[],
            )

    from horde_worker_regen.video.inference import HordeLibVideoInferencer

    result = HordeLibVideoInferencer(horde_lib=FakeHordeLib()).infer(job)
    assert result.raw_bytes == ANIMATED_WEBP_BYTES
    assert result.keyframes == ["first", "middle", "last"]
    assert seen["payload"]["prompt"] == "a paper boat drifting on a pond"


def test_result_from_hordelib_requires_raw_bytes() -> None:
    """Test result from hordelib requires raw bytes."""
    with pytest.raises(TypeError):
        result_from_hordelib(SimpleNamespace(raw_bytes=None))


def test_safety_runs_on_sampled_keyframes_only() -> None:
    """Test safety runs on sampled keyframes only."""
    checker = FakeSafetyChecker()
    keyframes = [object(), object(), object()]
    result = check_video_keyframes(
        keyframes,
        prompt="a paper boat",
        nsfw_worker=True,
        censor_nsfw=False,
        checker=checker,
    )
    assert result.frames_checked == 3
    assert checker.images == keyframes
    assert result.censored is False


def test_safety_censors_nsfw_on_sfw_worker() -> None:
    """Test safety censors nsfw on sfw worker."""
    checker = FakeSafetyChecker(is_nsfw=True)
    result = check_video_keyframes(
        [object(), object(), object()],
        prompt="a paper boat",
        nsfw_worker=False,
        censor_nsfw=False,
        checker=checker,
    )
    assert result.is_nsfw is True
    assert result.censored is True


def test_raw_animated_webp_upload_preserves_bytes_and_content_type() -> None:
    """Test raw animated webp upload preserves bytes and content type."""
    session = FakeSession()
    timeouts = video_timeouts_from_bridge_data(_bridge_data())
    assert looks_like_animated_webp(ANIMATED_WEBP_BYTES)
    uploaded = upload_raw_animated_webp(
        session=session,
        r2_upload_url="https://storage.example/upload/job-1.webp",
        raw_bytes=ANIMATED_WEBP_BYTES,
        timeouts=timeouts,
    )
    assert uploaded is True
    put = session.puts[0]
    assert put["data"] is ANIMATED_WEBP_BYTES
    assert put["headers"]["Content-Type"] == "image/webp"
    assert put["timeout"] >= 120


def test_base64_fallback_when_r2_upload_missing() -> None:
    """Test base64 fallback when r2 upload missing."""
    session = FakeSession()
    timeouts = video_timeouts_from_bridge_data(_bridge_data())
    generation = prepare_video_generation_payload(
        session=session,
        raw_bytes=ANIMATED_WEBP_BYTES,
        r2_upload_url=None,
        timeouts=timeouts,
    )
    assert generation == encode_raw_webp_base64(ANIMATED_WEBP_BYTES)
    assert base64.b64decode(generation) == ANIMATED_WEBP_BYTES
    assert session.puts == []


def test_timeout_config_from_bridge_data_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test timeout config from bridge data and env."""
    monkeypatch.delenv("AIWORKER_VIDEO_UPLOAD_TIMEOUT", raising=False)
    monkeypatch.delenv("AIWORKER_VIDEO_PROCESS_TIMEOUT", raising=False)
    timeouts = video_timeouts_from_bridge_data(_bridge_data(video_upload_timeout=150, video_process_timeout=2400))
    assert timeouts.upload_timeout_seconds == 150
    assert timeouts.process_timeout_seconds == 2400

    monkeypatch.setenv("AIWORKER_VIDEO_UPLOAD_TIMEOUT", "180")
    monkeypatch.setenv("AIWORKER_VIDEO_PROCESS_TIMEOUT", "3600")
    overridden = video_timeouts_from_bridge_data(_bridge_data())
    assert overridden.upload_timeout_seconds == 180
    assert overridden.process_timeout_seconds == 3600


def test_bridge_data_video_defaults() -> None:
    """Test bridge data video defaults."""
    parsed = reGenBridgeData.model_validate({})
    assert parsed.worker_type == "image"
    assert parsed.video_models_to_load == ["Wan 2.1 14B Alpha"]
    assert parsed.video_upload_timeout == 120
    assert parsed.video_process_timeout == 1800
    assert is_video_worker_mode(parsed) is False

    video_parsed = reGenBridgeData.model_validate({"worker_type": "video"})
    assert is_video_worker_mode(video_parsed) is True


def test_env_worker_type_enables_video_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test env worker type enables video mode."""
    monkeypatch.setenv("AIWORKER_WORKER_TYPE", "video")
    assert is_video_worker_mode(reGenBridgeData.model_validate({})) is True


def test_process_job_uploads_raw_webp_and_submits_r2() -> None:
    """Test process job uploads raw webp and submits r2."""
    session = FakeSession()
    timeouts = video_timeouts_from_bridge_data(_bridge_data())
    client = VideoHordeClient(
        horde_url="https://isolated.example/api/",
        api_key="test-api-key",
        client_agent="test-agent",
        timeouts=timeouts,
        session=session,
    )
    keyframes = [object(), object(), object()]

    def infer(job: object) -> VideoInferenceResult:
        return VideoInferenceResult(raw_bytes=ANIMATED_WEBP_BYTES, keyframes=keyframes, seed=7)

    worker = VideoWorker(
        _bridge_data(),
        client=client,
        inferencer=infer,
        safety_checker=FakeSafetyChecker(),
        timeouts=timeouts,
    )
    job = client.pop_job({"name": "Video Worker"})
    assert job is not None
    worker.process_job(job)

    assert session.puts[0]["data"] == ANIMATED_WEBP_BYTES
    submit = session.posts[-1]
    assert submit["url"].endswith("/v2/generate/video/submit")
    assert submit["json"]["generation"] == "R2"
    assert submit["json"]["state"] == "ok"
    assert submit["json"]["id"] == "job-1"


def test_unsafe_job_does_not_upload_original_webp() -> None:
    """Test unsafe job does not upload original webp."""
    session = FakeSession()
    timeouts = video_timeouts_from_bridge_data(_bridge_data())
    client = VideoHordeClient(
        horde_url="https://isolated.example/api/",
        api_key="test-api-key",
        client_agent="test-agent",
        timeouts=timeouts,
        session=session,
    )

    def infer(job: object) -> VideoInferenceResult:
        return VideoInferenceResult(raw_bytes=ANIMATED_WEBP_BYTES, keyframes=[object(), object(), object()])

    worker = VideoWorker(
        _bridge_data(nsfw=False),
        client=client,
        inferencer=infer,
        safety_checker=FakeSafetyChecker(is_nsfw=True),
        timeouts=timeouts,
    )
    job = parse_video_job_pop_response(session.pop_payload)
    assert job is not None
    worker.process_job(job)
    assert session.puts == []
    assert session.posts[-1]["json"]["state"] == "censored"


def test_inference_timeout_faults_job() -> None:
    """Test inference timeout faults job."""

    def slow_infer(job: object) -> VideoInferenceResult:
        import time

        time.sleep(1.2)
        return VideoInferenceResult(raw_bytes=ANIMATED_WEBP_BYTES)

    job = parse_video_job_pop_response(FakeSession().pop_payload)
    assert job is not None
    timeouts = video_timeouts_from_bridge_data(_bridge_data()).__class__(
        upload_timeout_seconds=120,
        process_timeout_seconds=1,
        heartbeat_timeout_seconds=1,
        pop_interval_seconds=0.01,
        submit_timeout_seconds=60,
    )
    with pytest.raises(TimeoutError):
        run_video_inference_with_timeout(slow_infer, job, timeouts)

    session = FakeSession()
    client = VideoHordeClient(
        horde_url="https://isolated.example/api/",
        api_key="test-api-key",
        client_agent="test-agent",
        timeouts=timeouts,
        session=session,
    )
    worker = VideoWorker(
        _bridge_data(),
        client=client,
        inferencer=slow_infer,
        safety_checker=FakeSafetyChecker(),
        timeouts=timeouts,
    )
    worker.process_job(job)
    assert session.posts[-1]["json"]["state"] == "faulted"


def test_wan_download_layout(tmp_path: Path) -> None:
    """Test wan download layout."""
    written: list[Path] = []

    def fake_download(url: str, destination: Path, session: object = None) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"model")
        written.append(destination)

    destinations = download_wan_models(tmp_path, downloader=fake_download)
    expected = [destination_for(entry, tmp_path) for entry in WAN_MODEL_FILES]
    assert destinations == expected
    assert (tmp_path / "compvis" / "wan2.1_t2v_14B_fp8_scaled.safetensors").is_file()
    assert (tmp_path / "text_encoders" / "umt5_xxl_fp8_e4m3fn_scaled.safetensors").is_file()
    assert (tmp_path / "lora" / "wan_alpha_2.1_rgba_lora.safetensors").is_file()
    assert (tmp_path / "vae" / "wan_alpha_2.1_vae_rgb_channel.safetensors").is_file()
    assert (tmp_path / "vae" / "wan_alpha_2.1_vae_alpha_channel.safetensors").is_file()
    assert (tmp_path / "lora" / "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors").is_file()
    assert len(written) == 6


def test_requirements_video_points_at_montrelvo_hordelib() -> None:
    """Test requirements video points at montrelvo hordelib."""
    contents = Path("requirements.video.txt").read_text(encoding="utf-8")
    assert "Montrelvo/hordelib" in contents
    assert "requirements.txt" in contents
