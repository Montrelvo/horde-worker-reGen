"""Download the six Wan 2.1 14B Alpha files into the Horde model cache layout.

The Hugging Face URLs below come from the May 2026 video-pipeline reference. Verify
that each URL is still live before the first production run; this helper does not
assume any previously created RunPod Serverless endpoint or cached model volume.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from pathlib import Path

import requests
from loguru import logger

WAN_MODEL_FILES: tuple[dict[str, str], ...] = (
    {
        "filename": "wan2.1_t2v_14B_fp8_scaled.safetensors",
        "url": (
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/"
            "split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors"
        ),
        "horde_subdir": "compvis",
    },
    {
        "filename": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "url": (
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/"
            "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
        ),
        "horde_subdir": "text_encoders",
    },
    {
        "filename": "wan_alpha_2.1_rgba_lora.safetensors",
        "url": (
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/"
            "split_files/loras/wan_alpha_2.1_rgba_lora.safetensors"
        ),
        "horde_subdir": "lora",
    },
    {
        "filename": "wan_alpha_2.1_vae_rgb_channel.safetensors",
        "url": (
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/"
            "split_files/vae/wan_alpha_2.1_vae_rgb_channel.safetensors"
        ),
        "horde_subdir": "vae",
    },
    {
        "filename": "wan_alpha_2.1_vae_alpha_channel.safetensors",
        "url": (
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/"
            "split_files/vae/wan_alpha_2.1_vae_alpha_channel.safetensors"
        ),
        "horde_subdir": "vae",
    },
    {
        "filename": "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors",
        "url": (
            "https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/"
            "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors"
        ),
        "horde_subdir": "lora",
    },
)


def default_cache_home() -> Path:
    """Return ``AIWORKER_CACHE_HOME``, or ``./models`` when unset."""
    return Path(os.getenv("AIWORKER_CACHE_HOME") or "./models").expanduser()


def destination_for(entry: dict[str, str], cache_home: Path) -> Path:
    """Return the Horde cache path for one Wan model file."""
    return cache_home / entry["horde_subdir"] / entry["filename"]


def verify_wan_model_urls(
    *,
    session: requests.Session | None = None,
    timeout: int = 30,
) -> list[str]:
    """HEAD each Hugging Face URL and return the ones that are not reachable.

    Args:
        session: Optional HTTP session.
        timeout: Per-request timeout in seconds.

    Returns:
        A list of URLs that failed verification.
    """
    http = session or requests.Session()
    failed: list[str] = []
    for entry in WAN_MODEL_FILES:
        url = entry["url"]
        try:
            response = http.head(url, allow_redirects=True, timeout=timeout)
            if response.status_code >= 400:
                # Some CDNs reject HEAD; fall back to a ranged GET.
                response = http.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=timeout)
            if response.status_code >= 400:
                logger.error(f"Wan model URL is not reachable ({response.status_code}): {url}")
                failed.append(url)
            else:
                logger.info(f"Verified Wan model URL: {url}")
        except requests.RequestException as exc:
            logger.error(f"Wan model URL verification failed for {url}: {exc}")
            failed.append(url)
    return failed


def download_file(
    url: str,
    destination: Path,
    *,
    session: requests.Session | None = None,
    timeout: int = 120,
    chunk_size: int = 1024 * 1024,
) -> None:
    """Download ``url`` to ``destination`` unless the file already exists."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        logger.info(f"Already present: {destination}")
        return

    http = session or requests.Session()
    tmp_path = destination.with_suffix(destination.suffix + ".partial")
    logger.info(f"Downloading {url} -> {destination}")
    with http.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(tmp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(destination)
    logger.success(f"Downloaded {destination}")


def download_wan_models(
    cache_home: Path | None = None,
    *,
    verify_urls: bool = False,
    session: requests.Session | None = None,
    downloader: Callable[..., None] | None = None,
) -> list[Path]:
    """Download the six Wan 2.1 14B Alpha files into the Horde cache layout.

    Args:
        cache_home: Model cache root. Defaults to ``AIWORKER_CACHE_HOME``.
        verify_urls: When true, HEAD/GET each URL before downloading.
        session: Optional HTTP session.
        downloader: Optional download function used by tests.

    Returns:
        The destination paths.

    Raises:
        RuntimeError: If URL verification fails.
    """
    cache_root = cache_home or default_cache_home()
    if verify_urls:
        failed = verify_wan_model_urls(session=session)
        if failed:
            raise RuntimeError(
                "One or more Wan 2.1 Hugging Face URLs from the May 2026 reference "
                "could not be verified live. Update the URLs before the first production run: " + ", ".join(failed),
            )

    download = downloader or download_file
    destinations: list[Path] = []
    for entry in WAN_MODEL_FILES:
        destination = destination_for(entry, cache_root)
        download(entry["url"], destination, session=session)
        destinations.append(destination)
    return destinations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the Wan model download helper."""
    parser = argparse.ArgumentParser(
        description=(
            "Download Wan 2.1 14B Alpha files into AIWORKER_CACHE_HOME. "
            "Verify the May 2026 Hugging Face URLs are live before production use."
        ),
    )
    parser.add_argument(
        "--cache-home",
        default=None,
        help="Override AIWORKER_CACHE_HOME / ./models",
    )
    parser.add_argument(
        "--verify-urls",
        action="store_true",
        help="Check that each May 2026 Hugging Face URL is reachable before downloading.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify the Hugging Face URLs; do not download.",
    )
    args = parser.parse_args(argv)

    cache_home = Path(args.cache_home).expanduser() if args.cache_home else default_cache_home()
    if args.verify_only:
        failed = verify_wan_model_urls()
        if failed:
            logger.error("URL verification failed. Do not start a production video worker yet.")
            return 1
        logger.success("All Wan 2.1 Hugging Face URLs responded successfully.")
        return 0

    download_wan_models(cache_home, verify_urls=args.verify_urls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
