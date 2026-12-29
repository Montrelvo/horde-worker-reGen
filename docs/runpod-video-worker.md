# Run a Wan 2.1 video worker on a fresh GPU Pod

This guide starts a **new** on-demand RunPod GPU Pod, or any standard CUDA GPU host.
It does **not** use, call, or assume that any previously created RunPod Serverless
endpoint is still live or valid.

The worker talks to your isolated HTTPS AI-Horde VPS through `AI_HORDE_URL`. It pops
jobs from `POST /v2/generate/video/pop` and submits to `POST /v2/generate/video/submit`.

## What you need

- A CUDA GPU with enough VRAM for Wan 2.1 14B Alpha (24 GB or more is the practical floor)
- Python 3.12 or newer when installing `Montrelvo/hordelib` `main`
- An isolated AI-Horde HTTPS URL that ends in `/api/`
- A worker API key for that Horde
- Disk space for the six Wan model files

Do not point this worker at an old Serverless endpoint ID, template, or network volume
unless you have independently confirmed that resource still exists. The supported path
is a fresh Pod or a normal CUDA machine.

## Verify the May 2026 Hugging Face URLs first

The model download helper uses the Wan 2.1 URLs from the May 2026 reference
`docs/video-pipeline.md` / Dockerfile layout. Those URLs have not been re-checked as
part of this worker change. Verify they are live before the first production run:

```bash
python download_wan_models.py --verify-only
```

If any URL fails, update `horde_worker_regen/download_wan_models.py` before downloading
tens of gigabytes or starting the worker.

## Fresh RunPod GPU Pod

1. In the RunPod console, create a **GPU Pod** (on-demand). Do not create or attach a
   Serverless endpoint for this worker.
2. Pick a CUDA PyTorch or Ubuntu image with NVIDIA drivers already installed.
3. Expose SSH. No public HTTP port is required; the worker only makes outbound calls
   to your Horde VPS and to Hugging Face.
4. Attach a volume large enough for the Wan files if you want the cache to survive
   Pod restarts. A new volume is fine; this guide does not reuse an old one.

SSH into the Pod, then:

```bash
git clone https://github.com/Montrelvo/horde-worker-reGen.git
cd horde-worker-reGen
git checkout main   # or the video-worker branch you intend to run

python3.12 -m venv venv
. venv/bin/activate
pip install -U pip
pip install -r requirements.video.txt
```

`requirements.video.txt` installs this worker's normal dependencies and then
`Montrelvo/hordelib` `main`, which provides `HordeLib.basic_inference_video`.

Set the isolated Horde URL and worker identity. Do not commit these values:

```bash
export AI_HORDE_URL="https://your-horde-vps.example/api/"
export AIWORKER_API_KEY="your_worker_api_key"
export AIWORKER_DREAMER_NAME="your-unique-video-worker-name"
export AIWORKER_WORKER_TYPE="video"
export AIWORKER_CACHE_HOME="/workspace/models"
export AIWORKER_NSFW="true"
```

Download the six Wan files into the Horde cache layout:

```bash
python download_wan_models.py --verify-urls
```

That writes:

| File | Directory |
|---|---|
| `wan2.1_t2v_14B_fp8_scaled.safetensors` | `$AIWORKER_CACHE_HOME/compvis/` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `$AIWORKER_CACHE_HOME/text_encoders/` |
| `wan_alpha_2.1_rgba_lora.safetensors` | `$AIWORKER_CACHE_HOME/lora/` |
| `wan_alpha_2.1_vae_rgb_channel.safetensors` | `$AIWORKER_CACHE_HOME/vae/` |
| `wan_alpha_2.1_vae_alpha_channel.safetensors` | `$AIWORKER_CACHE_HOME/vae/` |
| `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors` | `$AIWORKER_CACHE_HOME/lora/` |

Start the worker:

```bash
python run_worker.py --video -e
```

The first hordelib start may clone the pinned ComfyUI revision. Leave the Pod running
while it polls your VPS.

## Docker on a Pod or any CUDA host

Build from this fork and install `Montrelvo/hordelib`:

```bash
docker build -f Dockerfiles/Dockerfile.video.cuda \
  --build-arg GIT_OWNER=Montrelvo \
  --build-arg GIT_BRANCH=main \
  --build-arg HORDELIB_GIT_URL=https://github.com/Montrelvo/hordelib.git \
  --build-arg HORDELIB_GIT_REF=main \
  -t horde-worker-regen:video-cuda \
  Dockerfiles
```

Run it on the Pod or on any machine with the NVIDIA container toolkit:

```bash
docker run --gpus all --rm \
  -e AI_HORDE_URL="https://your-horde-vps.example/api/" \
  -e AIWORKER_API_KEY="your_worker_api_key" \
  -e AIWORKER_DREAMER_NAME="your-unique-video-worker-name" \
  -e AIWORKER_WORKER_TYPE=video \
  -e AIWORKER_CACHE_HOME=/horde-worker-reGen/models \
  -v "$PWD/models:/horde-worker-reGen/models" \
  horde-worker-regen:video-cuda
```

The video entrypoint verifies the Hugging Face URLs, downloads missing Wan files into
`AIWORKER_CACHE_HOME`, and starts `run_worker.py --video`.

## Any standard CUDA GPU host

The same clone, `requirements.video.txt`, environment variables, model download, and
`python run_worker.py --video -e` steps work on a local or cloud NVIDIA machine. RunPod
is optional packaging, not a required control plane.

## Timeouts

Video jobs run for minutes and upload multi-megabyte animated WebP files. Defaults:

- `video_upload_timeout`: 120 seconds
- `video_process_timeout`: 1800 seconds
- `video_heartbeat_timeout`: 300 seconds

Override them in `bridgeData.yaml` or with `AIWORKER_VIDEO_UPLOAD_TIMEOUT`,
`AIWORKER_VIDEO_PROCESS_TIMEOUT`, and `AIWORKER_VIDEO_HEARTBEAT_TIMEOUT`.

## Safety and upload

The worker runs `horde-safety` on the sampled first, middle, and last PIL keyframes
from `ResultingVideoReturn`. It uploads the untouched `raw_bytes` animated WebP with
`Content-Type: image/webp`. It never re-encodes that file through PIL.
