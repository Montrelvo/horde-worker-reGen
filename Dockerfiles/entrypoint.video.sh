#!/bin/bash
set -e

# Video worker entrypoint for a fresh on-demand GPU pod or any standard CUDA host.
# This script does not contact a RunPod Serverless endpoint.

if [ -f "/env_vars" ]; then
    . /env_vars
else
    echo "/env_vars file not found. Exiting."
    exit 1
fi

cd "${APP_HOME}"
git fetch
git reset --hard "origin/${GIT_BRANCH:-main}"

. venv/bin/activate

if [ -z "${CUDA_VERSION_SHORT}" ]; then
    echo "CUDA_VERSION_SHORT is not set. This video image requires a CUDA GPU host."
    exit 1
fi

export GPU_TYPE="cuda"
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
export PATH=${CUDA_HOME}/bin:${PATH}
export AIWORKER_WORKER_TYPE="${AIWORKER_WORKER_TYPE:-video}"
export AIWORKER_CACHE_HOME="${AIWORKER_CACHE_HOME:-${APP_HOME}/models}"

python -m pip install -r requirements.txt -U --extra-index-url "https://download.pytorch.org/whl/cu${CUDA_VERSION_SHORT}"
python -m pip uninstall -y horde_engine hordelib
python -m pip install "horde-engine @ git+${HORDELIB_GIT_URL:-https://github.com/Montrelvo/hordelib.git}@${HORDELIB_GIT_REF:-main}"

# Verify the May 2026 Hugging Face URLs, then download into AIWORKER_CACHE_HOME.
python download_wan_models.py --verify-urls

if [ -e bridgeData.yaml ]; then
    exec python run_worker.py --video
else
    exec python run_worker.py --video -e
fi
