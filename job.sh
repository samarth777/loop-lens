#!/bin/bash
# usage: bsub -q normal -n 4 -M 64G -R "rusage[mem=64G]" -gpu "num=1:mode=exclusive_process:gmem=75G" -o logs/x.%J.log ./job.sh src/smoke_inspect.py
set -euo pipefail
set -x
S=/tmp/looplens-$USER
mkdir -p "$S"
export HF_HOME="$S/hf"
export HF_XET_HIGH_PERFORMANCE=1
export OMP_NUM_THREADS=8
export UV_CACHE_DIR="$S/uvc"
export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="$S/venv"
export TOKENIZERS_PARALLELISM=false

hostname
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

cd "$HOME/loop-lens"
flock "$S/uv.lock" uv sync -q
exec "$S/venv/bin/python" -u "$@"
