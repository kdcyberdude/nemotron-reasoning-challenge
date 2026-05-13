#!/usr/bin/env bash
# Nemotron SFT training environment (UV venv) — target: Linux + NVIDIA CUDA.
# Pins follow `end-to-end-finetuning-for-lb-0-85.ipynb` Modal/Kaggle stack where possible.
#
# Usage (on your GPU server):
#   cd /path/to/nemotron
#   bash scripts/setup_train_env_uv.sh
#
# Optional env:
#   TORCH_CUDA_ARCH_LIST   default "8.9;12.0" (4090 + 5090). Required to build mamba kernels for BOTH.
#   UV_PYTHON              default 3.12
#   VENV_DIR               default .venv-nemotron-train

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${UV_PYTHON:=3.12}"
: "${VENV_DIR:=.venv-nemotron-train}"
: "${TORCH_CUDA_ARCH_LIST:=8.9;12.0}"

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Warning: this script is intended for Linux + NVIDIA. On macOS, create the venv but install CPU torch only for editing/smoke imports." >&2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv venv "$VENV_DIR" --python "$UV_PYTHON"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

# PyTorch with CUDA 12.8 (Blackwell-friendly). 4090 (sm_89) is included in these wheels.
uv pip install --upgrade pip
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

uv pip install \
  "transformers>=4.56.2" \
  "accelerate>=1.0.0" \
  "peft>=0.15.0" \
  "bitsandbytes>=0.45.0" \
  "huggingface_hub>=0.36.2" \
  "safetensors>=0.5.0" \
  "sentencepiece" \
  "protobuf" \
  "numpy" \
  "datasets" \
  "trl" \
  "einops" \
  "hf-transfer>=0.1.9" \
  "cut-cross-entropy>=25.1.0" \
  "wheel" "setuptools"

# Unsloth from git (matches notebook Modal image intent)
uv pip install --no-deps "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo"
uv pip install --no-deps "unsloth[base] @ git+https://github.com/unslothai/unsloth"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "Note: nvcc not in PATH. If mamba_ssm / causal_conv1d builds fail, install CUDA toolkit (nvcc) matching PyTorch's CUDA." >&2
fi

export TORCH_CUDA_ARCH_LIST
echo "Building mamba_ssm + causal_conv1d for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
uv pip install "packaging" "ninja"
uv pip install --no-build-isolation "mamba_ssm==2.3.1" "causal_conv1d==1.6.1"

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(i, p.name, f"{p.total_memory/2**30:.1f} GiB")
PY

echo "Done. Activate with: source $VENV_DIR/bin/activate"
