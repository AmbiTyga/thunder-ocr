#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
# User services do not inherit the interactive shell's CUDA configuration.
nvcc_path=$(command -v nvcc || true)
cuda_candidates=("${CUDA_HOME:-}" "${CUDA_PATH:-}")
if [[ -n "$nvcc_path" ]]; then
  cuda_candidates+=("$(dirname "$(dirname "$nvcc_path")")")
fi
cuda_candidates+=(/usr/local/cuda /usr/local/cuda-*)
for cuda_dir in "${cuda_candidates[@]}"; do
  if [[ -n "$cuda_dir" && -x "$cuda_dir/bin/nvcc" ]]; then
    export CUDA_HOME="$cuda_dir"
    break
  fi
done
if [[ ! -x "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" ]]; then
  printf 'CUDA compiler missing. Install a CUDA 13 toolkit or set CUDA_HOME to a toolkit containing bin/nvcc.\n' >&2
  exit 1
fi
export PATH="$CUDA_HOME/bin:$PATH"
model_dir=${UOCR_MODEL_DIR:-$PWD/models/Unlimited-OCR-2}
if [[ ! -f "$model_dir/model.safetensors.index.json" ]]; then
  printf 'Model files are missing in %s. Run .venv/bin/python scripts/download_model.py first.\n' "$model_dir" >&2
  exit 1
fi
export SGLANG_UOCR_EANABLE_DOC_LIMIT=1
export SGLANG_UOCR_DOC_GUNDAM_PAGE_WINDOW=2
export SGLANG_UOCR_DOC_BASE_PAGE_WINDOW=2
export SGLANG_UOCR_MAX_PAGE_TOKENS=20000
export SGLANG_OPT_UOCR_SAM_REL_POS_BIAS_MB=64
export SGLANG_UOCR_SHM_WRAP_MODEL_DATA=1
export SGLANG_UOCR_SHM_WRAP_MIN_MB=1
export SGLANG_VLM_CACHE_SIZE_MB=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "${UOCR_SERVER_PYTHON:-.venv/bin/python}" -m sglang.launch_server \
  --model-path "$model_dir" \
  --served-model-name Unlimited-OCR-2 \
  --trust-remote-code \
  --chat-template unlimited-ocr \
  --tokenizer-backend fastokens \
  --tokenizer-worker-num 1 \
  --mem-fraction-static 0.65 \
  --max-running-requests 1 \
  --max-prefill-tokens 1024 \
  --chunked-prefill-size 1024 \
  --enable-custom-logit-processor \
  --enable-streaming-session \
  --disable-radix-cache \
  --mm-preprocess-cache-size-mb 0 \
  --cuda-graph-backend-decode disabled \
  --cuda-graph-backend-prefill disabled \
  --host 127.0.0.1 --port 10000 "$@"
