#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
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
