#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv-mac/bin/python scripts/check_metal.py
model_dir=${UOCR_MODEL_DIR:-$PWD/models/Unlimited-OCR-2}
if [[ ! -f "$model_dir/model.safetensors.index.json" ]]; then
  printf 'Download the model first: .venv-mac/bin/python scripts/download_model.py\n' >&2
  exit 1
fi
# Unlimited-OCR-2 uses standard Torch MPS, not SGLang's MLX model runtime.
unset SGLANG_USE_MLX PYTORCH_CUDA_ALLOC_CONF
exec .venv-mac/bin/python -m sglang.launch_server \
  --model-path "$model_dir" \
  --served-model-name Unlimited-OCR-2 \
  --device mps \
  --dtype bfloat16 \
  --chat-template unlimited-ocr \
  --tokenizer-backend fastokens \
  --tokenizer-worker-num 1 \
  --uocr-doc-split \
  --uocr-doc-page-window 1 \
  --uocr-max-page-tokens 8000 \
  --max-total-tokens 32768 \
  --max-running-requests 1 \
  --enable-custom-logit-processor \
  --enable-streaming-session \
  --disable-overlap-schedule \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  --host 127.0.0.1 --port 10000 "$@"
