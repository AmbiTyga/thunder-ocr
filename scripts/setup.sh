#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in git uv; do
  command -v "$tool" >/dev/null || { printf 'Install %s before running setup. See README.md.\n' "$tool" >&2; exit 1; }
done
git lfs version >/dev/null || { printf 'Install git-lfs before running setup. See README.md.\n' >&2; exit 1; }
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
# The upstream PDF has mismatched LFS attributes; keep only the code and wheel needed here.
GIT_LFS_SKIP_SMUDGE=1 git -C vendor/unlimited-ocr sparse-checkout set --no-cone \
  /LICENSE /README.md /infer.py /utils/ /wheel/
wheel=wheel/sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl
git -C vendor/unlimited-ocr lfs pull --include="$wheel" --exclude=""
uv venv --python 3.10 --allow-existing .venv
.venv/bin/python - "vendor/unlimited-ocr/$wheel" <<'PY'
import sys
import zipfile
if not zipfile.is_zipfile(sys.argv[1]):
    sys.exit("The custom SGLang wheel is missing or still a Git LFS pointer. Re-run setup after checking Git LFS access.")
PY
uv pip install --python .venv/bin/python --prerelease=allow \
  "vendor/unlimited-ocr/$wheel" \
  fastokens==0.3.2 pymupdf==1.27.2.2 torchvision==0.28.0 ninja huggingface_hub
