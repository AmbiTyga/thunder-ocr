#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  printf 'Run this setup on native Apple Silicon macOS (arm64). See MACOS.md.\n' >&2
  exit 1
fi
for tool in git uv cargo; do
  command -v "$tool" >/dev/null || { printf 'Install %s first. See MACOS.md.\n' "$tool" >&2; exit 1; }
done
xcode-select -p >/dev/null
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init vendor/rune
revision=b38abf4280b4991d9b794bda0897b7f30229e357
source_dir=build/sglang-mps
if [[ ! -d "$source_dir/.git" ]]; then
  mkdir -p "$source_dir"
  git -C "$source_dir" init
  git -C "$source_dir" remote add origin https://github.com/sgl-project/sglang.git
  git -C "$source_dir" fetch --depth 1 origin "$revision"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
  printf 'Unexpected SGLang revision in %s; preserve local work and use a clean build directory.\n' "$source_dir" >&2
  exit 1
fi
# The upstream default pyproject targets CUDA; its alternate manifest provides srt_mps.
cp "$source_dir/python/pyproject_other.toml" "$source_dir/python/pyproject.toml"
uv venv --python 3.12 --allow-existing .venv-mac
uv pip install --python .venv-mac/bin/python --prerelease=allow \
  -e "$source_dir/python[srt_mps]" \
  fastokens==0.3.2 pymupdf==1.27.2.2 huggingface_hub dill
.venv-mac/bin/python scripts/check_metal.py
