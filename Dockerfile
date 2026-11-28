# Linux NVIDIA/CUDA inference server. Requires a CUDA-13-compatible host driver.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    UOCR_MODEL_DIR=/models \
    HF_HOME=/tmp/huggingface \
    PATH=/opt/thunder-ocr/.venv/bin:${PATH}

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv git git-lfs ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/thunder-ocr/.venv
WORKDIR /opt/thunder-ocr

# Fetch the pinned custom wheel from upstream, never from the host build context.
RUN git init /tmp/unlimited-ocr \
    && git -C /tmp/unlimited-ocr remote add origin https://github.com/baidu/Unlimited-OCR.git \
    && git -C /tmp/unlimited-ocr fetch --depth 1 origin 37cf646758611a3b81f53863d1e91128a98d58b1 \
    && GIT_LFS_SKIP_SMUDGE=1 git -C /tmp/unlimited-ocr checkout --detach FETCH_HEAD \
    && git -C /tmp/unlimited-ocr lfs pull \
         --include='wheel/sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl' --exclude='' \
    && python -m pip install --no-cache-dir --pre \
         /tmp/unlimited-ocr/wheel/sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl \
         fastokens==0.3.2 pymupdf==1.27.2.2 torchvision==0.28.0 ninja huggingface_hub \
    && rm -rf /tmp/unlimited-ocr

COPY scripts/serve.sh scripts/download_model.py ./scripts/
COPY LICENSE THIRD_PARTY.md ./
EXPOSE 10000
CMD ["bash", "scripts/serve.sh", "--host", "0.0.0.0"]
