# Apple Silicon / Metal configuration (`mac` branch)

Follow [AGENTS.md](AGENTS.md) directly for setup. It selects installed Kiri, otherwise Docker, for the Mac tooling image, tests, and model download. The native Metal runtime is installed on macOS using Python 3.12 and pip. No uv bootstrap or local uv lock workflow is used.

## Two Dockerfiles

| File | Runs where | Purpose |
| --- | --- | --- |
| `Dockerfile` | NVIDIA-capable Linux Docker engine | Custom CUDA SGLang server; weights mounted at runtime |
| `Dockerfile.mac` | Kiri or Docker on the Mac | CPU tooling, fixture tests, and model download for the native Metal workflow |

Kiri and Docker run Linux containers on macOS. The Mac image does not expose an Apple MPS device and does not contain a Metal inference installation. Its success is not evidence that Metal inference works. The native Rust UI also builds on macOS, not inside the Linux tooling image.

## Native runtime settings

| Setting | Configuration |
| --- | --- |
| Python | 3.12, standard-library `.venv-mac`, installed with pip |
| SGLang | Source `b38abf4280b4991d9b794bda0897b7f30229e357`, alternate `srt_mps` extra |
| Device | `--device mps`; unset `SGLANG_USE_MLX` |
| Checkpoint | Pinned `baidu/Unlimited-OCR-2`, BF16, without quantization |
| Windows | `--uocr-doc-split --uocr-doc-page-window 1` |
| KV pool | `--max-total-tokens 32768`, one running request |
| Page cap | 8000 tokens; incomplete output remains an error |
| Scheduling | Disable overlap and both CUDA-graph paths |
| Custom processor | `--enable-custom-logit-processor` for Thunder's request builder |

The model's upstream MPS implementation uses Metal kernels for its specialized attention/routing and standard MPS operators elsewhere. It is a different runtime from the Linux custom CUDA wheel. Do not mix environments.

Use native arm64 macOS, Xcode Command Line Tools, and a macOS version supported by the installed PyTorch wheel (the upstream installation baseline is macOS 14+). `scripts/check_metal.py` checks PyTorch >=2.13 and MPS APIs, executes a small Metal shader, and verifies a BF16 operation. A failing preflight must not be bypassed with CPU fallback. Full Xcode is only needed for upstream's optional separate `sgl-kernel` Metal build, which this procedure does not perform.

## Run after setup

In one native terminal:

```bash
.venv-mac/bin/python app/daemon.py
```

In another native terminal:

```bash
UOCR_PYTHON="$PWD/.venv-mac/bin/python" ./target/debug/thunder-ocr
```

The daemon chooses `scripts/serve_mac.sh` on macOS. For a dedicated inference terminal, run `bash scripts/serve_mac.sh` explicitly. Reusing a healthy server does not prove it uses MPS; inspect the server before testing a changed backend. Use an absolute `UOCR_MODEL_DIR` consistently if weights live elsewhere.

Keep the daemon running when the UI closes. There is no launchd installer or signed `.app` bundle yet. Begin with a one-page PDF and verify completion, cancellation, autosave, History, and actual memory use. New image sizes can incur compilation delay. The KV cap is a starting point, not a universal memory guarantee.

## Validation limits and references

Container and Linux tests cover launch arguments, CPU fixtures, and platform routing. Native Mac dependency resolution, compilation, Metal execution, OCR quality, memory, and speed require Apple Silicon hardware. Source/model revisions are pinned; Python transitive dependencies are not fully locked.

- [Kiri command forwarding](https://docs.runkiri.com/cli/) and [Linux VM architecture](https://docs.runkiri.com/how-it-works/)
- [Docker GPU support](https://docs.docker.com/desktop/features/gpu/)
- [Pinned SGLang Apple Metal guide](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/docs/docs/hardware-platforms/apple_metal.mdx)
- [Unlimited-OCR-2 cookbook](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx)
- [Platform dependencies](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/python/pyproject_other.toml)
