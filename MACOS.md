# Apple Silicon / Metal configuration (`mac` branch)

This branch prepares Thunder OCR to use SGLang's **standard PyTorch MPS** runtime for Unlimited-OCR-2. Metal inference is not hardware-tested here: development is on Linux with an NVIDIA GPU. The Mac setup uses its own Python environment and a pinned upstream SGLang source build.

## What changes on a Mac

| Setting | Mac configuration |
| --- | --- |
| Python | 3.12 in `.venv-mac` |
| SGLang | Official source at `b38abf4280b4991d9b794bda0897b7f30229e357`, installed with its alternate `srt_mps` extra |
| Inference device | `--device mps`; leave `SGLANG_USE_MLX` unset |
| Checkpoint | Existing pinned `baidu/Unlimited-OCR-2`, BF16; no quantization |
| Document windows | `--uocr-doc-split --uocr-doc-page-window 1` |
| Memory starting point | `--max-total-tokens 32768 --max-running-requests 1` |
| Page output limit | 8000 tokens; incomplete output is still reported as an error |
| Scheduling | Disable overlap scheduling and both CUDA-graph paths |
| Custom processor | Keep `--enable-custom-logit-processor` for Thunder's request builder |
| Service | Run the Python daemon manually; the systemd installer is Linux-only |

The upstream MPS model implementation has Metal kernels for its model-specific attention and routing. Its OpenAI-style API retains the request fields Thunder uses. This is a different serving build from the custom CUDA wheel used on `main`.

## Set up on Apple Silicon

Use native arm64 macOS, Git, uv, Rust stable/rustfmt, and Xcode Command Line Tools. Follow the upstream macOS baseline (14 or newer), and check that the selected PyTorch wheels support your OS. The shader/BF16 preflight is the runtime gate; a successful package installation alone is not enough.

```bash
xcode-select --install
# Install uv and rustup first if they are not already on PATH.
rustup toolchain install stable --profile minimal --component rustfmt
GIT_LFS_SKIP_SMUDGE=1 git clone --branch mac --recurse-submodules https://github.com/AmbiTyga/thunder-ocr.git
cd thunder-ocr
bash scripts/setup_mac.sh
.venv-mac/bin/python scripts/download_model.py
cargo +stable build --locked --bin thunder-ocr
```

`setup_mac.sh` checks out the pinned SGLang source in ignored `build/sglang-mps`, selects upstream's alternate platform manifest, and installs the `srt_mps` extra. It does not use the Linux wheel or install diffusion extras. Upstream's optional separate `sgl-kernel` Metal build requires full Xcode; that optional build is not part of this script. Rust is required by the source build's multimodal extension.

The final setup step runs `scripts/check_metal.py`. It checks PyTorch >=2.13, MPS availability and memory APIs, then executes a small Metal shader and BF16 tensor operation. Do not skip a failing preflight or assume CPU fallback is a successful Metal run.

## Run

Start the daemon in its own terminal:

```bash
.venv-mac/bin/python app/daemon.py
```

On macOS the daemon chooses `scripts/serve_mac.sh` when it needs to start the local server. It still reuses a healthy server already listening at `UOCR_URL`. Stop any old local server before testing a different backend; the URL alone does not prove which device an existing server uses.

For an explicit server terminal instead:

```bash
bash scripts/serve_mac.sh
```

Then open the UI from another terminal, with its preview interpreter pointing at the Mac environment:

```bash
UOCR_PYTHON="$PWD/.venv-mac/bin/python" ./target/debug/thunder-ocr
```

The existing Rune dependency enables wgpu's Metal backend on Apple targets. This is separate from SGLang's MPS compute device. Autosave and the Unix-socket daemon protocol are reused. Keep the daemon terminal running when closing the UI. There is no launchd installer or signed `.app` bundle in this branch yet; do not run `scripts/install_service.py` on a Mac.

Use an absolute `UOCR_MODEL_DIR` in the daemon/server environment if the model is stored elsewhere. Begin with a one-page PDF. Check actual memory, completion status, output, cancellation, and reopening History before trying long documents. The KV token cap is a starting configuration, not a promise that every document fits in unified memory. New image sizes can incur a first-request compilation delay.

## Validation and remaining hardware checks

```bash
.venv-mac/bin/python scripts/check_metal.py
.venv-mac/bin/python -m unittest discover -s tests -v
cargo +stable test --locked --bin thunder-ocr
```

Linux checks cover launch arguments, platform selection, runtime rejection paths, and existing bridge/daemon behavior. They cannot establish macOS dependency resolution, native compilation, Metal shader execution, OCR quality, memory use, or performance. Those need an Apple Silicon machine. Source and model revisions are pinned; transitive Python packages are not fully locked.

## Primary references

- [SGLang Apple Metal guide at the pinned revision](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/docs/docs/hardware-platforms/apple_metal.mdx)
- [Unlimited-OCR-2 cookbook and source-build requirements](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/docs/cookbook/autoregressive/Baidu/Unlimited-OCR-2.mdx)
- [Alternate platform dependencies, including `srt_mps`](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/python/pyproject_other.toml)
- [MPS runtime validation](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/python/sglang/srt/hardware_backend/mps/runtime.py)
