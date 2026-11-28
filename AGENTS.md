# Thunder OCR: agent setup instructions (`mac` branch)

Use this file as the setup procedure. Execute its commands from an ordinary Bash terminal at the repository root; do not call a setup wrapper. Read [AGENT.md](AGENT.md) before code changes. The uv bootstrap scripts have been removed from this branch. Do not run `uv sync`, generate `uv.lock`, or delete an existing environment or autosave store as part of setup. Keep `Cargo.lock` for Rust reproducibility.

## 1. Choose Kiri first, otherwise Docker

This selection is for the **Mac tooling image**. Kiri forwards Docker-compatible commands to its own engine, so it does not need a global Docker-context change. Start the selected engine before continuing. If the selected engine cannot answer, stop and fix it; do not silently switch engines or install one without the user's request.

```bash
if command -v kiri >/dev/null 2>&1; then
  ENGINE=(kiri)
elif [[ -x "$HOME/.kiri/bin/kiri" ]]; then
  ENGINE=("$HOME/.kiri/bin/kiri")
elif command -v docker >/dev/null 2>&1; then
  ENGINE=(docker)
else
  printf 'Install and start Kiri or Docker, then repeat this step.\n' >&2
  exit 1
fi
"${ENGINE[@]}" info
```

Keep using the same Bash terminal so the `ENGINE` array stays available. Detect engines on the target machine each time. On Linux, Kiri uses a privileged system service; start it with `sudo systemctl enable --now kiri.service` in an interactive terminal. Its normal `kiri` group grants control of that privileged engine: obtain explicit approval before adding anyone to it. Never capture or pipe passwords. If a container build hits Kiri's bridge DNS failure, use a dedicated BuildKit builder with `--driver-opt network=host` and build with `--network host --load` on Linux.

## 2. Build the Mac tooling image and download the model

Kiri and Docker run Linux containers on macOS. They can run the CPU tests and download the model, but they cannot expose Apple's Metal/MPS device to SGLang. The Metal runtime and native Mac UI are installed on the host in step 3. `Dockerfile.mac` deliberately contains no CUDA or MPS inference stack.

If the repository is not cloned, run the clone and `cd` lines from its parent directory. For an existing checkout, skip those two lines and stay at its root. Then build:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch mac https://github.com/AmbiTyga/thunder-ocr.git
cd thunder-ocr
"${ENGINE[@]}" build --load -f Dockerfile.mac -t thunder-ocr-tools:mac .
"${ENGINE[@]}" run --rm thunder-ocr-tools:mac
```

Download weights to a persistent host directory. The container runs as your UID/GID so it does not leave root-owned model files. Only this model directory is mounted; private PDFs and history are not build inputs.

```bash
mkdir -p models
"${ENGINE[@]}" run --rm \
  --user "$(id -u):$(id -g)" \
  --env HF_HOME=/tmp/huggingface \
  --mount "type=bind,src=$PWD/models,dst=/workspace/models" \
  thunder-ocr-tools:mac python scripts/download_model.py
```

If the model files already exist, verify them before considering another download:

```bash
"${ENGINE[@]}" run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/models,dst=/workspace/models" \
  thunder-ocr-tools:mac python -c \
  'from scripts.download_model import model_directory, verify_weights; verify_weights(model_directory()); print("Model shards verified")'
```

The downloader pins `baidu/Unlimited-OCR-2` to `cb16b920ec2249c4b280f3aa67942e00b5099122` and verifies the indexed shards. It downloads about 6.69 GB. For an existing model directory, mount it at `/workspace/models/Unlimited-OCR-2` and run its verification before downloading again. A public download does not require a token; never put credentials in a Dockerfile or image layer.

## Automatic application runtime

The daemon starts `app/runtime.py` when a local model server is needed. It chooses a healthy Kiri engine first, otherwise Docker, checks the actual GPU-request support, and uses the CUDA container when supported. The tested Kiri 0.2.2 Linux engine rejects GPU requests, so OCR falls back to native Python while Kiri handles downloads. On Apple Silicon, inference always stays native Metal. An already healthy configured server is reused.

The application's default model location is `$XDG_DATA_HOME/thunder-ocr/models/Unlimited-OCR-2` (normally `~/.local/share/thunder-ocr/models/Unlimited-OCR-2`); `UOCR_MODEL_DIR` overrides it. Indexed weights are checked first; download happens only when missing/incomplete. Container download uses a writable ephemeral Hugging Face cache and mounts only the weights directory, running as the user's UID/GID. Linux Kiri downloads use host networking to avoid its bridge DNS failure.

An existing native `.venv` is reused. If no container GPU or complete native Linux runtime is available, a standard Python/pip environment is installed under `$XDG_DATA_HOME/thunder-ocr/runtime`, using the pinned submodule wheel. This does not use uv and requires Python's venv/pip support on the host. Mac runtime installation remains the explicit native Metal procedure below. Missing source/LFS wheels and failed installs surface errors instead of starting a partial runtime.

Native Linux inference also requires the CUDA 13 development toolkit: SGLang compiles vision kernels using `nvcc`. `serve.sh` selects an executable compiler from `CUDA_HOME`, `CUDA_PATH`, `PATH`, or `/usr/local/cuda*`, then exports the resolved toolkit for the user service. A driver and Python CUDA runtime alone are insufficient; validate a real JIT kernel when changing the toolkit.

When installed Kiri's Linux service is stopped, the app may request `pkexec systemctl start kiri.service`; the system's polkit agent asks for authentication. Canceling authentication permits the local fallback. The app never reads a password or runs the GUI as root. Missing OS prerequisites still require an ordinary interactive administrator install.

Do not erase history, original PDFs, or model files during routine setup. A fresh-install/history reset is destructive and requires an explicit user request; it is not part of the downloader or application startup.

## 3. Install native Metal using Python and pip, without uv

Run this section **on an Apple Silicon Mac**, not in either container. Use native arm64 macOS, Python 3.12, Git, Rust stable/rustfmt, and Xcode Command Line Tools. If Python is missing, install Python 3.12 using your normal macOS package manager (for example `brew install python@3.12`). Complete `xcode-select --install` if the Command Line Tools are missing.

The shell below creates the separate native environment using the Python standard library. This is not an uv-managed or uv-locked environment.

```bash
python3.12 -m venv .venv-mac
.venv-mac/bin/python -m pip install --upgrade pip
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
  printf 'SGLang source revision differs; preserve local work and inspect it before continuing.\n' >&2
  exit 1
fi
cp "$source_dir/python/pyproject_other.toml" "$source_dir/python/pyproject.toml"
.venv-mac/bin/python -m pip install --pre \
  -e "$source_dir/python[srt_mps]" \
  fastokens==0.3.2 pymupdf==1.27.2.2 huggingface_hub dill
.venv-mac/bin/python scripts/check_metal.py
```

Unlimited-OCR-2 uses **PyTorch MPS**, with `SGLANG_USE_MLX` unset. Use BF16 weights; this path does not support quantized checkpoints. The preflight executes a small Metal shader and a BF16 operation; an installation or CPU fallback is not a successful Metal check. Upstream's optional separate `sgl-kernel` Metal build needs full Xcode and is not needed by this procedure.

Build the native UI on the Mac. A Linux Rust binary built in a container is not a Mac application:

```bash
rustup toolchain install stable --profile minimal --component rustfmt
cargo +stable build --locked --bin thunder-ocr
```

## 4. Start the daemon and desktop

In one native Mac terminal:

```bash
.venv-mac/bin/python app/daemon.py
```

In another native Mac terminal:

```bash
UOCR_PYTHON="$PWD/.venv-mac/bin/python" ./target/debug/thunder-ocr
```

The daemon selects `scripts/serve_mac.sh` on macOS. Its starting settings are MPS, BF16, one request/window, an 8000-token per-page cap, and a 32768-token KV pool. First check a one-page PDF and actual memory use. Verify completion, cancellation, autosave, and History before long documents. Keep the daemon terminal running while the UI is closed. There is no launchd or signed `.app` installer yet; do not invoke the Linux systemd installer on a Mac.

The shared autosave store is `$XDG_DATA_HOME/thunder-ocr` (normally `~/.local/share/thunder-ocr`). Preserve source-PDF copies, `history.sqlite3`, `result.md`, and `raw.txt`. Save exports a copy. Do not delete environments currently used by a running service, model server, or preview worker.

## 5. Optional normal Dockerfile: Linux CUDA server

`Dockerfile` is the NVIDIA/Linux server; `Dockerfile.mac` is the Mac tooling image. The normal image needs an NVIDIA-capable Linux Docker engine and a CUDA-13-compatible driver/runtime. Do not use it as a Metal container. Kiri GPU passthrough is not qualified here; the Kiri-first rule above is for Mac tooling.

On the Linux GPU host:

```bash
docker info
docker build -f Dockerfile -t thunder-ocr-server:cuda .
mkdir -p models/Unlimited-OCR-2
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD/models/Unlimited-OCR-2,dst=/models" \
  thunder-ocr-server:cuda python scripts/download_model.py
docker run -d --name thunder-ocr-server --gpus all --shm-size=2g \
  -p 127.0.0.1:10000:10000 \
  --mount "type=bind,src=$PWD/models/Unlimited-OCR-2,dst=/models,readonly" \
  thunder-ocr-server:cuda
```

The normal image fetches the pinned Baidu custom wheel during its build. Model weights are mounted at runtime, never baked into an image. `127.0.0.1` keeps the published API local; use an explicitly secured connection when accessing a remote host. Avoid starting another model server over a GPU already used by a job.

## Parallel work and validation

After cloning, container image construction/model download and native source/UI setup can run in separate terminals with separate logs. Downloads must finish before inference. Do not run two pip installers against `.venv-mac`, or edit submodule revisions while Cargo builds. Setup is guided by this file, not a bootstrap script.

```bash
"${ENGINE[@]}" run --rm thunder-ocr-tools:mac
.venv-mac/bin/python scripts/check_metal.py
cargo +stable test --locked --bin thunder-ocr
cargo +stable fmt --check
git diff --check
```

Linux checks cover the Docker tooling tests and configuration, not Mac Metal execution. Native installation, GPU inference, OCR quality, memory use, and performance still need Apple Silicon hardware. Do not claim that Docker/Kiri image success validates Metal. No model download or GPU install should be repeated merely to test documentation.

Primary references: [Kiri command forwarding](https://docs.runkiri.com/cli/), [Kiri VM architecture](https://docs.runkiri.com/how-it-works/), [Docker GPU support](https://docs.docker.com/desktop/features/gpu/), and [SGLang's pinned Apple Metal guide](https://github.com/sgl-project/sglang/blob/b38abf4280b4991d9b794bda0897b7f30229e357/docs/docs/hardware-platforms/apple_metal.mdx).
