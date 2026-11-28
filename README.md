# Thunder OCR (`mac` branch)

A native PDF workspace with page/zoom sliders, OCR progress, Markdown/math/text views, autosave, and History. This branch uses **native macOS PyTorch MPS/Metal inference**, with Kiri or Docker for preparation and CPU tooling.

## Setup methods

Follow [AGENTS.md](AGENTS.md) directly in a standalone Bash terminal. It is the setup procedure; there is no uv bootstrap or local `uv.lock` workflow in this branch.

| File / procedure | Purpose |
| --- | --- |
| [`Dockerfile`](Dockerfile) | Linux NVIDIA/CUDA inference server with the pinned custom Baidu wheel |
| [`Dockerfile.mac`](Dockerfile.mac) | Tooling and model downloads for the Mac workflow, using Kiri when installed and Docker otherwise |
| [Native Metal commands in AGENTS.md](AGENTS.md#3-install-native-metal-using-python-and-pip-without-uv) | Python 3.12 standard-library environment plus pip; installs the pinned MPS runtime on the Mac host |

Kiri and Docker use Linux containers on a Mac. `Dockerfile.mac` does not run Metal inference inside the container. The Metal runtime and the native Rust GUI run on macOS; see [MACOS.md](MACOS.md) for device settings and hardware-validation limits.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --branch mac https://github.com/AmbiTyga/thunder-ocr.git
cd thunder-ocr
# Follow AGENTS.md: select Kiri/Docker, build tooling, download, then native pip/Metal setup.
```

The procedure checks the chosen engine, keeps model files outside images, and supports an existing model directory. The tooling image runs the Python fixture tests without a CUDA or MPS installation. Rust compilation and the Metal preflight run on the Mac host. Do not use a Linux binary produced by a container as a Mac desktop application.

## Sources and model

| Component | Source | Pinned revision |
| --- | --- | --- |
| OCR model | [baidu/Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | `cb16b920ec2249c4b280f3aa67942e00b5099122` |
| CUDA source and custom wheel | [baidu/Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) | `37cf646758611a3b81f53863d1e91128a98d58b1` |
| Mac MPS serving source | [sgl-project/sglang](https://github.com/sgl-project/sglang) | `b38abf4280b4991d9b794bda0897b7f30229e357` |
| Native UI toolkit | [anomalyco/rune](https://github.com/anomalyco/rune) | `99811fa653d384a0096dbeab25c0d1a36c47973d` |

The request client and converter derive from Unlimited-OCR. Preserve [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md). The supplied Pikachu artwork has separate, unverified provenance; the code license does not grant rights to it. Model weights, environments, private PDFs, history, and build output are not repository or image contents.

## Run on the Mac

After completing the setup in `AGENTS.md`, start the daemon in one native terminal:

```bash
.venv-mac/bin/python app/daemon.py
```

Open the UI in another native terminal:

```bash
UOCR_PYTHON="$PWD/.venv-mac/bin/python" ./target/debug/thunder-ocr
```

The daemon starts the native MPS server when needed and reuses a healthy configured `UOCR_URL` (default `http://127.0.0.1:10000`). `UOCR_MODEL_DIR` selects another model location. An existing server must be checked for the correct device before Metal testing.

On Linux, the daemon prefers a GPU-capable Kiri/Docker container and otherwise uses the native user-local runtime. It downloads missing model files only when required, defaults to the user's Thunder OCR data directory, and uses system authentication if Kiri's service needs starting. See [automatic runtime setup](AGENTS.md#automatic-application-runtime). Kiri 0.2.2 on the tested Linux host supports tooling/downloads but rejects GPU requests.

One extraction runs at a time. Closing the window offers **Stop and close**, **Continue in background**, or **Cancel**. Keep the native daemon running when the window closes. This branch has no launchd installer or signed `.app` bundle. The Linux systemd installer is not a Mac setup method.

## Autosave and export

Jobs retain a private PDF copy, progress/output events, `result.md`, and `raw.txt` under `$XDG_DATA_HOME/thunder-ocr` (normally `~/.local/share/thunder-ocr`). **History** reopens these jobs, including useful partial results. **Save** exports a copy without changing the autosaved original.

Stopping the daemon, logging out, rebooting, or a process failure can interrupt work. Received output remains stored, and interrupted jobs are marked failed rather than silently resumed. No jobs are deleted automatically.

## Validation

Use the selected engine from `AGENTS.md`:

```bash
"${ENGINE[@]}" run --rm thunder-ocr-tools:mac
.venv-mac/bin/python scripts/check_metal.py
cargo +stable test --locked --bin thunder-ocr
cargo +stable fmt --check
```

Container tests use a worker fixture and mocked GPU transport. They do not validate Metal execution or OCR quality. Native Mac dependency resolution, Metal inference, memory use, and performance still require Apple Silicon hardware. Source and model revisions are pinned; Python transitive dependencies are not fully locked.

See [AGENT.md](AGENT.md) for development boundaries and publication hygiene.
