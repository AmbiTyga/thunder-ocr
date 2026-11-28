# Thunder OCR

The `mac` branch contains experimental Apple Silicon configuration: see [MACOS.md](MACOS.md) for the pinned SGLang MPS setup, launch settings, and hardware checks. The Linux setup below uses a separate CUDA stack.

A native Linux PDF workspace powered by Baidu's Unlimited-OCR-2 model and Rune. Read the original PDF beside extracted Markdown, equations, or plain text; scrub pages and zoom with vertical sliders; and export the result.

Extraction runs in a separate systemd user service. Closing the window offers **Stop and close**, **Continue in background**, or **Cancel**. The **History** button reopens autosaved jobs, including partial output from stopped or failed extractions. **Save** exports a copy without replacing the autosaved original.

## Sources and model

Thunder OCR is a desktop application built around the following upstream work. The model and serving protocol keep their upstream names; renaming the application does not rename `Unlimited-OCR-2` or the `unlimited-ocr` chat template.

| Component | Source | Pinned revision |
| --- | --- | --- |
| OCR model | [baidu/Unlimited-OCR-2 on Hugging Face](https://huggingface.co/baidu/Unlimited-OCR-2) | [`cb16b920ec2249c4b280f3aa67942e00b5099122`](https://huggingface.co/baidu/Unlimited-OCR-2/tree/cb16b920ec2249c4b280f3aa67942e00b5099122) |
| OCR source and custom SGLang wheel | [baidu/Unlimited-OCR](https://github.com/baidu/Unlimited-OCR), submodule `vendor/unlimited-ocr` | [`37cf646758611a3b81f53863d1e91128a98d58b1`](https://github.com/baidu/Unlimited-OCR/tree/37cf646758611a3b81f53863d1e91128a98d58b1) |
| Native UI toolkit | [anomalyco/rune](https://github.com/anomalyco/rune), submodule `vendor/rune` | [`99811fa653d384a0096dbeab25c0d1a36c47973d`](https://github.com/anomalyco/rune/tree/99811fa653d384a0096dbeab25c0d1a36c47973d) |

The Python request client and layout conversion code derive from Unlimited-OCR. Preserve upstream notices when modifying them. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for attribution. The user-supplied Pikachu icon has separate provenance; the code's license does not grant rights to that character or artwork.

Model weights, virtual environments, build output, and processed documents are not included in this repository. The download script fetches the pinned model snapshot and verifies its indexed weight shards; the model download is approximately 6.69 GB.

## Requirements

- Linux desktop with systemd user services, Git, Git LFS, [uv](https://docs.astral.sh/uv/getting-started/installation/), and [rustup](https://rustup.rs/).
- Python 3.10, provisioned by uv, and Rust stable with rustfmt.
- An NVIDIA GPU and a driver compatible with the CUDA 13 runtime selected by the custom wheel. Development used an RTX 4090 with 24 GB VRAM; memory requirements depend on document size and other GPU processes.
- A working graphics driver for Rune. On Linux the native file picker uses the XDG FileChooser portal; the appropriate desktop portal backend must be running.

On Ubuntu/Debian, install the native build dependencies before building:

```bash
sudo apt update
sudo apt install build-essential pkg-config git git-lfs \
  libfontconfig1-dev libxkbcommon-dev libwayland-dev libx11-dev \
  libx11-xcb-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev \
  libvulkan1 mesa-vulkan-drivers
```

Install uv and rustup using their official installation instructions, then make sure `uv`, `rustup`, and `cargo` are on `PATH`.

## Clone and set up

Run these commands in an ordinary terminal:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/AmbiTyga/thunder-ocr.git
cd thunder-ocr
bash scripts/setup.sh
.venv/bin/python scripts/download_model.py
rustup toolchain install stable --profile minimal --component rustfmt
cargo +stable build --locked --bin thunder-ocr
```

For an existing checkout with missing submodules:

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
```

`setup.sh` initializes the submodules, downloads only the required upstream wheel through Git LFS, and installs serving dependencies into `.venv`. Do not install stock SGLang in its place or mix the original repository's alternative Transformers pins into this environment. The required wheel is `sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl`.

A Hugging Face token is optional for public downloads; `HF_TOKEN` can improve authenticated download limits. Never commit a token or an `.env` file. To use another model storage location, set an absolute `UOCR_MODEL_DIR` consistently when downloading and starting the daemon or model server.

Rust compilation and Python/model setup can run independently after submodule initialization. [AGENT.md](AGENT.md#parallel-setup-in-a-standalone-terminal) contains a Bash example that logs each task, tracks its PID, and checks both exit codes. No orchestration application is required.

## Run

After the build and model download complete, install the user service and application launcher:

```bash
.venv/bin/python scripts/install_service.py
```

This enables `thunder-ocr.service` and starts it idle. It does not begin an extraction. Open **Thunder OCR** from the desktop launcher, or run:

```bash
./target/debug/thunder-ocr
```

Choose a PDF or drop one into the viewer, then use **Extract** in the PDF header. One extraction runs at a time. The service reuses the configured model server and can start the local model server on demand. To run that server explicitly in a separate terminal:

```bash
bash scripts/serve.sh
```

Do not start a second model server over an existing server using the same GPU. Check `nvidia-smi` and the service/server logs when troubleshooting memory errors.

Useful commands:

```bash
systemctl --user status thunder-ocr.service
journalctl --user -u thunder-ocr.service -f
systemctl --user stop thunder-ocr.service
systemctl --user start thunder-ocr.service
```

The app retains the `UOCR_URL` setting for compatibility; its default is `http://127.0.0.1:10000`. `UOCR_PYTHON` overrides the desktop's Python interpreter. Configure service environment variables with a systemd user override if needed; an environment change in a terminal does not automatically update an already-running service.

## Autosave and recovery

The default storage directory is `$XDG_DATA_HOME/thunder-ocr`, normally `~/.local/share/thunder-ocr`. Each job keeps a private source-PDF copy, progress and streamed output in `history.sqlite3`, and readable `result.md` and `raw.txt` files. The daemon socket is private to the current user. History does not delete jobs automatically.

The **Save** button exports a copy in the selected output format to your chosen location. Closing the UI or exporting a file does not remove the autosaved job. Stopping a job preserves the output already received. The model server can remain loaded after a job stops.

Closing the window does not stop a background job. Logging out, rebooting, stopping the service, or a process failure can interrupt it. On restart, saved output remains available and interrupted jobs are marked failed; the app does not claim to resume an unfinished GPU computation.

An older Unlimited OCR installation uses different service and storage names. Finish or stop its jobs before switching services, and preserve its data directory until any migration has been checked.

## Validation

```bash
cargo +stable test --locked --bin thunder-ocr
.venv/bin/python -m unittest discover -s tests -v
cargo +stable fmt --check
```

Setup-only tests can run without serving dependencies or a GPU:

```bash
python3 -m unittest discover -s tests -p test_setup.py -v
```

The development session verified desktop rendering, UI interaction tests, the Python bridge, daemon/client disconnection, autosave, cancellation, and recovery using a small worker fixture. A 62-page document was extracted by the earlier OCR pipeline, but that is not an end-to-end validation of every daemon configuration. Measure real OCR quality and GPU memory on your target machine.

The default serving script uses conservative 24 GB starting settings: two-page windows, one running request, a 0.65 static memory fraction, disabled CUDA graphs, and no automatic input truncation or quantization. These are starting settings, not a VRAM guarantee. Output-limit and missing-page failures are reported as incomplete rather than silently accepted.

Source revisions and the model are pinned. The custom wheel still has unpinned transitive Python dependencies, so this is not a fully reproducible Python environment lock.

## Repository map

- `app/main.rs`: native viewer, sliders, progress, close confirmation, History, and export.
- `app/jobs.rs`: private Unix-socket client for the daemon.
- `app/daemon.py`: background jobs, durable autosave, cancellation, and recovery.
- `app/backend.py`: PDF validation/rasterization and OCR stream bridge.
- `infer.py`, `utils/`: upstream-derived request and layout conversion code.
- `scripts/`: environment setup, pinned model download, server startup, and service installation.
- `tests/`: Python bridge, daemon, and setup checks; UI tests are in `app/main.rs`.
- `vendor/`: pinned upstream Git submodules.

See [AGENT.md](AGENT.md) for development and parallel setup instructions.
