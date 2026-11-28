# Working on Thunder OCR

Thunder OCR is a desktop client plus a separate per-user OCR daemon. On the `mac` branch, read [MACOS.md](MACOS.md) before configuring Apple Silicon; its MPS source build and `.venv-mac` are separate from the Linux CUDA environment. Work from this repository in a normal Bash terminal. Commands below use standard shell background jobs, PIDs, log files, and `wait`; no terminal orchestrator or agent-wrapper CLI is required.

## Read before changing code

Read the affected callers, tests, and scripts. Keep a change confined to the parts the task needs. Reuse Rune controls and the existing Python bridge. Do not add a dependency for a small standard-library operation.

Important boundaries:

- The product is **Thunder OCR**; the binary, user service, desktop identity, socket, and storage namespace are `thunder-ocr`.
- The model is still **Unlimited-OCR-2**, served with the `unlimited-ocr` chat template. Keep `UOCR_*` environment names compatible with existing integrations.
- `vendor/rune` and `vendor/unlimited-ocr` are pinned submodules. Do not edit vendor code or update their revisions incidentally.
- Keep all eight Rune `[patch.crates-io]` paths in the root `Cargo.toml`; dependency-workspace patches do not propagate to the application.
- Linux CUDA requires the custom upstream SGLang wheel. Apple Silicon uses the pinned official MPS source build in `scripts/setup_mac.sh`. Do not mix these environments, use `--no-deps`, or overlay incompatible Transformers/tokenizer pins.
- User jobs belong to the daemon, not to a window or a GUI worker thread. A UI disconnect must not cancel a job.
- Progress comes from prepared pages and emitted page boundaries. Keep waiting indeterminate. A page-opening marker is not proof that its page is complete, and incomplete output must not show a successful 100% extraction.
- Every processed job autosaves privately. **Save** exports a copy; it must not move, overwrite, or delete the autosaved original. Retain raw OCR alongside display Markdown and partial results.
- Never silently crop input or turn an interrupted stream into success. Keep errors visible and preserve useful partial output.
- Use separate subprocess arguments. Blocking process/network work belongs off the UI thread; cancel and reap owned children.
- Preserve keyboard, assistive-technology, reduced-motion, and native file-dialog behavior when changing UI controls.

## Sources to preserve

The exact source/model references are recorded in [README.md](README.md#sources-and-model) and [THIRD_PARTY.md](THIRD_PARTY.md):

- Baidu Unlimited-OCR source: `37cf646758611a3b81f53863d1e91128a98d58b1`.
- Rune: `99811fa653d384a0096dbeab25c0d1a36c47973d`.
- Hugging Face `baidu/Unlimited-OCR-2`: `cb16b920ec2249c4b280f3aa67942e00b5099122`.

Keep the upstream license notices. Model/third-party artwork rights are separate from this application's code license; do not invent an attribution or a license for the supplied Pikachu image.

## Parallel setup in a standalone terminal

Install the prerequisites listed in [README.md](README.md#requirements). Then clone and fully initialize submodules before starting the jobs, so Cargo never reads a checkout while another job changes it:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/AmbiTyga/thunder-ocr.git
cd thunder-ocr
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive
```

Run this block from the repository root. Each subshell stops on failure; the parent waits for both and returns a failure if either failed. Python installation and model download share one job because the downloader needs that environment.

```bash
bash <<'BASH'
set -euo pipefail
mkdir -p log

(
  set -euo pipefail
  bash scripts/setup.sh
  .venv/bin/python scripts/download_model.py
) >log/python-model-setup.log 2>&1 &
python_job=$!

(
  set -euo pipefail
  rustup toolchain install stable --profile minimal --component rustfmt
  cargo +stable fetch --locked
  cargo +stable build --locked --bin thunder-ocr
) >log/desktop-build.log 2>&1 &
desktop_job=$!

printf 'Python/model PID: %s; Rust build PID: %s\n' "$python_job" "$desktop_job"
printf 'Logs: log/python-model-setup.log and log/desktop-build.log\n'
setup_failed=0
wait "$python_job" || setup_failed=1
wait "$desktop_job" || setup_failed=1
if (( setup_failed )); then
  printf 'Setup failed; read the logs before continuing.\n' >&2
  exit 1
fi
printf 'Both setup jobs completed.\n'
BASH
```

In another ordinary terminal, follow the logs with:

```bash
tail -f log/python-model-setup.log log/desktop-build.log
```

Do not run multiple package installers against `.venv` at once, start multiple model downloads into the same destination, or launch the GPU server while dependency installation is still changing its environment. Use an absolute `UOCR_MODEL_DIR` in both downloader and server/service configuration when storing weights elsewhere.

A successful download must include every `.safetensors` file named in `model.safetensors.index.json` with at least the indexed total size. An exit-zero download of only configuration/tokenizer files is not a usable model.

Once both jobs pass:

```bash
cargo +stable test --locked --bin thunder-ocr
.venv/bin/python -m unittest discover -s tests -v
cargo +stable fmt --check
.venv/bin/python scripts/install_service.py
./target/debug/thunder-ocr
```

The installer modifies the current user's systemd units and desktop launcher and starts the daemon idle. Keep installation separate from compilation/testing; do not run several installers or service restarts in parallel. Before migrating an older installation, finish or stop its jobs and back up its private storage. Do not delete old data or start a second GPU model process to resolve a naming change.

## Parallel development

When parallel agents are explicitly requested, assign non-overlapping ownership before editing. A useful split is:

1. Python setup/model scripts and setup tests.
2. Rust UI/daemon-client changes and UI tests.
3. Documentation, source references, and setup verification.

Have one integrator own shared interfaces, submodule revisions, service installation, final tests, and publication. Communicate changed command names and environment variables before updating docs. Agents should return the exact files changed, checks run, and unresolved limits. They should not share write ownership of a file or independently install/restart the service.

## Checks and failure diagnosis

- Run `python3 -m unittest discover -s tests -p test_setup.py -v` for setup-only checks.
- Run `.venv/bin/python -m unittest discover -s tests -v` for the bridge and daemon.
- Run `cargo +stable test --locked --bin thunder-ocr` after UI or protocol changes.
- Run `cargo +stable fmt --check` and `git diff --check` before committing.
- Use Rune headless snapshots for layout inspection; read the resulting image, not only the exit code. Async math/images need actual readiness or wall-clock time. Headless state tests do not validate real pixels.
- A `Finished dev profile` build is not a release build. Dependency warnings are not application test failures, and a build is not proof of successful live OCR.
- If CUDA memory is exhausted, inspect `nvidia-smi` and the owning server. Do not start a second server or kill unrelated GPU processes. `disabled` is the valid CUDA graph backend value; `off` is invalid for the bundled wheel.
- Do not use `--allow-auto-truncate`; it can silently discard input. Keep the document-wide output budget proportional to page count and let the model's split-document scheduler cap child windows. Do not retry against a fabricated fixed context length.
- XDG FileChooser portal failures are a native desktop integration issue; a PDF extension filter is not PDF-content validation.
- A stopped or reboot-interrupted job keeps its received output. It is not resumed transparently, and history must not mark it completed.

The development session passed UI/bridge/daemon tests and rendered the viewer. The earlier pipeline completed a 62-page OCR document; the new daemon still needs live OCR qualification on each target system. GPU memory and OCR quality are not established by fixture tests.

## Publication hygiene

Keep the repository public-source safe: never stage `.venv`, `target`, model weights, output/history directories, PDFs submitted by users, SQLite databases, Unix sockets, authentication tokens, or machine-specific logs. Preserve `.gitignore`, inspect `git status` and staged changes, and verify submodule remotes point to the intended public repositories. Commit the submodule pointers, not expanded copies of their repositories.
