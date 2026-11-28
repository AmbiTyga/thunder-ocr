# Working on Thunder OCR

Read [AGENTS.md](AGENTS.md) for the executable setup procedure on this branch. Use ordinary Bash terminals. Prefer installed Kiri for container tooling, otherwise Docker. Bootstrap scripts and the local uv/uv.lock workflow have been removed; do not restore them as another setup path.

## Scope and source boundaries

Read the affected callers and tests before editing. Use the smallest complete change, existing Rune controls, and standard-library facilities before adding dependencies.

- Product, binary, socket, and private storage namespace: `thunder-ocr`; UI title: **Thunder OCR**.
- Model protocol names remain `Unlimited-OCR-2` and `unlimited-ocr`. Preserve `UOCR_*` compatibility variables.
- `Dockerfile` contains the Linux CUDA server. `Dockerfile.mac` contains CPU tooling for the native Mac Metal workflow. A Linux container on macOS is not an MPS device.
- Metal installation uses the native Python/pip commands in `AGENTS.md`; do not add CUDA packages to `.venv-mac`. The Linux custom wheel and the official MPS source build are distinct runtimes.
- Preserve the Baidu, SGLang, Rune, and model revisions in [THIRD_PARTY.md](THIRD_PARTY.md). Do not incidentally edit or advance submodules.
- Keep all eight Rune `[patch.crates-io]` paths and `Cargo.lock`. Workspace dependency patches do not propagate to the application.
- Never invent artwork attribution or imply the supplied Pikachu icon is covered by the code license.

## Behavior to preserve

- Jobs belong to the daemon; closing or disconnecting the UI must not cancel them.
- Autosave every job privately, including its source PDF, raw stream, partial output, status, and display Markdown. Save exports a copy and preserves the autosaved original.
- Progress follows actual prepared pages and page boundaries. Waiting is indeterminate. A page-start marker is not a completed page; missing pages, output limits, and interrupted streams remain visible failures.
- Keep input validation, subprocess error handling, child cancellation/reaping, accessibility, native file dialogs, and reduced-motion behavior.
- Do not fabricate a fixed context-length retry, crop input silently, or enable `--allow-auto-truncate`.
- Model weights and private job data are runtime mounts, not image layers. Preserve the `.dockerignore` source allowlist.

## Parallel work

Initialize the Rune submodule before native compilation. Container image construction/model download and native source/UI setup can then run in separate terminals with distinct logs. Finish downloads before inference. Do not run two pip installers against one environment, edit revisions while Cargo builds, or start another model server over a busy GPU.

When parallel agents are explicitly requested, give each one non-overlapping ownership (for example, container/configuration work, native UI/runtime work, and documentation). One integrator owns shared interfaces, final checks, installation, and publication. Agents report changed files, executed checks, and hardware limits. They do not independently restart services.

## Checks

Use the commands in `AGENTS.md`: run Python fixture tests in the selected tooling container, run Rust tests/format checks on the native host, and inspect rendered screenshots rather than relying only on exit status. On Apple Silicon, execute the Metal shader/BF16 preflight and a one-page OCR test before long documents.

Do not treat container success as Metal validation, a development build as a release build, or a fixture test as live OCR evidence. `disabled` is the valid CUDA-graph backend setting for the bundled Linux wheel; the MPS source runtime uses the explicit disable flags in `serve_mac.sh`.

Before publishing, inspect staged files and submodule remotes. Never stage model weights, `.venv*`, `target`, private PDFs, output/history directories, SQLite files, sockets, tokens, or machine-specific logs. Do not delete an environment used by a running process or remove existing autosave data during setup changes.
