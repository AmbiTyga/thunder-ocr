# Thunder OCR desktop

Thunder OCR is the native Rune viewer and local background-job client for Baidu's Unlimited-OCR-2 model. See the repository [README](../README.md) for the app overview; follow [AGENTS.md](../AGENTS.md) directly for Kiri/Docker tooling, native pip/Metal setup, model downloads, and parallel work. [AGENT.md](../AGENT.md) records contributor rules.

The PDF pane has a page slider on the left and a continuous 75–200% zoom slider on the right. Extract is in the PDF header. Both panes can expand. Copy and Save follow the selected `.md`, `.ltx`, or `.txt` view. LaTeX renders equations inside Markdown; it is not a full TeX compiler.

The `thunder-ocr.service` user service owns extraction jobs, independently of the window. Closing an active extraction offers **Stop and close**, **Continue in background**, or **Cancel**. Reopening reconnects to a running job. **History** opens saved jobs, including partial output after cancellation or failure. PDF copies, progress events, `result.md`, and `raw.txt` autosave privately under `$XDG_DATA_HOME/thunder-ocr` (normally `~/.local/share/thunder-ocr`). Save exports a copy without changing the autosaved original. Reboot or logout can interrupt work; saved history remains.

The upstream inference protocol keeps the model name `Unlimited-OCR-2` and chat template `unlimited-ocr`. `UOCR_URL` selects the server (default `http://127.0.0.1:10000`); a remote URL sends PDF page images there. `UOCR_PYTHON` overrides the Python executable used for previews. Model loading is managed by the daemon and the serving script.

PDFs must be unlocked, at most 200 MB, and contain 1–500 pages. Rasterization caps the longest edge at 2400 pixels. Incomplete output is marked explicitly. HTML tables are adapted for Rune; spanning cells are flattened. Figure links do not have generated crop assets. Review OCR text against the source.

```bash
"${ENGINE[@]}" run --rm thunder-ocr-tools:mac
cargo +stable test --locked --bin thunder-ocr
cargo +stable run --locked --bin thunder-ocr -- --scene demo --snap /tmp/thunder-ocr.png --size 1280x850 --at 1 --settle
```

Python tests mock GPU transport and exercise the real request builder and converter. Rendering snapshots use Rune's GPU renderer. Live OCR requires complete model weights and the platform-specific native MPS runtime or Linux CUDA server described in AGENTS.md.
