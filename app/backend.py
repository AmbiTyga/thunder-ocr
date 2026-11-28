#!/usr/bin/env python3
"""JSON-lines bridge between Rune and the existing Unlimited-OCR SGLang client."""
import argparse
import json
import os
import re
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAX_PDF_BYTES = 200 * 1024 * 1024
MAX_PAGES = 500


class TableMarkdown(HTMLParser):
    """Keep OCR table text visible in Rune, which does not render HTML blocks."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.all_text = []
        self.row = []
        self.cell = None
        self.extras = []
        self.has_header = False

    def flush_cell(self):
        if self.cell is not None:
            self.row.append(escape(" ".join("".join(self.cell).split()), quote=False).replace("|", "\\|"))
            self.cell = None

    def flush_row(self):
        self.flush_cell()
        if self.row:
            self.rows.append(self.row)
            self.row = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.flush_row()
        elif tag in ("td", "th"):
            self.flush_cell()
            self.cell = []
            self.has_header |= tag == "th"
        elif tag in ("br", "p", "div") and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data):
        self.all_text.append(data)
        if self.cell is not None:
            self.cell.append(data)
        elif data.strip():
            self.extras.append(data.strip())

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.flush_cell()
        elif tag == "tr":
            self.flush_row()
        elif tag in ("p", "div") and self.cell is not None:
            self.cell.append(" ")

    def markdown(self):
        self.flush_row()
        if not self.rows:
            return "\n\n" + escape(" ".join(" ".join(self.all_text).split()), quote=False) + "\n\n"
        # shortcut: spanning cells are flattened, add a span-aware grid if exact table geometry is needed.
        width = max(map(len, self.rows))
        if not self.has_header:
            self.rows.insert(0, [""] * width)
        rows = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in self.rows]
        rows.insert(1, "| " + " | ".join(["---"] * width) + " |")
        return "\n\n" + escape(" ".join(self.extras), quote=False) + "\n\n" + "\n".join(rows) + "\n\n"


def display_markdown(markdown):
    def table(match):
        parser = TableMarkdown()
        parser.feed(match.group())
        return parser.markdown()
    return re.sub(r"<table\b[^>]*>.*?(?:</table\s*>|$)", table, markdown, flags=re.I | re.S)


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, ensure_ascii=False), flush=True)


def open_pdf(path):
    import fitz
    path = Path(path)
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError("Choose a PDF file.")
    if path.stat().st_size > MAX_PDF_BYTES:
        raise ValueError("This PDF exceeds the desktop app's 200 MB limit.")
    doc = fitz.open(path)
    if not doc.is_pdf or doc.needs_pass or not 0 < len(doc) <= MAX_PAGES:
        doc.close()
        raise ValueError("Use an unlocked PDF with 1–500 pages.")
    return doc


def raster(page, destination, dpi):
    import fitz
    if not 0 < page.rect.width or not 0 < page.rect.height:
        raise ValueError("PDF contains a page with invalid dimensions.")
    # Bound pathological page dimensions before allocating the pixmap.
    scale = min(dpi / 72, 2400 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    pix.save(destination)
    return pix.width, pix.height


def inspect_pdf(path, cache, page=1):
    with open_pdf(path) as doc:
        if not 1 <= page <= len(doc):
            raise ValueError("Page number is outside the PDF.")
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        preview = cache / f"preview-{page}.png"
        width, height = raster(doc[page - 1], preview, 200)
        emit("preview", path=str(preview), pages=len(doc), page=page, width=width, height=height)


def endpoint(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.query or parsed.fragment or parsed.username:
        raise ValueError("UOCR_URL must be an HTTP(S) server URL without credentials or query parameters.")
    return url.rstrip("/") + "/v1/chat/completions"


def extract_pdf(path, url, cache=None):
    import requests
    # Lazy import lets PDF preview work without loading the serving stack.
    from infer import build_payload, read_stream
    from utils.process_unlimitedOCR2 import convert, PAGE_SPLIT_RE

    target = endpoint(url)
    if cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True, mode=0o700)
    with open_pdf(path) as doc, tempfile.TemporaryDirectory(prefix="thunder-ocr-", dir=cache) as folder:
        images = []
        emit("progress", message=f"Preparing {len(doc)} pages…", completed=0, total=len(doc))
        for i, page in enumerate(doc):
            image = Path(folder) / f"page_{i + 1:04d}.jpg"
            raster(page, image, 200)
            images.append(str(image))
            emit("progress", message=f"Prepared {i + 1} of {len(doc)} pages", completed=i + 1, total=len(doc))
        # Base mode is the model's whole-document mode and uses fewer image tokens.
        payload = build_payload(images, crop_mode=False, max_tokens=8000 * len(images))
        payload.update(stream=True)
        if os.environ.get("UOCR_JOB_ID"):
            payload["rid"] = os.environ["UOCR_JOB_ID"]
        payload["custom_params"].update(page_token_id=128827, eos_token_id=1,
            max_page_tokens=8000 if sys.platform == "darwin" else 20000)
        with requests.Session() as session:
            session.trust_env = False
            emit("status", message="Waiting for Unlimited-OCR 2…")
            with session.post(target, json=payload, stream=True, timeout=(10, 6000)) as response:
                if response.status_code != 200:
                    body = response.text[:2000]
                    raise RuntimeError(f"SGLang returned HTTP {response.status_code}: {body}")
                response.encoding = "utf-8"
                answer, reason = read_stream(response, len(images), lambda completed, total:
                    emit("progress", message=f"Extracting page {completed + 1} of {total}…",
                         completed=completed, total=total),
                    on_output=lambda text: emit("output", text=text))
                incomplete = reason == "length" or (len(images) > 1 and len(PAGE_SPLIT_RE.findall(answer)) != len(images))
                markdown = display_markdown(convert(answer))
                if not incomplete:
                    emit("progress", message=f"Extracted {len(images)} of {len(images)} pages",
                         completed=len(images), total=len(images))
                emit("result", markdown=markdown, raw=answer)
                if incomplete:
                    emit("error", message="The extraction is incomplete (output limit or missing pages). Try a shorter PDF.")
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "extract"))
    parser.add_argument("pdf")
    parser.add_argument("--cache", default=tempfile.gettempdir())
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--url", default="http://127.0.0.1:10000")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            inspect_pdf(args.pdf, args.cache, args.page)
        else:
            extract_pdf(args.pdf, args.url, args.cache)
    except Exception as error:
        emit("error", message=str(error))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
