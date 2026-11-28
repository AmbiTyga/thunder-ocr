import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import backend

# Exercise the real request builder without loading GPU serving dependencies.
processor = types.ModuleType("sglang.srt.sampling.custom_logit_processor")
processor.DeepseekOCRNoRepeatNGramLogitProcessor = type("Processor", (), {"to_str": staticmethod(lambda: "test-ngram")})
with patch.dict(sys.modules, {processor.__name__: processor}):
    import infer
sys.modules["infer"] = infer


class Response:
    def __init__(self, events=(), status=200, text=""):
        self.events, self.status_code, self.text = events, status, text

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_lines(self, **kwargs):
        return iter(self.events)


def stream(text, reason="stop", done=True):
    lines = ["data: " + json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]}),
             "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": reason}]})]
    if done:
        lines.append("data: [DONE]")
    return Response(lines)


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pdf = Path(self.tmp.name) / "sample.PDF"
        with fitz.open() as doc:
            doc.new_page().insert_text((30, 50), "A small document")
            doc.save(self.pdf)

    def capture(self, fn, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            fn(*args)
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_preview_is_rasterized_and_validated(self):
        events = self.capture(backend.inspect_pdf, self.pdf, self.tmp.name)
        preview = events[0]
        self.assertEqual((preview["kind"], preview["pages"], preview["page"]), ("preview", 1, 1))
        self.assertTrue(Path(preview["path"]).read_bytes().startswith(b"\x89PNG"))
        with self.assertRaisesRegex(ValueError, "outside"):
            backend.inspect_pdf(self.pdf, self.tmp.name, 2)
        invalid = Path(self.tmp.name) / "wrong.txt"
        invalid.write_text("not a PDF")
        with self.assertRaisesRegex(ValueError, "PDF"):
            backend.open_pdf(invalid)

    def test_encrypted_pdf_is_rejected(self):
        encrypted = Path(self.tmp.name) / "locked.pdf"
        with fitz.open(self.pdf) as doc:
            doc.save(encrypted, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
        with self.assertRaisesRegex(ValueError, "unlocked"):
            backend.open_pdf(encrypted)

    def test_raster_caps_extreme_page_dimensions(self):
        with fitz.open() as doc:
            page = doc.new_page(width=10000, height=10000)
            dims = backend.raster(page, Path(self.tmp.name) / "large.png", 200)
            self.assertLessEqual(max(dims), 2400)

    def test_extract_reuses_payload_and_converts_layout(self):
        raw = "<PAGE><BLOCK>title<LEVEL1>[0,0,100,100]<FORK>Résumé\n<BLOCK>text[0,100,100,200]<FORK>Hello world"
        with patch("requests.Session") as session:
            client = session.return_value.__enter__.return_value
            client.post.return_value = stream(raw)
            cache = Path(self.tmp.name) / "private-cache"
            events = self.capture(backend.extract_pdf, self.pdf, "http://127.0.0.1:10000", cache)
            self.assertEqual(list(cache.iterdir()), [])
            payload = client.post.call_args.kwargs["json"]
            self.assertEqual(payload["model"], infer.MODEL)
            self.assertFalse(payload["images_config"]["crop_mode"])
            self.assertEqual(payload["custom_logit_processor"], "test-ngram")
            self.assertTrue(payload["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertEqual(events[-1]["kind"], "result")
            self.assertIn("# Résumé", events[-1]["markdown"])
            self.assertEqual(events[-1]["raw"], raw)
            self.assertFalse(client.trust_env)

    def test_platform_page_guard_matches_the_serving_configuration(self):
        for system, cap in (("darwin", 8000), ("linux", 20000)):
            with self.subTest(system=system), patch.object(sys, "platform", system), patch("requests.Session") as session:
                client = session.return_value.__enter__.return_value
                client.post.return_value = stream("<PAGE>Text")
                self.capture(backend.extract_pdf, self.pdf, "http://localhost:10000")
                self.assertEqual(client.post.call_args.kwargs["json"]["custom_params"]["max_page_tokens"], cap)

    def test_truncation_keeps_result_but_reports_incomplete(self):
        with patch("requests.Session") as session:
            session.return_value.__enter__.return_value.post.return_value = stream("partial", "length")
            events = self.capture(backend.extract_pdf, self.pdf, "http://localhost:10000")
            self.assertEqual([event["kind"] for event in events[-2:]], ["result", "error"])
            self.assertIn("incomplete", events[-1]["message"])

    def test_interrupted_stream_is_not_success(self):
        with patch("requests.Session") as session:
            session.return_value.__enter__.return_value.post.return_value = stream("partial", done=False)
            with self.assertRaisesRegex(RuntimeError, "before completion"):
                self.capture(backend.extract_pdf, self.pdf, "http://localhost:10000")

    def test_context_errors_preserve_the_global_document_budget(self):
        with patch("requests.Session") as session:
            client = session.return_value.__enter__.return_value
            client.post.return_value = Response(status=400, text="maximum context length of 10000 tokens")
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                self.capture(backend.extract_pdf, self.pdf, "http://localhost:10000")
            self.assertEqual(client.post.call_count, 1)
            self.assertEqual(client.post.call_args.kwargs["json"]["max_tokens"], 8000)

    def test_multipage_budget_and_missing_page_detection(self):
        with fitz.open(self.pdf) as doc:
            doc.new_page()
            other = Path(self.tmp.name) / "two.pdf"
            doc.save(other)
        with patch("requests.Session") as session:
            client = session.return_value.__enter__.return_value
            client.post.return_value = stream("<PAGE>Only first page")
            events = self.capture(backend.extract_pdf, other, "http://localhost:10000")
            payload = client.post.call_args.kwargs["json"]
            self.assertEqual(payload["max_tokens"], 16000)
            self.assertEqual(len(payload["messages"][0]["content"]), 3)
            self.assertEqual(events[-1]["kind"], "error")
            self.assertIn("missing pages", events[-1]["message"])
            client.post.return_value = stream("<PAGE>First<PAGE>Second")
            events = self.capture(backend.extract_pdf, other, "http://localhost:10000")
            self.assertEqual(events[-1]["kind"], "result")

    def test_html_table_text_survives_native_markdown_rendering(self):
        source = '<table><tr><th>Name</th><th>Value</th></tr><tr><td>A &amp; B</td><td>x|y<br>z</td></tr></table>'
        converted = backend.display_markdown(source)
        self.assertIn('| Name | Value |', converted)
        self.assertIn('| --- | --- |', converted)
        self.assertIn('A &amp; B', converted)
        self.assertIn(r'x\|y z', converted)
        self.assertNotIn('<table', converted)
        self.assertIn('Unclosed row', backend.display_markdown('<table><td>Unclosed row</table>'))
        self.assertIn('Open table', backend.display_markdown('<table><tr><td>Open table'))
        self.assertIn('Caption', backend.display_markdown('<table><caption>Caption</caption><tr><td>value</td></tr></table>'))
        self.assertIn('one two', backend.display_markdown('<table><tr><td><p>one</p><p>two</p></td></tr></table>'))

    def test_stream_progress_counts_split_markers_without_premature_completion(self):
        chunks = ["<PA", "GE>First page", "<PA", "GE>Second", "< / PA", "GE 3 >Third"]
        events = ["data: " + json.dumps({"choices": [{"delta": {"content": chunk}}]}) for chunk in chunks]
        events += ["data: " + json.dumps({"choices": [{"finish_reason": "stop"}]}), "data: [DONE]"]
        progress = []
        answer, reason = infer.read_stream(Response(events), 3, lambda done, total: progress.append((done, total)))
        self.assertEqual(answer, "".join(chunks))
        self.assertEqual(reason, "stop")
        self.assertEqual(progress, [(0, 3), (1, 3), (2, 3)])

    def test_extraction_progress_only_finishes_after_success(self):
        for reason in ("stop", "length"):
            with self.subTest(reason=reason), patch("requests.Session") as session:
                session.return_value.__enter__.return_value.post.return_value = stream("<PAGE>Some text", reason)
                events = self.capture(backend.extract_pdf, self.pdf, "http://localhost:10000")
                waiting = next(i for i, event in enumerate(events) if event["kind"] == "status")
                progress = [e for e in events[waiting + 1:] if e["kind"] == "progress"]
                self.assertEqual(progress[0]["completed"], 0)
                self.assertEqual(progress[-1]["completed"], 1 if reason == "stop" else 0)
                self.assertEqual(events[-1]["kind"], "result" if reason == "stop" else "error")

    def test_endpoint_rejects_ambiguous_urls(self):
        for value in ("file:///etc/passwd", "http://localhost/?secret=x", "http://user:pass@localhost"):
            with self.assertRaises(ValueError):
                backend.endpoint(value)


if __name__ == "__main__":
    unittest.main()
