"""Setup checks that need neither a model download nor GPU dependencies."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_model", ROOT / "scripts/download_model.py")
download_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_model)


class SetupTests(unittest.TestCase):
    def test_verifies_all_unique_weight_shards_and_total_size(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            index = {"weight_map": {"a": "one.safetensors", "b": "two.safetensors", "c": "one.safetensors"},
                     "metadata": {"total_size": 6}}
            (folder / "model.safetensors.index.json").write_text(json.dumps(index))
            (folder / "one.safetensors").write_bytes(b"123")
            with self.assertRaisesRegex(RuntimeError, "Missing.*two.safetensors"):
                download_model.verify_weights(folder)
            (folder / "two.safetensors").write_bytes(b"12")
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                download_model.verify_weights(folder)
            (folder / "two.safetensors").write_bytes(b"123")
            download_model.verify_weights(folder)

    def test_rejects_empty_or_escaping_weight_names(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for names in ({}, {"a": "../one.safetensors"}, {"a": "/tmp/one.safetensors"}):
                (folder / "model.safetensors.index.json").write_text(json.dumps(
                    {"weight_map": names, "metadata": {"total_size": 0}}))
                with self.assertRaisesRegex(ValueError, "valid weight"):
                    download_model.verify_weights(folder)

    def test_model_directory_override_is_shared_with_server(self):
        with patch.dict(os.environ, {"UOCR_MODEL_DIR": "cached model"}):
            self.assertEqual(download_model.model_directory(), ROOT / "cached model")
        with patch.dict(os.environ, {"UOCR_MODEL_DIR": "/tmp/cached model"}):
            self.assertEqual(download_model.model_directory(), Path("/tmp/cached model"))

    def test_server_keeps_upstream_protocol_and_quotes_model_override(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model = folder / "cached model"
            model.mkdir()
            (model / "model.safetensors.index.json").write_text("{}")
            toolkit = folder / "cuda toolkit"
            (toolkit / "bin").mkdir(parents=True)
            (toolkit / "bin/nvcc").write_text("#!/bin/sh\nexit 0\n")
            (toolkit / "bin/nvcc").chmod(0o755)
            # Substitute only the final executable: exercise the real shell expansion and argv.
            script = (ROOT / "scripts/serve.sh").read_text().replace(
                'exec "${UOCR_SERVER_PYTHON:-.venv/bin/python}"', 'exec python3 -c \'import json,sys; print(json.dumps(sys.argv[1:]))\'')
            result = subprocess.run(["bash", "-c", script, str(ROOT / "scripts/serve.sh")], cwd=ROOT,
                env={**os.environ, "UOCR_MODEL_DIR": str(model), "CUDA_HOME": str(toolkit)}, capture_output=True, text=True, check=True)
            args = json.loads(result.stdout)
            self.assertEqual(args[args.index("--model-path") + 1], str(model))
            self.assertEqual(args[args.index("--served-model-name") + 1], "Unlimited-OCR-2")
            self.assertEqual(args[args.index("--chat-template") + 1], "unlimited-ocr")
            self.assertEqual(args[args.index("--cuda-graph-backend-decode") + 1], "disabled")
            self.assertEqual(args[args.index("--cuda-graph-backend-prefill") + 1], "disabled")
            self.assertNotIn("--allow-auto-truncate", args)

            # A service with a stale CUDA_HOME must recover using nvcc on PATH.
            probe = script.replace('print(json.dumps(sys.argv[1:]))',
                'print(json.dumps(__import__("os").environ["CUDA_HOME"]))')
            result = subprocess.run(["bash", "-c", probe, str(ROOT / "scripts/serve.sh")], cwd=ROOT,
                env={**os.environ, "UOCR_MODEL_DIR": str(model), "CUDA_HOME": str(folder / "missing"),
                     "CUDA_PATH": "", "PATH": str(toolkit / "bin") + os.pathsep + os.environ["PATH"]},
                capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout), str(toolkit))



if __name__ == "__main__":
    unittest.main()
