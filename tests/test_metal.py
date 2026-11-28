"""Configuration checks; actual Metal execution requires Apple Silicon."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_metal", ROOT / "scripts/check_metal.py")
check_metal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_metal)


class MetalConfigurationTests(unittest.TestCase):
    def test_preflight_rejects_linux_and_rosetta_before_importing_torch(self):
        for system, machine in (("linux", "arm64"), ("darwin", "x86_64")):
            with self.subTest(system=system, machine=machine):
                with patch.object(sys, "platform", system), patch.object(check_metal.platform, "machine", return_value=machine):
                    with self.assertRaisesRegex(RuntimeError, "native Apple Silicon"):
                        check_metal.check()

    def test_preflight_rejects_unavailable_mps_and_missing_shader_api(self):
        torch = types.ModuleType("torch")
        torch.__version__ = "2.13.0"
        torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        torch.mps = types.SimpleNamespace()
        with patch.object(sys, "platform", "darwin"), patch.object(check_metal.platform, "machine", return_value="arm64"), patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "cannot access"):
                check_metal.check()
            torch.backends.mps.is_available = lambda: True
            with self.assertRaisesRegex(RuntimeError, "compile_shader"):
                check_metal.check()
            torch.__version__ = "2.12.0"
            with self.assertRaisesRegex(RuntimeError, "2.13"):
                check_metal.check()

    def test_launch_uses_mps_protocol_and_bounded_pool_without_mlx(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model with spaces"
            model.mkdir()
            (model / "model.safetensors.index.json").write_text("{}")
            script = (ROOT / "scripts/serve_mac.sh").read_text()
            script = script.replace('.venv-mac/bin/python scripts/check_metal.py', 'true')
            script = script.replace('exec .venv-mac/bin/python',
                'exec python3 -c \'import json,os,sys; print(json.dumps({"args":sys.argv[1:],"mlx":os.environ.get("SGLANG_USE_MLX")}))\'')
            result = subprocess.run(["bash", "-c", script, str(ROOT / "scripts/serve_mac.sh")],
                env={**os.environ, "UOCR_MODEL_DIR": str(model), "SGLANG_USE_MLX": "1"},
                capture_output=True, text=True, check=True)
            data = json.loads(result.stdout)
            args = data["args"]
            self.assertIsNone(data["mlx"])
            for key, value in (("--device", "mps"), ("--dtype", "bfloat16"),
                ("--model-path", str(model)), ("--served-model-name", "Unlimited-OCR-2"),
                ("--chat-template", "unlimited-ocr"), ("--max-total-tokens", "32768"),
                ("--uocr-max-page-tokens", "8000"), ("--max-running-requests", "1")):
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertIn("--uocr-doc-split", args)
            self.assertIn("--enable-custom-logit-processor", args)
            self.assertNotIn("--allow-auto-truncate", args)
            self.assertNotIn("--quantization", args)

    def test_linux_installer_rejects_mac_before_modifying_user_files(self):
        from scripts import install_service
        with patch.object(sys, "platform", "darwin"), patch.object(install_service.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "MACOS.md"):
                install_service.main()
            run.assert_not_called()

    def test_shell_scripts_parse_and_mac_setup_rejects_this_linux_host(self):
        for name in ("setup_mac.sh", "serve_mac.sh"):
            subprocess.run(["bash", "-n", str(ROOT / "scripts" / name)], check=True)
        if sys.platform == "linux":
            result = subprocess.run(["bash", str(ROOT / "scripts/setup_mac.sh")], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Apple Silicon", result.stderr)


if __name__ == "__main__":
    unittest.main()
