import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from app import runtime


class RuntimeTests(unittest.TestCase):
    def test_prefers_healthy_kiri_and_uses_docker_if_unavailable(self):
        with patch.object(runtime.shutil, "which", side_effect=lambda name: "/bin/" + name), \
             patch.object(runtime, "engine_command", side_effect=lambda name, args: [name, *args]), \
             patch.object(runtime.sys, "platform", "darwin"), patch.object(runtime.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(runtime.engine(), "/bin/kiri")
            run.side_effect = [Mock(returncode=1), Mock(returncode=0)]
            self.assertEqual(runtime.engine(), "/bin/docker")

    def test_verified_weights_do_not_download_or_build(self):
        with patch.object(runtime, "verify_weights"), patch.object(runtime, "run_engine") as run:
            runtime.ensure_model("kiri", Path("/unused"))
            run.assert_not_called()

    def test_linux_kiri_build_loads_image_with_dedicated_host_network_builder(self):
        with patch.object(runtime.sys, "platform", "linux"), \
             patch.object(runtime, "engine_command", side_effect=lambda name, args: [name, *args]), \
             patch.object(runtime.subprocess, "run", return_value=Mock(returncode=1)), \
             patch.object(runtime, "run_engine") as run:
            runtime.ensure_image("/usr/bin/kiri", "Dockerfile.mac", "tools:test")
            create, build = [call.args[1] for call in run.call_args_list]
            self.assertEqual(create[:3], ["buildx", "create", "--name"])
            self.assertIn("network=host", create)
            self.assertIn("--load", build)
            self.assertEqual(build[build.index("--builder") + 1], "thunder-ocr-host")

    def test_missing_native_runtime_installs_under_user_data_with_pip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            wheel = root / "vendor/unlimited-ocr/wheel/sglang-pinned.whl"
            wheel.parent.mkdir(parents=True)
            wheel.write_bytes(b"x" * 1000001)
            data = Path(directory) / "user-data"
            with patch.object(runtime, "ROOT", root), patch.object(runtime.sys, "platform", "linux"), \
                 patch.dict(os.environ, {"XDG_DATA_HOME": str(data)}), \
                 patch.object(runtime.subprocess, "run") as run:
                run.return_value.returncode = 1
                python = runtime.native_python()
                self.assertEqual(python, data / "thunder-ocr/runtime/bin/python")
                self.assertEqual(run.call_args_list[0].args[0][1:3], ["-m", "venv"])
                install = run.call_args.args[0]
                self.assertEqual(install[:5], [str(python), "-m", "pip", "install", "--pre"])
                self.assertIn(str(wheel), install)

    def test_missing_weights_download_via_nonroot_container_then_verify(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(runtime, "verify_weights", side_effect=[RuntimeError("missing"), None]) as verify, \
             patch.object(runtime, "ensure_image") as image, patch.object(runtime, "run_engine") as run:
            runtime.ensure_model("kiri", Path(directory))
            image.assert_called_once()
            args = run.call_args.args[1]
            self.assertIn(f"{os.getuid()}:{os.getgid()}", args)
            self.assertEqual(args[-2:], ["python", "scripts/download_model.py"])
            self.assertEqual(verify.call_count, 2)

    def test_declined_system_authentication_falls_back_without_password_capture(self):
        with patch.object(runtime.shutil, "which", side_effect=lambda name: "/bin/" + name), \
             patch.object(runtime, "engine_command", side_effect=lambda name, args: [name, *args]), \
             patch.object(runtime.sys, "platform", "linux"), patch.object(runtime.subprocess, "run") as run:
            run.side_effect = [Mock(returncode=1), Mock(returncode=3), Mock(returncode=126), Mock(returncode=1)]
            self.assertIsNone(runtime.engine())
            self.assertEqual(run.call_args_list[2].args[0], ["pkexec", "systemctl", "start", "kiri.service"])

    def test_gpu_rejection_uses_native_runtime_without_building_cuda(self):
        with patch.object(runtime, "engine", return_value="kiri"), \
             patch.object(runtime, "ensure_model"), patch.object(runtime, "ensure_image") as image, \
             patch.object(runtime, "engine_command", side_effect=lambda name, args: [name, *args]), \
             patch.object(runtime.sys, "platform", "linux"), patch.object(runtime.sys, "argv", ["runtime.py"]), \
             patch.object(runtime.subprocess, "run", return_value=Mock(returncode=1, stderr="GPU unsupported")), \
             patch.object(runtime, "native_python", return_value=Path("/private/python")), \
             patch.dict(os.environ, {}, clear=False), patch.object(runtime.os, "execvp", side_effect=RuntimeError("exec")) as execute:
            with self.assertRaisesRegex(RuntimeError, "exec"):
                runtime.main()
            image.assert_called_once_with("kiri", "Dockerfile.mac", "thunder-ocr-tools:mac")
            self.assertEqual(os.environ["UOCR_SERVER_PYTHON"], "/private/python")
            self.assertEqual(execute.call_args.args[0], "bash")

    def test_gpu_container_exposes_only_loopback_and_readonly_weights(self):
        with patch.object(runtime, "engine", return_value="docker"), \
             patch.object(runtime, "ensure_model"), patch.object(runtime, "ensure_image"), \
             patch.object(runtime, "engine_command", side_effect=lambda name, args: [name, *args]), \
             patch.object(runtime.sys, "platform", "linux"), patch.object(runtime.sys, "argv", ["runtime.py"]), \
             patch.object(runtime.subprocess, "run", return_value=Mock(returncode=0)), \
             patch.object(runtime.os, "execvp", side_effect=RuntimeError("exec")) as execute:
            with self.assertRaisesRegex(RuntimeError, "exec"):
                runtime.main()
            args = execute.call_args.args[1]
            self.assertIn("127.0.0.1:10000:10000", args)
            self.assertTrue(args[args.index("--mount") + 1].endswith("dst=/models,readonly"))
            self.assertNotIn("--privileged", args)


if __name__ == "__main__":
    unittest.main()
