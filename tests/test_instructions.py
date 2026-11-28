"""Exercise the command-based setup procedure without installing host packages."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SetupInstructionsTests(unittest.TestCase):
    def test_all_bash_blocks_parse(self):
        for name in ("AGENTS.md", "AGENT.md", "README.md", "MACOS.md"):
            blocks = re.findall(r"^```bash\n(.*?)^```", (ROOT / name).read_text(), re.M | re.S)
            for i, code in enumerate(blocks):
                with self.subTest(file=name, block=i):
                    subprocess.run(["bash", "-n"], input=code, text=True, check=True)

    def test_engine_selection_prefers_kiri_and_falls_back_to_docker(self):
        code = re.findall(r"^```bash\n(.*?)^```", (ROOT / "AGENTS.md").read_text(), re.M | re.S)[0]
        bash = shutil.which("bash")
        cases = ((True, True, False, "kiri"), (False, True, False, "docker"),
                 (False, True, True, "kiri"), (False, False, False, None))
        for kiri, docker, home_kiri, expected in cases:
            with self.subTest(kiri=kiri, docker=docker, home_kiri=home_kiri), tempfile.TemporaryDirectory() as folder:
                home = Path(folder)
                bin_dir = home / "bin"
                bin_dir.mkdir()
                for name, present in (("kiri", kiri), ("docker", docker)):
                    if present:
                        executable = bin_dir / name
                        executable.write_text(f'#!/bin/sh\nprintf "{name}:%s\\n" "$*"\n')
                        executable.chmod(0o755)
                if home_kiri:
                    executable = home / ".kiri/bin/kiri"
                    executable.parent.mkdir(parents=True)
                    executable.write_text('#!/bin/sh\nprintf "kiri:%s\\n" "$*"\n')
                    executable.chmod(0o755)
                result = subprocess.run([bash, "-c", code], env={**os.environ, "HOME": str(home), "PATH": str(bin_dir)},
                    text=True, capture_output=True)
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("Install and start Kiri or Docker", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected + ":info")


if __name__ == "__main__":
    unittest.main()
