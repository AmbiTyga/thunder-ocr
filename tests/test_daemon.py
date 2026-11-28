import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import fitz
from app import daemon
from scripts import install_service
from scripts.install_service import unit_text


class DaemonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf = self.root / "notes.pdf"
        with fitz.open() as doc:
            doc.new_page()
            doc.save(self.pdf)
        self.worker = self.root / "worker.py"
        self.worker.write_text('''import json, time
print(json.dumps({"kind":"progress", "message":"Extracting", "completed":0, "total":1}), flush=True)
print(json.dumps({"kind":"output", "text":"<PAGE>Useful text"}), flush=True)
time.sleep(0.1)
print(json.dumps({"kind":"result", "markdown":"Useful text", "raw":"<PAGE>Useful text"}), flush=True)
''')
        self.jobs = daemon.Jobs(self.root / "data")
        self.addCleanup(self.jobs.close)
        self.addCleanup(patch.stopall)
        patch.object(daemon, "BACKEND", self.worker).start()
        patch.object(self.jobs, "_ensure_server", lambda job: None).start()
        patch("requests.Session").start()

    def wait(self):
        with self.jobs.changed:
            self.assertTrue(self.jobs.changed.wait_for(lambda: self.jobs.active is None, timeout=5))

    def test_autosaves_source_events_and_result_and_reopens_after_restart(self):
        job = self.jobs.submit(str(self.pdf), "http://127.0.0.1:10000")
        self.wait()
        self.pdf.unlink()
        snapshot = self.jobs.dispatch({"operation":"events", "id":job["id"]})
        self.assertEqual(snapshot["job"]["state"], "completed")
        self.assertTrue(Path(job["pdf"]).is_file())
        self.assertEqual((self.jobs.folder / job["id"] / "result.md").read_text(), "Useful text")
        self.assertEqual((self.jobs.folder / job["id"] / "raw.txt").read_text(), "<PAGE>Useful text")
        self.assertEqual((self.jobs.folder / job["id"]).stat().st_mode & 0o777, 0o700)
        self.assertEqual(Path(job["pdf"]).stat().st_mode & 0o777, 0o600)
        with daemon.sqlite3.connect(self.jobs.folder / "history.sqlite3") as db:
            self.assertEqual(db.execute("SELECT state FROM jobs").fetchone()[0], "completed")
            events = [json.loads(row[0]) for row in db.execute("SELECT event FROM events ORDER BY seq")]
            self.assertEqual(next(e["text"] for e in events if e["kind"] == "output"), "<PAGE>Useful text")
            self.assertEqual(events[-1]["kind"], "result")
        # A second service instance reads the existing history; it never reruns completed jobs.
        reopened = daemon.Jobs(self.jobs.folder)
        try:
            self.assertEqual(reopened.dispatch({"operation":"list"})["jobs"][0]["id"], job["id"])
            self.assertIsNone(reopened.active)
        finally:
            reopened.close()

    def test_cancel_saves_partial_output_and_rejects_concurrent_extractions(self):
        self.worker.write_text(self.worker.read_text().replace("time.sleep(0.1)", "time.sleep(20)"))
        job = self.jobs.submit(str(self.pdf), "http://127.0.0.1:10000")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            data = self.jobs.dispatch({"operation":"events", "id":job["id"]})
            if any(e["kind"] == "output" for e in data["events"]):
                break
        else:
            self.fail("No output from worker")
        with self.assertRaisesRegex(ValueError, "already running"):
            self.jobs.submit(str(self.pdf), "http://127.0.0.1:10000")
        self.jobs.cancel(job["id"])
        self.wait()
        data = self.jobs.dispatch({"operation":"events", "id":job["id"]})
        self.assertEqual(data["job"]["state"], "stopped")
        partial = next(event for event in data["events"] if event["kind"] == "result")
        self.assertIn("Useful text", partial["markdown"])
        self.assertEqual(partial["raw"], "<PAGE>Useful text")

    def test_client_disconnect_does_not_cancel_job(self):
        path = self.root / "daemon.sock"
        server = daemon.Server(path, self.jobs)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with socket.socket(socket.AF_UNIX) as client:
                client.connect(str(path))
                client.sendall((json.dumps({"operation":"submit", "pdf":str(self.pdf), "url":"http://127.0.0.1:10000"}) + "\n").encode())
                # Disconnect after registration: only the daemon owns the running job.
                client.shutdown(socket.SHUT_WR)
                client.recv(65536)
            self.wait()
            self.assertEqual(self.jobs.dispatch({"operation":"list"})["jobs"][0]["state"], "completed")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_service_restart_marks_interrupted_job_failed_and_keeps_output(self):
        job = self.jobs.submit(str(self.pdf), "http://127.0.0.1:10000")
        self.wait()
        self.jobs.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job["id"],))
        self.jobs.db.commit()
        recovered = daemon.Jobs(self.jobs.folder)
        try:
            data = recovered.dispatch({"operation":"events", "id":job["id"]})
            self.assertEqual(data["job"]["state"], "failed")
            self.assertIn("interrupted", data["job"]["error"])
            self.assertTrue(any(event["kind"] == "result" for event in data["events"]))
        finally:
            recovered.close()

    def test_restart_recovers_streamed_output_without_a_final_result(self):
        job = self.jobs.submit(str(self.pdf), "http://127.0.0.1:10000")
        self.wait()
        self.jobs.db.execute("DELETE FROM events WHERE job=? AND event LIKE ?", (job["id"], '%"kind": "result"%'))
        self.jobs.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job["id"],))
        self.jobs.db.commit()
        recovered = daemon.Jobs(self.jobs.folder)
        try:
            data = recovered.dispatch({"operation":"events", "id":job["id"]})
            result = next(e for e in data["events"] if e["kind"] == "result")
            self.assertEqual(result["raw"], "<PAGE>Useful text")
            self.assertIn("Useful text", result["markdown"])
            self.assertEqual(data["job"]["state"], "failed")
        finally:
            recovered.close()

    def test_invalid_input_is_rejected_before_creating_a_job(self):
        invalid = self.root / "invalid.pdf"
        invalid.write_text("not a PDF")
        with self.assertRaises(Exception):
            self.jobs.submit(str(invalid), "http://127.0.0.1:10000")
        with self.assertRaisesRegex(ValueError, "HTTP"):
            self.jobs.submit(str(self.pdf), "file:///tmp/test")
        self.assertEqual(self.jobs.dispatch({"operation":"list"})["jobs"], [])
        with self.assertRaisesRegex(ValueError, "not found"):
            self.jobs.dispatch({"operation":"events", "id":"../another-user"})

    @unittest.skipUnless(sys.platform == "linux", "Linux systemd installer")
    def test_installer_and_runtime_paths_use_thunder_identity(self):
        config = self.root / "config"
        data = self.root / "data-home"
        runtime = self.root / "runtime"
        with patch.dict(daemon.os.environ, {"XDG_CONFIG_HOME": str(config), "XDG_DATA_HOME": str(data), "XDG_RUNTIME_DIR": str(runtime)}):
            self.assertEqual(daemon.data_directory(), data / "thunder-ocr")
            self.assertEqual(daemon.socket_path(), runtime / "thunder-ocr/daemon.sock")
            with patch.object(install_service.subprocess, "run") as run:
                install_service.main()
            self.assertEqual(run.call_args.args[0], ["systemctl", "--user", "enable", "--now", "thunder-ocr.service"])
        unit = (config / "systemd/user/thunder-ocr.service").read_text()
        desktop = (data / "applications/thunder-ocr.desktop").read_text()
        self.assertIn("Description=Thunder OCR", unit)
        self.assertIn("Name=Thunder OCR", desktop)
        self.assertIn("target/debug/thunder-ocr", desktop)
        self.assertIn("StartupWMClass=thunder-ocr", desktop)
        self.assertNotIn("unlimited-ocr.service", unit + desktop)

    def test_server_startup_selects_the_platform_launcher(self):
        import requests
        for system, script in (("darwin", "serve_mac.sh"), ("linux", "serve.sh")):
            with self.subTest(system=system):
                self.jobs.model = None
                with patch.object(sys, "platform", system), patch.object(daemon.socket, "socket") as probe, \
                        patch.object(daemon.subprocess, "Popen") as launch, patch.object(self.jobs.cancelled, "wait"):
                    client = requests.Session.return_value.__enter__.return_value
                    client.get.side_effect = [requests.ConnectionError(), type("Ready", (), {"status_code": 200})()]
                    probe.return_value.__enter__.return_value.connect_ex.return_value = 111
                    launch.return_value.poll.return_value = None
                    daemon.Jobs._ensure_server(self.jobs, {"url": "http://127.0.0.1:10000"})
                    self.assertEqual(launch.call_args.args[0], [sys.executable, str(daemon.ROOT / "app/runtime.py")])
        self.jobs.model = None

    def test_user_service_has_private_storage_and_runs_the_repo_venv(self):
        unit = unit_text(Path('/tmp/OCR project%'))
        self.assertIn('UMask=0077', unit)
        self.assertIn('"/tmp/OCR project%%/.venv/bin/python"', unit)
        self.assertIn('KillMode=control-group', unit)
        self.assertNotIn('sudo', unit)


if __name__ == "__main__":
    unittest.main()
