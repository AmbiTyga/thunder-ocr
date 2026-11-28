#!/usr/bin/env python3
"""Per-user OCR job service. The desktop can disconnect without cancelling jobs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.backend import endpoint, open_pdf

BACKEND = ROOT / "app/backend.py"
ACTIVE = ("starting", "running", "stopping")


def data_directory():
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "thunder-ocr"


def socket_path():
    base = Path(os.environ["XDG_RUNTIME_DIR"]) if os.environ.get("XDG_RUNTIME_DIR") else data_directory() / "runtime"
    return base / "thunder-ocr/daemon.sock"


class Jobs:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.folder.chmod(0o700)
        self.changed = threading.Condition(threading.RLock())
        self.db = sqlite3.connect(self.folder / "history.sqlite3", check_same_thread=False)
        (self.folder / "history.sqlite3").chmod(0o600)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, pdf TEXT NOT NULL, name TEXT NOT NULL,
                state TEXT NOT NULL, created_at REAL NOT NULL, message TEXT NOT NULL,
                done INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL, error TEXT,
                url TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL, event TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS events_job ON events(job, seq);
        """)
        self.process = None
        self.cancelled = threading.Event()
        self.thread = None
        self.model = None
        self.active = None
        for row in self.db.execute("SELECT id FROM jobs WHERE state IN ('starting','running','stopping')").fetchall():
            self._save_partial(row["id"])
            self._record(row["id"], {"kind": "error", "message": "Extraction interrupted when the service stopped. Start a new extraction to retry."})
            self.db.execute("UPDATE jobs SET state='failed' WHERE id=?", (row["id"],))
        self.db.commit()

    def _job(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise ValueError("Job not found.")
        return dict(row)

    def _record(self, job_id, event):
        if event["kind"] == "result":
            for name, content in (("result.md", event["markdown"]), ("raw.txt", event["raw"])):
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.folder / job_id, delete=False) as saved:
                        temporary = Path(saved.name)
                        saved.write(content)
                        saved.flush()
                        os.fsync(saved.fileno())
                    os.replace(temporary, self.folder / job_id / name)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        # Commit every event before publishing it to any UI, including partial results.
        self.db.execute("INSERT INTO events(job,event) VALUES (?,?)", (job_id, json.dumps(event, ensure_ascii=False)))
        if event["kind"] in ("status", "progress", "error"):
            self.db.execute("UPDATE jobs SET message=? WHERE id=?", (event["message"], job_id))
        if event["kind"] == "progress":
            self.db.execute("UPDATE jobs SET done=?, total=? WHERE id=?", (event["completed"], event["total"], job_id))
        if event["kind"] == "error":
            self.db.execute("UPDATE jobs SET error=? WHERE id=?", (event["message"], job_id))
        self.db.commit()

    def _save_partial(self, job_id):
        chunks = []
        for row in self.db.execute("SELECT event FROM events WHERE job=? ORDER BY seq", (job_id,)):
            event = json.loads(row[0])
            if event["kind"] == "result":
                return
            if event["kind"] == "output":
                chunks.append(event["text"])
        if chunks:
            from app.backend import display_markdown
            from utils.process_unlimitedOCR2 import convert
            partial = "".join(chunks)
            self._record(job_id, {"kind": "result", "raw": partial, "markdown": display_markdown(convert(partial))})

    def record(self, job_id, event):
        with self.changed:
            self._record(job_id, event)
            self.changed.notify_all()

    def submit(self, pdf, url):
        endpoint(url)
        source = Path(pdf).resolve(strict=True)
        with open_pdf(source) as document:
            pages = len(document)
        with self.changed:
            if self.active:
                raise ValueError("An extraction is already running. Open it from History or stop it first.")
            job_id = uuid.uuid4().hex
            folder = self.folder / job_id
            folder.mkdir(mode=0o700)
            saved = folder / source.name
            try:
                shutil.copyfile(source, saved)
                saved.chmod(0o600)
                with saved.open("rb") as handle:
                    os.fsync(handle.fileno())
                self.db.execute("INSERT INTO jobs(id,pdf,name,state,created_at,message,total,url) VALUES (?,?,?,?,?,?,?,?)",
                    (job_id, str(saved), source.name, "starting", time.time(), "Starting extraction…", pages, url))
                self.db.commit()
            except BaseException:
                shutil.rmtree(folder)
                raise
            self.active = job_id
            self.cancelled.clear()
            self.thread = threading.Thread(target=self._run, args=(job_id,), daemon=True)
            self.thread.start()
            return self._job(job_id)

    def _ensure_server(self, job):
        import requests
        parsed = urlsplit(job["url"])
        local = parsed.hostname in ("localhost", "127.0.0.1") and (parsed.port or 80) == 10000
        with requests.Session() as session:
            session.trust_env = False
            started = self.model is not None and self.model.poll() is None
            # First launch can include a multi-GB model download and runtime installation.
            for _ in range(3600):
                if self.cancelled.is_set():
                    return
                try:
                    response = session.get(job["url"].rstrip("/") + "/health", timeout=2)
                    if response.status_code == 200:
                        return
                except requests.ConnectionError:
                    if not local:
                        raise RuntimeError("The configured OCR server is unavailable.")
                    if not started:
                        # Reuse a listening/loading server; never start a second model over it.
                        with socket.socket() as probe:
                            listening = probe.connect_ex(("127.0.0.1", 10000)) == 0
                        if not listening:
                            log = open(self.folder / "server.log", "ab")
                            try:
                                self.model = subprocess.Popen([sys.executable, str(ROOT / "app/runtime.py")],
                                    cwd=ROOT, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
                            finally:
                                log.close()
                        started = True
                except requests.Timeout:
                    pass
                if self.model is not None and self.model.poll() is not None:
                    raise RuntimeError("The OCR server failed to start. See the service's server.log.")
                self.cancelled.wait(1)
        raise RuntimeError("The OCR server setup did not become ready within one hour. See server.log.")

    def _run(self, job_id):
        result_seen = False
        try:
            with self.changed:
                job = self._job(job_id)
            self.record(job_id, {"kind": "status", "message": "Waiting for the OCR model…"})
            self._ensure_server(job)
            with self.changed:
                if self.cancelled.is_set():
                    return
                cache = self.folder / job_id / "cache"
                env = dict(os.environ, UOCR_JOB_ID=job_id)
                errors = open(self.folder / job_id / "backend.log", "ab")
                try:
                    self.process = subprocess.Popen([sys.executable, str(BACKEND), "extract", job["pdf"],
                        "--url", job["url"], "--cache", str(cache)], cwd=ROOT, env=env,
                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors,
                        text=True, encoding="utf-8", start_new_session=True)
                finally:
                    errors.close()
                child = self.process
                self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
                self.db.commit()
                self.changed.notify_all()
            try:
                for line in child.stdout:
                    event = json.loads(line)
                    if event.get("kind") not in ("status", "progress", "output", "result", "error"):
                        raise ValueError("Unexpected response from the OCR worker.")
                    self.record(job_id, event)
                    result_seen |= event["kind"] == "result"
            finally:
                child.stdout.close()
                if child.poll() is None and self.cancelled.is_set():
                    child.terminate()
            status = child.wait()
            if not self.cancelled.is_set() and (status != 0 or not result_seen):
                with self.changed:
                    if not self._job(job_id)["error"]:
                        raise RuntimeError(f"OCR worker exited ({status}) without a complete result. See backend.log.")
        except Exception as error:
            if not self.cancelled.is_set():
                self.record(job_id, {"kind": "error", "message": str(error)})
        finally:
            with self.changed:
                child = self.process
                if child is not None and child.poll() is None:
                    child.kill()
                    child.wait()
                self.process = None
                job = self._job(job_id)
                if not result_seen:
                    self._save_partial(job_id)
                state = "stopped" if self.cancelled.is_set() else "failed" if job["error"] or not result_seen else "completed"
                message = "Stopped · autosaved output is available" if state == "stopped" else job["message"]
                self.db.execute("UPDATE jobs SET state=?,message=? WHERE id=?", (state, message, job_id))
                self.db.commit()
                self.active = None
                self.changed.notify_all()
            shutil.rmtree(self.folder / job_id / "cache", ignore_errors=True)

    def cancel(self, job_id):
        with self.changed:
            job = self._job(job_id)
            if job_id != self.active:
                return job
            self.cancelled.set()
            self.db.execute("UPDATE jobs SET state='stopping',message='Stopping extraction…' WHERE id=?", (job_id,))
            self.db.commit()
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self.changed.notify_all()
        # The named request only: unrelated requests on an external server are left alone.
        import requests
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.post(job["url"].rstrip("/") + "/abort_request", json={"rid": job_id}, timeout=3).raise_for_status()
        except requests.RequestException:
            pass  # Closing the worker's SSE connection also cancels its server request.
        with self.changed:
            return self._job(job_id)

    def dispatch(self, request):
        operation = request.get("operation")
        if operation == "submit":
            return {"job": self.submit(request["pdf"], request["url"])}
        if operation == "cancel":
            return {"job": self.cancel(request["id"])}
        with self.changed:
            if operation == "list":
                return {"jobs": [dict(row) for row in self.db.execute("SELECT * FROM jobs ORDER BY created_at DESC")]}
            if operation == "events":
                job_id = request["id"]
                cursor = max(0, int(request.get("after", 0)))
                job = self._job(job_id)
                if job["state"] in ACTIVE:
                    self.changed.wait_for(lambda: self._job(job_id)["state"] not in ACTIVE or
                        self.db.execute("SELECT 1 FROM events WHERE job=? AND seq>? LIMIT 1", (job_id, cursor)).fetchone(), timeout=1)
                rows = self.db.execute("SELECT seq,event FROM events WHERE job=? AND seq>? ORDER BY seq", (job_id, cursor)).fetchall()
                return {"job": self._job(job_id), "events": [json.loads(row["event"]) for row in rows],
                        "cursor": rows[-1]["seq"] if rows else cursor}
        raise ValueError("Unknown daemon operation.")

    def close(self):
        if self.active:
            self.cancel(self.active)
        if self.thread is not None:
            self.thread.join(timeout=8)
        if self.model is not None and self.model.poll() is None:
            self.model.terminate()
        with self.changed:
            if self.thread is None or not self.thread.is_alive():
                self.db.close()


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path, jobs):
        self.jobs = jobs
        super().__init__(str(path), Handler)
        os.chmod(path, 0o600)


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            line = self.rfile.readline(1024 * 1024 + 1)
            if len(line) > 1024 * 1024:
                raise ValueError("Request is too large.")
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Invalid daemon request.")
            response = self.server.jobs.dispatch(request)
        except Exception as error:
            response = {"error": str(error)}
        try:
            self.wfile.write((json.dumps(response, ensure_ascii=False) + "\n").encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # A desktop disconnect never owns the lifetime of an OCR job.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data_directory())
    parser.add_argument("--socket", type=Path, default=socket_path())
    args = parser.parse_args()
    os.umask(0o077)
    args.socket.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.socket.parent / "daemon.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.socket.unlink(missing_ok=True)
        jobs = Jobs(args.data)
        try:
            with Server(args.socket, jobs) as server:
                def stop(*_):
                    threading.Thread(target=server.shutdown, daemon=True).start()
                signal.signal(signal.SIGTERM, stop)
                signal.signal(signal.SIGINT, stop)
                server.serve_forever(poll_interval=0.2)
        finally:
            jobs.close()
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
