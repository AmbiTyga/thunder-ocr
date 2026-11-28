"""Select container inference where supported, otherwise use a private native runtime."""
import grp
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_model import verify_weights


def engine_command(engine, args):
    command = [engine, *args]
    if Path(engine).name == "kiri" and sys.platform == "linux":
        try:
            group = grp.getgrnam("kiri")
            if group.gr_gid not in os.getgroups() and os.environ.get("USER") in group.gr_mem:
                return ["sg", "kiri", "-c", shlex.join(command)]
        except KeyError:
            pass
    return command


def engine():
    for name in ("kiri", "docker"):
        executable = shutil.which(name)
        if executable:
            try:
                result = subprocess.run(engine_command(executable, ["info"]),
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                if result.returncode == 0:
                    return executable
                if name == "kiri" and sys.platform == "linux" and shutil.which("pkexec"):
                    state = subprocess.run(["systemctl", "is-active", "kiri.service"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if state.returncode == 3:
                        # Authentication belongs to polkit; never collect a password in the app.
                        started = subprocess.run(["pkexec", "systemctl", "start", "kiri.service"])
                        if started.returncode == 0:
                            retry = subprocess.run(engine_command(executable, ["info"]),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
                            if retry.returncode == 0:
                                return executable
            except subprocess.TimeoutExpired:
                pass
    return None


def run_engine(executable, args, **kwargs):
    return subprocess.run(engine_command(executable, args), check=True, **kwargs)


def ensure_image(executable, dockerfile, tag):
    found = subprocess.run(engine_command(executable, ["image", "inspect", tag]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if found.returncode:
        options = []
        if Path(executable).name == "kiri" and sys.platform == "linux":
            builder = "thunder-ocr-host"
            present = subprocess.run(engine_command(executable, ["buildx", "inspect", builder]),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if present.returncode:
                run_engine(executable, ["buildx", "create", "--name", builder, "--driver", "docker-container",
                    "--driver-opt", "network=host", "--buildkitd-flags", "--allow-insecure-entitlement network.host"])
            options = ["--builder", builder, "--network", "host"]
        run_engine(executable, ["build", *options, "--load", "-f", dockerfile, "-t", tag, str(ROOT)])


def model_directory():
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "thunder-ocr"
    return Path(os.environ.get("UOCR_MODEL_DIR", base / "models/Unlimited-OCR-2")).expanduser().resolve()


def ensure_model(executable, folder, python=None):
    try:
        verify_weights(folder)
        return
    except (OSError, ValueError, RuntimeError, KeyError):
        pass
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    if executable:
        ensure_image(executable, "Dockerfile.mac", "thunder-ocr-tools:mac")
        network = ["--network", "host"] if sys.platform == "linux" and Path(executable).name == "kiri" else []
        run_engine(executable, ["run", "--rm", *network, "--user", f"{os.getuid()}:{os.getgid()}",
            "--env", "HF_HOME=/tmp/huggingface",
            "--mount", f"type=bind,src={folder},dst=/workspace/models/Unlimited-OCR-2",
            "thunder-ocr-tools:mac", "python", "scripts/download_model.py"])
    else:
        subprocess.run([str(python or sys.executable), str(ROOT / "scripts/download_model.py")],
            env={**os.environ, "UOCR_MODEL_DIR": str(folder)}, check=True)
    verify_weights(folder)


def native_python():
    existing = ROOT / (".venv-mac" if sys.platform == "darwin" else ".venv") / "bin/python"
    if existing.is_file():
        ready = subprocess.run([str(existing), "-c", "import sglang, fitz, huggingface_hub"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ready.returncode == 0:
            return existing
    if sys.platform == "darwin":
        raise RuntimeError("Install the native Metal runtime using AGENTS.md; Linux containers cannot provide MPS.")
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "thunder-ocr/runtime"
    python = base / "bin/python"
    if not python.exists():
        subprocess.run([sys.executable, "-m", "venv", str(base)], check=True)
    ready = subprocess.run([str(python), "-c", "import sglang, fitz, huggingface_hub"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if ready.returncode == 0:
        return python
    wheels = list((ROOT / "vendor/unlimited-ocr/wheel").glob("sglang-*.whl"))
    if len(wheels) != 1 or wheels[0].stat().st_size < 1000000:
        raise RuntimeError("Initialize the pinned Unlimited-OCR submodule and its LFS wheel as described in AGENTS.md.")
    subprocess.run([str(python), "-m", "pip", "install", "--pre", str(wheels[0]),
        "fastokens==0.3.2", "pymupdf==1.27.2.2", "torchvision==0.28.0", "huggingface_hub", "ninja"], check=True)
    return python


def main():
    if sys.platform == "linux" and Path("/run/kiri/docker.sock").exists():
        os.environ.setdefault("KIRI_SOCKET", "/run/kiri/docker.sock")
    executable = engine()
    folder = model_directory()
    python = native_python() if executable is None else None
    ensure_model(executable, folder, python)
    if "--prepare" in sys.argv:
        print(f"Model verified: {folder}", flush=True)
        return
    if executable and sys.platform == "linux":
        # Check actual GPU support before constructing the large inference image.
        ensure_image(executable, "Dockerfile.mac", "thunder-ocr-tools:mac")
        probe = subprocess.run(engine_command(executable, ["run", "--rm", "--gpus", "all",
            "thunder-ocr-tools:mac", "true"]), capture_output=True, text=True)
        if probe.returncode == 0:
            ensure_image(executable, "Dockerfile", "thunder-ocr-server:cuda")
            print(f"OCR runtime: {Path(executable).name} container", flush=True)
            command = engine_command(executable, ["run", "--rm", "--gpus", "all", "--shm-size", "2g",
                "-p", "127.0.0.1:10000:10000", "--mount", f"type=bind,src={folder},dst=/models,readonly",
                "thunder-ocr-server:cuda"])
            os.execvp(command[0], command)
        print("Container GPU unavailable; using user-local OCR. " + probe.stderr.strip(), flush=True)
    python = native_python()
    os.environ["UOCR_MODEL_DIR"] = str(folder)
    os.environ["UOCR_SERVER_PYTHON"] = str(python)
    print(f"OCR runtime: native {python}", flush=True)
    script = "serve_mac.sh" if sys.platform == "darwin" else "serve.sh"
    os.execvp("bash", ["bash", str(ROOT / "scripts" / script)])


if __name__ == "__main__":
    main()
