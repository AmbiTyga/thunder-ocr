#!/usr/bin/env python3
"""Install and start the per-user service. Does not start OCR until a job is submitted."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def quote(value):
    return '"' + str(value).replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'


def unit_text(root):
    working_directory = str(root).replace('%', '%%')
    return f'''[Unit]
Description=Thunder OCR background jobs and autosave

[Service]
Type=exec
WorkingDirectory={working_directory}
ExecStart={quote(root / '.venv/bin/python')} {quote(root / 'app/daemon.py')}
UMask=0077
Restart=on-failure
RestartSec=2
TimeoutStopSec=15
KillMode=control-group

[Install]
WantedBy=default.target
'''


def main():
    if sys.platform != "linux":
        raise SystemExit("This installer configures Linux systemd. Use the manual macOS daemon commands in MACOS.md.")
    directory = Path(os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')) / 'systemd/user'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'thunder-ocr.service'
    path.write_text(unit_text(ROOT))
    applications = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'applications'
    applications.mkdir(parents=True, exist_ok=True)
    (applications / 'thunder-ocr.desktop').write_text(f'''[Desktop Entry]
Type=Application
Name=Thunder OCR
Comment=PDF extraction with autosave and history
Exec={quote(ROOT / 'target/debug/thunder-ocr')}
Path={ROOT}
Icon={ROOT / 'app/assets/pixel-pikachu.jpg'}
Terminal=false
Categories=Office;
StartupWMClass=thunder-ocr
''')
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', '--now', 'thunder-ocr.service'], check=True)
    print(f'Background service installed: {path}')


if __name__ == '__main__':
    main()
