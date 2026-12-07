import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

BROWSERS = [os.environ.get("BROWSER"),
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "C:/Program Files/Google/Chrome/Application/chrome.exe",
            shutil.which("chromium"), shutil.which("google-chrome")]
NAMES = ["a.pdf", "b.pdf", "c.pdf"]

node = shutil.which("node")
browser = next((path for path in BROWSERS if path and Path(path).exists()), None)
if not node or not browser:
    print("SKIP: tarayıcı testi için Node 22+ ve Edge/Chrome gerekli")
    sys.exit(0)

import torch

from app import CSS, HEAD, build_ui

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    pdf_dir = Path(tmp) / "pdfs"
    pdf_dir.mkdir()
    for name in NAMES:
        (pdf_dir / name).write_bytes(b"x")
    chunks = [{"pdf": name, "first_page": 1, "last_page": 1, "text": name} for name in NAMES]
    ui = build_ui(None, torch.zeros(len(chunks), 4), chunks, pdf_dir=pdf_dir, index_path=Path(tmp) / "index.pt")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    ui.launch(server_port=port, css=CSS, head=HEAD, prevent_thread_lock=True, quiet=True)
    try:
        code = subprocess.run([node, str(Path(__file__).with_suffix(".mjs")), browser, f"http://127.0.0.1:{port}/",
                               str(pdf_dir), str(Path(tmp) / "profile")], timeout=180).returncode
    finally:
        ui.close()
sys.exit(code)
