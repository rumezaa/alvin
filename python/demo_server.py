"""Demo server: draw a digit in the browser, the Verilog chip answers.

Run from the repo root:
    source .venv/bin/activate
    python python/demo_server.py
then open http://localhost:8000

GET  /          -> demo/index.html
POST /predict   body: {"pixels": [64 ints, 0..16]}
                reply: {"scores": [...], "pred": int, "golden_pred": int,
                        "match": bool, "cycles": int, "seconds": float}
"""

import json
import os
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "demo" / "index.html"
TESTS = ROOT / "tests"
VENV_BIN = ROOT / ".venv" / "bin"
IMAGES = {".gif": "image/gif", ".png": "image/png", ".jpg": "image/jpeg",
          ".jpeg": "image/jpeg", ".webp": "image/webp", ".svg": "image/svg+xml"}
PORT = int(os.environ.get("PORT", 8000))

# one simulation at a time: they share the same build folder
sim_lock = threading.Lock()


def run_on_chip(pixels):
    with sim_lock, tempfile.TemporaryDirectory() as tmp:
        din, dout = Path(tmp) / "in.json", Path(tmp) / "out.json"
        din.write_text(json.dumps(pixels))
        env = {**os.environ, "DIGIT_IN": str(din), "DIGIT_OUT": str(dout)}
        # the simulation needs cocotb from .venv, even if the server was started without it
        env["PATH"] = f"{VENV_BIN}{os.pathsep}{env.get('PATH', '')}"
        env.pop("PYTHONHOME", None)
        start = time.time()
        proc = subprocess.run(
            ["make", "digit"], cwd=TESTS, env=env, capture_output=True, text=True
        )
        if not dout.exists():
            raise RuntimeError("simulation failed:\n" + proc.stdout[-2000:] + proc.stderr[-2000:])
        result = json.loads(dout.read_text())
        result["seconds"] = round(time.time() - start, 2)
        return result


def check_pixels(body):
    pixels = body.get("pixels")
    if not isinstance(pixels, list) or len(pixels) != 64:
        raise ValueError("pixels must be a list of 64 numbers")
    if not all(isinstance(p, int) and 0 <= p <= 16 for p in pixels):
        raise ValueError("every pixel must be a whole number from 0 to 16")
    return pixels


class Handler(BaseHTTPRequestHandler):
    def send(self, code, data, kind="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        # images sitting next to the page, e.g. /thinking.gif
        name = self.path.lstrip("/")
        file = PAGE.parent / name
        if "/" not in name and file.suffix.lower() in IMAGES and file.is_file():
            return self.send(200, file.read_bytes(), IMAGES[file.suffix.lower()])
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            pixels = check_pixels(json.loads(self.rfile.read(length)))
        except (ValueError, json.JSONDecodeError) as e:
            return self.send(400, {"error": str(e)})
        try:
            result = run_on_chip(pixels)
        except RuntimeError as e:
            return self.send(500, {"error": str(e)})
        print(f"chip says {result['pred']} in {result['seconds']} s")
        self.send(200, result)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"open http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
