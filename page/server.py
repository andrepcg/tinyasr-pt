"""Serves the dictation page on this computer only. Standard library only; writes nothing and keeps no log.

    python page/server.py [--port 8790] [--no-browser]

Only the files listed in FILES and the models in models/*.tzf.gz can be read, whatever address is asked for.
"""
import argparse
import re
import shutil
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SAFE = ROOT / "runtime/safe"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".wasm": "application/wasm",
         ".gz": "application/octet-stream"}
FILES = {"/": HERE / "index.html"}
FILES |= {f"/{n}": HERE / n for n in ("style.css", "app.mjs", "worker.mjs", "mic.mjs", "preview.mjs")}
FILES |= {f"/runtime/safe/{n}": SAFE / n for n in ("engine.mjs", "safe.mjs", "names.json.gz", "silero_vad.onnx.gz", "tinyasr.wasm", "tinyasr-relaxed.wasm")}
MODEL = re.compile(r"/models/([A-Za-z0-9][A-Za-z0-9._-]*)\.tzf\.gz")  # one name, no folders
HEADERS = {
    # the browser itself refuses any request to another address
    "Content-Security-Policy": "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; style-src 'self'; "
                               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


def find(path, models=ROOT / "models"):
    """The file for an address, or None."""
    m = MODEL.fullmatch(path)
    file = models / f"{m[1]}.tzf.gz" if m else FILES.get(path)
    return file if file and file.is_file() else None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def do_GET(self, body=True):
        # a page on the internet that points its own name at this computer is turned away
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.answer(403)
        path = urlsplit(self.path).path
        if path == "/favicon.ico":
            return self.answer(204)
        file = find(path)
        if not file:
            return self.answer(404)
        with file.open("rb") as f:
            self.answer(200, TYPES[file.suffix], file.stat().st_size)
            if body:
                shutil.copyfileobj(f, self.wfile, 1 << 20)

    def do_HEAD(self):
        self.do_GET(body=False)

    def answer(self, status, kind=None, size=0):
        self.send_response(status)
        if kind:
            self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()

    def log_message(self, *_):
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), ConnectionError | TimeoutError):  # a closed tab is no fault
            super().handle_error(request, client_address)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8790)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = Server(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Open {url} (Ctrl+C stops it)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
