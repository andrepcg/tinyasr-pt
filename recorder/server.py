"""Local recording page: shows one sentence at a time and saves each clip on this computer. Nothing leaves the machine.

    python recorder/server.py [--script recorder/script-dev-1.txt] [--out recordings] [--port 8770] [--no-browser]

Clips go to OUT/<script>/<speaker>/NNN.wav (16 kHz mono 16-bit) with a ref.jsonl that transcribe.mjs and score.py read.
A second microphone, recorded at the same moment, goes to OUT/<script>/<speaker>/mic2/ in the same form.
Standard library only.
"""
import argparse
import io
import json
import os
import re
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEAKER = re.compile(r"[A-Z][0-9]{2}")  # a code, never a name
MAX_BYTES = 44 + 60 * 16000 * 2  # one minute
LOCK = threading.Lock()


def read_script(path):
    return [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")]


def replace(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def check_wav(data):
    """Seconds of audio, or ValueError."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                raise ValueError("need 16 kHz mono 16-bit")
            seconds = len(w.readframes(w.getnframes())) / 32000
    except (wave.Error, EOFError) as e:
        raise ValueError(f"not a WAV file: {e}") from None
    if seconds < 0.3:
        raise ValueError("too short")
    return seconds


class Store:
    def __init__(self, script, out):
        self.name = re.sub(r"[^\w-]", "_", Path(script).stem.removeprefix("script-"))
        self.sentences, self.root = read_script(script), Path(out) / self.name

    def folder(self, speaker, mic):
        return self.root / speaker / "mic2" if mic == 2 else self.root / speaker

    def rows(self, speaker, mic=1):
        path = self.folder(speaker, mic) / "ref.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        return {r["n"]: r for r in map(json.loads, lines)}

    def done(self, speaker, mics=1):
        """Sentences already recorded with every microphone in use, leaving out any whose text has changed since."""
        good = [{n for n, r in self.rows(speaker, m).items() if n <= len(self.sentences) and r["text"] == self.sentences[n - 1]} for m in range(1, mics + 1)]
        return sorted(set.intersection(*good))

    def save(self, speaker, n, data, mic=1):
        if not SPEAKER.fullmatch(speaker) or not 1 <= n <= len(self.sentences):
            raise ValueError("unknown speaker code or sentence")
        seconds = check_wav(data)
        with LOCK:
            folder = self.folder(speaker, mic)
            folder.mkdir(parents=True, exist_ok=True)
            replace(folder / f"{n:03}.wav", data)
            rows = self.rows(speaker, mic)
            rows[n] = {"id": f"{self.name}-{speaker}-{n:03}" + ("-mic2" if mic == 2 else ""), "n": n, "audio": f"{n:03}.wav", "text": self.sentences[n - 1],
                       "speaker": speaker, "seconds": round(seconds, 2)}
            replace(folder / "ref.jsonl", "".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)).encode())


def make_server(store, port):
    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            for k, v in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"),
                         ("Content-Security-Policy", "default-src 'self' 'unsafe-inline' blob:; connect-src 'self'; frame-ancestors 'none'")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            """Only this page may talk to the server: other sites open in the browser must not read or write recordings."""
            host = self.headers.get("Host", "")
            good = host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
            return good and self.headers.get("Origin", f"http://{host}") == f"http://{host}"

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if not self.local():
                return self.send(403, {"error": "forbidden"})
            if path == "/":
                return self.send(200, (HERE / "index.html").read_bytes(), "text/html")
            if path == "/api/state":
                q = re.fullmatch(r"speaker=([A-Z][0-9]{2})(?:&mics=([12]))?", query)
                return self.send(200, {"sentences": store.sentences, "done": store.done(q[1], int(q[2] or 1)) if q else []})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            m = re.fullmatch(r"/api/clip/([A-Z][0-9]{2})/([0-9]{1,4})(/mic2)?", self.path)
            length = self.headers.get("Content-Length", "")
            size = int(length) if re.fullmatch(r"[0-9]{1,9}", length) else -1
            if not self.local() or self.headers.get("Content-Type") != "audio/wav" or not m or not 0 < size <= MAX_BYTES:
                self.close_connection = True
                return self.send(403, {"error": "refused"})
            try:
                store.save(m[1], int(m[2]), self.rfile.read(size), 2 if m[3] else 1)
            except ValueError as e:
                return self.send(400, {"error": str(e)})
            self.send(200, {"done": store.done(m[1])})  # with two microphones the page asks /api/state

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--script", type=Path, default=HERE / "script-dev-1.txt")
    p.add_argument("--out", type=Path, default=HERE.parent / "recordings")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = make_server(Store(a.script, a.out), a.port)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Recording page: {url}\nClips are saved in {a.out.resolve()}\nPress Ctrl+C here to stop.", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
