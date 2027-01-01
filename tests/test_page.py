"""The dictation page (page/): what the local server hands out, the page's own parts, and one dictation in a real browser with a made-up microphone."""
import http.client
import importlib.util
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("page_server", ROOT / "page/server.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
BROWSERS = ["C:/Program Files/Google/Chrome/Application/chrome.exe", "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"]
CLIPS = sorted((ROOT / "data/synthetic-owner-2/clips").glob("*.flac"))[:1]  # a computer voice, no person
MODEL = re.search(r'const MODEL = "([^"]+)"', (ROOT / "page/app.mjs").read_text(encoding="utf-8"))[1]


@pytest.fixture
def port():
    server = P.Server(("127.0.0.1", 0), P.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def get(port, path, method="GET", **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers=headers)
    r = c.getresponse()
    return r.status, r.headers, r.read()


def test_only_the_files_of_the_page(port):
    for path in ("/doctor_messages.csv", "/openrouter.txt", "/recordings/dev-1/A01/ref.jsonl", "/README.md", "/page/server.py", "/server.py", "/models/", "/models",
                 "/runtime/safe/", "/runtime/safe/engine.patch", "/runtime/safe/transcribe.mjs", "/drug-names/held-back.txt", "/../openrouter.txt",
                 "/runtime/safe/../../openrouter.txt", "/%2e%2e/openrouter.txt", "/models/../openrouter.txt", "/models/..%2fopenrouter.txt", "/models/..tzf.gz",
                 "/models/voices/x.tzf.gz", "//openrouter.txt", "/C:/Windows/win.ini", "/models/no-such-model.tzf.gz"):
        status, _, body = get(port, path)
        assert (status, body) == (404, b""), path
    assert get(port, "/", "POST")[0] == 501


def test_types_and_headers(port):
    for path, kind in {"/": "text/html", "/style.css": "text/css", "/app.mjs": "text/javascript", "/mic.mjs": "text/javascript", "/runtime/safe/engine.mjs": "text/javascript",
                       "/runtime/safe/tinyasr.wasm": "application/wasm", "/runtime/safe/names.json.gz": "application/octet-stream", "/?model=x": "text/html"}.items():
        status, h, body = get(port, path)
        assert status == 200 and h["Content-Type"].startswith(kind) and int(h["Content-Length"]) == len(body) > 0 and h["Content-Encoding"] is None, path
        assert "default-src 'none'" in h["Content-Security-Policy"] and h["Cache-Control"] == "no-store" and h["X-Content-Type-Options"] == "nosniff"
        assert get(port, path, "HEAD")[2] == b""


def test_another_name_for_this_computer_is_turned_away(port):
    assert get(port, "/", Host=f"localhost:{port}")[0] == 200
    for host in ("evil.example", f"evil.example:{port}", "127.0.0.1", ""):
        assert get(port, "/", Host=host)[0] == 403


def test_nothing_from_outside_and_nothing_kept():
    for f in (ROOT / "page").glob("*.[hcm]*"):
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"https?://|localStorage|sessionStorage|indexedDB|document\.cookie|sendBeacon|XMLHttpRequest", text), f.name
    assert set(P.FILES) >= {f"/{n}" for n in re.findall(r'(?:src|href)="([^"]+)"', (ROOT / "page/index.html").read_text(encoding="utf-8"))}


@node
def test_held_back_names_and_resampler():
    r = subprocess.run(["node", "--test", str(ROOT / "tests/page.test.mjs")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout[-3000:]


@node
@pytest.mark.skipif(not any(Path(b).exists() for b in BROWSERS) or not CLIPS or not (ROOT / f"models/{MODEL}.tzf.gz").exists(), reason="needs Chrome or Edge, the model and a computer voice")
def test_a_dictation_in_a_real_browser(port, tmp_path):
    sf = pytest.importorskip("soundfile")
    x, rate = sf.read(CLIPS[0])
    sf.write(tmp_path / "mic.wav", x, rate, subtype="PCM_16")
    r = subprocess.run(["node", str(ROOT / "tests/page_check.mjs"), "--url", f"http://127.0.0.1:{port}/", "--wav", str(tmp_path / "mic.wav"), "--seconds", str(len(x) / rate + 1),
                        "--phone", "1"], capture_output=True, text=True, encoding="utf-8", timeout=170)
    d = json.loads(r.stdout or "{}")
    assert r.returncode == 0 and not d["errors"], (d, r.stderr[-1000:])
    assert d["live"] and d["live"] == d["whole"]
    assert d["outside"] == [] and d["saved"] == 0 and d["fits"]
