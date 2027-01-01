import http.client
import io
import json
import sys
import threading
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "recorder"), str(ROOT / "tools/score")]
import server as R  # noqa: E402


def wav(seconds=1.0, rate=16000):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes(b"\1\0" * int(seconds * rate))
    return f.getvalue()


@pytest.fixture
def site(tmp_path):
    (tmp_path / "script-t.txt").write_text("# nota\nTome 5 mg.\n\nNão tome isto.\n", encoding="utf-8")
    s = R.make_server(R.Store(tmp_path / "script-t.txt", tmp_path / "out"), 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=5)
        c.request(method, path, body, {"Content-Type": "audio/wav", **{k.replace("_", "-"): v for k, v in headers.items()}})
        r = c.getresponse()
        return r.status, r.read()
    yield call, tmp_path
    s.shutdown()
    s.server_close()


def test_save_again_and_resume(site):
    call, tmp = site
    assert call("POST", "/api/clip/A01/2", wav(1))[0] == 200
    assert call("POST", "/api/clip/A01/1", wav(1))[0] == 200
    assert json.loads(call("POST", "/api/clip/A01/2", wav(2))[1]) == {"done": [1, 2]}
    rows = [json.loads(x) for x in (tmp / "out/t/A01/ref.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["text"], r["seconds"]) for r in rows] == [("t-A01-001", "Tome 5 mg.", 1.0), ("t-A01-002", "Não tome isto.", 2.0)]
    assert sorted(p.name for p in (tmp / "out/t/A01").iterdir()) == ["001.wav", "002.wav", "ref.jsonl"]
    assert json.loads(call("GET", "/api/state?speaker=A01")[1])["done"] == [1, 2]
    assert json.loads(call("GET", "/api/state?speaker=B01")[1])["done"] == []


def test_changed_sentence_must_be_recorded_again(site):
    call, tmp = site
    call("POST", "/api/clip/A01/1", wav())
    (tmp / "script-t.txt").write_text("Tome 10 mg.\nNão tome isto.\n", encoding="utf-8")
    assert R.Store(tmp / "script-t.txt", tmp / "out").done("A01") == []


def test_refusals(site):
    call, tmp = site
    assert call("POST", "/api/clip/A01/1", wav(), Origin="https://example.com")[0] == 403
    assert call("POST", "/api/clip/A01/1", wav(), Host="example.com")[0] == 403
    assert call("GET", "/api/state", Host="example.com")[0] == 403
    assert call("POST", "/api/clip/A01/1", wav(), Content_Type="text/plain")[0] == 403
    for path in ("/api/clip/../1", "/api/clip/Ana/1", "/api/clip/A01/x"):
        assert call("POST", path, wav())[0] == 403
    for path, body in (("/api/clip/A01/3", wav()), ("/api/clip/A01/0", wav()), ("/api/clip/A01/1", b"x"), ("/api/clip/A01/1", wav(rate=8000)),
                       ("/api/clip/A01/1", wav(0.1))):
        assert call("POST", path, body)[0] == 400
    assert call("GET", "/server.py")[0] == 404 and call("GET", "/../README.md")[0] == 404
    assert not (tmp / "out").exists()


def test_script_covers_the_important_drugs():
    import csv

    from ptnorm import ambiguous_numbers, normalise
    from score import Lexicon
    lexicon, lines = Lexicon(ROOT / "drug-names/lexicon.csv"), R.read_script(ROOT / "recorder/script-dev-1.txt")
    found = {lexicon.entries[k]["name"] for s in lines for *_, k in lexicon.find(normalise(s))}
    want = {r["name"] for r in csv.DictReader(open(ROOT / "drug-names/lexicon.csv", encoding="utf-8")) if r["priority"] == "Alta"}
    assert not want - found
    assert not any(ambiguous_numbers(s) for s in lines) and len(set(lines)) == len(lines)


def test_two_microphones(site):
    call, tmp = site
    assert call("POST", "/api/clip/A01/1", wav())[0] == 200
    assert json.loads(call("GET", "/api/state?speaker=A01&mics=2")[1])["done"] == []  # the second one is still missing
    assert call("POST", "/api/clip/A01/1/mic2", wav(1.2))[0] == 200
    assert json.loads(call("GET", "/api/state?speaker=A01&mics=2")[1])["done"] == [1]
    assert json.loads(call("GET", "/api/state?speaker=A01")[1])["done"] == [1]
    row = json.loads((tmp / "out/t/A01/mic2/ref.jsonl").read_text(encoding="utf-8"))
    assert row["id"] == "t-A01-001-mic2" and row["text"] == "Tome 5 mg." and (tmp / "out/t/A01/mic2/001.wav").exists()
    assert call("POST", "/api/clip/A01/1/mic3", wav())[0] == 403
