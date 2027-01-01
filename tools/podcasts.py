"""Turn podcast episodes into labelled passages: cut at pauses, transcribe with two open models, keep where they agree.

    podcasts.py cut        --work DIR          DIR/wav/*.wav (16 kHz mono) -> DIR/clips/*.flac and DIR/clips.jsonl
    podcasts.py transcribe --work DIR --model whisper|voxtral [--limit N] [--max-usd 1.5]
    podcasts.py agree      --work DIR [--max-diff 0.1]      DIR/exclude.json, {"p8": "reason"}, leaves episodes out

`cut` needs onnxruntime (.venv-voices). `transcribe` sends the clips to OpenRouter, with the key in openrouter.txt: only
public audio, never the doctors' messages or recordings, so it refuses any folder but data/podcasts*, data/videos* (public videos) and data/synthetic* (computer voices, invented sentences). It continues where it stopped.
"""
import argparse
import base64
import gzip
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATE, FRAME = 16000, 512
MODELS = {"whisper": "openai/whisper-large-v3", "voxtral": "mistralai/voxtral-small-24b-2507-stt"}


def speech(x):
    """Silero speech probability for every 32 ms."""
    import numpy as np
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    s = ort.InferenceSession(gzip.open(ROOT / "exp/browser/silero_vad.onnx.gz").read(), o)
    state, past, out = np.zeros((2, 1, 128), "float32"), np.zeros(64, "float32"), []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        p, state = s.run(None, {"input": np.concatenate([past, x[i:i + FRAME]])[None], "state": state, "sr": np.array(RATE, "int64")})
        past = x[i + FRAME - 64:i + FRAME]
        out.append(float(p[0, 0]))
    return np.array(out)


def spans(p, lo=6, hi=20):
    """Passages of lo to hi seconds, each cut at the quietest point available. Returns (first frame, end frame)."""
    import numpy as np
    per = RATE / FRAME
    quiet = np.convolve(p, np.ones(9) / 9, "same")
    out, i = [], 0
    while i < len(p):
        if p[i] < .5:
            i += 1
            continue
        a, b = i + int(lo * per), min(len(p), i + int(hi * per))
        end = a + int(np.argmin(quiet[a:b])) if a < b else len(p)
        talk = np.flatnonzero(p[i:end] >= .5)
        s, e = max(0, i - 5), min(end, i + talk[-1] + 6)
        if (e - s) / per >= 2 and len(talk) / (e - s) >= .5:
            out.append((s, e))
        i = max(end, i + 1)
    return out


def cut_one(job):
    import soundfile as sf
    wav, work = job
    x, r = sf.read(wav, dtype="float32")
    assert r == RATE and x.ndim == 1, wav
    rows = []
    for s, e in spans(speech(x)):
        i = f"{wav.stem}-{s * FRAME // RATE:05d}"
        sf.write(work / f"clips/{i}.flac", x[s * FRAME:e * FRAME], RATE, subtype="PCM_16")
        rows.append({"id": i, "episode": wav.stem, "start": round(s * FRAME / RATE, 2), "seconds": round((e - s) * FRAME / RATE, 2)})
    return rows


def cut(a):
    (a.work / "clips").mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        rows = [r for part in pool.map(cut_one, [(w, a.work) for w in sorted((a.work / "wav").glob("*.wav"))]) for r in part]
    assert len({r["id"] for r in rows}) == len(rows)
    (a.work / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} passages, {sum(r['seconds'] for r in rows) / 3600:.2f} h")


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def transcribe(a):
    big = Path("E:/tinyasr-pt")  # the second drive holds public videos and podcasts only
    if a.work.resolve().parent not in (ROOT / "data", big) or not a.work.name.startswith(("podcasts", "videos") if a.work.resolve().parent == big else ("podcasts", "synthetic", "videos")):
        raise SystemExit("Only data/podcasts*, data/videos* (public videos), data/synthetic*, E:/tinyasr-pt/videos* and E:/tinyasr-pt/podcasts* may be sent out.")
    key = (ROOT / "openrouter.txt").read_text(encoding="utf-8").strip()
    out = a.work / f"{a.model}.jsonl"
    done = {r["id"] for r in lines(out)}
    todo = [r for r in lines(a.work / "clips.jsonl") if r["id"] not in done]
    if a.ids:
        want = set(a.ids.read_text(encoding="utf-8").split())
        todo = [r for r in todo if r["id"] in want]
    todo = todo[::max(1, len(todo) // a.limit)][:a.limit] if a.limit else todo
    lock, spent, failed, t0 = threading.Lock(), [0.0], [], time.time()

    def one(r):
        if spent[0] > a.max_usd:
            return
        body = json.dumps({"model": MODELS[a.model], "language": "pt", "temperature": 0, "provider": {"only": ["deepinfra"], "data_collection": "deny"},
                           "input_audio": {"format": "flac", "data": base64.b64encode((a.work / f"clips/{r['id']}.flac").read_bytes()).decode()}}).encode()
        for wait in (2, 8, 0):
            req = urllib.request.Request("https://openrouter.ai/api/v1/audio/transcriptions", body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=40) as f:
                    d = json.load(f)
                break
            except urllib.error.HTTPError as e:
                why = f"{e.code} {e.read()[:200].decode(errors='replace')}".replace(key, "KEY")
                if e.code not in (408, 429) and e.code < 500:
                    wait = 0
            except (OSError, ValueError) as e:
                why = type(e).__name__
            if not wait:
                failed.append((r["id"], why))
                return
            time.sleep(wait)
        with lock, out.open("a", encoding="utf-8") as f:
            spent[0] += (d.get("usage") or {}).get("cost") or 0
            f.write(json.dumps({"id": r["id"], "text": d["text"].strip(), "cost": (d.get("usage") or {}).get("cost")}, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.threads) as pool:
        list(pool.map(one, todo))
    print(f"{a.model}: {len(todo)} asked, {len(failed)} failed {failed[:3]}, ${spent[0]:.4f}, {time.time() - t0:.0f} s")
    if spent[0] > a.max_usd:
        raise SystemExit("Stopped at the spending cap.")


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


BRAZIL = {"você", "vocês", "né", "tô", "cê", "pra", "pro", "ônibus", "celular", "legal", "cara", "equipe", "bebê"}


def brazilian(texts):
    """Brazilian forms per 100 words. "Você" and "pra" are also heard in Portugal, so only a high rate means anything."""
    import re
    words = [w for t in texts for w in re.findall(r"\w+", t.lower())]
    return 100 * sum(w in BRAZIL for w in words) / max(1, len(words))


def agree(a):
    """The two transcripts are compared as the scorer compares them: case, punctuation and number style do not count."""
    sys.path.insert(0, str(ROOT / "tools/score"))
    from ptnorm import normalise
    words = lambda t: w.split() if isinstance(w := normalise(t), str) else list(w)  # noqa: E731
    one, two = ({r["id"]: r["text"] for r in lines(a.work / f"{m}.jsonl")} for m in MODELS)
    rows, kept, total = [], 0, 0
    skip = json.loads((a.work / "exclude.json").read_text(encoding="utf-8")) if (a.work / "exclude.json").exists() else {}
    for c in lines(a.work / "clips.jsonl"):
        if c["id"] not in one or c["id"] not in two:
            continue
        x, y = words(one[c["id"]]), words(two[c["id"]])
        diff = distance(x, y) / max(len(x), len(y), 1)
        ok = diff <= a.max_diff and len(y) >= 3 and c["episode"] not in skip
        rows.append({**c, "text": two[c["id"]], "whisper": one[c["id"]], "diff": round(diff, 3), "keep": ok})
        kept, total = kept + ok * c["seconds"], total + c["seconds"]
    (a.work / "labels.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{sum(r['keep'] for r in rows)} of {len(rows)} passages kept, {kept / 3600:.2f} of {total / 3600:.2f} h")
    for e in sorted({r["episode"] for r in rows}):
        k = [r for r in rows if r["episode"] == e]
        print(f"  {e}: kept {sum(r['seconds'] for r in k if r['keep']) / 60:.0f} of {sum(r['seconds'] for r in k) / 60:.0f} min, median difference {sorted(r['diff'] for r in k)[len(k) // 2]:.0%}, "
              f"Brazilian forms {(b := brazilian(r['text'] for r in k)):.1f}%{'  <- LISTEN, may be Brazilian' if b > 1 else ''}{'  EXCLUDED: ' + skip[e] if e in skip else ''}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("cut", "transcribe", "agree"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", type=Path, help="only the clips listed in this file")
    p.add_argument("--max-usd", type=float, default=1.5)
    p.add_argument("--max-diff", type=float, default=.1)
    p.add_argument("--threads", type=int, default=16)
    a = p.parse_args()
    {"cut": cut, "transcribe": transcribe, "agree": agree}[a.step](a)
