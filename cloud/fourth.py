"""A second opinion on public passages where Whisper and Cohere disagree: INESC-ID's Whisper EP-X (CC BY-NC), run on our own Modal account.

    modal run cloud/fourth.py --tar FILE.tar --out FILE.jsonl

It only says whether Cohere's text can be trusted. Its own text is never a training target, and what it lets through stays in a set of its own
("hardsaid"), so that a version without it can be made. The tar holds clips/ID.flac of public audio. Nothing is stored.
"""
import json
from pathlib import Path

import modal

REPO, REV = "inesc-id/WhisperLv3-EP-X", "aa29669e1a4d73ca12c78d23aa86e5c0979716a2"
app = modal.App("tinyasr-fourth")


def fetch():
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, local_dir="/model", ignore_patterns=["*.msgpack", "*.h5", "*.wav", "*.png", "*.py"])


image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("soundfile", "huggingface_hub", "faster-whisper==1.2.1")
         .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib"})
         .run_function(fetch, timeout=1800))


@app.function(gpu="A10", cpu=6, memory=16384, timeout=30 * 60, max_containers=3, image=image, retries=1)
def hear(clips):
    import io
    import time
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf
    from faster_whisper import WhisperModel
    model = WhisperModel("/model", device="cuda", compute_type="float16", num_workers=4)
    t = time.time()

    def one(c):
        x = sf.read(io.BytesIO(c[1]), dtype="float32")[0]
        return {"id": c[0], "text": " ".join(s.text.strip() for s in model.transcribe(x, language="pt", beam_size=5, condition_on_previous_text=False)[0])}
    with ThreadPoolExecutor(4) as pool:
        out = list(pool.map(one, clips))
    print(f"{len(out)} clips in {time.time() - t:.0f} s", flush=True)
    return out


@app.local_entrypoint()
def main(tar: str, out: str, limit: int = 0):
    import tarfile
    with tarfile.open(tar) as t:
        clips = [(Path(m.name).stem, t.extractfile(m).read()) for m in t if m.name.endswith(".flac")][:limit or None]
    parts, size = [[]], 0
    for c in clips:  # parts of at most 60 MB, so that each call is short and a lost one costs little
        if size + len(c[1]) > 60e6:
            parts.append([])
            size = 0
        parts[-1].append(c)
        size += len(c[1])
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for got in hear.map(parts, order_outputs=False):
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got))
            f.flush()
            n += len(got)
            print(n, "of", len(clips), flush=True)
