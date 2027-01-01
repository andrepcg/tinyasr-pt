"""A third transcript of public passages the first two models disagree on: Cohere Transcribe 2, open weights (Apache-2.0), run on our own Modal account.

    modal run cloud/third.py --tar data/videos-2-work/third-raw.tar --out data/videos-2-work/cohere.jsonl

The tar holds clips/ID.flac. Only public audio or invented sentences. Nothing is stored: the clips go in with the call and the text comes back.
"""
import json
from pathlib import Path

import modal

MODEL, REV = "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"
app = modal.App("tinyasr-third")


def fetch():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REV, allow_patterns=["*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*"], local_dir="/model")


image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers[audio]>=5.27.0", "accelerate", "soundfile", "huggingface_hub").run_function(fetch))


@app.function(gpu="A10", cpu=4, memory=16384, timeout=20 * 60, max_containers=2, image=image, retries=0)
def hear(clips):
    """[(id, flac bytes)] -> [{"id", "text"}]"""
    import io
    import time

    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    t0 = time.time()
    proc = AutoProcessor.from_pretrained("/model")
    model = AutoModelForSpeechSeq2Seq.from_pretrained("/model", dtype=torch.bfloat16).to("cuda").eval()
    sound = sorted(((i, sf.read(io.BytesIO(b), dtype="float32")[0]) for i, b in clips), key=lambda x: len(x[1]))
    out, t1 = [], time.time()
    for k in range(0, len(sound), 32):
        part = sound[k:k + 32]
        inputs = proc.apply_transcription_request([x for _, x in part], language="pt", transcript_mode="clean").to("cuda", dtype=model.dtype)
        with torch.inference_mode():
            got = model.generate(**inputs, max_new_tokens=400)
        out += [{"id": i, "text": t.strip()} for (i, _), t in zip(part, proc.decode(got, skip_special_tokens=True), strict=True)]
    print(f"{len(out)} clips, load {t1 - t0:.0f} s, hear {time.time() - t1:.0f} s, {sum(len(x) for _, x in sound) / 16000 / 3600:.2f} h", flush=True)
    return out


@app.function(gpu="A10", cpu=4, memory=16384, timeout=40 * 60, max_containers=3, image=image, retries=1, volumes={"/data": modal.Volume.from_name("tinyasr-smoke")})
def hear_stored(tar):
    """One tar that is already on the volume: for sets too large to send with the call."""
    import tarfile
    with tarfile.open(f"/data/{tar}") as t:
        return tar, hear.local([(Path(m.name).stem, t.extractfile(m).read()) for m in t if m.name.endswith(".flac")])


@app.local_entrypoint()
def main(out: str, tar: str = "", limit: int = 0, stored: str = "", n: int = 12):
    if stored:  # NAME on the volume, in n pieces run2/NAME-all-K.tar
        done = {json.loads(x)["id"] for x in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
        with open(out, "a", encoding="utf-8") as f:
            for piece, got in hear_stored.map([f"run2/{stored}-all-{k}.tar" for k in range(n)], order_outputs=False):
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got if r["id"] not in done)
                f.flush()
                print("saved", piece, len(got), flush=True)
        print("done")
        return
    import tarfile
    import threading
    from concurrent.futures import ThreadPoolExecutor
    done = {json.loads(s)["id"] for s in Path(out).read_text(encoding="utf-8").splitlines()} if Path(out).exists() else set()
    with tarfile.open(tar) as t:
        clips = [(Path(m.name).stem, t.extractfile(m).read()) for m in t if m.name.endswith(".flac") and Path(m.name).stem not in done]
    clips = clips[::max(1, len(clips) // limit)][:limit] if limit else clips
    n = max(1, len(clips) // 400)  # about 100 MB each: a large part breaks off on a home connection
    parts, lock = [clips[k::n] for k in range(n)], threading.Lock()

    def one(part):
        for left in (2, 1, 0):
            try:
                got = hear.remote(part)
                break
            except modal.exception.Error as e:
                print("retry" if left else "FAILED", type(e).__name__, str(e)[:80], flush=True)
                if not left:
                    return 0
        with lock, open(out, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
        print("saved", len(got), flush=True)
        return len(got)
    with ThreadPoolExecutor(3) as pool:  # three at a time: one uploads while another is heard
        print("done", sum(pool.map(one, parts)), "of", len(clips))
