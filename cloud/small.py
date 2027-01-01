"""Speech models of our own size on our test sets, for comparison only: nothing here is used for training.

    modal run cloud/small.py --test interviews|parliament|ten|talk [--models a,b] [--limit 20]

interviews (camoes_SI) may only run on the personal account. The models are fetched while the image is built; the tests run
with the network switched off, because Bem-te-vi and Vosk bring code of their own.
Each model runs as its authors recommend, and in full precision where no small version is published, which can only favour it.
Writes exp/others/MODEL/TEST.jsonl (id, text). Score with tools/score/others.py.
"""
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
BEM = "4548bbb5dd8e45b9067bbfc7af1106bdc386af53"
BEM_CODE = "8aa449b22c42330063ac88fa421a4b1246f6000a"
VOSK = "https://alphacephei.com/vosk/models/vosk-model-small-pt-0.3.zip"
HUB = {"moonshine-tiny-pt": "aomocelin/moonshine_tiny_pt_v08", "whisper-tiny-pt": "yuriyvnv/whisper-tiny-high-mixed-pt", "whisper-base-pt": "zuazo/whisper-base-pt"}
NAMES = ["bemtevi", "bemtevi-lm", "vosk-small-pt", *HUB]
app = modal.App("tinyasr-small")
volume = modal.Volume.from_name("tinyasr-smoke")


def fetch():
    import io
    import urllib.request
    import zipfile

    from huggingface_hub import snapshot_download
    snapshot_download("marcelolx/bemtevi", revision=BEM, local_dir="/models/bemtevi", allow_patterns=["v2/mckp75/*", "v2/lm/*", "v2/tokenizer/*"])
    for name, repo in HUB.items():
        snapshot_download(repo, local_dir=f"/models/{name}", allow_patterns=["*.json", "*.txt", "model.safetensors"], ignore_patterns=["*/*"])
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(VOSK, timeout=300).read())).extractall("/models/vosk")


image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "libgomp1")
         .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install("transformers>=5.27.0", "soundfile", "huggingface_hub", "vosk==0.3.45", f"git+https://github.com/marcelolx/bemtevi.git@{BEM_CODE}")
         .run_function(fetch, timeout=1800))


@app.function(cpu=8, memory=16384, timeout=100 * 60, max_containers=4, image=image, volumes={"/vol": volume.read_only()}, block_network=True)
def hear(name, clips, limit=0):
    import io
    import time

    import numpy as np
    import soundfile as sf
    if isinstance(clips, str):  # with the network off a container cannot fetch a large input, so big sets are read from the volume
        at = Path("/vol") / clips
        rows = [json.loads(s) for s in (at / "ref.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = rows[::max(1, len(rows) // limit)][:limit] if limit else rows
        clips = [(r["id"], (at / r["audio"]).read_bytes()) for r in rows]
    sound = [(i, *sf.read(io.BytesIO(b), dtype="float32")) for i, b in clips]
    assert all(rate == 16000 and x.ndim == 1 for _, x, rate in sound), "the clips must be 16 kHz, one channel"
    if name.startswith("bemtevi"):
        from bemtevi import BemTeVi
        model = BemTeVi(model_dir="/models/bemtevi", threads=8, load_lm=name.endswith("-lm"))
        assert (model.lm is not None) == name.endswith("-lm"), "the language model did not load"
        mode = "beam_lm" if name.endswith("-lm") else "beam"
        one = lambda x: model.transcribe_array(x, mode=mode)["text"]
    elif name.startswith("vosk"):
        from vosk import KaldiRecognizer, Model
        model = Model(str(next(Path("/models/vosk").iterdir())))

        def one(x):
            r = KaldiRecognizer(model, 16000)
            out = []
            pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
            for k in range(0, len(pcm), 8000):
                if r.AcceptWaveform(pcm[k:k + 8000]):
                    out.append(json.loads(r.Result())["text"])
            return " ".join([*out, json.loads(r.FinalResult())["text"]])
    else:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        torch.set_num_threads(8)
        proc = AutoProcessor.from_pretrained(f"/models/{name}")
        model = AutoModelForSpeechSeq2Seq.from_pretrained(f"/models/{name}", dtype=torch.float32).eval()
        how = {"language": "pt", "task": "transcribe", "num_beams": 5} if name.startswith("whisper") else {"num_beams": 5}

        def one(x):
            i = proc(x, sampling_rate=16000, return_tensors="pt")
            most = 400 if name.startswith("whisper") else max(16, int(len(x) / 16000 * 8))
            with torch.inference_mode():
                return proc.batch_decode(model.generate(**i, max_new_tokens=most, **how), skip_special_tokens=True)[0]
    t = time.time()
    out = [{"id": i, "text": one(x).strip()} for i, x, _ in sound]
    return name, out, time.time() - t


@app.local_entrypoint()
def main(test: str, models: str = "", limit: int = 0):
    from concurrent.futures import ThreadPoolExecutor
    ref = {"interviews": ROOT / "data/camoes/ref.jsonl", "parliament": ROOT / "data/falar-dev/ref-clean.jsonl",
           "ten": ROOT / "data/videos-2-work/test/ref.jsonl", "talk": Path("E:/tinyasr-pt/talk-test/ref.jsonl")}[test]
    rows = [json.loads(s) for s in ref.read_text(encoding="utf-8").splitlines()]
    rows = rows[::max(1, len(rows) // limit)][:limit] if limit else rows
    stored = {"interviews": "run2/camoes", "parliament": "run2/falar-dev"}  # the second: ref.jsonl (id, audio) and the clips, put there by hand
    clips = stored[test] if test in stored else [(r["id"], (ref.parent / r["audio"]).read_bytes()) for r in rows]
    hours = sum(r["seconds"] for r in rows) / 3600

    def one(name):
        try:
            _, got, busy = hear.remote(name, clips, limit)
        except Exception as e:  # noqa: BLE001  one model failing must not lose the others
            return print("FAILED", name, repr(e)[:400], flush=True)
        out = ROOT / f"exp/others/{name}{'-try' if limit else ''}"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{test}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
        print(f"{name}: {len(got)} clips, {hours:.2f} h in {busy:.0f} s", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, models.split(",") if models else NAMES))
