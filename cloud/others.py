"""Other open speech models on our test sets, for comparison only: nothing here is used for training.

    modal run cloud/others.py --test interviews|parliament|ten [--models a,b] [--limit 20]

interviews (camoes_SI) may only run on the personal account. They are read from its volume;
the other clips go in with the call and are not stored on Modal.
Writes exp/others/MODEL/TEST.jsonl (id, text). Score with tools/score/others.py.
"""
import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# name: (repository, revision, kind)
MODELS = {
    "whisper-tiny": ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356", "whisper"),
    "whisper-base": ("Systran/faster-whisper-base", "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66", "whisper"),
    "whisper-small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", "whisper"),
    "whisper-turbo": ("deepdml/faster-whisper-large-v3-turbo-ct2", "4df90f75321148c3a29a9e2351b7ddf8f5b115a8", "whisper"),
    "whisper-large-v3": ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478", "whisper"),
    "whisper-ep-x": ("inesc-id/WhisperLv3-EP-X", "aa29669e1a4d73ca12c78d23aa86e5c0979716a2", "whisper"),
    "cohere-2-nano": ("CohereLabs/cohere-transcribe-2.0-nano", "d99838e261282b5198596c33d7a106ca66230ff0", "cohere"),
    "cohere-2": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201", "cohere"),
    "parakeet-v3": ("nvidia/parakeet-tdt-0.6b-v3", "541d1f99c6b0c3cd0b11a95167540bb8edefd82b", "parakeet"),
}
# fetched when asked for, not kept in the image; "convert" is a Whisper in the Transformers format, turned into the one the others use
LATER = {"whisper-amalia": ("amalia-llm/CAMOES-whisper-asr", "4e919ac9346895bef63bad9a5247948593d0cb62", "convert")}
app = modal.App("tinyasr-others")
volume = modal.Volume.from_name("tinyasr-smoke")


def fetch():
    from huggingface_hub import snapshot_download
    for name, (repo, rev, _) in MODELS.items():
        snapshot_download(repo, revision=rev, local_dir=f"/models/{name}", ignore_patterns=["*.nemo", "*.gguf", "*.msgpack", "*.h5", "*.wav", "*.png", "fp8*", "*.py"])


bare = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("transformers[audio]>=5.27.0", "accelerate", "soundfile", "huggingface_hub", "faster-whisper==1.2.1")
         .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib"}))
image = bare if os.environ.get("ONLY_LATER") else bare.run_function(fetch, timeout=3600)  # ONLY_LATER=1 with --models from LATER: a much smaller build


@app.function(gpu="A10", cpu=6, memory=24576, timeout=30 * 60, max_containers=1, image=image, volumes={"/vol": volume.read_only()})
def hear(names, clips, limit=0):
    """Yields (model, [{"id", "text"}], seconds busy) or (model, error, 0)."""
    import gc
    import io
    import time
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf
    import torch
    if clips is None:
        at = Path("/vol/run2/camoes")
        rows = [json.loads(s) for s in (at / "ref.jsonl").read_text(encoding="utf-8").splitlines()]
        rows = rows[::max(1, len(rows) // limit)][:limit] if limit else rows
        clips = [(r["id"], (at / r["audio"]).read_bytes()) for r in rows]
    sound = sorted(((i, sf.read(io.BytesIO(b), dtype="float32")[0]) for i, b in clips), key=lambda x: len(x[1]))
    for name in names:
        repo, rev, kind = {**MODELS, **LATER}[name]
        at = f"/models/{name}"
        try:
            if name in LATER:
                from huggingface_hub import snapshot_download
                snapshot_download(repo, revision=rev, local_dir=at, allow_patterns=["*.json", "*.safetensors"])
            if kind == "convert":
                from ctranslate2.converters import TransformersConverter
                TransformersConverter(at, copy_files=["tokenizer.json"]).convert(f"{at}-ct2", quantization="float16")
                Path(f"{at}-ct2/preprocessor_config.json").write_text(json.dumps({"feature_size": 128, "sampling_rate": 16000, "hop_length": 160, "chunk_length": 30, "n_fft": 400}))
                kind, at = "whisper", f"{at}-ct2"
            if kind == "whisper":
                from faster_whisper import WhisperModel
                model = WhisperModel(at, device="cuda", compute_type="float16", num_workers=4)

                def one(x, model=model):
                    return " ".join(s.text.strip() for s in model.transcribe(x, language="pt", beam_size=5, condition_on_previous_text=False)[0])
                one(sound[0][1])
                t = time.time()
                with ThreadPoolExecutor(4) as pool:
                    text = list(pool.map(one, [x for _, x in sound]))
            else:
                from transformers import AutoModelForSpeechSeq2Seq, AutoModelForTDT, AutoProcessor
                proc = AutoProcessor.from_pretrained(at)
                model = (AutoModelForTDT if kind == "parakeet" else AutoModelForSpeechSeq2Seq).from_pretrained(at, dtype=torch.bfloat16).to("cuda").eval()
                text, t = [], time.time()
                for k in range(0, len(sound), 16):
                    part = [x for _, x in sound[k:k + 16]]
                    with torch.inference_mode():
                        if kind == "cohere":
                            i = proc.apply_transcription_request(part, language="pt", transcript_mode="verbatim").to("cuda", dtype=model.dtype)
                            text += proc.decode(model.generate(**i, max_new_tokens=400), skip_special_tokens=True)
                        else:
                            i = proc(part, sampling_rate=16000, return_tensors="pt").to("cuda", dtype=model.dtype)
                            o = model.generate(**i, return_dict_in_generate=True)
                            text += proc.decode(o.sequences, skip_special_tokens=True)
            assert len(text) == len(sound), f"{len(text)} texts for {len(sound)} clips"
            yield name, [{"id": i, "text": s.strip()} for (i, _), s in zip(sound, text)], time.time() - t
        except Exception as e:  # noqa: BLE001  one model failing must not lose the others
            yield name, repr(e)[:600], 0
        model = proc = None
        gc.collect()
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main(test: str, models: str = "", limit: int = 0):
    ref = ROOT / {"interviews": "data/camoes/ref.jsonl", "parliament": "data/falar-dev/ref-clean.jsonl", "ten": "data/videos-2-work/test/ref.jsonl"}[test]
    rows = [json.loads(s) for s in ref.read_text(encoding="utf-8").splitlines()]
    rows = rows[::max(1, len(rows) // limit)][:limit] if limit else rows
    clips = None if test == "interviews" else [(r["id"], (ref.parent / r["audio"]).read_bytes()) for r in rows]
    hours = sum(r["seconds"] for r in rows) / 3600
    for name, got, busy in hear.remote_gen(models.split(",") if models else list(MODELS), clips, limit):
        if isinstance(got, str):
            print("FAILED", name, got)
            continue
        out = ROOT / f"exp/others/{name}{'-try' if limit else ''}"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{test}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
        print(f"{name}: {len(got)} clips, {hours:.2f} h in {busy:.0f} s", flush=True)
