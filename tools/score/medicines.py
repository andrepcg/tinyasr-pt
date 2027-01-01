"""The other models on the owner's recordings, on this computer only: the recordings never leave it.

    .venv-voices python with PYTHONPATH=E:\\tinyasr-pt\\pylibs:   medicines.py [MODEL...] [--limit N] [--device cuda|cpu]

Models from E:/tinyasr-pt/models (the revisions in cloud/others.py), the same settings as there: Whisper with beam 5 and the language
set, Cohere word for word. No model gets help with names. Writes exp/others/MODEL/{recordings,noisy,everyday,everyday2}.jsonl;
score with medicines_table.py.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
STORE = Path("E:/tinyasr-pt/models")
SETS = {"recordings": "recordings/dev-1/A01/ref.jsonl", "noisy": "data/dev-noisy/ref.jsonl", "everyday": "exp/eval/everyday.jsonl", "everyday2": "exp/eval/everyday2.jsonl"}


def load(name, device):
    at = str(STORE / name)
    if name.startswith("whisper"):
        from faster_whisper import WhisperModel
        m = WhisperModel(at, device=device, compute_type="float16" if device == "cuda" else "int8", cpu_threads=5)
        return lambda x: " ".join(s.text.strip() for s in m.transcribe(x, language="pt", beam_size=5, condition_on_previous_text=False)[0])
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    p, m = AutoProcessor.from_pretrained(at), AutoModelForSpeechSeq2Seq.from_pretrained(at, dtype=torch.bfloat16, use_kernels=False).to(device).eval()

    def hear(x):
        with torch.inference_mode():
            i = p.apply_transcription_request([x], language="pt", transcript_mode="verbatim").to(device, dtype=m.dtype)
            return p.decode(m.generate(**i, max_new_tokens=400), skip_special_tokens=True)[0].strip()
    return hear


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("models", nargs="*", default=["cohere-2-nano", "whisper-ep-x", "whisper-large-v3", "cohere-2"])
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    for name in a.models:
        hear = load(name, a.device)
        for s, ref in SETS.items():
            ref, t, out, sound = ROOT / ref, time.time(), [], 0
            for r in [json.loads(x) for x in ref.read_text(encoding="utf-8").splitlines() if x.strip()][:a.limit or None]:
                pcm, rate = sf.read(ref.parent / r["audio"], dtype="float32")
                assert rate == 16000 and pcm.ndim == 1, r["audio"]
                sound += len(pcm) / rate
                out.append({"id": r["id"], "text": hear(pcm)})
            if not a.limit:
                (ROOT / f"exp/others/{name}").mkdir(parents=True, exist_ok=True)
                (ROOT / f"exp/others/{name}/{s}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
            print(name, s, len(out), f"{sound / 60:.1f} min in {time.time() - t:.0f} s", flush=True)
        del hear
        gc.collect()
        torch.cuda.empty_cache()
