"""Smoke test on Modal: does the whole chain work on a GPU, how fast is it, and how much memory does it need?

    modal run cloud/smoke.py                 # everything, in order
    modal run cloud/smoke.py --only train    # one step: prepare, train or finish

Only public material goes up: train/, tools/ and this file. The model and the FalAR clips are fetched by the container
from Hugging Face at pinned revisions. Never add the project root, doctor_messages.csv or recordings to the image.

The trained model is thrown away: 200 steps on a few minutes of parliament speech teach nothing useful.
"""
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")  # some workspaces default to one Modal dropped

import modal  # noqa: E402

ICEFALL = "b7d623af542d6100cbe0e982bf69ca36dbc5fe83"
TINYASR = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
K2 = ("https://huggingface.co/csukuangfj2/k2/resolve/main/ubuntu-cuda/1.24.4.dev20260625/"
      "k2-1.24.4.dev20260625+cuda12.8.torch2.8.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl")
MODEL_SHA = "d1e1800a1db4a6ea9c4d1f019bc933efa05076c44087b348a7c77e1a2bc85532"
PACK_SHA = "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20"

GPU = "A10"
GPU_HOURLY = 1.46  # USD list price: A10 with 4 cores and 16 GB, read 2026-12-30
START, FLOAT_END, QAT_END, SAVE = 1000, 1200, 1300, 100

LOCAL = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(K2)
    .pip_install("numpy", "safetensors", "sentencepiece==0.2.1", "soundfile", "lhotse==2.0.1", "tensorboard",
                 "kaldialign", "pypinyin==0.50.0", "packaging", "typeguard", "dill", "pyarrow", "huggingface_hub>=0.30",
                 "setuptools<81")
    # A checkout, not a pip install: icefall links files from its recipes folder.
    .run_commands("git clone --filter=blob:none https://github.com/k2-fsa/icefall /opt/icefall",
                  f"git -C /opt/icefall checkout {ICEFALL}")
    .env({"PYTHONPATH": "/opt/icefall", "PYTHONUTF8": "1", "V5_LANGS": "en,es,it,pt", "V5_TOK_SIZE": "1024",
          "V5_OWN_PIECES": "en,es,it,pt"})
    .add_local_dir(LOCAL / "train", "/app/train", ignore=["**/__pycache__"])
    .add_local_dir(LOCAL / "tools", "/app/tools", ignore=["**/__pycache__"])
)
app = modal.App("tinyasr-smoke", image=image)
volume = modal.Volume.from_name("tinyasr-smoke", create_if_missing=True)
V = Path("/vol")
BASE = V / "base/checkpoints/float32/en-es-it-pt"
SCHEME = "all=4g64,join=8,dec=8,embed=8"
common = dict(volumes={str(V): volume}, max_containers=1, retries=0)


def sh(*cmd, log=None, env=None):
    """Run a command, show its output live and return it. Stops the step if the command fails."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    lines = []
    with subprocess.Popen(cmd, cwd="/app", text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={**os.environ, **(env or {})}) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    if log:
        Path(log).write_text("".join(lines), encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"exit code {proc.returncode}: {' '.join(cmd[:3])}")
    return "".join(lines)


@app.function(cpu=4, memory=8192, timeout=40 * 60, **common)
def prepare():
    """No GPU: fetch the model, prove the exporter reproduces the published file, cut a little public audio."""
    import hashlib
    import json

    from huggingface_hub import snapshot_download
    snapshot_download("TelegramMessenger/TinyASR", revision=TINYASR, local_dir=V / "base", token=False,
                      allow_patterns=["checkpoints/float32/en-es-it-pt/*", "models/en-es-it-pt.tzf.gz"])
    for path, want in ((BASE / "model.safetensors", MODEL_SHA), (V / "base/models/en-es-it-pt.tzf.gz", PACK_SHA)):
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"{path.name}: checksum {got}, expected {want}")
    work = V / "work"
    work.mkdir(exist_ok=True)
    sh("python", "train/checkpoint.py", BASE / "model.safetensors", "--config", BASE / "config.json",
       "--step", START, "--output", work / "base.pt")
    sh("python", "tools/convert_eou_head.py", BASE / "eou_head.dequantized.safetensors", work / "eou_head.pt")
    sh("python", "train/support/export_tzf2.py", work / "base.pt", BASE / "tokenizer", work / "base.tzf", SCHEME, 16,
       env={"HEAD": str(work / "eou_head.pt")})
    sh("python", "tools/compare_packs.py", V / "base/models/en-es-it-pt.tzf.gz", work / "base.tzf")
    data = V / "data"
    for source, shard, groups in (("falar0", "train_0-00000-of-00071", 2), ("falar15", "train_15-00000-of-00027", 2),
                                  ("falardev", "dev-00000-of-00011", 1)):
        if not (data / f"{source}.jsonl.gz").exists():
            sh("python", "tools/falar_subset.py", "--shard", shard, "--row-groups", groups, "--source", source,
               "--tok-dir", BASE / "tokenizer", "--out", data)
    (data / "mix.json").write_text(json.dumps({str(data / "falar0.jsonl.gz"): 0.6, str(data / "falar15.jsonl.gz"): 0.4}))
    volume.commit()


def run_training(name, init, start, end, max_duration, *extra):
    import shutil
    exp = V / "exp" / name
    if exp.exists():  # only ever holds the output of an earlier smoke test
        shutil.rmtree(exp)
    t0 = time.time()
    text = sh("python", "train/run.py", "--icefall-root", "/opt/icefall", "--config", "train/recipes/zipformer_rnnt_pt.json",
              "--exp-dir", exp, "--init", init, "--tok-dir", BASE / "tokenizer", "--mix", V / "data/mix.json",
              "--dev", V / "data/falardev.jsonl.gz", "--langs", "en,es,it,pt", "--start-step", start, "--end-step", end,
              "--cooldown", 50, "--max-duration", max_duration, "--save-every", SAVE, *extra, log=V / f"{name}.log")
    volume.commit()
    stamps = {}
    for line in text.splitlines():  # time between the two saved checkpoints = SAVE steps
        m = re.match(r"\S+ (\d+):(\d+):(\d+),\d+ .*Saving checkpoint to .*checkpoint-(\d+)\.pt", line)
        if m:
            h, mi, s, step = map(int, m.groups())
            stamps.setdefault(step, h * 3600 + mi * 60 + s)
    memory = [int(x) for x in re.findall(r"Maximum memory allocated so far is (\d+)MB", text)]
    steps = sorted(stamps)
    return {"minutes": round((time.time() - t0) / 60, 1),
            "seconds_per_step": round(((stamps[steps[-1]] - stamps[steps[-2]]) % 86400) / (steps[-1] - steps[-2]), 2)
            if len(steps) > 1 else None,
            "validation": re.findall(r"validation: loss=([\d.]+)", text), "logged_memory_mb": max(memory, default=None)}


class GpuMemory:
    """Highest memory use seen by nvidia-smi; the trainer itself reports it only at validation."""

    def __enter__(self):
        import threading
        self.peak, self.stop = 0, threading.Event()

        def watch():
            while not self.stop.wait(2):
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True).stdout.split()
                self.peak = max([self.peak, *(int(x) for x in out if x.isdigit())])
        threading.Thread(target=watch, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.stop.set()


@app.function(gpu=GPU, cpu=4, memory=16384, timeout=45 * 60, **common)
def train(max_duration: int = 250):
    """GPU: 200 normal steps, average the two checkpoints, then 100 INT4 steps."""
    volume.reload()
    t0 = time.time()
    with GpuMemory() as memory:
        result = {"float": run_training("float", BASE / "model.safetensors", START, FLOAT_END, max_duration,
                                        "--lr-scale", 0.07)}
        result["float"]["peak_gpu_mb"], memory.peak = memory.peak, 0
        soup = V / "work/soup.pt"
        soup.unlink(missing_ok=True)
        sh("python", "train/checkpoint.py", V / f"exp/float/checkpoint-{FLOAT_END - SAVE}.pt",
           V / f"exp/float/checkpoint-{FLOAT_END}.pt", "--step", FLOAT_END, "--output", soup)
        result["int4"] = run_training("int4", soup, FLOAT_END, QAT_END, max_duration, "--lr-scale", 0.04, "--qat")
        result["int4"]["peak_gpu_mb"] = memory.peak
    volume.commit()
    result["gpu"], result["max_duration"] = GPU, max_duration
    result["about_usd"] = round((time.time() - t0) / 3600 * GPU_HOURLY, 2)
    return result


@app.function(cpu=8, memory=8192, timeout=30 * 60, **common)
def finish():
    """No GPU: export the INT4 model, compare it with the published one, transcribe the same clips before and after."""
    volume.reload()
    out = V / "out"
    out.mkdir(exist_ok=True)
    trained = V / f"exp/int4/checkpoint-{QAT_END}.pt"
    sh("python", "train/support/export_tzf2.py", trained, BASE / "tokenizer", out / "smoke.tzf", SCHEME, 16,
       env={"HEAD": str(V / "work/eou_head.pt")})
    sh("python", "tools/compare_packs.py", V / "base/models/en-es-it-pt.tzf.gz", out / "smoke.tzf", "--tolerance", 1.0)
    sh("gzip", "-9", "-n", "-f", out / "smoke.tzf")
    wer = {}
    for name, checkpoint in (("before", V / "work/base.pt"), ("after", trained)):
        text = sh("python", "tools/transcribe.py", checkpoint, BASE / "tokenizer", V / "data/falardev.jsonl.gz",
                  "--limit", 40, "--quant", SCHEME)
        wer[name] = re.findall(r"WER ([\d.]+)%", text)[-1]
    volume.commit()
    return {"wer_percent": wer, "file": "out/smoke.tzf.gz", "bytes": (out / "smoke.tzf.gz").stat().st_size}


@app.local_entrypoint()
def main(only: str = "", max_duration: int = 250):
    import json
    steps = {"prepare": prepare.remote, "train": lambda: train.remote(max_duration), "finish": finish.remote}
    if only and only not in steps:
        raise SystemExit(f"--only must be one of {', '.join(steps)}")
    results = {name: run() for name, run in steps.items() if only in ("", name)}
    print(json.dumps(results, indent=2))
