"""First training run on Modal: parliament speech plus the invented drug sentences, with noise added.

    modal run cloud/first_run.py --step data                          CPU: fetch and clean FalAR, add noise, build the lists
    modal run --detach cloud/first_run.py --step train --name mix10 --drugs-share 0.10       GPU: train, make it small, export
    modal volume get tinyasr-smoke run1/out/mix10.tzf.gz models/mix10.tzf.gz

What goes up: train/, tools/, the list of held-back names, and run1/drugs.tar (computer voices reading invented sentences,
put there by hand). Never private recordings or doctor messages.
"""
import collections
import io
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke import BASE, GPU, SCHEME, V, image, sh, volume  # noqa: E402

FALAR = "2a48bad7c7a2248fbb38fdaddceb55a0c0f20d56"
SHARDS = {5: 71, 6: 71, 7: 72, 8: 71, 9: 71, 10: 73, 11: 70, 12: 71, 13: 71, 14: 72, 15: 27}  # files per part, 2012 onwards
PICK = 48  # files of about 0.5 GB
MAX_CER, FROM, SPEAKER_MINUTES, NOISY, COPIES = 0.06, "2012", 30, 0.4, 6
START, END, QAT = 1000, 5000, 5500
R, LOCAL = V / "run1", Path("/tmp/data")
HELD = Path(__file__).resolve().parents[1] / "drug-names/held-back.txt"

app = modal.App("tinyasr-first-run")
img = image.add_local_python_source("smoke")
if modal.is_local():
    img = img.add_local_file(HELD, "/app/held-back.txt")
common = dict(image=img, volumes={str(V): volume}, retries=0)
BIG = re.compile(r"\b(onze|doze|treze|[qc]uatorze|catorze|quinze|dez[ae]ss[ae]is|dez[ae]ssete|dezoito|dez[ae]nove|vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta"
                 r"|noventa|cem|cento|\w+(centos|centas)|duzent[oa]s|trezent[oa]s|quinhent[oa]s|mil|milhão|milhões|milhares)\b", re.I)


def names():
    return [s.removesuffix(" *").strip() for s in Path("/app/held-back.txt").read_text(encoding="utf-8").splitlines() if s and s[0] != "#"]


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def flac(x):
    import numpy as np
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1, 1), 16000, format="FLAC", subtype="PCM_16")
    return b.getvalue()


@app.function(cpu=2, memory=6144, timeout=15 * 60, max_containers=16, **common)
def shard(part, k):
    """One FalAR file: keep clips whose text matches the sound, spoil some of them with noise, store them as one tar."""
    sys.path[:0] = ["/app/tools", "/app/tools/score"]
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    import torchaudio
    from degrade import degrade
    from falar_text import repair
    from huggingface_hub import HfFileSystem
    name = f"train_{part}-{k:05d}-of-{SHARDS[part]:05d}"
    out = R / f"falar/{name}.tar"
    done = out.with_suffix(".json")
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    held = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names())) + r")(?!\w)", re.I)
    table = pq.ParquetFile(HfFileSystem(token=False).open(f"datasets/inesc-id/FalAR@{FALAR}/data/{name}.parquet", block_size=2**25))
    rng, count, rows, voices = np.random.default_rng([part, k]), collections.Counter(), [], []
    with tarfile.open(out, "w") as tar:
        for g in range(table.num_row_groups):
            for r in table.read_row_group(g, columns=["ID", "wav", "wrd", "cer", "date", "speaker_id"]).to_pylist():
                text = " ".join((r["wrd"] or "").split())
                try:
                    cer = float(r["cer"])
                except (TypeError, ValueError):
                    cer = 9
                fixed = repair(text) if text else None
                why = ("no text" if not text else "before 2012" if str(r["date"]) < FROM else "text does not match" if not cer <= MAX_CER else "damaged numbers" if fixed is None
                       else "number words above ten" if BIG.search(fixed) else "held-back name" if held.search(fixed) else "")
                if why:
                    count[why] += 1
                    continue
                x, rate = sf.read(io.BytesIO(r["wav"]["bytes"]), dtype="float32", always_2d=True)
                x = x.mean(1)
                if rate != 16000:
                    x = torchaudio.functional.resample(torch.from_numpy(x), rate, 16000).numpy()
                if not 1 <= len(x) / 16000 <= 28:
                    count["too short or too long"] += 1
                    continue
                voices = (voices + [x])[-12:]
                noisy = len(voices) > 4 and rng.random() < NOISY
                y = degrade(x, rng, voices[:-1])[0] if noisy else x
                i = f"falar__{name[6:14].replace('-', '_')}_{r['ID']}"
                add(tar, f"falar/{i}.flac", flac(y))
                rows.append({"id": i, "file": f"falar/{i}.flac", "text": fixed, "speaker": str(r["speaker_id"]), "seconds": len(x) / 16000, "noisy": bool(noisy)})
                count["kept"] += 1
    result = {"tar": out.name, "rows": rows, "count": dict(count)}
    done.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return result


@app.function(cpu=8, memory=12288, timeout=20 * 60, max_containers=1, **common)
def drugs():
    """The invented drug sentences: every clip once clean and COPIES times spoiled in different ways."""
    sys.path[:0] = ["/app/tools"]
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import soundfile as sf
    volume.reload()
    with tarfile.open(R / "drugs.tar") as t:
        t.extractall("/tmp/raw", filter="data")
    rows = [json.loads(s) for s in Path("/tmp/raw/keep.jsonl").read_text(encoding="utf-8").splitlines()]
    text = " ".join(r["text"] for r in rows)
    bad = [n for n in names() if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text, re.I)]
    if bad or any(r["set"] != "owner" for r in rows):
        raise RuntimeError(f"held-back names in the batch: {bad}")
    out, count = [], collections.Counter()
    behind = [sf.read(f"/tmp/raw/clips/{r['id']}.flac", dtype="float32")[0] for r in rows[:60]]
    with ProcessPoolExecutor(8, initializer=_start, initargs=(behind,)) as pool, tarfile.open(R / "drugs-noisy.tar", "w") as tar:
        for n, (r, made) in enumerate(zip(rows, pool.map(_copies, [(n, r["id"]) for n, r in enumerate(rows)], chunksize=16))):
            for c, (data, what) in enumerate(made):
                i = f"drugs__{r['id']}_{c}"
                add(tar, f"drugs/{i}.flac", data)
                out.append({"id": i, "file": f"drugs/{i}.flac", "text": r["text"], "seconds": r["seconds"]})
                count.update(w.split()[0] for w in what)
    (R / "drugs-noisy.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"clips": len(rows), "copies": len(out), "hours": round(sum(r["seconds"] for r in out) / 3600, 1), "effects": dict(count)}


def _start(behind):
    global BEHIND
    BEHIND = behind


def _copies(job):
    import numpy as np
    import soundfile as sf
    from degrade import degrade
    n, i = job
    x = sf.read(f"/tmp/raw/clips/{i}.flac", dtype="float32")[0]
    out = [(flac(x), ["clean"])]
    for c in range(COPIES):
        y, what = degrade(x, np.random.default_rng([n, c]), BEHIND)
        out.append((flac(y), what))
    return out


def unpack():
    t0 = time.time()
    for t in [*sorted((R / "falar").glob("*.tar")), R / "drugs-noisy.tar"]:
        subprocess.run(["tar", "-xf", str(t), "-C", str(LOCAL)], check=True)
    print(f"unpacked in {time.time() - t0:.0f} s", flush=True)


@app.function(cpu=8, memory=12288, timeout=20 * 60, max_containers=1, **common)
def lists():
    """The two shuffled lists the trainer reads, with at most SPEAKER_MINUTES of each member of parliament."""
    import os
    import random
    sys.path[:0] = ["/app/train/support"]
    from concurrent.futures import ThreadPoolExecutor

    from lhotse import CutSet, Recording, SupervisionSegment
    from v5tok import Tokenizer
    volume.reload()
    LOCAL.mkdir(parents=True, exist_ok=True)
    unpack()
    tok, report = Tokenizer(BASE / "tokenizer"), {}
    os.makedirs(R / "lists", exist_ok=True)
    falar = [r for f in sorted((R / "falar").glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))["rows"]]
    for name, rows in (("falar", falar), ("drugs", json.loads((R / "drugs-noisy.json").read_text(encoding="utf-8")))):
        random.Random(1).shuffle(rows)
        used, keep, lost, seen = collections.Counter(), [], collections.Counter(), set()
        for r in rows:
            who = r.get("speaker")
            if 2 in tok.encode(r["text"], "pt"):
                lost["character the tokenizer does not know"] += 1
            elif r["id"] in seen:
                lost["twice"] += 1
            elif who and used[who] + r["seconds"] > SPEAKER_MINUTES * 60:
                lost["speaker has enough"] += 1
            else:
                seen.add(r["id"])
                used[who] += r["seconds"]
                keep.append(r)

        def cut(r):
            c = Recording.from_file(LOCAL / r["file"], recording_id=r["id"]).to_cut()
            c.id = r["id"]
            c.supervisions = [SupervisionSegment(id=r["id"], recording_id=r["id"], start=0, duration=c.duration, channel=0, text=r["text"], language="pt")]
            return c

        with ThreadPoolExecutor(8) as pool:
            CutSet.from_cuts(pool.map(cut, keep)).to_file(R / f"lists/{name}.jsonl.gz")
        hours = sum(r["seconds"] for r in keep) / 3600
        report[name] = {"clips": len(keep), "hours": round(hours, 1), "seconds_each": round(hours * 3600 / len(keep), 2), "speakers": len([u for u in used if u]), "lost": dict(lost),
                        "examples": [r["text"] for r in keep[:6]]}
    (R / "lists/report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return report


@app.function(gpu=GPU, cpu=6, memory=20480, timeout=75 * 60, max_containers=1, **common)
def train(name, share, resume=""):
    return _train(name, share, resume, 4, 0.99)


@app.function(gpu="H100", cpu=14, memory=40960, timeout=25 * 60, max_containers=1, **common)
def train_fast(name, share, resume=""):
    return _train(name, share, resume, 20, 4.29)


def _train(name, share, resume, workers, hourly, lr=0.07, end=END):
    """Train all layers, average the last checkpoints, train on with INT4 weights, export.

    resume: the name of another run (it may still be going); continue from its newest finished checkpoint in a new folder."""
    import shutil
    t0 = time.time()
    volume.reload()
    LOCAL.mkdir(parents=True, exist_ok=True)
    unpack()
    report = json.loads((R / "lists/report.json").read_text(encoding="utf-8"))
    weights = {"falar": (1 - share) / report["falar"]["seconds_each"], "drugs": share / report["drugs"]["seconds_each"]}  # the trainer draws clips, not hours
    mix = LOCAL / "mix.json"
    mix.write_text(json.dumps({str(R / f"lists/{k}.jsonl.gz"): round(w / sum(weights.values()), 4) for k, w in weights.items()}))
    exp, qat = R / f"exp/{name}", R / f"exp/{name}-int4"
    for d in (exp, qat):
        if d.exists():  # only ever holds an earlier try under the same name
            shutil.rmtree(d)

    recipe = json.loads(Path("/app/train/recipes/zipformer_rnnt_pt.json").read_text())
    recipe["args"]["num-workers"] = workers
    config = Path("/app/train/recipes/run.json")
    config.write_text(json.dumps(recipe))
    if resume:
        exp.mkdir(parents=True)
        steps = sorted((int(f.stem.split("-")[1]), f) for f in (R / f"exp/{resume}").glob("checkpoint-*.pt"))
        for step, f in steps[-4:-1] if len(steps) > 4 else steps[:-1]:  # the newest may be half written
            shutil.copy(f, exp / f.name)
        print(f"continuing {resume} from step {step}", flush=True)

    def go(folder, init, a, b, cooldown, *extra):
        return sh("python", "train/run.py", "--icefall-root", "/opt/icefall", "--config", config, "--exp-dir", folder, "--init", init,
                  "--tok-dir", BASE / "tokenizer", "--mix", mix, "--dev", V / "data/falardev.jsonl.gz", "--langs", "en,es,it,pt", "--start-step", a, "--end-step", b,
                  "--cooldown", cooldown, "--max-duration", 250, "--save-every", 250, *extra, log=R / f"{folder.name}.log", env={"V9_SPEED": "0.9,1.1:0.3"})

    text = go(exp, BASE / "model.safetensors", START, end, 1500, "--lr-scale", lr, *(["--resume"] if resume else []))
    volume.commit()
    soup = exp / "soup.pt"
    sh("python", "train/checkpoint.py", *[exp / f"checkpoint-{end - k * 250}.pt" for k in (3, 2, 1, 0)], "--step", end, "--output", soup)
    small = go(qat, soup, end, end + QAT - END, 250, "--lr-scale", 0.04, "--qat")
    (R / "out").mkdir(exist_ok=True)
    tzf = R / f"out/{name}.tzf"
    sh("python", "train/support/export_tzf2.py", qat / f"checkpoint-{end + QAT - END}.pt", BASE / "tokenizer", tzf, SCHEME, 16, env={"HEAD": str(V / "work/eou_head.pt")})
    sh("gzip", "-9", "-n", "-f", tzf)
    for f in [*exp.glob("checkpoint-*.pt"), *qat.glob("checkpoint-*.pt")]:  # large; the averaged float model and the last small one stay
        if f.name != f"checkpoint-{end + QAT - END}.pt":
            f.unlink()
    volume.commit()
    dropped = [s.split("WARNING")[-1][:160] for s in text.splitlines() if "Dropped clip" in s or "Exclude cut" in s]
    minutes = (time.time() - t0) / 60
    return {"name": name, "share": share, "validation": re.findall(r"validation: loss=([\d.]+)", text), "validation_int4": re.findall(r"validation: loss=([\d.]+)", small),
            "dropped": len(dropped), "dropped_examples": dropped[:4], "minutes": round(minutes, 1), "about_usd": round(minutes / 60 * hourly * 1.4, 2)}


@app.function(cpu=4, memory=8192, timeout=10 * 60, max_containers=1, **common)
def peek(name):
    """An early look at a run that is still going: average its last finished checkpoints and export, without INT4 training."""
    volume.reload()
    steps = sorted(int(f.stem.split("-")[1]) for f in (R / f"exp/{name}").glob("checkpoint-*.pt"))[-4:-1]
    (R / "out").mkdir(exist_ok=True)
    out = R / f"out/{name}-{steps[-1]}.tzf"
    sh("python", "train/checkpoint.py", *[R / f"exp/{name}/checkpoint-{s}.pt" for s in steps], "--step", steps[-1], "--output", "/tmp/soup.pt")
    sh("python", "train/support/export_tzf2.py", "/tmp/soup.pt", BASE / "tokenizer", out, SCHEME, 16, env={"HEAD": str(V / "work/eou_head.pt")})
    sh("gzip", "-9", "-n", "-f", out)
    volume.commit()
    return f"run1/out/{out.name}.gz"


@app.local_entrypoint()
def main(step: str, name: str = "", drugs_share: float = 0.10, limit: int = 0, fast: bool = False, resume: str = ""):
    if step == "data":
        every = [(p, k) for p, n in SHARDS.items() for k in range(n)]
        jobs = [every[int((i + .5) * len(every) / PICK)] for i in range(PICK)]
        jobs = jobs[::max(1, len(jobs) // limit)][:limit] if limit else jobs
        t0, total, other = time.time(), collections.Counter(), drugs.spawn()
        for r in shard.starmap(jobs, return_exceptions=True, order_outputs=False):
            if isinstance(r, Exception):
                print("FAILED", repr(r)[:300])
            else:
                total.update(r["count"])
        print("falar", dict(total), f"{time.time() - t0:.0f} s")
        print("drugs", json.dumps(other.get(), ensure_ascii=False))
        print(json.dumps(lists.remote(), ensure_ascii=False, indent=1))
    elif step == "train" and name:
        print(json.dumps((train_fast if fast else train).remote(name, drugs_share, resume), indent=1))
    elif step == "peek" and name:
        print("exported", peek.remote(name))
    else:
        raise SystemExit("--step data, --step peek --name NAME, or --step train --name NAME")
