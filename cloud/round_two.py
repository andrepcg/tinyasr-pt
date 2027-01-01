"""Round 2 speech on Modal: short parliament clips, recorded rooms and noises, and the second batch of computer voices.

    modal run cloud/round_two.py --step noise                 fetch recorded rooms and noises (SLR28, Apache-2.0)
    modal run cloud/round_two.py --step short [--limit 1]     GPU: cut the 48 FalAR files of round 1 at pauses, 2 to 10 s
    modal run cloud/round_two.py --step voices [--only 3]     spoil a batch of computer voices; needs run2/drugs2.tar or drugs3.tar
    modal run cloud/round_two.py --step hard                  much harder copies of the voices and of clean parliament clips
    modal run cloud/round_two.py --step speech --only doses   spoil one more set of clips, run2/doses-raw.tar or videos-raw.tar
    modal run cloud/round_two.py --step lists                 one shuffled list per source, for training
    modal run --detach cloud/round_two.py --step train --name NAME --mix '{"short": 0.4, "voices2": 0.4, "falar": 0.2}'

Everything lands in run2/ on the volume. Never recordings of people we know, podcasts of the owner, or doctor messages.
"""
import collections
import io
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from first_run import FALAR, FROM, HELD, LOCAL, PICK, SHARDS, SPEAKER_MINUTES, add, flac, names  # noqa: E402
from smoke import BASE, V, image, sh, volume  # noqa: E402

R, R1 = V / "run2", V / "run1"
SLR28, SLR28_BYTES = "https://openslr.elda.org/resources/28/rirs_noises.zip", 1311166223  # the main site sends 1.4 MB/s
ALIGNER, ALIGNER_REV = "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese", "634ac655299bcdc46c83bc01da9bab52d2987e4f"  # Apache-2.0
MAX_CER, PAUSE, SHORT, LONG, SURE, NOISY, COPIES = 0.06, 0.24, 2.0, 10.0, 0.55, 0.6, 6

app = modal.App("tinyasr-round-two")
img = image.add_local_python_source("smoke", "first_run")
if modal.is_local():
    img = img.add_local_file(HELD, "/app/held-back.txt")
common = dict(image=img, volumes={str(V): volume}, retries=0)


def recorded():
    """(rooms, noises) as lists of arrays."""
    import numpy as np
    z = np.load(R / "real.npz", allow_pickle=False)
    cut = lambda k: np.split(z[k].astype(np.float32) / 32768, z[k + "_ends"][:-1])  # noqa: E731
    return cut("rooms"), cut("noises")


@app.function(cpu=2, memory=8192, timeout=15 * 60, max_containers=1, **common)
def noise():
    import urllib.request
    import zipfile

    import numpy as np
    import soundfile as sf
    if (R / "real.npz").exists():
        return "already there"
    R.mkdir(exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(SLR28, headers={"User-Agent": "python"}), timeout=120) as f, open("/tmp/s.zip", "wb") as g:
        while part := f.read(2**22):
            g.write(part)
            if g.tell() > 1.5e9:
                raise RuntimeError("larger than expected")
    if Path("/tmp/s.zip").stat().st_size != SLR28_BYTES:
        raise RuntimeError("not the size the main site gives")
    out, note = {}, {}
    with zipfile.ZipFile("/tmp/s.zip") as z:
        wavs = [n for n in z.namelist() if n.endswith(".wav")]
        groups = {"rooms": [n for n in wavs if "real_rirs" in n and "noise" not in Path(n).name], "noises": [n for n in wavs if "pointsource_noises" in n]}
        for k, files in groups.items():
            parts = []
            for n in sorted(files):
                x, rate = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
                x = x[:, 0]
                if rate != 16000:
                    raise RuntimeError(f"{n}: {rate} Hz")
                x = x[: 16000 * (1 if k == "rooms" else 20)] if k == "noises" else x[max(0, int(np.argmax(np.abs(x))) - 40):][:16000]
                if len(x) > 800 and np.abs(x).max() > 1e-4:
                    parts.append((x / np.abs(x).max() * 32000).astype(np.int16))
            out[k], out[k + "_ends"] = np.concatenate(parts), np.cumsum([len(p) for p in parts])
            note[k] = f"{len(parts)} files, {len(out[k]) / 16000 / 60:.0f} min"
    np.savez(R / "real.npz", **out)
    volume.commit()
    return note


gimg = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch==2.8.0", "torchaudio==2.8.0", "transformers==4.57.1", "huggingface_hub", "pyarrow", "soundfile", "numpy", "modal")
gimg = gimg.add_local_python_source("smoke", "first_run")
if modal.is_local():
    gimg = gimg.add_local_file(HELD, "/app/held-back.txt").add_local_dir(Path(__file__).resolve().parents[1] / "tools", "/app/tools", ignore=["**/__pycache__"])


@app.cls(gpu="A10", cpu=4, memory=16384, timeout=20 * 60, max_containers=4, scaledown_window=20, image=gimg, volumes={str(V): volume}, retries=0)
class Cutter:
    @modal.enter()
    def load(self):
        sys.path[:0] = ["/app/tools", "/app/tools/score"]
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC
        for f in ("config.json", "pytorch_model.bin", "vocab.json", "preprocessor_config.json"):
            path = hf_hub_download(ALIGNER, f, revision=ALIGNER_REV, token=False)
        self.vocab = json.loads((Path(path).parent / "vocab.json").read_text(encoding="utf-8"))
        self.model = Wav2Vec2ForCTC.from_pretrained(Path(path).parent, dtype=torch.float16).cuda().eval()
        self.real = recorded()
        self.held = re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names())) + r")(?!\w)", re.I)

    def align(self, x, text):
        """[(word, start s, end s, sureness 0-1)], or None if the text has something that cannot be matched to sound."""
        import torch
        import torchaudio.functional as F
        words = text.split()
        plain = [re.sub(r"[^\w'-]", "", w.lower()).strip("-'_") for w in words]
        if not all(plain) or any(c not in self.vocab for w in plain for c in w):
            return None
        targets = [self.vocab[c] for c in "|".join(plain)]
        with torch.inference_mode():
            v = torch.from_numpy((x - x.mean()) / (x.std() + 1e-7)).cuda().half()[None]
            logp = self.model(v).logits.float().log_softmax(-1)
            if logp.shape[1] <= len(targets) + 2:
                return None
            path, score = F.forced_align(logp, torch.tensor([targets], device="cuda", dtype=torch.int32), blank=0)
            spans = F.merge_tokens(path[0], score[0].exp(), blank=0)
        step, out, k = len(x) / 16000 / logp.shape[1], [], 0
        for w, p in zip(words, plain):
            part = spans[k:k + len(p)]
            k += len(p) + 1
            out.append((w, part[0].start * step, part[-1].end * step, sum(s.score * (s.end - s.start) for s in part) / sum(s.end - s.start for s in part)))
        return out

    @modal.method()
    def shard(self, part, k):
        import numpy as np
        import pyarrow.parquet as pq
        import soundfile as sf
        import torch
        import torchaudio
        from degrade import degrade
        from falar_text import repair
        from spoken_numbers import joined, to_digits
        from huggingface_hub import HfFileSystem
        t0, name = time.time(), f"train_{part}-{k:05d}-of-{SHARDS[part]:05d}"
        out = R / f"short/{name}.tar"
        done = out.with_suffix(".json")
        if done.exists():
            return json.loads(done.read_text(encoding="utf-8"))
        out.parent.mkdir(parents=True, exist_ok=True)
        table = pq.ParquetFile(HfFileSystem(token=False).open(f"datasets/inesc-id/FalAR@{FALAR}/data/{name}.parquet", block_size=2**25))
        rng, count, rows, voices = np.random.default_rng([part, k, 2]), collections.Counter(), [], []
        with tarfile.open(out, "w") as tar:
            for g in range(table.num_row_groups):
                for r in table.read_row_group(g, columns=["ID", "wav", "wrd", "cer", "date", "speaker_id"]).to_pylist():
                    text = " ".join((r["wrd"] or "").split())
                    try:
                        cer = float(r["cer"])
                    except (TypeError, ValueError):
                        cer = 9
                    if not text or cer > MAX_CER or str(r["date"]) < FROM:
                        count["clip: text does not match, or old"] += 1
                        continue
                    text = repair(text)
                    if text is None:
                        count["clip: damaged numbers"] += 1
                        continue
                    x, rate = sf.read(io.BytesIO(r["wav"]["bytes"]), dtype="float32", always_2d=True)
                    x = x.mean(1)
                    if rate != 16000:
                        x = torchaudio.functional.resample(torch.from_numpy(x), rate, 16000).numpy()
                    if not 2 <= len(x) / 16000 <= 60:
                        count["clip: length"] += 1
                        continue
                    words = self.align(x, text)
                    if words is None:
                        count["clip: cannot be matched"] += 1
                        continue
                    count["clips cut"] += 1
                    a, goal = 0, rng.uniform(SHORT, LONG)
                    for i in range(len(words)):
                        last = i == len(words) - 1
                        pause = 9 if last else words[i + 1][1] - words[i][2]
                        long = words[i][2] - words[a][1]
                        if pause < PAUSE or not last and joined([w[0] for w in words], i) or (long < goal and not last and not (long >= SHORT and (pause > .7 or words[i][0][-1] in ".?!"))):
                            continue
                        piece, a0 = words[a:i + 1], a
                        a, goal = i + 1, rng.uniform(SHORT, LONG)
                        before = piece[0][1] if a0 == 0 else piece[0][1] - words[a0 - 1][2]
                        s0 = max(0, piece[0][1] - min(.2, before / 2))
                        s1 = min(len(x) / 16000, piece[-1][2] + (min(.25, pause / 2) if not last else .25))
                        said, sure = " ".join(w[0] for w in piece), [w[3] for w in piece]
                        why = ("too short" if s1 - s0 < 1 else "no pause to cut at" if s1 - s0 > 15 else "unsure match" if np.mean(sure) < SURE or min(sure[0], sure[-1]) < .15
                               or any(c < .02 and len(w[0]) > 5 for c, w in zip(sure, piece))
                               else "held-back name" if self.held.search(said) else "")
                        label = to_digits(said)
                        why = why or ("a number that cannot be written safely" if label is None else "")
                        if why:
                            count["piece: " + why] += 1
                            continue
                        y = x[int(s0 * 16000):int(s1 * 16000)]
                        voices = (voices + [y])[-12:]
                        noisy = len(voices) > 4 and rng.random() < NOISY
                        z = degrade(y, rng, voices[:-1], self.real)[0] if noisy else y
                        i_ = f"short__{name[6:14].replace('-', '_')}_{r['ID']}_{a0}"
                        add(tar, f"short/{i_}.flac", flac(z))
                        rows.append({"id": i_, "file": f"short/{i_}.flac", "text": label, "said": said, "speaker": str(r["speaker_id"]), "seconds": len(y) / 16000, "noisy": bool(noisy),
                                     "sure": round(float(np.mean(sure)), 2)})
                        count["pieces kept"] += 1
                        count["pieces with digits"] += label != said
        result = {"tar": out.name, "rows": rows, "count": dict(count), "took": round(time.time() - t0)}
        done.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        volume.commit()
        return result


@app.function(cpu=8, memory=16384, timeout=30 * 60, max_containers=1, **common)
def voices(batch=2):
    """One batch of computer voices (run2/drugs2.tar or drugs3.tar): every clip once clean and COPIES times spoiled in different ways, half of it with recorded sounds."""
    sys.path[:0] = ["/app/tools"]
    from concurrent.futures import ProcessPoolExecutor

    import soundfile as sf
    volume.reload()
    with tarfile.open(R / f"drugs{batch}.tar") as t:
        t.extractall("/tmp/raw", filter="data")
    rows = [json.loads(s) for s in Path("/tmp/raw/keep.jsonl").read_text(encoding="utf-8").splitlines()]
    text = " ".join(r["text"] for r in rows)
    bad = [n for n in names() if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text, re.I)]
    if bad or any(r["set"] != "owner" for r in rows):
        raise RuntimeError(f"held-back names in the batch: {bad}")
    out, count = [], collections.Counter()
    behind = [sf.read(f"/tmp/raw/clips/{r['id']}.flac", dtype="float32")[0] for r in rows[:80]]
    with ProcessPoolExecutor(8, initializer=_start, initargs=(behind,)) as pool, tarfile.open(R / f"voices{batch}.tar", "w") as tar:
        for r, made in zip(rows, pool.map(_copies, [(n, r["id"], batch) for n, r in enumerate(rows)], chunksize=16)):
            for c, (data, what) in enumerate(made):
                i = f"voices{batch}__{r['id']}_{c}"
                add(tar, f"voices{batch}/{i}.flac", data)
                out.append({"id": i, "file": f"voices{batch}/{i}.flac", "text": r["text"], "seconds": r["seconds"], "topic": r.get("category") or r["kind"]})
                count.update(w.split()[0] for w in what)
    (R / f"voices{batch}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"clips": len(rows), "copies": len(out), "hours": round(sum(r["seconds"] for r in out) / 3600, 1), "effects": dict(count)}


@app.function(cpu=16, memory=24576, timeout=40 * 60, max_containers=1, **common)
def hard(hours=45, copies=3):
    """Harder sound (degrade.far_away): every computer voice of batches 2 to 4 `copies` times, and `hours` of parliament clips that were still clean."""
    import random
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    import soundfile as sf
    sys.path[:0] = ["/app/tools"]
    volume.reload()
    jobs, raw = [], Path("/tmp/raw")
    raw.mkdir(exist_ok=True)
    for batch in (2, 3, 4):
        with tarfile.open(R / f"drugs{batch}.tar") as t:
            t.extractall(raw / str(batch), filter="data")
        for r in map(json.loads, (raw / f"{batch}/keep.jsonl").read_text(encoding="utf-8").splitlines()):
            jobs += [(raw / f"{batch}/clips/{r['id']}.flac", {"id": f"hard__{batch}_{r['id']}_{c}", "text": r["text"], "seconds": r["seconds"]}) for c in range(copies)]
    unpack(["short"])
    rows, left = [r for r in files_of("short")[1] if not r["noisy"] and not HALF.search(r["text"])], hours * 3600
    random.Random(6).shuffle(rows)
    for r in rows:
        if left <= 0:
            break
        left -= r["seconds"]
        jobs.append((LOCAL / r["file"], {"id": "hard__" + r["id"], "text": r["text"], "seconds": r["seconds"], "speaker": r["speaker"]}))
    behind = [sf.read(p, dtype="float32")[0] for p, _ in random.Random(7).sample(jobs, 150)]
    count, out, part = collections.Counter(), [], Path("/tmp/hard.tar")
    with ProcessPoolExecutor(16, initializer=_start, initargs=(behind,)) as pool, tarfile.open(part, "w") as tar:
        for (_, r), (data, what) in zip(jobs, pool.map(_far, [(n, p) for n, (p, _) in enumerate(jobs)], chunksize=32)):
            r["file"] = f"hard/{r['id']}.flac"
            add(tar, r["file"], data)
            out.append(r)
            count.update(w.split()[0] for w in what)
    shutil.copy(part, R / "hard.tar")
    (R / "hard.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"clips": len(out), "hours": round(sum(r["seconds"] for r in out) / 3600, 1), "parliament": sum("speaker" in r for r in out), "effects": dict(count)}


@app.function(cpu=16, memory=24576, timeout=40 * 60, max_containers=1, **common)
def speech(name, soft=3, harsh=3):
    """run2/NAME-raw.tar (keep.jsonl and clips/) becomes run2/NAME.tar: every clip clean once, `soft` times through degrade and `harsh` times through far_away."""
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    import soundfile as sf
    sys.path[:0] = ["/app/tools"]
    volume.reload()
    raw = Path("/tmp/raw")
    chosen = R / f"{name}-keep.jsonl"  # the clips are already here, in NAME-all-K.tar, and only the choice was sent
    for f in sorted(R.glob(f"{name}-all-*.tar")) if chosen.exists() else [R / f"{name}-raw.tar"]:
        with tarfile.open(f) as t:
            t.extractall(raw, filter="data")
    if chosen.exists():
        shutil.copy(chosen, raw / "keep.jsonl")
    rows = [json.loads(s) for s in (raw / "keep.jsonl").read_text(encoding="utf-8").splitlines()]
    text = " ".join(r["text"] for r in rows)
    if bad := [n for n in names() if re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", text, re.I)]:
        raise RuntimeError(f"held-back names: {bad}")
    kinds = ["clean"] + ["soft"] * soft + ["harsh"] * harsh
    jobs = [(n, c, kind, raw / f"clips/{r['id']}.flac") for n, r in enumerate(rows) for c, kind in enumerate(kinds)]
    behind = [sf.read(raw / f"clips/{r['id']}.flac", dtype="float32")[0] for r in rows[:: max(1, len(rows) // 100)]]
    out, count = [], collections.Counter()
    with ProcessPoolExecutor(16, initializer=_start, initargs=(behind,)) as pool, tarfile.open(f"/tmp/{name}.tar", "w") as tar:
        for (n, c, _, _), (data, what) in zip(jobs, pool.map(_spoil, jobs, chunksize=16)):
            i = f"{name}__{rows[n]['id']}_{c}"
            add(tar, f"{name}/{i}.flac", data)
            out.append({"id": i, "file": f"{name}/{i}.flac", "text": rows[n]["text"], "seconds": rows[n]["seconds"]})
            count.update(w.split()[0] for w in what)
    shutil.copy(f"/tmp/{name}.tar", R / f"{name}.tar")
    (R / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"clips": len(rows), "copies": len(out), "hours": round(sum(r["seconds"] for r in out) / 3600, 1), "effects": dict(count)}


@app.function(cpu=16, memory=24576, timeout=40 * 60, max_containers=1, **common)
def talkhard(hours=30):
    """Harder sound (degrade.far_away) for `hours` of the podcasts, one copy each, at most 40 minutes of a show."""
    import random
    import shutil
    from concurrent.futures import ProcessPoolExecutor

    import soundfile as sf
    sys.path[:0] = ["/app/tools"]
    volume.reload()
    unpack(["tagarela", "tagarela2"])
    rows = files_of("tagarela")[1] + files_of("tagarela2")[1]
    random.Random(8).shuffle(rows)
    used, left, jobs = collections.Counter(), hours * 3600, []
    for r in rows:
        if left <= 0:
            break
        if used[r.get("speaker")] < 40 * 60:
            used[r.get("speaker")] += r["seconds"]
            left -= r["seconds"]
            jobs.append((LOCAL / r["file"], {"id": "talkhard__" + r["id"], "text": r["text"], "seconds": r["seconds"], "speaker": r.get("speaker")}))
    behind, count, out = [sf.read(p, dtype="float32")[0] for p, _ in jobs[:150]], collections.Counter(), []
    with ProcessPoolExecutor(16, initializer=_start, initargs=(behind,)) as pool, tarfile.open("/tmp/talkhard.tar", "w") as tar:
        for (_, r), (data, what) in zip(jobs, pool.map(_far, [(n, p) for n, (p, _) in enumerate(jobs)], chunksize=32)):
            r["file"] = f"talkhard/{r['id']}.flac"
            add(tar, r["file"], data)
            out.append(r)
            count.update(w.split()[0] for w in what)
    shutil.copy("/tmp/talkhard.tar", R / "talkhard.tar")
    (R / "talkhard.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return {"clips": len(out), "shows": len(used), "hours": round(sum(r["seconds"] for r in out) / 3600, 1), "effects": dict(count)}


def _spoil(job):
    import numpy as np
    import soundfile as sf
    from degrade import degrade, far_away
    n, c, kind, path = job
    x, rng = sf.read(path, dtype="float32")[0], np.random.default_rng([n, c, 9])
    y, what = (x, ["clean"]) if kind == "clean" else (degrade if kind == "soft" else far_away)(x, rng, BEHIND, REAL)
    return flac(y), what


def _far(job):
    import numpy as np
    import soundfile as sf
    from degrade import far_away
    n, path = job
    y, what = far_away(sf.read(path, dtype="float32")[0], np.random.default_rng([n, 6]), BEHIND, REAL)
    return flac(y), what


def _start(behind):
    global BEHIND, REAL
    BEHIND, REAL = behind, recorded()


def _copies(job):
    import numpy as np
    import soundfile as sf
    from degrade import degrade
    n, i, batch = job
    x = sf.read(f"/tmp/raw/clips/{i}.flac", dtype="float32")[0]
    out = [(flac(x), ["clean"])]
    for c in range(COPIES):
        y, what = degrade(x, np.random.default_rng([n, c, batch]), BEHIND, REAL)
        out.append((flac(y), what))
    return out


SOURCES = {"falar": R1 / "falar", "drugs": R1, "short": R / "short", "voices2": R, "voices3": R, "voices4": R, "hard": R, "videos": R, "videos2": R, "videos3": R, "videos4": R, "videos5": R, "videos6": R, "pods": R, "rest": R, "midsaid": R, "hardsaid": R, "pods2": R, "talks": R, "talkhard": R, "doses": R, "tagarela": R / "tagarela", "tagarela2": R / "tagarela2"}
HALF = re.compile(r"\w/\w|\bmil e \w|\b(onze|doze|treze|catorze|quinze|deza\w{3,6}|dezoito|vinte|trinta|(quar|cinqu|sess|set|oit|nov)enta|cento|(duz|trez|quinh|(quatro|seis|sete|oito|nove)c)ent[oa]s)\b", re.I)
MINUTES = {"tagarela": 120, "tagarela2": 120, "talkhard": 60}  # most minutes of one speaker (one show); SPEAKER_MINUTES elsewhere


def files_of(source):
    """(tars, rows) of a source."""
    where = SOURCES[source]
    if source in ("drugs", "voices2", "voices3", "voices4", "hard", "videos", "videos2", "videos3", "videos4", "videos5", "videos6", "pods", "pods2", "rest", "hardsaid", "midsaid", "talks", "talkhard", "doses"):
        stem = "drugs-noisy" if source == "drugs" else source
        return [where / f"{stem}.tar"], json.loads((where / f"{stem}.json").read_text(encoding="utf-8"))
    notes = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(where.glob("*_*.json"))]  # not report.json or plan.json
    return [where / n["tar"] for n in notes], [r for n in notes for r in n["rows"]]


def unpack(sources):
    import subprocess
    LOCAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in sources:
        for t in files_of(s)[0]:
            subprocess.run(["tar", "-xf", str(t), "-C", str(LOCAL)], check=True)
    print(f"unpacked {sources} in {time.time() - t0:.0f} s", flush=True)


@app.function(cpu=8, memory=16384, timeout=20 * 60, max_containers=1, **common)
def lists(only=""):
    import random
    sys.path[:0] = ["/app/train/support"]
    from concurrent.futures import ThreadPoolExecutor

    from lhotse import CutSet, Recording, SupervisionSegment
    from v5tok import Tokenizer
    volume.reload()
    tok, out = Tokenizer(BASE / "tokenizer"), R / "lists"
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((out / "report.json").read_text(encoding="utf-8")) if (out / "report.json").exists() else {}
    for name in only.split(",") if only else SOURCES:
        if SOURCES[name] == R and not (R / f"{name}.json").exists() or not files_of(name)[1]:
            continue
        unpack([name])
        rows = files_of(name)[1]
        random.Random(2).shuffle(rows)
        used, keep, lost, seen, most = collections.Counter(), [], collections.Counter(), set(), MINUTES.get(name, SPEAKER_MINUTES) * 60
        for r in rows:
            who = r.get("speaker")
            if r["id"] in seen:
                lost["twice"] += 1
            elif name == "short" and HALF.search(r["text"]):
                lost["half-written number"] += 1
            elif 2 in tok.encode(r["text"], "pt"):
                lost["character the tokenizer does not know"] += 1
            elif who and used[who] + r["seconds"] > most:
                lost["speaker has enough"] += 1
            else:
                seen.add(r["id"])
                used[who] += r["seconds"]
                keep.append(r)

        def cut(r):
            c = Recording.from_file(LOCAL / r["file"], recording_id=r["id"]).to_cut()
            c.id = r["id"]
            c.supervisions = [SupervisionSegment(id=r["id"], recording_id=r["id"], start=0, duration=c.duration, channel=0, text=mil(r["text"]), language="pt")]
            return c

        with ThreadPoolExecutor(8) as pool:
            CutSet.from_cuts(pool.map(cut, keep)).to_file(out / f"{name}.jsonl.gz")
        hours = sum(r["seconds"] for r in keep) / 3600
        report[name] = {"clips": len(keep), "hours": round(hours, 1), "seconds_each": round(hours * 3600 / len(keep), 2), "speakers": len([u for u in used if u]),
                        "lost": dict(lost), "examples": [r["text"] for r in keep[:5]]}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return report


def mil(text):
    """1000 mg -> mil mg, 2000 mg -> 2 mil mg. The model writes one zero at a time and remembers two symbols, so after 100 it cannot tell whether
    a zero is still missing. "mil" is one symbol, and the original model and the parliament speech use it already. The engine shows digits again."""
    text = re.sub(r"(?<![\d.,])1\.?000(?![\d.,]*\d)", lambda m: "mil" if text[:m.start()].strip(' "«(') else "Mil", text)
    return re.sub(r"(?<![\d.,])(\d{1,3}?)\.?000(?= (?:mg|mcg|ml|UI|g|kg|euros|pessoas|passos|unidades|calorias)\b)", r"\1 mil", text)


@app.function(cpu=2, memory=8192, timeout=10 * 60, max_containers=1, **common)
def thousands():
    """Writes whole thousands as "mil" in every list, and makes a list of its own for doses of 100 and 1000, which the models confuse.
    That one points at clips of the computer voices, so train it together with those."""
    import gzip
    volume.reload()
    out, count = [], collections.Counter()
    for f in sorted((R / "lists").glob("*.jsonl.gz")):
        if f.name == "thousands.jsonl.gz":
            continue
        with gzip.open(f, "rt", encoding="utf-8") as g:
            cuts = [json.loads(x) for x in g]
        for c in cuts:
            s = c["supervisions"][0]
            old, s["text"] = s["text"], mil(s["text"])
            if old != s["text"]:
                count["changed in " + f.name.split(".")[0]] += 1
                if count["shown"] < 12:
                    count["shown"] += 1
                    print(old, "->", s["text"], flush=True)
            found = set(re.findall(r"(?<![\d.,])(100|[Mm]il) (?:mg|mcg|ml|UI|g)\b", s["text"]))
            if found and f.name.startswith(("voices", "hard")):
                out.append({**c, "id": "thousands__" + c["id"]})
                count.update(x.lower() for x in found)
        part = f.with_name(f.name + ".part")
        with gzip.open(part, "wt", encoding="utf-8") as g:
            g.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cuts)
        part.rename(f)
    with gzip.open(R / "lists/thousands.jsonl.gz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in out)
    seconds, file = sum(c["duration"] for c in out), R / "lists/report.json"
    report = json.loads(file.read_text(encoding="utf-8"))
    report["thousands"] = {"clips": len(out), "hours": round(seconds / 3600, 1), "seconds_each": round(seconds / len(out), 2), "with": dict(count)}
    file.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return report["thousands"]


START, END, KEEP = 1000, 5000, (0.6, 0.75, 1.0)


def start_from(soup):
    """The original weights, or an averaged checkpoint written in the same form."""
    if not soup:
        return BASE / "model.safetensors"
    import torch
    from safetensors.torch import load_file, save_file
    old, new, out = load_file(BASE / "model.safetensors"), torch.load(V / soup, map_location="cpu", weights_only=True)["model"], LOCAL / "init.safetensors"
    lost = [k for k in old if k not in new]
    if lost:
        raise SystemExit(f"{soup} lacks {len(lost)} layers, such as {lost[:3]}")
    save_file({k: new[k].to(v.dtype).clone().contiguous() for k, v in old.items()}, out)
    print(f"starting from {soup}, {len(old)} layers", flush=True)
    return out


def blend(new, keep, out):
    """keep parts of the trained weights and 1 - keep parts of the original ones; layers the original lacks stay as trained."""
    import torch
    from safetensors.torch import load_file
    c, old = torch.load(new, map_location="cpu", weights_only=True), load_file(BASE / "model.safetensors")
    c["model"] = {k: keep * v + (1 - keep) * old[k].float() if k in old and v.is_floating_point() else v for k, v in c["model"].items()}
    torch.save(c, out)


def whole(exp):
    """The checkpoints of a stopped run; the newest is removed if it was cut off while being written."""
    import torch
    found = sorted(exp.glob("checkpoint-*.pt"), key=lambda f: int(f.stem.split("-")[1]))
    while found:
        try:
            torch.load(found[-1], map_location="cpu", weights_only=False)
            break
        except Exception as e:  # noqa: BLE001
            print(f"{found[-1].name} is not whole ({type(e).__name__}); removed", flush=True)
            found.pop().unlink()
    print(f"continuing from {found[-1].name}" if found else "starting fresh", flush=True)
    return found


@app.function(gpu="A10", cpu=6, memory=20480, timeout=190 * 60, max_containers=4, **common)
def train(name, shares, end=END, extra=None, seed=42, init="", lr=0.07):
    """Train all layers, average the last four checkpoints, mix in some of the original weights, export in 6 bits.

    shares: hours of each list, e.g. {"short": 0.7, "voices2": 0.3}. extra: more trainer settings. A run that was stopped carries on where it was.
    init: an averaged checkpoint on the volume to start from, instead of the original model. lr: how big the steps are, 0.07 in rounds 1 to 8."""
    import shutil
    t0 = time.time()
    volume.reload()
    unpack([s for s in shares if s != "thousands"])  # thousands points at clips of the other lists
    report = json.loads((R / "lists/report.json").read_text(encoding="utf-8"))
    weights = {k: v / report[k]["seconds_each"] for k, v in shares.items()}  # the trainer draws clips, not hours
    mix = LOCAL / "mix.json"
    mix.write_text(json.dumps({str(R / f"lists/{k}.jsonl.gz"): round(w / sum(weights.values()), 4) for k, w in weights.items()}))
    exp = R / f"exp/{name}"
    if (exp / "soup.pt").exists():  # finished, or stopped while the model files were being written
        out = export(name)
        volume.commit()
        return {"name": name, "files": out, "note": "was already trained"}
    resume = bool(whole(exp))  # Modal may take the machine back at any time and start this function again
    exp.mkdir(parents=True, exist_ok=True)
    recipe = json.loads(Path("/app/train/recipes/zipformer_rnnt_pt.json").read_text())
    recipe["args"].update({"num-workers": 4, "seed": seed, **(extra or {})})
    config = LOCAL / "run.json"
    config.write_text(json.dumps(recipe))
    text = sh("python", "train/run.py", "--icefall-root", "/opt/icefall", "--config", config, "--exp-dir", exp, "--init", start_from(init),
              "--tok-dir", BASE / "tokenizer", "--mix", mix, "--dev", V / "data/falardev.jsonl.gz", "--langs", "en,es,it,pt", "--start-step", START, "--end-step", end,
              "--cooldown", (end - START) * 3 // 8, "--max-duration", 250, "--save-every", 250, "--lr-scale", lr, *(["--resume"] if resume else []),
              log=R / f"{name}-{int(t0)}.log", env={"V9_SPEED": "0.9,1.1:0.3"})
    volume.commit()
    (exp / "soup.tmp").unlink(missing_ok=True)
    sh("python", "train/checkpoint.py", *[exp / f"checkpoint-{end - k * 250}.pt" for k in (3, 2, 1, 0)], "--step", end, "--output", exp / "soup.tmp")
    (exp / "soup.tmp").rename(exp / "soup.pt")
    out = export(name)
    for f in exp.glob("checkpoint-*.pt"):  # 300 MB each; soup.pt stays
        f.unlink()
    volume.commit()
    dropped = [x for x in text.splitlines() if "Dropped clip" in x or "Exclude cut" in x]
    minutes = (time.time() - t0) / 60
    return {"name": name, "shares": shares, "files": out, "validation": re.findall(r"validation: loss=([\d.]+)", text), "dropped": len(dropped),
            "missing": [x[-300:] for x in text.splitlines() if "issing" in x or "nexpected" in x][:3], "minutes": round(minutes, 1), "about_usd": round(minutes / 60 * 1.43, 2)}


def export(name, keeps=KEEP):
    (R / "out").mkdir(exist_ok=True)
    out = []
    for keep in keeps:
        blend(R / f"exp/{name}/soup.pt", keep, "/tmp/blend.pt")
        tzf = R / f"out/{name}-k{round(keep * 100)}.tzf"
        sh("python", "train/support/export_tzf2.py", "/tmp/blend.pt", BASE / "tokenizer", tzf, "all=8g64,join=8,dec=8,embed=8", 16,
           env={"HEAD": str(V / "work/eou_head.pt"), "SIX_BIT": "1", "DROP_LANGS": "es,it"})
        sh("gzip", "-9", "-n", "-f", tzf)
        out.append(f"{tzf.name}.gz {Path(f'{tzf}.gz').stat().st_size / 1e6:.1f} MB")
    return out


@app.function(cpu=4, memory=8192, timeout=15 * 60, max_containers=2, **common)
def export_again(name, soup, keeps=KEEP):
    """Write the model files from an averaged checkpoint that is already on the volume."""
    import shutil
    volume.reload()
    (R / f"exp/{name}").mkdir(parents=True, exist_ok=True)
    if soup:  # one averaged checkpoint, or several separated by commas, which are averaged in equal parts
        parts = soup.split(",")
        shutil.copy(V / parts[0], R / f"exp/{name}/soup.pt")
        if len(parts) > 1:
            import torch
            got = [torch.load(V / x, map_location="cpu", weights_only=False) for x in parts]
            first = got[0]["model"]
            if any(g["model"].keys() != first.keys() for g in got):
                raise SystemExit("the checkpoints have different layers")
            for k, v in first.items():
                if v.is_floating_point():
                    got[0]["model"][k] = (sum(g["model"][k].double() for g in got) / len(got)).to(v.dtype)
            torch.save(got[0], R / f"exp/{name}/soup.pt")
    out = export(name, keeps)
    volume.commit()
    return out


@app.local_entrypoint()
def main(step: str, limit: int = 0, only: str = "", name: str = "", mix: str = "", end: int = END, extra: str = "{}", seed: int = 42, init: str = "", lr: float = 0.07, keep: str = ""):
    if step == "noise":
        print(noise.remote())
    elif step == "export":
        print(export_again.remote(name, only, [float(x) for x in keep.split(",")] if keep else KEEP))
    elif step == "train":
        print(json.dumps(train.remote(name, json.loads(mix), end, json.loads(extra), seed, init, lr), ensure_ascii=False, indent=1))
    elif step == "lists":
        print(json.dumps(lists.remote(only), ensure_ascii=False, indent=1))
    elif step == "voices":
        print(json.dumps(voices.remote(int(only or 2)), indent=1))
    elif step == "speech":
        print(json.dumps(speech.remote(only, *((1, 1) if only in ("pods", "pods2") else ())), indent=1))  # the podcasts are large: fewer copies of each clip
    elif step == "talkhard":
        print(json.dumps(talkhard.remote(), indent=1))
    elif step == "hard":
        print(json.dumps(hard.remote(), indent=1))
    elif step == "thousands":
        print(json.dumps(thousands.remote(), indent=1))
    elif step == "short":
        every = [(p, k) for p, n in SHARDS.items() for k in range(n)]
        jobs = [every[int((i + .5) * len(every) / PICK)] for i in range(PICK)][:limit or None]
        t0, total, hours, speakers, shown = time.time(), collections.Counter(), 0, collections.Counter(), 0
        for r in Cutter().shard.starmap(jobs, return_exceptions=True, order_outputs=False):
            if isinstance(r, Exception):
                print("FAILED", repr(r)[:400])
                continue
            total.update(r["count"])
            hours += sum(x["seconds"] for x in r["rows"]) / 3600
            for x in r["rows"]:
                speakers[x["speaker"]] += x["seconds"] / 60
            print(r["tar"], len(r["rows"]), "pieces", r.get("took"), "s", flush=True)
            for x in r["rows"][5:200:40] if shown < 3 else []:
                print("   ", round(x["seconds"], 1), x["sure"], x["text"][:150])
            shown += 1
        print(json.dumps(dict(total), indent=1), f"{hours:.1f} h, {sum(min(SPEAKER_MINUTES, m) for m in speakers.values()) / 60:.1f} h at {SPEAKER_MINUTES} min a speaker, "
              f"{len(speakers)} speakers, {time.time() - t0:.0f} s")
    else:
        raise SystemExit("--step noise, short, voices, speech, hard, thousands, lists or train")
