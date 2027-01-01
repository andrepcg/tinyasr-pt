"""Round 2 speech on Modal: TAGARELA podcasts for training, camoes_SI interviews as a test. Nothing passes through this computer.

    modal run cloud/tagarela.py --step camoes              the test set: run2/camoes/ref.jsonl and wav/
    modal run cloud/tagarela.py --step choose              read the labels of all files and choose about 10 GB
    modal run cloud/tagarela.py --step make --limit 1      one file from start to end, to measure
    modal run --detach cloud/tagarela.py --step make       the rest
    modal run cloud/tagarela.py --step look                40 random pairs of texts

The first 21.5 hours are finished in run2/tagarela and are only read now. This version makes the second part, in run2/tagarela2.

Both sets have non-commercial licences (CC BY-NC-SA, CC BY-NC): owner only, never an ancestor of a released model.
camoes_SI is TEST ONLY. TAGARELA's own texts descend from a service our rules exclude, so they are only a second opinion:
the training text is always Whisper's.

Spending: every step first adds up what was spent (run2/tagarela2/cost) and refuses to start if its worst case, every
call running until its time limit, could pass LIMIT_USD. No step is retried.
"""
import collections
import io
import json
import random
import re
import sys
import tarfile
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke import V, volume  # noqa: E402

TAGARELA, CAMOES = "a66648fc49383e4803d0c9b9fa4998c3bcc35dc7", "e8846f87c543f990ee87c714285fa836072e1714"
WHISPER = "openai/whisper-large-v3"
FILES, BUDGET_GB, LIMIT_USD = 1764, 14.8, 2.5
RAW_HOURS, HOURS = 4.0, 2.0  # of one show: before and after the checks
SHORT, LONG, NOISY, MAX_WER, MIN_LOGPROB = 1.5, 20.0, 0.4, 0.10, -0.45
R, OLD, C = V / "run2/tagarela2", V / "run2/tagarela", V / "run2/camoes"
HELD = Path(__file__).resolve().parents[1] / "drug-names/held-back.txt"

app = modal.App("tinyasr-tagarela")
img = (
    modal.Image.debian_slim(python_version="3.12").apt_install("libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("numpy", "soundfile", "pyarrow", "huggingface_hub>=0.30,<1", "transformers==4.56.2", "accelerate")
    .env({"PYTHONUTF8": "1"})
    .add_local_dir(Path(__file__).resolve().parents[1] / "tools", "/app/tools", ignore=["**/__pycache__"])
    .add_local_python_source("smoke"))
if modal.is_local():
    img = img.add_local_file(HELD, "/app/held-back.txt")
common = dict(image=img, volumes={str(V): volume}, retries=0)
# worst case of each call: containers at once, minutes, USD per hour (list prices of 2026-12-30, rounded up)
WORST = {"index": (4, 10, .10), "fetch": (4, 2, .20), "hear": (2, 26, 1.60), "finish": (1, 10, .60), "camoes": (1, 15, .20)}


def limits(name):
    return dict(max_containers=WORST[name][0], timeout=WORST[name][1] * 60)


class paid:
    """Writes what a container cost, also when it fails."""
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()

    def __exit__(self, *_):
        f = R / f"cost/{self.name}-{time.time_ns()}.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        s = time.time() - self.t + 20  # 20 s to start and stop
        f.write_text(json.dumps({"step": self.name, "seconds": round(s), "usd": round(s / 3600 * WORST[self.name][2], 4)}))
        volume.commit()


@app.function(cpu=.25, memory=512, timeout=120, max_containers=1, **common)
def spent():
    volume.reload()
    total = collections.Counter()
    for f in (R / "cost").glob("*.json"):
        r = json.loads(f.read_text())
        total[r["step"]] += r["usd"]
    return dict(total)


def allow(**calls):
    """calls: how often each function will be called."""
    now = sum(spent.remote().values())
    worst = sum(n * WORST[s][1] / 60 * WORST[s][2] for s, n in calls.items())
    print(f"spent so far about ${now:.2f}; this step can cost at most ${worst:.2f}")
    if now + worst > LIMIT_USD:
        raise SystemExit(f"stopped: this could pass ${LIMIT_USD}")


def url(k):
    return f"datasets/freds0/TAGARELA@{TAGARELA}/data/train-{k:05d}-of-{FILES:05d}.parquet"


PATH = re.compile(r"show_(\w+)/(\w{22})_\w+?_([\d.]+)_([\d.]+)-(\d+)(?:_SPEAKER_\d+_(\d+)_(\d+))?\.\w+$")


def parse(path):
    """show, piece of an episode, seconds or None. The set holds some shows twice, cut in two ways; the piece tells."""
    m = PATH.search(path)
    if not m:
        return None
    return m[1], (m[2], m[3], m[4], m[5]), (int(m[7]) - int(m[6])) / 1000 if m[7] else None, bool(m[7])


# ---------------------------------------------------------------- choosing

@app.function(cpu=1, memory=4096, **limits("index"), **common)
def index(ks):
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    with paid("index"):
        fs = HfFileSystem(token=False)
        read = [0]

        def one(k):
            for again in range(4):
                try:
                    f = fs.open(url(k), block_size=2**16, cache_type="none")
                    p = pq.ParquetFile(f, pre_buffer=True)
                    accent = p.read(columns=["accent"], use_threads=False)["accent"].to_pylist()
                    share = accent.count("pt-pt") / len(accent)
                    pieces = {}
                    if share >= .1:
                        for i, path in enumerate(p.read(columns=["path"], use_threads=False)["path"].to_pylist()):
                            if accent[i] == "pt-pt" and (x := parse(path)):
                                pieces.setdefault(x[0], []).append([i, *x[1], x[2], x[3]])
                        read[0] += 250_000
                    return {"k": k, "size": f.size, "clips": len(accent), "ptpt": accent.count("pt-pt"), "shows": pieces}
                except Exception as e:  # mostly the site's request limit
                    error = e
                    time.sleep(20 * (again + 1))
            return {"k": k, "error": repr(error)[:200]}

        with ThreadPoolExecutor(4) as pool:
            out = list(pool.map(one, ks))
        (R / "index").mkdir(parents=True, exist_ok=True)
        (R / f"index/{ks[0]:05d}.json").write_text(json.dumps(out))
        return {"files": len(out), "failed": sum("error" in x for x in out), "read_mb": read[0] / 1e6}


@app.function(cpu=1, memory=8192, **limits("index"), **common)
def choose():
    """Greedy: the file that adds most hours per GB, where the first hours of a show count most and hours above its limit nothing.

    New shows, and shows of the first part of which much was kept. No episode of the first part comes again, however it is cut."""
    with paid("index"):
        volume.reload()
        files = {x["k"]: x for f in sorted((OLD / "index").glob("*.json")) for x in json.loads(f.read_text()) if "error" not in x}
        old, seen_ep = collections.defaultdict(lambda: [0, 0, False]), set()
        for f in (OLD / "checked").glob("*.json"):
            for r in json.loads(f.read_text(encoding="utf-8")):
                seen_ep.add(r["episode"])
                o = old[r["show"]]
                o[0] += r["seconds"] / 3600
                o[1] += r["seconds"] / 3600 * bool(r["text"])
                o[2] |= r["why"] == "show looks Brazilian"
        good = {s for s, (raw, kept, br) in old.items() if not br and kept >= .1 and kept / raw >= .4}
        cap = {s: (HOURS / (old[s][1] / old[s][0]) if s in good else 0 if s in old else RAW_HOURS) for x in files.values() for s in x["shows"]}
        table = {}
        for k, x in files.items():
            parts = collections.Counter(tuple(c[1:4]) for cs in x["shows"].values() for c in cs)
            table[k] = {}
            for show, cs in x["shows"].items():
                if not cap[show]:
                    continue
                table[k][show] = {}
                for i, ep, a, b, n, sec, cut in cs:
                    sec = sec if sec is not None else (float(b) - float(a)) / parts[(ep, a, b)]
                    if ep not in seen_ep and (SHORT <= sec <= LONG or not cut):
                        table[k][show].setdefault((ep, a, b, n), []).append((i, min(sec, LONG), cut))
        whole = collections.Counter()
        for t in table.values():
            for s, ps in t.items():
                whole[s] += sum(x for cs in ps.values() for _, x, _ in cs) / 3600
        seen, have, chosen, used = set(), collections.Counter(), [], 0.0

        def new(k):
            return {s: sum(t for p, cs in ps.items() if p not in seen for _, t, _ in cs) / 3600 for s, ps in table[k].items()}

        def worth(s, h):
            base = old[s][0] if s in good else 0
            return (base + min(h, cap[s])) ** .5 - base ** .5

        while True:
            best, gain = None, 0
            for k in table:
                gb = files[k]["size"] / 1e9
                if k in chosen or used + gb > BUDGET_GB:
                    continue
                g = sum(worth(s, have[s] + h) - worth(s, have[s]) for s, h in new(k).items()) / gb
                if g > gain:
                    best, gain = k, g
            if best is None:
                break
            for s, h in new(best).items():
                have[s] += h
            seen.update(p for ps in table[best].values() for p in ps)
            chosen.append(best)
            used += files[best]["size"] / 1e9
        # which clips: whole episodes in random order until the show has enough; a piece found in two files counts once
        rng, taken, plan, repeats = random.Random(2), set(), {k: [] for k in chosen}, 0
        shows = collections.defaultdict(lambda: collections.defaultdict(list))
        for k in chosen:
            for s, ps in table[k].items():
                for p, cs in ps.items():
                    if p in taken:
                        repeats += len(cs)
                        continue
                    taken.add(p)
                    shows[s][p[0]] += [(k, i, t) for i, t, _ in cs]
        for s, eps in sorted(shows.items()):
            seconds, order = 0, sorted(eps)
            rng.shuffle(order)
            for k, i, t in (c for ep in order for c in eps[ep]):
                if seconds < cap[s] * 3600:
                    plan[k].append(i)
                    seconds += t
        R.mkdir(parents=True, exist_ok=True)
        (R / "plan.json").write_text(json.dumps({"order": chosen, "clips": plan}))
        volume.commit()
        hours = {s: min(h, cap[s]) for s, h in have.items() if h}
        return {"files_read": len(files), "old_shows": len(old), "good_old_shows": len(good), "chosen": len(chosen), "gb": round(used, 2), "shows": len(shows),
                "raw_hours_new_shows": round(sum(h for s, h in hours.items() if s not in good), 1), "raw_hours_good_shows": round(sum(h for s, h in hours.items() if s in good), 1),
                "all_new_shows": len([s for s in whole if s not in good]), "all_new_hours": round(sum(h for s, h in whole.items() if s not in good)),
                "clips": sum(map(len, plan.values())), "repeats_dropped": repeats, "per_file": str([(k, round(files[k]["size"] / 1e9, 2), len(plan[k])) for k in chosen])}


# ---------------------------------------------------------------- text rules

BRAZIL = re.compile(r"\b(cê|cês|né|pra|pro|pras|pros|tá|tô|tava|tavam|vocês? (?:está|é) \w+ndo|(?:est|and|fic|vou|vai|vão|vamos|continu)\w* (?!quando|lindo|vindo)\w{2,}(?:ando|endo|indo)|celular|ônibus|trem|"
                    r"banheiro|geladeira|usuários?|planejamento|esportes?|esportiv\w+|galera|moleque|bebê|econômic\w+|acadêmic\w+|gênero|Antônio|prêmio|quilômetros?|"
                    r"fenômeno|polêmic\w+|eletrônic\w+|tênis|ideia legal|que legal|muito legal|cadastro|a gente vai|registro|contato|fato|equipe|controles?|diretoria|porcentage(m|ns))\b", re.I)
PORTUGAL = re.compile(r"\b((?:est|and|fic|continu)\w* a \w+[aeiô]r|pá|malta|fixe|giro|gajo|equipa|contacto|facto|registo|telemóvel|autocarro|comboio|connosco|convosco|se calhar|"
                      r"económic\w+|género|António|prémio|miúdos?|tu \w+s)\b", re.I)
NOT_SPEECH = re.compile(r"[♪♫\[\]()<>{}*#@=]|legendas|amara\.org|subscrev|obrigad[oa] por assistir|www\.|\.com\b|https?:", re.I)
WORDS = {3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 9: "nove", 10: "dez", 0: "zero"}
UNIT = re.compile(r"\s?(?:mg|g|mcg|ml|kg|km|cm|mm|l|h|min|mil|milh\w+)\b|\s?%", re.I)


def held_back():
    names = [s.removesuffix(" *").strip() for s in Path("/app/held-back.txt").read_text(encoding="utf-8").splitlines() if s and s[0] != "#"]
    return re.compile(r"(?<!\w)(" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I)


def tidy(text):
    """Whisper's text in our written style, or None if the right form of a number or a mark is unclear."""
    t = " ".join(text.replace("…", "...").split())
    t = re.sub(r"^(?:- |\.\.\. ?|, )", "", t)
    t = re.sub(r"[ ,]*\.\.\.$", "", t)
    if " - " in t or "..." in t or '"' in t or re.search(r"[^\w\s.,;:?!%«»'’-]", t):
        return None
    t = t.replace("’", "'")

    def small(m):
        n, before, after = int(m[0]), t[:m.start()], t[m.end():]
        if UNIT.match(after) or re.search(r"\d\s$", before) or re.match(r"\s\d", after):
            raise ValueError
        if re.search(r"(?:^|\s)(?!E |O |A |Os |As |São |Há |Mas )[A-ZÁÉÍÓÚÂÊÔ]\w*\s$", before) and not re.search(r"(?:^|[.?!]\s)\w+\s$", before):
            raise ValueError  # the number of a title or a name: Diablo 4
        if n not in WORDS:
            raise ValueError  # 1 and 2 are masculine or feminine
        return WORDS[n]

    if re.search(r"\d[.:hªº/]\d|\d[ªºh]\b|\d \d|[A-Za-zÀ-ÿ]\d|\d[A-Za-zÀ-ÿ]|\d-|-\d|\b0\d|\d{5}", t):
        return None
    try:
        t = re.sub(r"(?<![\d,])\d(?![\d,]\d|\d)|(?<![\d,])10(?![\d,]\d|\d)", small, t)
    except ValueError:
        return None
    return t[:1].upper() + t[1:] if re.match(r"(?:três|quatro|cinco|seis|sete|oito|nove|dez|zero)\b", t) else t


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


SMALL = set("a o as os um uma uns umas de do da dos das em no na nos nas à ao e ou que é se me te lhe eu tu ele ela eles elas nós isso isto já só lá cá aí aqui também mas porque por para com "
            "pronto portanto então assim tipo ah ai oh hum hã eh pá epá ok bem bom olha pois sim depois mesmo".split())
NEAR = [{"este", "esse"}, {"esta", "essa"}, {"isto", "isso"}, {"estes", "esses"}, {"estas", "essas"}, {"que", "porque"}, {"a", "à"}, {"o", "ao"}, {"de", "do"}, {"de", "da"}]
LOOSE_WER, LOOSE_LOGPROB = 0.25, -0.35


def only_small(a, b):
    """The texts differ only in small words or fillers that one of them left out, or in two forms of the same small word. "não" is not a small word."""
    n, m = len(a), len(b)
    ok = [[False] * (m + 1) for _ in range(n + 1)]
    ok[0][0] = True
    for i in range(n + 1):
        for j in range(m + 1):
            ok[i][j] |= bool(i and ok[i - 1][j] and a[i - 1] in SMALL or j and ok[i][j - 1] and b[j - 1] in SMALL
                             or i and j and ok[i - 1][j - 1] and (a[i - 1] == b[j - 1] or {a[i - 1], b[j - 1]} in NEAR))
    return ok[n][m]


def shaky(whisper, given, logprob, normalise):
    """The clip passes only because of the looser rule."""
    a, b = normalise(whisper), normalise(given)
    d, most = distance(a, b), max(len(a), len(b))
    return MAX_WER * most < d


def useless(given, seconds, held):
    """Sure to fail the checks whatever Whisper hears: not worth the graphics card."""
    n = len(given.split())
    return ("Brazilian or careless spelling" if BRAZIL.search(given) else "music, caption or marks" if NOT_SPEECH.search(given) else "held-back name" if held.search(given)
            else "words do not fit the length" if not .35 <= n / seconds <= 8 else "")


def brazilian_shows(marks):
    return {s for s, (br, pt) in marks.items() if br >= 5 and br > pt}


def count_marks(pairs):
    marks = collections.defaultdict(lambda: [0, 0])
    for show, text in pairs:
        marks[show][0] += len(BRAZIL.findall(text))
        marks[show][1] += len(PORTUGAL.findall(text))
    return marks


def judge(whisper, given, logprob, seconds, held, big, normalise, modern):
    """(text to train on, "") or (None, reason)."""
    a, b = normalise(whisper), normalise(given)
    if not a or not b:
        return None, "no words"
    if NOT_SPEECH.search(whisper) or NOT_SPEECH.search(given):
        return None, "music, caption or marks"
    if any(a[i] == a[i + 1] == a[i + 2] == a[i + 3] for i in range(len(a) - 3)) or max(collections.Counter(zip(a, a[1:], a[2:])).values(), default=0) > 2:
        return None, "repetition"
    if logprob < MIN_LOGPROB:
        return None, "low confidence"
    if not .5 <= len(a) / seconds <= 6.5:
        return None, "words do not fit the length"
    d, most = distance(a, b), max(len(a), len(b))
    if d > MAX_WER * most and not (d <= LOOSE_WER * most and len(a) >= 4 and logprob >= LOOSE_LOGPROB and only_small(a, b)):
        return None, "texts disagree"
    if BRAZIL.search(whisper) or BRAZIL.search(given):
        return None, "Brazilian or careless spelling"
    if any(modern(w) != w for w in re.findall(r"[^\W\d_]+", whisper.lower()) if not w.endswith("ámos")):
        return None, "old spelling"  # also Brazilian: perspectiva
    if held.search(whisper) or held.search(given):
        return None, "held-back name"
    if big.search(whisper):
        return None, "number words above ten"
    text = tidy(whisper)
    return (text, "") if text else (None, "unclear number or mark")


# ---------------------------------------------------------------- sound

def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


@app.function(cpu=2, memory=8192, **limits("fetch"), **common)
def fetch(k, clips):
    """Only the chosen clips of one file, as they are, kept on the volume so that the checks can be repeated for free."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    with paid("fetch"):
        out = R / f"raw/{k:05d}.tar"
        if out.with_suffix(".json").exists():
            return json.loads(out.with_suffix(".json").read_text())["info"]
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        f = hf_hub_download("freds0/TAGARELA", url(k).split("/", 3)[3], repo_type="dataset", revision=TAGARELA, token=False, local_dir="/tmp/hf")
        t1, want, rows, at, count = time.time(), set(clips), [], 0, collections.Counter()
        p = pq.ParquetFile(f)
        with tarfile.open(f"/tmp/{k}.tar", "w") as tar:
            for batch in p.iter_batches(256, columns=["audio", "path", "sentence", "accent"]):
                here = [i for i in range(len(batch)) if at + i in want]
                for r in (batch.take(here).to_pylist() if here else []):
                    x = parse(r["path"])
                    data = r["audio"]["bytes"]
                    s = sf.info(io.BytesIO(data))
                    given = " ".join((r["sentence"] or "").split())
                    why = ("not pt-PT" if r["accent"] != "pt-pt" else "not 16 kHz mono" if (s.samplerate, s.channels) != (16000, 1)
                           else "too short or too long" if not SHORT <= s.duration <= LONG else "no text" if not given else "")
                    if why:
                        count[why] += 1
                        continue
                    i = f"tagarela2__{k:05d}_{len(rows):04d}"
                    add(tar, f"{i}.flac", data)
                    rows.append({"id": i, "show": x[0], "episode": x[1][0], "at": x[1][1], "given": given, "seconds": s.duration})
                at += len(batch)
        import shutil
        shutil.copy(f"/tmp/{k}.tar", out)
        info = {"k": k, "gb": Path(f).stat().st_size / 1e9, "clips": len(rows), "hours": sum(r["seconds"] for r in rows) / 3600, "shows": len({r["show"] for r in rows}),
                "download_s": round(t1 - t0), "seconds": round(time.time() - t0), "count": dict(count)}
        out.with_suffix(".json").write_text(json.dumps({"info": info, "rows": rows}, ensure_ascii=False), encoding="utf-8")
        volume.commit()
        return info


@app.function(gpu="A10", cpu=4, memory=16384, **limits("hear"), **common)
def hear(ks, until):
    """Whisper large v3 on the raw clips that can still pass, with how sure it is. until: when to be done, also for a container that Modal started again."""
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    with paid("hear"):
        t0 = time.time()
        if t0 > until - 300:
            return "too late"
        volume.reload()
        held = held_back()
        brazilian = brazilian_shows(count_marks((r["show"], r["given"]) for f in (R / "raw").glob("*.json") for r in json.loads(f.read_text(encoding="utf-8"))["rows"]))
        proc = WhisperProcessor.from_pretrained(WHISPER, token=False)
        model = WhisperForConditionalGeneration.from_pretrained(WHISPER, torch_dtype=torch.float16, attn_implementation="sdpa", token=False).to("cuda").eval()
        loaded, info = time.time() - t0, []
        config, words = model.generation_config, proc.tokenizer.convert_tokens_to_ids
        prompt = [words(x) for x in ("<|startoftranscript|>", "<|pt|>", "<|transcribe|>", "<|notimestamps|>")]
        end = words("<|endoftext|>")

        def greedy(feats, most):
            """Most likely words for a batch, and the mean log probability. The library's own loop keeps everything twice and ran out of memory."""
            sound = model.model.encoder(feats)
            ids, cache, made = torch.tensor([prompt] * len(feats), device="cuda"), None, []
            done, total, n = torch.zeros(len(feats), dtype=torch.bool, device="cuda"), torch.zeros(len(feats), device="cuda"), torch.zeros(len(feats), device="cuda")
            for step in range(most):
                o = model(encoder_outputs=sound, decoder_input_ids=ids, past_key_values=cache, use_cache=True)
                cache, logits = o.past_key_values, o.logits[:, -1].float()
                logits[:, config.suppress_tokens] = -torch.inf
                logits[:, end + 1:] = -torch.inf  # languages, tasks, times
                if step == 0:
                    logits[:, config.begin_suppress_tokens] = -torch.inf
                best, token = torch.log_softmax(logits, -1).max(-1)
                token = token.masked_fill(done, end)
                total += best * ~done
                n += ~done
                done |= token == end
                made.append(token)
                ids = token[:, None]
                if step % 8 == 7 and done.all():
                    break
            return torch.stack(made, 1), total / n

        for k in ks:
            out = R / f"heard/{k:05d}.json"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            t1 = time.time()
            rows = json.loads((R / f"raw/{k:05d}.json").read_text(encoding="utf-8"))["rows"]
            rows = [r for r in rows if r["show"] not in brazilian and not useless(r["given"], r["seconds"], held)]
            with tarfile.open(R / f"raw/{k:05d}.tar") as tar:
                sound = {m.name[:-5]: tar.extractfile(m).read() for m in tar}
            rows.sort(key=lambda r: r["seconds"])
            batches = [rows[i:i + 40] for i in range(0, len(rows), 40)]

            def load(batch):
                xs = [sf.read(io.BytesIO(sound[r["id"]]), dtype="float32")[0] for r in batch]
                return batch, proc.feature_extractor(xs, sampling_rate=16000, return_tensors="pt", device="cpu").input_features

            heard = {}
            with ThreadPoolExecutor(3) as pool, torch.inference_mode():
                for batch, feats in pool.map(load, batches):
                    made, mean = greedy(feats.to("cuda", torch.float16), int(20 + batch[-1]["seconds"] * 9))
                    for r, text, p in zip(batch, proc.batch_decode(made, skip_special_tokens=True), mean.tolist(), strict=True):
                        heard[r["id"]] = [" ".join(text.split()), round(p, 3)]
            out.write_text(json.dumps(heard, ensure_ascii=False), encoding="utf-8")
            volume.commit()
            info.append({"k": k, "clips": len(rows), "audio_h": round(sum(r["seconds"] for r in rows) / 3600, 2), "seconds": round(time.time() - t1)})
            print(info[-1], flush=True)
            if time.time() > until - 330:
                print("stopping before the time limit; run the step again for the rest", flush=True)
                break
        return {"load_s": round(loaded), "files": info}


def _spoil(job):
    import numpy as np
    import soundfile as sf
    sys.path[:0] = ["/app/tools"]
    from degrade import degrade
    data, seed, behind = job
    y = degrade(sf.read(io.BytesIO(data), dtype="float32")[0], np.random.default_rng(seed), [sf.read(io.BytesIO(b), dtype="float32")[0] for b in behind])[0]
    b = io.BytesIO()
    sf.write(b, np.clip(y, -1, 1), 16000, format="FLAC", subtype="PCM_16")
    return b.getvalue()


@app.function(cpu=8, memory=16384, **limits("finish"), **common)
def finish(fresh=False):
    """Check every text, at most HOURS of each show, spoil NOISY of the clips, and store them like first_run.py's shard().

    Clips of the first part that pass only by the looser rule come too, as files tagarela2_oldKKKKK.
    Files made earlier stay exactly as they are, because a training may be reading them; fresh=True makes all again."""
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    sys.path[:0] = ["/app/tools/score"]
    from ptnorm import modern_spelling, normalise
    with paid("finish"):
        volume.reload()
        held, count, files, good = held_back(), collections.defaultdict(collections.Counter), {}, collections.defaultdict(list)
        big = re.compile(r"\b(onze|doze|treze|[qc]uatorze|catorze|quinze|dez[ae]ss[ae]is|dez[ae]ssete|dezoito|dez[ae]nove|vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta"
                         r"|noventa|cem|cento|\w+(centos|centas)|duzent[oa]s|trezent[oa]s|quinhent[oa]s|mil|milhão|milhões|milhares|bilhões)\b", re.I)
        old_kept = {r["id"]: r["text"] for x in OLD.glob("tagarela_*.json") for r in json.loads(x.read_text(encoding="utf-8"))["rows"]}
        heard_by, given_by, bad = [], [], set()
        for x in sorted((OLD / "checked").glob("*.json")):
            rows = json.loads(x.read_text(encoding="utf-8"))
            bad |= {r["show"] for r in rows if r["why"] == "show looks Brazilian"}
            heard_by += [(r["show"], r["whisper"]) for r in rows]
            files["old" + x.stem] = [r for r in rows if r["why"] == "texts disagree"]
        for x in sorted((R / "heard").glob("*.json")):
            heard = json.loads(x.read_text(encoding="utf-8"))
            files[x.stem] = json.loads((R / f"raw/{x.name}").read_text(encoding="utf-8"))["rows"]
            for r in files[x.stem]:
                r["whisper"], r["logprob"] = heard.get(r["id"], (None, None))
                heard_by.append((r["show"], r["whisper"] or r["given"]))
                given_by.append((r["show"], r["given"]))
        brazilian = bad | brazilian_shows(count_marks(heard_by)) | brazilian_shows(count_marks(given_by))
        long = {t for t in old_kept.values() if len(t.split()) >= 8}  # the same long sentence is an opening or an advert
        said, before = set(), {}
        for f in sorted(R.glob("tagarela2_*.json")):
            if fresh:  # only this script's own earlier result
                f.with_suffix(".tar").unlink()
                f.unlink()
            else:
                before[f.stem.split("_")[1]] = json.loads(f.read_text(encoding="utf-8"))
        old = [r for x in before.values() for r in x["rows"]]
        stored = {r["id"]: r["text"] for r in old}
        for k, rows in sorted(files.items(), key=lambda x: x[0] not in before):  # earlier files first, with the texts they were stored with
            for r in rows:
                if k in before:
                    r["text"] = stored.get(r["id"])
                    if r["text"]:
                        said.add((r["episode"], r["text"]))
                    continue
                text, why = (None, "show looks Brazilian") if r["show"] in brazilian else (None, useless(r["given"], r["seconds"], held) or "not heard") if r["whisper"] is None else judge(r["whisper"], r["given"], r["logprob"], r["seconds"], held, big, normalise, modern_spelling)
                if text and ((r["episode"], text) in said or text in long):
                    text, why = None, "same words twice"
                r["loose"] = bool(text) and shaky(r["whisper"], r["given"], r["logprob"], normalise)
                if text and len(text.split()) >= 8:
                    long.add(text)
                r["text"], r["why"] = text, why
                if text:
                    said.add((r["episode"], text))
                    good[r["show"]].append(r)
                else:
                    count[k][why] += 1
        keep = {r["id"] for r in old}
        for s, rows in sorted(good.items()):
            random.Random(s).shuffle(rows)
            used = sum(r["seconds"] for r in old if r["speaker"] == s)
            for r in rows:
                if used + r["seconds"] <= HOURS * 3600:
                    keep.add(r["id"])
                    used += r["seconds"]
        (R / "checked").mkdir(exist_ok=True)
        with ProcessPoolExecutor(8) as pool:
            for k, rows in files.items():
                if k in before:
                    count[k] = collections.Counter(before[k]["count"])
                    continue
                (R / f"checked/{k}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                rows, name = [r for r in rows if r["id"] in keep], f"tagarela2_{k}"
                with tarfile.open((OLD if k[:3] == "old" else R) / f"raw/{k.removeprefix('old')}.tar") as tar:
                    sound = {m.name[:-5]: tar.extractfile(m).read() for m in tar}
                rng = np.random.default_rng([20261231, int(k.removeprefix("old")), k[:3] == "old"])
                noisy = [bool(x) for x in rng.random(len(rows)) < NOISY]
                ids = list(sound)
                jobs = [(sound[r["id"]], [int(k.removeprefix("old")), n, 2], [sound[ids[int(j)]] for j in rng.integers(len(ids), size=6)]) for n, r in enumerate(rows) if noisy[n]]
                made, out = pool.map(_spoil, jobs, chunksize=8), []
                with tarfile.open(f"/tmp/{name}.tar", "w") as tar:
                    for r, n in zip(rows, noisy):
                        add(tar, f"tagarela2/{r['id']}.flac", next(made) if n else sound[r["id"]])
                        out.append({"id": r["id"], "file": f"tagarela2/{r['id']}.flac", "text": r["text"], "speaker": r["show"], "seconds": r["seconds"], "noisy": n, "loose": r["loose"], "terms": "restricted"})
                import shutil
                shutil.copy(f"/tmp/{name}.tar", R / f"{name}.tar")
                count[k]["kept"] = len(out)
                count[k]["show has enough"] = sum(bool(r["text"]) for r in files[k]) - len(out)
                (R / f"{name}.json").write_text(json.dumps({"tar": f"{name}.tar", "terms": "restricted", "rows": out, "count": dict(count[k])}, ensure_ascii=False), encoding="utf-8")
        volume.commit()
        total = sum((c for k, c in count.items() if k[:3] != "old"), collections.Counter())
        kept = [r for rows in files.values() for r in rows if r["id"] in keep]
        by = collections.Counter()
        for r in kept:
            by[r["show"]] += r["seconds"] / 3600
        raw = [r for k, rows in files.items() if k[:3] != "old" for r in rows]
        loose, first = [r for x in R.glob("tagarela2_*.json") for r in json.loads(x.read_text(encoding="utf-8"))["rows"] if r["loose"]], {r["show"] for x in (OLD / "checked").glob("*.json") for r in json.loads(x.read_text(encoding="utf-8"))}
        report = {"files": len(files), "raw_clips": len(raw), "raw_hours": round(sum(r["seconds"] for r in raw) / 3600, 2), "kept_clips": len(kept),
                  "kept_hours": round(sum(by.values()), 2), "loose_clips": len(loose), "loose_hours": round(sum(r["seconds"] for r in loose) / 3600, 2),
                  "hours_from_first_part": round(sum(r["seconds"] for k, rows in files.items() if k[:3] == "old" for r in rows if r["id"] in keep) / 3600, 2),
                  "new_shows": len([s for s in by if s not in first]), "new_show_hours": round(sum(h for s, h in by.items() if s not in first), 2),
                  "twice": len({r["id"] for r in kept} & set(old_kept)) + len(kept) - len({r["id"] for r in kept}),
                  "episodes_twice": len({r["episode"] for r in raw} & {r["episode"] for x in (OLD / "raw").glob("*.json") for r in json.loads(x.read_text(encoding="utf-8"))["rows"]}), "shows": len(by), "raw_shows": len({r["show"] for r in raw}), "biggest_shows_h": [round(h, 2) for _, h in by.most_common(8)],
                  "episodes": len({r["episode"] for r in kept}), "seconds_quartiles": [round(float(x), 1) for x in np.percentile([r["seconds"] for r in kept] or [0], [5, 25, 50, 75, 95])],
                  "clips_with_digits": sum(bool(re.search(r"\d", r["text"])) for r in kept), "brazilian_shows": len(brazilian), "count": dict(total)}
        (R / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        volume.commit()
        return report


@app.function(cpu=1, memory=2048, timeout=300, max_containers=1, **common)
def look(n, seed, loose=False):
    volume.reload()
    rows = [r for f in sorted((R / "checked").glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    kept = {r["id"] for f in R.glob("tagarela2_*.json") for r in json.loads(f.read_text(encoding="utf-8"))["rows"] if r["loose"] or not loose}
    rng = random.Random(seed)
    lost = collections.defaultdict(list)
    for r in rows:
        if r["whisper"] and not r["text"]:
            lost[r["why"]].append(r)
    return rng.sample([r for r in rows if r["id"] in kept], min(n, len(kept))), {w: rng.sample(v, min(5, len(v))) for w, v in lost.items()}


# ---------------------------------------------------------------- the test set

ANNOTATION = re.compile(r"<[^>]*>|\[[^\]]*\]|\([^)]*\)|\{[^}]*\}")


@app.function(cpu=2, memory=8192, **limits("camoes"), **common)
def camoes(minutes, seed):
    import wave

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    with paid("camoes"):
        rows, odd, count = [], collections.Counter(), collections.Counter()
        for n in range(3):
            f = hf_hub_download("inesc-id/camoes_SI", f"data/test-{n:05d}-of-00003.parquet", repo_type="dataset", revision=CAMOES, token=False)
            at = 0
            for batch in pq.ParquetFile(f).iter_batches(256, columns=["audio", "wrd", "speaker_id", "dataset", "age", "sex"]):
                for r in batch.to_pylist():
                    raw = r["wrd"] or ""
                    odd.update(c for c in raw if not re.match(r"[\w\s]", c))
                    odd.update("broken word: x-" for _ in re.findall(r"\w-(?=\s|$)", raw))
                    odd.update("in brackets: " + m for m in ANNOTATION.findall(raw))
                    text = ANNOTATION.sub(" ", raw)
                    text = " ".join(re.sub(r"\S+-(?=\s|$)|(?<=\s)-\S+", " ", text).replace("…", " ").replace("...", " ").split())  # words broken off are left out
                    text = re.sub(r"\s+([?!.,;:])", r"\1", " ".join(re.sub("[“”«»]", "", text).split()))
                    s = sf.info(io.BytesIO(r["audio"]["bytes"]))
                    words = re.findall(r"\w+", text)
                    why = ("shorter than 2 s or longer than 30 s" if not 2 <= s.duration <= 30 else "fewer than 3 words" if len(words) < 3 else "word broken off" if re.search(r"\w-(?=\s|$)|&", raw)
                           else "unintelligible mark" if re.search(r"\b(xxx|yyy|hhh|x{2,})\b", raw, re.I) else "")
                    count[why or "usable"] += 1
                    if not why:
                        rows.append({"id": f"camoes_{n}_{at:05d}", "text": text, "speaker": r["speaker_id"], "part": r["dataset"], "age": r["age"], "sex": r["sex"],
                                     "seconds": round(s.duration, 2), "raw": raw, "data": r["audio"]["bytes"]})
                    at += 1
        people = collections.defaultdict(list)
        for r in rows:
            people[(r["part"], r["speaker"])].append(r)
        rng = random.Random(seed)
        for p in sorted(people):
            rng.shuffle(people[p])
        taken, used = [], collections.Counter()
        while sum(used.values()) < minutes * 60 and any(people.values()):  # always the speaker with the least so far
            p = min((q for q in sorted(people) if people[q]), key=lambda q: used[q])
            r = people[p].pop()
            taken.append(r)
            used[p] += r["seconds"]
        (C / "wav").mkdir(parents=True, exist_ok=True)
        for old in (C / "wav").glob("*.wav"):
            old.unlink()
        lines = []
        for r in sorted(taken, key=lambda r: r["id"]):
            x, rate = sf.read(io.BytesIO(r["data"]), dtype="int16", always_2d=True)
            if rate != 16000 or x.shape[1] != 1:
                raise RuntimeError(f"{r['id']}: {rate} Hz, {x.shape[1]} channels")
            with wave.open(str(C / f"wav/{r['id']}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(np.ascontiguousarray(x[:, 0]).tobytes())
            lines.append(json.dumps({"id": r["id"], "audio": f"wav/{r['id']}.wav", "text": r["text"], "speaker": r["speaker"], "part": r["part"], "age": r["age"], "sex": r["sex"],
                                     "seconds": r["seconds"], "terms": "restricted, test only"}, ensure_ascii=False))
        (C / "ref.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        volume.commit()
        part = collections.defaultdict(lambda: [0, 0, set()])
        for r in taken:
            part[r["part"]][0] += 1
            part[r["part"]][1] += r["seconds"] / 60
            part[r["part"]][2].add(r["speaker"])
        return {"count": dict(count), "clips": len(taken), "minutes": round(sum(used.values()) / 60, 1), "speakers": len(used), "all_speakers": len(people),
                "seconds_per_speaker": [round(min(used.values()), 1), round(max(used.values()), 1)], "parts": {k: [a, round(b, 1), len(c)] for k, (a, b, c) in part.items()},
                "sex": dict(collections.Counter(str(r["sex"]) for r in taken)), "marks": dict(odd.most_common(40)),
                "marked": [(r["part"], r["raw"], r["text"]) for c in ("…", ".", "“", "—", "&", "'") for r in [r for r in rows if c in r["raw"]][:80:10]], "examples": [(r["raw"], r["text"]) for r in rng.sample(taken, 25)]}


@app.local_entrypoint()
def main(step: str, limit: int = 0, seed: int = 1, fresh: bool = False, loose: bool = False):
    show = lambda x: print(json.dumps(x, ensure_ascii=False, indent=1))  # noqa: E731
    if step == "camoes":
        allow(camoes=1)
        show(camoes.remote(60, 20261230))
    elif step == "choose":
        allow(index=1)  # the labels of all files were read for the first part
        show(choose.remote())
    elif step == "make":
        plan = json.loads(b"".join(volume.read_file((R / "plan.json").relative_to(V).as_posix())))
        ks = plan["order"][:limit] if limit else plan["order"]
        print(len(ks), "files", ks, flush=True)
        allow(fetch=len(ks), hear=2, finish=1)
        for x in fetch.starmap([(k, plan["clips"][str(k)]) for k in ks], order_outputs=False):
            print(x)
        until = time.time() + WORST["hear"][1] * 60
        for x in hear.starmap([(ks[0::2], until), (ks[1::2], until)], order_outputs=False):
            print(x)
        show(finish.remote(fresh))
    elif step == "finish":
        allow(finish=1)
        show(finish.remote(fresh))
    elif step == "look":
        kept, lost = look.remote(40, seed, loose)
        for r in kept:
            print(f"{r['seconds']:.1f}s {r['logprob']}\n  T {r['text']}\n  G {r['given']}")
        for why, rows in lost.items():
            print(f"\n== {why}")
            for r in rows:
                print(f"  W {r['whisper']}\n  G {r['given']}")
    else:
        raise SystemExit("--step camoes, choose, make, finish or look")
    print("spent", spent.remote())
