"""Score models on public speech on Modal, CPU only: the camoes_SI interviews (150 speakers, spontaneous speech) and parliament.

    modal run cloud/interviews.py --models published=base/models/en-es-it-pt.tzf.gz,r2-a30-k75=run2/out/r2-a30-k75.tzf.gz

    --parliament   also writes exp/eval/NAME/parliament-{plain,hints,safe}.jsonl; then run evaluate.py --only parliament --ready

TEST ONLY and non-commercial (CC BY-NC). Writes exp/eval/NAME/interviews-plain.jsonl, then prints one line per model. The texts have no
punctuation and mark broken-off words, so broken-off words, fillers and words said twice in a row are left out on both sides.
"""
import json
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/app")
app = modal.App("tinyasr-interviews")
volume = modal.Volume.from_name("tinyasr-smoke")
image = modal.Image.debian_slim(python_version="3.12").apt_install("nodejs")
if modal.is_local():
    image = image.add_local_file(ROOT / "tools/score/transcribe.mjs", "/app/transcribe.mjs")
    image = image.add_local_file(ROOT / "drug-names/hints.txt", "/app/hints.txt").add_local_dir(ROOT / "runtime/safe", "/app/safe")
    for f in ("tinyasr.wasm", "silero_vad.onnx.gz"):
        image = image.add_local_file(ROOT / "exp/browser" / f, f"/app/runtime/{f}")


@app.function(image=image, volumes={"/vol": volume}, cpu=8, memory=8192, timeout=15 * 60, max_containers=12, retries=0)
def transcribe(name, model, test="interviews", mode="plain"):
    engine = ["/app/safe/transcribe.mjs", "--simd", "plain"] if mode == "safe" else ["/app/transcribe.mjs", "--runtime", "/app/runtime"]
    extra = ["--beam", "8", "--hints", "/app/hints.txt"] if mode == "hints" else []
    extra += ["--lead", name.split("-lead")[1]] if "-lead" in name else []  # NAME-lead0.5: half a second of silence in front
    clips = {"interviews": "/vol/run2/camoes/ref.jsonl", "parliament": "/vol/run2/parliament/ref-clean.jsonl"}[test]
    done = subprocess.run(["node", *engine, *extra, "--model", f"/vol/{model}", "--clips", clips,
                           "--out", "/tmp/out.jsonl", "--workers", "8"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode:
        raise RuntimeError(done.stdout[-1500:])
    return name, test, mode, Path("/tmp/out.jsonl").read_text(encoding="utf-8")


def words(text):
    sys.path.insert(0, str(ROOT / "tools/score"))
    from ptnorm import FILLERS, normalise
    text = " ".join(w for w in text.split() if "&" not in w and not w.strip(".,?!").endswith("-"))
    out = []
    for w in normalise(text):
        if w not in FILLERS and out[-1:] != [w]:
            out.append(w)
    return out


def wrong(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def table(names):
    import random
    ref = [json.loads(s) for s in (ROOT / "data/camoes/ref.jsonl").read_text(encoding="utf-8").splitlines()]
    result = {}
    for n in names:
        hyp = {r["id"]: r["text"] for r in map(json.loads, (ROOT / f"exp/eval/{n}/interviews-plain.jsonl").read_text(encoding="utf-8").splitlines())}
        result[n] = [(r["speaker"], r["part"], wrong(words(r["text"]), words(hyp[r["id"]])), len(words(r["text"]))) for r in ref]
    rate = lambda rows: 100 * sum(r[2] for r in rows) / sum(r[3] for r in rows)  # noqa: E731
    first = result[names[0]]
    for n, rows in result.items():
        by = {}
        for a, b in zip(rows, first):
            by.setdefault(a[0], []).append((a, b))
        rng, gaps = random.Random(0), []
        for _ in range(1000):
            pick = [p for s in rng.choices(list(by), k=len(by)) for p in by[s]]
            gaps.append(rate([a for a, _ in pick]) - rate([b for _, b in pick]))
        gaps.sort()
        old, new = [r for r in rows if r[1] == "PTFundamental"], [r for r in rows if r[1] != "PTFundamental"]
        print(f"{n:<22} wrong words {rate(rows):.1f}% | 1970s {rate(old):.1f}% | modern {rate(new):.1f}% | against {names[0]} {rate(rows) - rate(first):+.1f} ({gaps[25]:+.1f} to {gaps[974]:+.1f})")


@app.local_entrypoint()
def main(models: str, parliament: bool = False):
    names = [m.split("=") for m in models.split(",")]
    jobs = [(*m, "interviews", "plain") for m in names] + [(*m, "parliament", mode) for m in names if parliament for mode in ("plain", "hints", "safe")]
    jobs = [j for j in jobs if j[0] != "published" or not (ROOT / f"exp/eval/published/{j[2]}-{j[3]}.jsonl").exists()]  # the original never changes
    for r in transcribe.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            print("FAILED", repr(r)[:600])
            continue
        out = ROOT / f"exp/eval/{r[0]}"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{r[1]}-{r[2]}.jsonl").write_text(r[3], encoding="utf-8")
    table([m[0] for m in names])
