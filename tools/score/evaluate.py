"""Score a model on the local test sets, the same way every time, against the published model.

    python tools/score/evaluate.py --model models/mix10.tzf.gz --name mix10 [--workers 5] [--only recordings] [--mode safe]

Runs the browser engine without hints (beam 1), with hints (beam 8) and "safe" (the engine in runtime/safe with its own settings: beam 8,
hints, brake, near-miss correction, loudness) on the recordings, their noisy copy (noisy.py),
appointments and everyday speech (recordings/dev-2, once somebody records it) and FalAR dev, then measures speed. Writes transcripts, scores and model.json (file size, speed) to exp/eval/NAME; gate.py reads them.
Recordings and their noisy copy (data/dev-noisy) stay on this computer.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import noisy

ROOT = Path(__file__).resolve().parents[2]
SETS = {"recordings": "recordings/dev-1/A01/ref.jsonl", "noisy": "data/dev-noisy/ref.jsonl",
        "everyday": "exp/eval/everyday.jsonl", "parliament": "data/falar-dev/ref-clean.jsonl"}
MODES = {"plain": [], "hints": ["--beam", "8", "--hints", str(ROOT / "drug-names/hints.txt")]}
SAFE = "safe"  # not in MODES: gate.py judges it by a rule of its own
PUBLISHED = ROOT / "models/en-es-it-pt.tzf.gz"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def replace(path, text):
    """Write in one step, and only when something changed, because other runs may be reading the file."""
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def write_lexicon(heldback, out):
    held = {s.removesuffix(" *").strip() for s in heldback.read_text(encoding="utf-8").splitlines() if s and s[0] != "#"}
    names = list(csv.DictReader((ROOT / "drug-names/lexicon.csv").open(encoding="utf-8-sig")))
    part = out.with_name(f"{out.name}.{os.getpid()}.part")
    with part.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, names[0])
        w.writeheader()
        w.writerows({**r, "group": "heldback" if r["name"] in held else "core"} for r in names)
    if out.exists() and out.read_bytes() == part.read_bytes():
        part.unlink()
    else:
        os.replace(part, out)


SECOND_MIC = "exp/eval/everyday2.jsonl"  # reported by evaluate.py, no part in the gate


def gather_everyday(root=ROOT, second=False):
    """Join what every reader recorded of recorder/script-dev-2.txt into one list. None while nobody has recorded it.

    second: the same readings through the second microphone, a separate test so that one reading never counts twice."""
    found = sorted((root / "recordings/dev-2").glob("*/mic2/ref.jsonl" if second else "*/ref.jsonl"))
    if not found:
        return None
    script, part, parts = root / "recorder/script-dev-2.txt", "", {}
    for line in script.read_text(encoding="utf-8").splitlines() if script.exists() else []:
        if line.startswith("# tema:"):
            part = line.removeprefix("# tema:").split(",")[0].strip()
        elif line.strip() and not line.startswith("#"):
            parts[line.strip()] = part
    out = root / (SECOND_MIC if second else SETS["everyday"])
    clips = [{**r, "audio": Path(os.path.relpath(f.parent / r["audio"], out.parent)).as_posix(), "part": parts.get(r["text"], ""),
              "sha256": digest(f.parent / r["audio"])} for f in found for r in rows(f)]
    replace(out, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clips))
    return out


def command(model, clips, out, workers, extra):
    """extra: options for the standard engine, or SAFE for the engine in runtime/safe."""
    engine = ["runtime/safe/transcribe.mjs"] if extra == SAFE else ["tools/score/transcribe.mjs", "--runtime", str(ROOT / "exp/browser")]
    return ["node", str(ROOT / engine[0]), *engine[1:], "--model", str(model), "--clips", str(clips), "--out", str(out), "--workers", str(workers),
            *([] if extra == SAFE else extra)]


def transcribe(model, clips, out, workers, extra):
    done = subprocess.run(command(model, clips, out, workers, extra), check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure_speed(models, clips, work, run=transcribe, rounds=3, modes=MODES):
    """Seconds of audio per second with one worker, best of 3. The models take turns, so a busy computer slows them alike."""
    best = {name: dict.fromkeys(modes, 0) for name in models}
    for _ in range(rounds):
        for mode, extra in modes.items():
            for name, path in models.items():
                best[name][mode] = max(best[name][mode], run(path, clips, work, 1, extra)["speed_per_thread"])
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--heldback", type=Path, default=ROOT / "drug-names/held-back.txt")
    p.add_argument("--only", choices=[*SETS, "everyday2", "speed", ""], default="")
    p.add_argument("--mode", choices=[*MODES, SAFE, ""], default="", help="only this one; speed is always measured in all three")
    p.add_argument("--ready", action="store_true", help="the transcripts are already in exp/eval/NAME (cloud/interviews.py); only score them")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    modes = {**MODES, SAFE: SAFE}
    out, base = ROOT / "exp/eval" / a.name, ROOT / "exp/eval/published"
    out.mkdir(parents=True, exist_ok=True)
    lexicon = ROOT / "exp/eval/lexicon.csv"
    write_lexicon(a.heldback, lexicon)
    refs = {k: ROOT / v for k, v in {**SETS, "everyday2": SECOND_MIC}.items()}

    def note(**new):  # read again each time: two runs for one model may share the file
        info = out / "model.json"
        old = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
        old["runs"] = {**old.get("runs", {}), **new.pop("runs", {})}
        replace(info, json.dumps({**old, **new}, ensure_ascii=False, indent=1))

    sha = digest(a.model)
    note(model=str(a.model), model_sha256=sha, bytes=a.model.stat().st_size)
    for name, ref in refs.items():
        if a.only and name != a.only:
            continue
        if name == "noisy":
            behind = [refs["parliament"].parent / c["audio"] for c in rows(refs["parliament"])[::15]]
            if noisy.make(refs["recordings"], ref, behind):
                print(f"Made a new noisy copy in {ref.parent}: older noisy results no longer compare")
        if name == "everyday" and not gather_everyday():
            print("\n===== everyday: NOT CHECKED, nobody has recorded recorder/script-dev-2.txt yet")
            continue
        if name == "everyday2" and not gather_everyday(second=True):
            continue
        for mode, extra in modes.items():
            if a.mode and mode != a.mode:
                continue
            hyp = out / f"{name}-{mode}.jsonl"
            if not a.ready:
                transcribe(a.model, ref, hyp, a.workers, extra)
            elif {r["id"] for r in rows(hyp)} != {r["id"] for r in rows(ref)}:
                raise SystemExit(f"{hyp} does not hold the clips of {ref}")
            old = base / hyp.name
            against = ["--baseline", str(old)] if old.exists() and out != base else []
            print(f"\n===== {name}, {mode}", flush=True)
            subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools/score/score.py"), str(ref), str(hyp), "--lexicon", str(lexicon),
                            "--out", str(hyp.with_suffix(".score.json")), *against], check=True)
            note(runs={f"{name}-{mode}": sha})
    if a.only == "speed" or not (a.only or a.mode):
        clips, work = out / "speed-clips.jsonl", out / "speed.jsonl"
        replace(clips, "".join(json.dumps({"id": c["id"], "audio": str(refs["recordings"].parent / c["audio"])}) + "\n" for c in rows(refs["recordings"])[::11]))
        found = measure_speed({"published": PUBLISHED, a.name: a.model}, clips, work, modes=modes)
        work.unlink()
        note(speed=found[a.name], speed_published=found["published"], speed_model_sha256=sha)
        print("\n===== speed, seconds of audio per second, one worker, best of 3")
        for name, s in found.items():
            print(f"{name:<34} {s['plain']} without hints, {s['hints']} with hints, {s[SAFE]} safe")
    print(f"\nFile size {a.model.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
