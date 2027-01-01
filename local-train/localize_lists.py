"""Rewrite the cloud's lists for this PC: python localize_lists.py videos=1.0 [more=hours-share]

Reads data/run2/lists/NAME.jsonl.gz and data/data/falardev.jsonl.gz, replaces the cloud paths, checks that every
audio file exists, and writes lists/*.jsonl.gz and lists/mix.json. Shares are hours, turned into clip weights the
same way as cloud/round_two.py does."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAP = (("/vol/", (HERE / "data").as_posix() + "/"), ("/tmp/data/", (HERE / "data/audio").as_posix() + "/"))


def convert(source, target):
    lost = n = 0
    with gzip.open(source, "rt", encoding="utf-8") as f, gzip.open(target, "wt", encoding="utf-8") as g:
        for line in f:
            c = json.loads(line)
            for s in c["recording"]["sources"]:
                for old, new in MAP:
                    if s["source"].startswith(old):
                        s["source"] = new + s["source"][len(old):]
                lost += not Path(s["source"]).is_file()
            g.write(json.dumps(c, ensure_ascii=False) + "\n")
            n += 1
    print(target.name, n, "clips,", lost, "without audio")
    if lost:
        raise SystemExit("audio missing: download and unpack its archive into data/audio first")


out = HERE / "lists"
out.mkdir(exist_ok=True)
convert(HERE / "data/data/falardev.jsonl.gz", out / "falardev.jsonl.gz")
report = json.loads((HERE / "data/run2/lists/report.json").read_text(encoding="utf-8"))
weights = {}
for arg in sys.argv[1:] or ["videos=1"]:
    name, share = arg.split("=")
    convert(HERE / f"data/run2/lists/{name}.jsonl.gz", out / f"{name}.jsonl.gz")
    weights[(out / f"{name}.jsonl.gz").as_posix()] = float(share) / report[name]["seconds_each"]
(out / "mix.json").write_text(json.dumps({k: round(v / sum(weights.values()), 4) for k, v in weights.items()}))
if len(weights) == 1:  # the trainer mixes at least two lists: split a single one in halves
    name = next(iter(weights))
    with gzip.open(name, "rt", encoding="utf-8") as f:
        lines = f.readlines()
    halves = [name.replace(".jsonl.gz", f"-{k}.jsonl.gz") for k in "ab"]
    for k, half in enumerate(halves):
        with gzip.open(half, "wt", encoding="utf-8") as g:
            g.writelines(lines[k::2])
    (out / "mix.json").write_text(json.dumps({h: 0.5 for h in halves}))
