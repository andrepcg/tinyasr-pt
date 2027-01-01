"""Ordinary Portuguese words for the safe mode, from the transcripts of our own training speech. Only single words leave, never sentences.

    python tools/ordinary_words.py OUT.json.gz        a copy of runtime/safe/names.json.gz with new "words"

A word must occur three times. One that sounds like a medicine must occur fifteen times, or twice in parliament, whose text people wrote:
a medicine the transcriber misheard is no ordinary word. The sentences we wrote ourselves are spelled right, so each of their words counts, medicines aside.
"""
import collections
import gzip
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "local-train/data/run2/lists"
WRITTEN = ("falar", "short")  # parliament: written by people
READ = ("drugs", "voices2", "voices3", "voices4", "doses")  # our own invented sentences
COPIES = ("hard", "hardsaid", "midsaid", "talkhard", "thousands")  # pieces and noisy copies of the other lists
SPEECH = [f.name.split(".")[0] for f in sorted(LISTS.glob("*.jsonl.gz")) if f.name.split(".")[0] not in READ + COPIES]
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
NEAR = """import { Safe } from "%s"; import { readFileSync } from "node:fs";
const d = JSON.parse(readFileSync(0, "utf8")), s = new Safe({ ...d.data, words: [] });
process.stdout.write(JSON.stringify(d.words.filter(w => s.known.has(w) || s.doubtful(w))));"""


def fold(w):
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if not unicodedata.combining(c))


def count(lists):
    n, seen = collections.Counter(), set()
    for name in lists:
        with gzip.open(LISTS / f"{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)["supervisions"][0]["text"]
                if t not in seen:
                    seen.add(t)
                    n.update(fold(w) for w in WORD.findall(t))
    return n


def main():
    data = json.loads(gzip.decompress((ROOT / "runtime/safe/names.json.gz").read_bytes()))
    drugs = {fold(p) for n in [*data["names"], *data["rivals"]] for p in re.split(r"[\s-]+", n[0]) if len(p) > 3}
    n, own, written = count(SPEECH), count(READ), count(WRITTEN)
    sure = lambda w: n[w] >= 15 or written[w] >= 2 or (own[w] and w not in drugs)
    words = {w for w, c in n.items() if c >= 3} | set(own)
    words -= {w for w in words if w in drugs and not sure(w)}
    bare = {k: data[k] for k in ("names", "rivals")}
    r = subprocess.run(["node", "--input-type=module", "-e", NEAR % (ROOT / "runtime/safe/safe.mjs").as_uri()], input=json.dumps({"data": bare, "words": sorted(w for w in words if not sure(w))}), capture_output=True, text=True, encoding="utf-8", check=True)
    near = set(json.loads(r.stdout))
    words -= near
    data["words"] = sorted(words)
    Path(sys.argv[1]).write_bytes(gzip.compress(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0))
    print(len(words), "words;", len(near), "rare ones that sound like a medicine left out, such as", sorted(near)[::max(1, len(near) // 40)])


if __name__ == "__main__":
    main()
