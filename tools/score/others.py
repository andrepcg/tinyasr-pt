"""Our models beside other open speech models, on the same clips with the same rules.

    others.py [--ours d-five-k75]      needs exp/others/MODEL/TEST.jsonl from cloud/others.py

Every text goes through ptnorm (numbers, spelling before and after 1990) and loses hesitations and doubled words. The range is for the
difference with --ours: 95%, resampled by speaker (interviews, parliament) or by video (ten).
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/score")]
from ptnorm import FILLERS, normalise  # noqa: E402

TESTS = {"interviews": "data/camoes/ref.jsonl", "parliament": "data/falar-dev/ref-clean.jsonl", "ten": "data/videos-2-work/test/ref.jsonl"}


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]


def words(text):
    text = re.sub("[\u2010\u2011\u2012]", "-", text)  # AMALIA's model writes a hyphen that does not break lines
    out = []
    for w in normalise(" ".join(w for w in text.split() if "&" not in w and not w.strip(".,?!").endswith("-"))):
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


def answers(name, test):
    for p in (ROOT / f"exp/others/{name}/{test}.jsonl", ROOT / f"exp/eval/{name}/{test}-plain.jsonl", ROOT / f"exp/marks/ten-{name}.jsonl" if test == "ten" else ROOT / "none"):
        if p.exists():
            return {r["id"]: r["text"] for r in lines(p)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ours", default="d-five-k75")
    a = p.parse_args()
    names = [a.ours, "published", *sorted(d.name for d in (ROOT / "exp/others").iterdir() if not d.name.endswith("-try"))]
    for test, ref in TESTS.items():
        rows, table = lines(ROOT / ref), {}
        said = {r["id"]: words(r["text"]) for r in rows}
        for n in names:
            if got := answers(n, test):
                missing = [r["id"] for r in rows if r["id"] not in got]
                assert not missing, (n, test, len(missing))
                table[n] = [(r.get("video") or r["speaker"], wrong(said[r["id"]], words(got[r["id"]])), len(said[r["id"]])) for r in rows]
        rate = lambda x: 100 * sum(r[1] for r in x) / sum(r[2] for r in x)  # noqa: E731
        print(f"\n{test}: {len(rows)} clips, {len({x[0] for x in table[a.ours]})} speakers, {sum(map(len, said.values()))} words")
        for n, x in sorted(table.items(), key=lambda t: rate(t[1])):
            by, rng, gaps = {}, random.Random(0), []
            for u, v in zip(x, table[a.ours]):
                by.setdefault(u[0], []).append((u, v))
            for _ in range(1000):
                pick = [q for s in rng.choices(list(by), k=len(by)) for q in by[s]]
                gaps.append(rate([u for u, _ in pick]) - rate([v for _, v in pick]))
            gaps.sort()
            print(f"  {n:<18} {rate(x):5.1f}%" + ("" if n == a.ours else f"   {rate(x) - rate(table[a.ours]):+5.1f} ({gaps[25]:+.1f} to {gaps[974]:+.1f})"))
