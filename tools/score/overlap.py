"""Do training sentences repeat a test script? Run it before any new training text is voiced.

    python tools/score/overlap.py voices/round-2/sentences.jsonl        .jsonl with "text", or .txt with the sentence after the last |

Compares with every recorder/script-dev-*.txt. SAME: the same words. CLOSE: at least 80% of a test sentence of 5 or more words, in
the same order. Test sentences of 1 to 4 words ("Olá, tudo bem?") are only counted: ordinary speech cannot avoid them.
Prints line numbers only, so that the result can go to whoever writes the training text; --show is for the coordinator.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from ptnorm import fold, normalise

ROOT = Path(__file__).resolve().parents[2]
CLOSE, SHORT = 0.8, 4


def words(text):
    return [fold(w) for w in normalise(text)]


def read_lines(path):
    """[(line number, text)] of a training or test file."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        text = json.loads(line)["text"] if Path(path).suffix == ".jsonl" else line.split("|")[-1]
        out.append((n, re.sub(r"\{\w+\}", " ", text).strip()))
    return out


def in_order(a, b):
    """How many words of a also come in b, in the same order."""
    row = [0] * (len(b) + 1)
    for x in a:
        last = 0
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], last + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


def overlap(training, tests):
    """Both [(where, text)]. Returns [(kind, training where, test where, share)] with kind same, close or short."""
    tests, by_word, out = [(w, words(t)) for w, t in tests], defaultdict(set), []
    for k, (_, t) in enumerate(tests):
        for w in t:
            by_word[w].add(k)
    for where, text in training:
        said, shared = words(text), defaultdict(int)
        for w in set(said):
            for k in by_word.get(w, ()):
                shared[k] += 1
        for k in sorted(shared):
            place, t = tests[k]
            if len(t) <= SHORT:
                if t == said:
                    out.append(("short", where, place, 1.0))
            elif shared[k] >= (CLOSE * len(t) - (len(t) - len(set(t)))) and (share := in_order(t, said) / len(t)) >= CLOSE:
                out.append(("same" if t == said else "close", where, place, round(share, 2)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("training", type=Path, nargs="+")
    p.add_argument("--show", action="store_true", help="also print the sentences; never pass that on to whoever writes training text")
    a = p.parse_args()
    tests = [((s.stem, n), t) for s in sorted((ROOT / "recorder").glob("script-dev-*.txt")) for n, t in read_lines(s)]
    texts, bad = dict(tests), 0
    for path in a.training:
        lines = read_lines(path)
        found, own = overlap(lines, tests), dict(lines)
        count = {k: len({w for kind, w, *_ in found if kind == k}) for k in ("same", "close", "short")}
        bad += count["same"] + count["close"]
        print(f"{path}: {len(lines)} sentences; {count['same']} same, {count['close']} close, {count['short']} short phrases also in a test")
        for kind, where, place, share in found:
            if kind != "short":
                print(f"  line {where}: {kind.upper()} ({share:.0%})" + (f"\n    training {own[where]}\n    {place[0]}, line {place[1]}: {texts[place]}" if a.show else ""))
    print("Remove or rewrite those lines before training." if bad else "No test sentence is in this training text.")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
