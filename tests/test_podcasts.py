import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import podcasts as P  # noqa: E402

PER = P.RATE / P.FRAME


def test_cuts_at_pauses_and_skips_silence():
    p = np.ones(int(60 * PER))
    for s in (0, 1, 2, 15, 30, 31, 32, 33, 45):  # silence at these seconds
        p[int(s * PER):int((s + 1) * PER)] = 0
    got = [(s / PER, e / PER) for s, e in P.spans(p)]
    assert all(2 <= e - s <= 20.5 for s, e in got)
    assert abs(got[0][0] - 3) < .3 and any(abs(e - 15) < .4 for _, e in got) and not any(30.5 < s < 33 for s, _ in got)
    assert all(a[1] <= b[0] + .4 for a, b in zip(got, got[1:]))
    assert P.spans(np.zeros(500)) == []


def test_distance():
    assert P.distance("a b c".split(), "a x c d".split()) == 2 and P.distance([], ["a"]) == 1


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_agree_ignores_style_and_drops_differences(tmp_path):
    write(tmp_path / "clips.jsonl", [{"id": i, "episode": "p1", "seconds": 10} for i in "abc"])
    write(tmp_path / "whisper.jsonl", [{"id": "a", "text": "tome 2 comprimidos por dia"}, {"id": "b", "text": "uma coisa muito diferente"}])
    write(tmp_path / "voxtral.jsonl", [{"id": "a", "text": "Tome dois comprimidos, por dia."}, {"id": "b", "text": "Outra frase."}, {"id": "c", "text": "x"}])
    P.agree(argparse.Namespace(work=tmp_path, max_diff=.1))
    assert [(r["id"], r["keep"]) for r in P.lines(tmp_path / "labels.jsonl")] == [("a", True), ("b", False)]


@pytest.mark.parametrize("folder", ["recordings/dev-1", "data/falar-dev", "data", "data/podcasts/../falar-dev"])
def test_refuses_to_send_other_folders(folder):
    with pytest.raises(SystemExit, match="podcasts"):
        P.transcribe(argparse.Namespace(work=P.ROOT / folder, model="whisper", limit=None, max_usd=0, threads=1))


def test_brazilian_and_excluded_episodes(tmp_path):
    assert P.brazilian(["E aí, gente, como é que vocês estão? Tô bem, né?"]) > 10 > 1 > P.brazilian(["Está a tomar o comprimido, como combinámos?"])
    write(tmp_path / "clips.jsonl", [{"id": i, "episode": i, "seconds": 10} for i in "ab"])
    for m in P.MODELS:
        write(tmp_path / f"{m}.jsonl", [{"id": i, "text": "tome um comprimido por dia"} for i in "ab"])
    (tmp_path / "exclude.json").write_text('{"b": "songs"}', encoding="utf-8")
    P.agree(argparse.Namespace(work=tmp_path, max_diff=.1))
    assert [r["keep"] for r in P.lines(tmp_path / "labels.jsonl")] == [True, False]
