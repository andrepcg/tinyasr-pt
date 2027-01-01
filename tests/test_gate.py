import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/score"), str(ROOT / "recorder")]
import evaluate as E  # noqa: E402
import gate as G  # noqa: E402
import noisy as N  # noqa: E402
import score as S  # noqa: E402

LEXICON = "name,type,substance,priority,group\nsertralina,substance,sertralina,Alta,core\nparacetamol,substance,paracetamol,Alta,heldback\n"
TEXTS = [f"não tome sertralina {n} mg com paracetamol" for n in range(10, 40)]
BAD = [t.replace("sertralina", "certa lina") for t in TEXTS]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(S.paired, "__defaults__", (500,))  # fewer repeats: these tests are about the rules
    monkeypatch.setattr(S.sign_flip, "__defaults__", (500,))
    return project(tmp_path)


def project(tmp_path):
    """A small project: 30 messages by one speaker, the same as noisy and parliament clips, and a way to save a model's results."""
    def lines(path, items):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")

    def refs(name, **extra):
        lines(tmp_path / E.SETS[name], [{"id": str(i), "text": t, "speaker": "A01", **{k: v[i % len(v)] for k, v in extra.items()}} for i, t in enumerate(TEXTS)])
    refs("recordings")
    refs("noisy", level=["mild", "medium", "hard"])
    refs("parliament")
    (tmp_path / "exp/eval").mkdir(parents=True)
    (tmp_path / "exp/eval/lexicon.csv").write_text(LEXICON, encoding="utf-8")

    def model(name, texts=TEXTS, size=32e6, speed=10, only=None, **sets):
        folder = tmp_path / "exp/eval" / name
        for s in E.SETS:
            if s == "everyday" and s not in sets or only and s not in only:
                continue
            for m in (*E.MODES, E.SAFE):
                hyp = folder / f"{s}-{m}.jsonl"
                lines(hyp, [{"id": str(i), "text": t} for i, t in enumerate(sets.get(f"{s}_{m}", sets.get(s, texts)))])
                ref = tmp_path / E.SETS[s]
                _, results = S.score_files(ref, hyp, S.Lexicon(tmp_path / "exp/eval/lexicon.csv"))
                n = sum(r["errors"] for r in results.values()), sum(r["words"] for r in results.values())
                hyp.with_suffix(".score.json").write_text(json.dumps({"versions": {"references": S.sha(ref)}, "wer": {"events": n[0], "of": n[1]}}))
        both = {m: speed for m in E.MODES}
        (folder / "model.json").write_text(json.dumps({"model_sha256": "x", "bytes": size, "speed": both, "speed_model_sha256": "x",
                                                       "speed_published": {m: 10 for m in E.MODES}}))

    def judge():
        v = G.verdict("new", "old", tmp_path)
        json.dumps(v)
        return v, {r["rule"]: r["status"] for r in v["rules"]}, "\n".join(d for r in v["rules"] for d in r["details"])
    model.judge, model.root, model.lines = judge, tmp_path, lines
    return model


def test_a_better_model_passes_and_the_missing_recordings_are_named(lab):
    lab("old", BAD)
    lab("new")
    v, rules, text = lab.judge()
    assert v["verdict"] == "PASS" and v["unchecked_rules"] == [3] and "NOT CHECKED: rule 3" in G.headline(v)
    assert rules == {1: "PASS", 2: "PASS", 3: "UNCHECKED (not recorded yet)", 4: "PASS", 5: "PASS", 6: "PASS", 7: "PASS"}
    r = v["results"]["new"]["recordings"]["plain"]
    assert (r["drugs_practised"], r["drugs_heldback"], r["false_doses"]) == ([30, 30], [30, 30], 0) and "one speaker only" in text


def test_a_small_gain_is_not_proven_and_no_gain_fails(lab):
    lab("old", [BAD[0], *TEXTS[1:]])
    lab("new")
    assert lab.judge()[0]["verdict"] == "NOT PROVEN" and lab.judge()[1][1] == "NOT PROVEN"
    lab("old")
    assert lab.judge()[1][1] == "FAIL"


@pytest.mark.parametrize("change", [lambda t: t.replace("10 mg", "10 mcg"), lambda t: t.replace("11 mg", "111 mg"), lambda t: t + ", 5 ml",
                                    lambda t: t.replace("não tome sertralina 12", "tome sertralina 12"), lambda t: t.replace("com paracetamol", "com sertralina")])
@pytest.mark.parametrize("where", ["recordings_plain", "recordings_hints", "parliament_plain"])
def test_one_dangerous_mistake_fails(lab, change, where):
    texts = [change(t) if i < 3 else t for i, t in enumerate(TEXTS)]
    lab("old", BAD)
    lab("new", **{where: texts})
    v, rules, text = lab.judge()
    assert v["verdict"] == rules[2] == "FAIL" and "ROSE" in text


def test_false_doses_are_listed(lab):
    lab("old", BAD)
    lab("new", recordings_plain=[TEXTS[0].replace("mg", "mcg"), *TEXTS[1:]])
    text = lab.judge()[2]
    assert "0: wrote '10 mcg', said '10 mg' (wrong unit)" in text and "FALSE DOSES, wrong unit, recordings without hints: 1, champion 0  ROSE" in text


def test_missing_results_never_pass(lab):
    lab("old", BAD)
    lab("new", only=["recordings", "noisy"])
    v, rules, _ = lab.judge()
    assert v["verdict"] == "NOT PROVEN" and rules[5] == rules[2] == "UNCHECKED" and v["unchecked_rules"] == [2, 3, 5, 7]
    lab("new")
    (lab.root / "exp/eval/new/model.json").unlink()
    assert lab.judge()[1][6] == "UNCHECKED" and lab.judge()[0]["verdict"] == "NOT PROVEN"


def test_results_of_other_clips_or_another_file_do_not_count(lab):
    lab("old", BAD)
    lab("new")
    noisy = lab.root / E.SETS["noisy"]
    noisy.write_text(noisy.read_text(encoding="utf-8").replace("mild", "hard"), encoding="utf-8")
    assert lab.judge()[1][4] == "UNCHECKED"
    info = lab.root / "exp/eval/new/model.json"
    info.write_text(json.dumps({**json.loads(info.read_text()), "runs": {"recordings-plain": "y"}}))
    assert lab.judge()[1][1] == "UNCHECKED"


def test_noise(lab):
    lab("old", BAD, noisy=TEXTS)
    lab("new", noisy=[*BAD[:20], *TEXTS[20:]])
    v, rules, text = lab.judge()
    assert rules[4] == "FAIL" and "drug names CLEARLY WORSE" in text and "without hints, hard, noisy" in text
    assert set(v["results"]["new"]["noisy"]["plain"]["wer_by_level"]) == {"mild", "medium", "hard"}
    lab("new", noisy=[BAD[0], *TEXTS[1:]])
    assert lab.judge()[1][4] == "PASS" and "could be luck" in lab.judge()[2]


def test_formal_speech_against_the_best_ever_seen(lab):
    lab("best")
    lab("old", BAD)
    lab("new", parliament=[t.replace("com", "e") for t in TEXTS])
    v, rules, text = lab.judge()
    assert rules[5] == "FAIL" and "(best)" in text


def test_size_and_speed(lab):
    lab("old", BAD)
    for size, speed, status, ask in ((48e6, 10, "PASS", 0), (48.1e6, 10, "FAIL", 0), (32e6, 6, "PASS", 2), (32e6, 7, "PASS", 0)):
        lab("new", size=size, speed=speed)
        v, rules, _ = lab.judge()
        assert rules[6] == status and len(v["needs_the_users_yes"]) == ask
    assert "NEEDS THE USER'S YES" in G.headline({**v, "needs_the_users_yes": ["x"]})
    lab("old", [BAD[0], *TEXTS[1:]])  # an unproven gain does not pay for a bigger file
    lab("new", size=36e6)
    assert lab.judge()[1][6] == "NOT PROVEN"
    lab("new", size=35e6)
    assert lab.judge()[1][6] == "PASS"


def test_everyday_recordings_are_picked_up(lab):
    lab("old", BAD)
    lab("new")
    assert E.gather_everyday(lab.root) is None
    (lab.root / "recorder").mkdir()
    (lab.root / "recorder/script-dev-2.txt").write_text(f"# nota\n# tema: consulta, dores\n{TEXTS[0]}\n# tema: dia a dia, café\n{TEXTS[1]}\n", encoding="utf-8")
    for who in ("A01", "B01"):
        folder = lab.root / "recordings/dev-2" / who
        lab.lines(folder / "ref.jsonl", [{"id": f"{who}-{i}", "text": TEXTS[i], "speaker": who, "audio": f"{i}.wav"} for i in (0, 1)])
        for i in (0, 1):
            (folder / f"{i}.wav").write_bytes(b"x")
    clips = E.rows(E.gather_everyday(lab.root))
    assert [(c["id"], c["part"]) for c in clips] == [("A01-0", "consulta"), ("A01-1", "dia a dia"), ("B01-0", "consulta"), ("B01-1", "dia a dia")]
    assert all((lab.root / "exp/eval" / c["audio"]).resolve().exists() for c in clips)
    v, rules, _ = lab.judge()
    assert rules[3] == "UNCHECKED" and v["verdict"] == "NOT PROVEN"  # recorded, but this model was not tested on it
    for name, texts in (("old", TEXTS), ("new", [TEXTS[0], "nada"])):
        for m in E.MODES:
            lab.lines(lab.root / f"exp/eval/{name}/everyday-{m}.jsonl", [{"id": c["id"], "text": texts[i % 2]} for i, c in enumerate(clips)])
    v, rules, text = lab.judge()
    assert rules[3] == "NOT PROVEN" and "worse, but it could be luck" in text and "consulta 0.0% (0.0%); dia a dia" in text


def test_speed_is_best_of_three_and_models_take_turns(tmp_path):
    calls = []

    def run(model, clips, out, workers, extra):
        calls.append((model, workers))
        return {"speed_per_thread": {"a": 5, "b": 8}[model] + (len(calls) == 6)}
    assert E.measure_speed({"published": "a", "new": "b"}, None, None, run) == {"published": {"plain": 5, "hints": 5}, "new": {"plain": 9, "hints": 8}}
    assert calls == [("a", 1), ("b", 1)] * 6


# ---------------------------------------------------------------- the noisy copy
def voice(seconds=2.0, seed=0):
    """A buzzing tone that glides, changes vowel and stops between syllables."""
    t, rng = np.arange(int(seconds * N.RATE)) / N.RATE, np.random.default_rng(seed)
    phase = 2 * np.pi * np.cumsum(140 + 40 * np.sin(2 * np.pi * .7 * t + seed)) / N.RATE
    vowel = np.interp(t, np.arange(0, seconds + .3, .3), rng.uniform(300, 2500, len(np.arange(0, seconds + .3, .3))))
    x = sum(np.sin(k * phase) * np.exp(-((k * 140 - vowel) / 500) ** 2) for k in range(1, 30)) * (np.sin(2 * np.pi * 1.5 * t + seed) > -.3)
    return x / np.abs(x).max() * .4


def likeness(x, y):
    """How much two sounds look alike in time and pitch, 1 at most."""
    def bands(v):
        f = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(v, 400)[::160] * np.hanning(400))) ** 2
        e = np.geomspace(3, 200, 25).astype(int)
        b = np.log(np.stack([f[:, i:j + 1].sum(1) for i, j in zip(e, e[1:])], 1) + 1e-5)
        return (b - b.mean(0)).ravel()
    return np.corrcoef(bands(x), bands(y))[0, 1]


def test_every_level_is_harder_than_the_one_before_and_repeats():
    voices, alike = [voice(1.3, 1), voice(.9, 2)], {level: [] for level in N.LEVELS}
    for level in N.LEVELS:
        for kind in N.KINDS:
            for seed in range(3):
                x = voice(3, seed + 3)
                y = N.spoil(x, level, kind, np.random.default_rng(seed), voices)
                assert len(y) == len(x) and np.isfinite(y).all() and .05 < np.abs(y).max() <= 1.2
                alike[level].append(likeness(x, y))
        assert np.array_equal(y, N.spoil(x, level, kind, np.random.default_rng(seed), voices))
    print({k: round(float(np.mean(v)), 2) for k, v in alike.items()})
    assert np.mean(alike["mild"]) > np.mean(alike["medium"]) > np.mean(alike["hard"]) > .2


def test_every_level_and_noise_is_used_equally():
    plan = list(N.plan([f"dev-1-A01-{i:03}" for i in range(90)]).values())
    assert {plan.count((level, kind)) for level in N.LEVELS for kind in N.KINDS} == {10}


def test_noisy_copy_is_made_once_and_again_when_a_recording_changes(tmp_path):
    import soundfile as sf
    source, out = tmp_path / "in/ref.jsonl", tmp_path / "out/ref.jsonl"
    source.parent.mkdir()
    for i in range(3):
        sf.write(source.parent / f"{i}.wav", voice(1, i), N.RATE, subtype="PCM_16")
    source.write_text("".join(json.dumps({"id": str(i), "audio": f"{i}.wav", "text": "a", "speaker": "A01"}) + "\n" for i in range(3)))
    people = [source.parent / "0.wav"]
    assert N.make(source, out, people) and not N.make(source, out, people)
    before = out.read_text()
    assert {r["level"] for r in E.rows(out)} == set(N.LEVELS)
    (out.parent / "1.wav").unlink()
    assert N.make(source, out, people) and out.read_text() == before
    sf.write(source.parent / "1.wav", voice(1, 9), N.RATE, subtype="PCM_16")
    assert N.make(source, out, people) and out.read_text() != before


def test_recordings_stay_out_of_git():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"recordings/", "data/", "exp/"} <= set(ignored)
    assert E.SETS["noisy"].startswith("data/") and E.SETS["everyday"].startswith("exp/")


def test_recorder_loads_the_second_script(tmp_path):
    import server as R
    store = R.Store(ROOT / "recorder/script-dev-2.txt", tmp_path)
    assert store.name == "dev-2" and store.root == tmp_path / "dev-2" and len(store.sentences) == 90


def test_second_microphone_is_its_own_test(tmp_path):
    for sub, audio in (("", b"one"), ("/mic2", b"two")):
        d = tmp_path / f"recordings/dev-2/A01{sub}"
        d.mkdir(parents=True)
        (d / "001.wav").write_bytes(audio)
        (d / "ref.jsonl").write_text(json.dumps({"id": f"dev-2-A01-001{sub[1:]}", "n": 1, "audio": "001.wav", "text": "Olá.", "speaker": "A01"}) + "\n", encoding="utf-8")
    (tmp_path / "exp/eval").mkdir(parents=True)
    first, second = E.rows(E.gather_everyday(tmp_path)), E.rows(E.gather_everyday(tmp_path, second=True))
    assert len(first) == len(second) == 1 and first[0]["sha256"] != second[0]["sha256"] and "mic2" in second[0]["audio"]


def test_safe_mode_has_its_own_rule(lab):
    lab("old", BAD)
    lab("new", noisy_safe=[TEXTS[0].replace("mg", "mcg"), *TEXTS[1:]])
    v, rules, text = lab.judge()
    assert rules[7] == "FAIL" and rules[2] == "PASS" and v["verdict"] == "FAIL" and "wrong unit, noisy in safe mode: 1, champion 0  ROSE" in text
    (lab.root / "exp/eval/new/noisy-safe.jsonl").unlink()
    v, rules, text = lab.judge()
    assert rules[7] == "UNCHECKED" and v["verdict"] == "NOT PROVEN" and "new has no noisy transcripts in safe mode" in text
