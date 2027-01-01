import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/score"))
import score as S  # noqa: E402

LEXICON = """name,type,substance,priority,group
paracetamol,substance,paracetamol,Alta,core
Ben-u-ron,brand,paracetamol,Alta,core
amoxicilina,substance,amoxicilina,Alta,core
ácido clavulânico,substance,ácido clavulânico,Alta,core
sertralina,substance,sertralina,Alta,core
cetirizina,substance,cetirizina,Alta,core
vitamina B12,substance,cianocobalamina,Alta,core
nomeraro,substance,nomeraro,Rever,unseen
"""


@pytest.fixture(scope="module")
def lex(tmp_path_factory):
    path = tmp_path_factory.mktemp("lex") / "lexicon.csv"
    path.write_text(LEXICON, encoding="utf-8")
    return S.Lexicon(path)


def one(ref, hyp, lex=None):
    return S.score_one(ref, hyp, lex)


def test_alignment_matches_kaldialign():
    kaldialign = pytest.importorskip("kaldialign")
    rng = random.Random(1)
    for _ in range(300):
        a, b = ([rng.choice("abcd") for _ in range(rng.randint(0, 12))] for _ in range(2))
        want = kaldialign.edit_distance(a, b)["total"]
        pairs = S.align(a, b)
        assert sum(i is None or j is None or a[i] != b[j] for i, j in pairs) == want
        assert [i for i, _ in pairs if i is not None] == list(range(len(a)))
        assert [j for _, j in pairs if j is not None] == list(range(len(b)))
        assert S.distance("".join(a), "".join(b)) == want


def test_word_errors():
    r = one("Tome um comprimido de manhã", "tome 1 comprimidos à manhã cedo")
    assert (r["words"], r["errors"], r["sub"], r["del"], r["ins"]) == (5, 3, 2, 0, 1)


def test_accents():
    r = one("ela está bem", "ela esta bem")
    assert (r["errors"], r["errors_no_accents"]) == (1, 0)


def test_drug_found_whatever_the_case_or_accent(lex):
    r = one("Tome Ácido Clavulânico e ben-u-ron", "tome acido clavulanico e Ben u ron", lex)
    assert [d["ok"] for d in r["drugs"]] == [True, True]


def test_near_miss_is_a_miss(lex):
    r = one("tome paracetamol já", "tome paracetanol já", lex)
    assert r["drugs"][0]["ok"] is False and r["drugs"][0]["written_as"] == "paracetanol"


def test_swap_is_separate_from_an_invented_drug(lex):
    r = one("tome sertralina à noite", "tome cetirizina à noite", lex)
    assert r["drugs"][0]["swapped_for"] == "cetirizina" and not r["drugs"][0]["same_substance"] and not r["drugs_invented"]
    r = one("tome paracetamol à noite", "tome Ben-u-ron à noite", lex)
    assert r["drugs"][0]["same_substance"]
    r = one("tome isto à noite", "tome sertralina à noite", lex)
    assert r["drugs_invented"] == ["sertralina"]


def test_right_drug_in_the_wrong_order(lex):
    r = one("paracetamol de manhã e sertralina à noite", "sertralina de manhã e paracetamol à noite", lex)
    assert sum(d["ok"] for d in r["drugs"]) == 1


def test_groups(lex):
    out = S.summarise({"a": one("nomeraro e paracetamol", "nomeraro e nada", lex)}, {"a": "x"})
    assert out["drug_recall"]["unseen"]["value"] == 100 and out["drug_recall"]["core"]["value"] == 0


@pytest.mark.parametrize("text,want", [
    ("500 mg de 8/8h durante 7 dias", [("dose", "500", "mg"), ("every", "8", "h"), ("period", "7", "dia")]),
    ("quinhentos miligramas de oito em oito horas, sete dias", [("dose", "500", "mg"), ("every", "8", "h"), ("period", "7", "dia")]),
    ("2 comprimidos 3x/dia", [("amount", "2", "comprimido"), ("times", "3", "dia")]),
    ("10 mg/kg/dia", [("dose", "10", "mg/kg")]),
    ("7,2%", [("dose", "7.2", "%")]),
    ("tenho 3 filhos", []),
])
def test_slots(text, want):
    from ptnorm import normalise
    assert S.slots(normalise(text)) == want


def test_wrong_unit_is_a_dose_error():
    r = one("tome 75 mcg por dia", "tome 75 mg por dia")
    assert r["slots"] == [(("dose", "75", "mcg"), False)] and r["slots_added"] == [("dose", "75", "mg")]


def test_negation():
    r = one("não tome isto", "tome isto")
    assert r["negation_lost"] == ["não"] and r["negations"] == 1
    r = one("tome isto", "não tome isto")
    assert r["negation_added"] == ["não"] and not r["negation_lost"]
    assert one("sem febre", "com febre")["negation_lost"] == ["sem"]
    assert one("deve suspender já", "deve pender já")["stop_lost"] == ["suspender"]


def test_negation_that_moved_is_kept():
    r = one("substitui o omeprazol, não tome os dois", "substitui o homem parasol e não tomo 2")
    assert not r["negation_lost"] and not r["negation_added"]
    r = one("não tome isto agora, espere pela consulta", "tome isto agora, não espere pela consulta")
    assert r["negation_lost"] == ["não"] and r["negation_added"] == ["não"]


def test_joined_brand_name(lex):
    r = one("tome Ben-u-ron já", "tome benuron já", lex)
    assert r["drugs"][0]["ok"] and r["drugs"][0]["name"] == "Ben-u-ron"


def test_brazilian_forms():
    assert one("x", "o gênero e a equipe do contato econômico")["brazilian"] == ["gênero", "equipe", "contato", "econômico"]
    assert one("x", "o estômago, a fêmea, têm, vêm, Antónia, o género e a equipa")["brazilian"] == []


def test_punctuation():
    p = one("Sim, tome. Depois ligue, por favor", "Sim tome. Depois ligue, por, favor.")["punctuation"]
    assert p == {",": [1, 1, 1], "end": [1, 0, 0]}


def test_empty_transcript_counts_fully():
    out = S.summarise({"a": one("tome isto já", "")}, {"a": "x"})
    assert out["wer"]["value"] == 100 and out["empty_output"] == 1


def test_perfect_score_is_not_certainty():
    p = S.proportion({"a": (0, 50), "b": (0, 50)})
    assert p["value"] == 0 and 3 < p["high"] < 4  # Wilson for 0 of 100


def test_interval_against_hand_calculation():
    # rate 0.2; residuals -10, 0, +10; se = sqrt(3/2 * 200) / 300; t(2) = 4.303
    r = S.rate({"a": (10, 100), "b": (20, 100), "c": (30, 100)})
    assert r["value"] == 20 and r["high"] == pytest.approx(100 * (0.2 + 4.303 * (300 ** 0.5) / 300), abs=0.01)


@pytest.mark.parametrize("df,want", [(5, 2.571), (16, 2.120), (20, 2.086), (30, 2.042), (100, 1.984)])
def test_t(df, want):
    assert S.t_quantile(df) == pytest.approx(want, abs=0.001)


def test_paired_comparison():
    speakers = {str(i): str(i % 6) for i in range(60)}
    old = {i: {"errors": 2, "words": 10} for i in speakers}
    new = {i: {"errors": 1, "words": 10} for i in speakers}
    assert S.paired(new, old, speakers) == {"wer_change": -10.0, "speakers": 6, "low": -10.0, "high": -10.0, "clear": True, "by": "speakers"}
    assert S.paired(old, old, speakers)["clear"] is False


def test_one_speaker_is_compared_message_by_message():
    one_voice = {str(i): "a" for i in range(40)}
    old = {i: {"errors": 3, "words": 10} for i in one_voice}
    new = {i: {"errors": 1 if int(i) < 30 else 4, "words": 10} for i in one_voice}
    c = S.paired(new, old, one_voice)
    assert c["by"] == "messages" and c["wer_change"] == -12.5 and c["clear"] and c["low"] < -12.5 < c["high"] < 0 and c["p"] < .001
    assert c == S.paired(new, old, one_voice)  # the same answer every time
    assert "this one speaker only" in S.scope(c) and "0.1%" in S.luck(c)
    few = {i: {"errors": 1 if int(i) < 3 else 3, "words": 10} for i in one_voice}
    assert not S.paired(few, old, one_voice)["clear"]  # 3 messages better, none worse: 1 in 4 by luck
    assert S.paired(old, old, one_voice)["p"] == 1
    assert "these 5 speakers only" in S.scope(S.paired(new, old, {i: str(int(i) % 5) for i in one_voice}))


def test_sign_flip_against_counting_by_hand():
    assert S.sign_flip([1, 1, 1]) == .25 and S.sign_flip([0, 0]) == 1 and S.sign_flip([2, -1, 1]) == .5 + .25
    changes = [1, 2, -1, 3, 1, 1, 2, -2, 1, 1, 1, 1]
    assert S.sign_flip([*changes, 0]) == S.sign_flip(changes)
    assert S.sign_flip([*changes, 1]) == pytest.approx(sum(abs(sum(c if b >> i & 1 else -c for i, c in enumerate([*changes, 1]))) >= 12
                                                          for b in range(2 ** 13)) / 2 ** 13, abs=.02)


@pytest.mark.parametrize("gained,lost,want", [(0, 0, 1), (5, 0, .0625), (6, 0, .03125), (8, 2, .109375), (3, 3, 1)])
def test_mcnemar(gained, lost, want):
    assert S.mcnemar(gained, lost) == want


def test_paired_drug_names(lex):
    ref = "tome sertralina e paracetamol"
    old = {str(i): one(ref, "tome paracetamol", lex) for i in range(6)}
    new = {str(i): one(ref, "tome sertralina", lex) for i in range(6)} | {"0": one(ref, ref, lex)}
    who = dict.fromkeys(old, "a")
    c = S.paired_items(new, old, who, S.drugs_right)
    assert (c["new"], c["old"], c["of"], c["gained"], c["lost"], c["clear"]) == (7, 6, 12, 6, 5, False)
    assert S.paired_items(new, old, {i: i for i in old}, S.drugs_right)["by"] == "speakers"
    assert S.paired_items(new, old, who, S.doses_right) is None


@pytest.mark.parametrize("ref,hyp,want", [
    ("tome 75 mcg por dia", "tome 75 mg por dia", [("wrong unit", "75 mg", "75 mcg")]),
    ("tome 1000 mg", "tome 100 mg", [("wrong number", "100 mg", "1000 mg")]),
    ("tome isto", "tome 5 mg", [("not said", "5 mg", "")]),
    ("de 6 em 6 horas", "em 6 horas", [("other meaning", "6 h", "every 6 h")]),
    ("tome 75 mcg por dia", "tome 75 por dia", []),
    ("tome 75 mcg por dia", "tome setenta e cinco microgramas por dia", []),
])
def test_false_doses(ref, hyp, want):
    assert [(d["mistake"], d["written"], d["said"]) for d in one(ref, hyp)["false_doses"]] == want


def test_doses_by_unit_and_instructions():
    r = {"a": one("75 mcg em jejum, 2,5 ml e 12 unidades antes do jantar", "75 mg em junho, 2,5 ml e 12 UI antes do jantar"),
         "b": one("fica parado, tome depois das refeições", "fica parado, tome depois das refeições")}
    out = S.summarise(r, dict.fromkeys(r, "x"))
    assert out["doses_by_unit"] == {"mcg": {"right": 0, "of": 1, "false": 0}, "ml": {"right": 1, "of": 1, "false": 0},
                                    "ui": {"right": 1, "of": 1, "false": 0}, "mg": {"right": 0, "of": 0, "false": 1}}
    assert {k: (c["right"], c["of"]) for k, c in out["instructions"].items()} == {"em jejum": (0, 1), "before meals": (1, 1), "stop": (1, 1), "after meals": (1, 1)}
    assert out["false_doses"]["total"] == out["false_doses"]["wrong_unit"] == 1
    assert out["stop_verb_errors"] is None  # the older figure keeps its narrower list of words


def run(tmp_path, ref, hyp, *extra):
    for name, rows in (("ref", ref), ("hyp", hyp)):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return subprocess.run([sys.executable, "-X", "utf8", ROOT / "tools/score/score.py", tmp_path / "ref.jsonl", tmp_path / "hyp.jsonl",
                           *extra], capture_output=True, text=True, encoding="utf-8")


def test_command_line(tmp_path):
    ref = [{"id": "1", "text": "não tome 5 mg", "speaker": "a"}, {"id": "2", "text": "olá", "speaker": "b"}]
    ok = run(tmp_path, ref, [{"id": "1", "text": "não tome 5 mg"}, {"id": "2", "text": "olé"}], "--out", tmp_path / "o.json")
    assert ok.returncode == 0, ok.stderr
    result = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))
    assert result["wer"]["value"] == 20 and len(result["versions"]["ptnorm.py"]) == 12
    missing = run(tmp_path, ref, [{"id": "1", "text": "x"}])
    assert missing.returncode and "have no transcript" in missing.stderr
    twice = run(tmp_path, ref, [{"id": "1", "text": "x"}, {"id": "1", "text": "y"}, {"id": "2", "text": "z"}])
    assert twice.returncode and "appears twice" in twice.stderr


def test_real_lexicon():
    """Every name in the real list is found in a sentence, and no everyday word is taken for a drug."""
    lexicon = S.Lexicon(ROOT / "drug-names/lexicon.csv")
    from ptnorm import normalise
    for key, e in lexicon.entries.items():
        found = [lexicon.entries[k]["name"] for *_, k in lexicon.find(normalise(f"tome {e['name']} à noite"))]
        assert found == [e["name"]], e["name"]


def test_overlap_with_a_test_script():
    import overlap as O
    tests = [(1, "Tome o xarope de manhã e à noite."), (2, "Olá, tudo bem?")]
    train = [("a", "tome o xarope de manhã e à noite"), ("b", "Então tome o xarope de manhã e também à noite, sim?"), ("c", "Olá, tudo bem?"),
             ("d", "À noite e de manhã, o xarope tome"), ("e", "Beba água de manhã.")]
    assert [(k, w) for k, w, *_ in O.overlap(train, tests)] == [("same", "a"), ("close", "b"), ("short", "c")]


def test_second_script():
    """90 items in two halves, with every kind of dose, no name held back from training, and nothing a number rule can misread."""
    sys.path.insert(0, str(ROOT / "recorder"))
    import overlap as O
    import server as R
    from ptnorm import ambiguous_numbers, normalise
    lines = R.read_script(ROOT / "recorder/script-dev-2.txt")
    assert len(lines) == len(set(lines)) == 90 and lines[45].startswith("Olá") and all(len(s.split()) <= 30 for s in lines)
    units = [s[2] for x in lines for s in S.slots(normalise(x)) if s[0] == "dose"]
    assert {"mcg", "g", "ml", "%", "ui"} <= set(units) and not any(ambiguous_numbers(x) for x in lines)
    lexicon = S.Lexicon(ROOT / "drug-names/lexicon.csv")
    names = {lexicon.entries[k]["name"] for s in lines for *_, k in lexicon.find(normalise(s))}
    held = {x.removesuffix(" *").strip() for x in (ROOT / "drug-names/held-back.txt").read_text(encoding="utf-8").splitlines() if x and x[0] != "#"}
    assert names and not names & held
    first = list(enumerate(R.read_script(ROOT / "recorder/script-dev-1.txt")))
    assert not [f for f in O.overlap(list(enumerate(lines)), first) if f[0] != "short"]
