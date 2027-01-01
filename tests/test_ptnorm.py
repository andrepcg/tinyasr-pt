import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/score"))
from ptnorm import ambiguous_numbers, normalise  # noqa: E402

CASES = [line for line in (ROOT / "tests/ptnorm_cases.txt").read_text(encoding="utf-8").splitlines()
         if line.strip() and not line.startswith("#")]


@pytest.mark.parametrize("case", CASES)
def test_case(case):
    same = " == " in case
    a, b = case.split(" == " if same else " != ")
    na, nb = normalise(a), normalise(b)
    assert (na == nb) is same, f"{na} / {nb}"


@pytest.mark.parametrize("case", CASES)
def test_stable(case):
    """Normalising twice changes nothing, so already clean text is safe."""
    for text in case.split(" == " if " == " in case else " != "):
        once = normalise(text)
        assert normalise(" ".join(once)) == once


def test_enough_cases():
    assert len(CASES) >= 150


def test_ambiguous_numbers_are_listed():
    assert ambiguous_numbers("1.125 mg e 0.125 mg e 2,5 mg") == ["1.125"]


@pytest.mark.parametrize("text", ["", "...", "%", "/", "e meia", "por", "vírgula", "1/", "mil mil", "milhões", "b 12", "de em"])
def test_odd_input(text):
    normalise(text)
