import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/score"))
from falar_text import repair  # noqa: E402


@pytest.mark.parametrize("text", [
    "mais de setecentos zero portugueses", "vinte e dois zero agregados", "existem um oitocentos zero pessoas",
    "onze cento e oitenta e cinco milhões", "duzentos e setenta e seis quatrocentos euros", "nove, sete por cento",
    "entre três, cinco milhões e dez"])
def test_damaged_numbers_are_dropped(text):
    assert repair(text) is None


@pytest.mark.parametrize("text", [
    "crianças dos zero aos três anos", "dois mil e quinhentos euros", "mil novecentos e noventa", "doze vírgula cinco por cento",
    "zero vírgula três por cento", "zero vírgula zero cinco", "cento e vinte e cinco mil trezentos e quatro", "um, dois, três", "vinte e um milhões duzentos mil",
    "um novo ano, mil desafios"])
def test_good_text_is_unchanged(text):
    assert repair(text) == text


def test_title_and_stray_letter():
    assert repair("Pergunto a quinto. Ex. ª, Sr. Ministro") == "Pergunto a V. Ex.ª, Sr. Ministro"
    assert repair("s se já tivéssemos") == "se já tivéssemos"
    assert repair("é preciso") == "é preciso" and repair("a seguir") == "a seguir"
