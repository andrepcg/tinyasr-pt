import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from spoken_numbers import joined, to_digits  # noqa: E402


@pytest.mark.parametrize("said, written", [
    ("Em dois mil e quatro, cresceu doze vírgula cinco por cento.", "Em 2004, cresceu 12,5%."),
    ("mais de cinquenta milhões de euros", "mais de 50 milhões de euros"),
    ("mais de dois mil milhões de euros", "mais de 2 mil milhões de euros"),
    ("três medidas e uma ideia", "três medidas e uma ideia"),
    ("próximas dos três por cento", "próximas dos 3%"),
    ("os restantes dezasseis serviços", "os restantes 16 serviços"),
    ("entre dois mil e doze e dois mil e catorze.", "entre 2012 e 2014."),
    ("em dois mil e dezanove, vinte e oito vírgula quatro", "em 2019, 28,4"),
    ("cerca de mil pessoas e quinze mil euros", "cerca de mil pessoas e 15 mil euros"),
    ("cento e vinte e uma camas, cem por cento", "121 camas, 100%"),
    ("mil novecentos e setenta e quatro", "1974"),
    ("zero vírgula zero cinco por cento", "0,05%"),
    ("de vinte, trinta ou quarenta anos", "de 20, 30 ou 40 anos"),
    ("um milhão e duzentos mil euros", None),
    ("três milhões e meio", "3 milhões e meio"),
    ("dois mil euros", "2 mil euros"),
])
def test_to_digits(said, written):
    assert to_digits(said) == written


def test_no_cut_inside_a_number():
    w = "em dois mil e quatro foi".split()
    assert [joined(w, i) for i in range(5)] == [False, True, True, True, False]
