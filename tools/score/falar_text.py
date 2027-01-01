"""Find and repair damage in FalAR's `wrd` text, for scoring and for training.

FalAR spells numbers out, and got groups of digits wrong: "700 000" became "setecentos zero" and "276 400" became
"duzentos e setenta e seis quatrocentos". "V. Ex.ª" became "quinto. Ex. ª" (V read as a Roman numeral). The numbers cannot
be repaired safely, so those clips are dropped; the title can.
"""
import re

from ptnorm import HUNDREDS, TEENS, TENS, UNITS

_SMALL = "|".join([*UNITS, *TEENS, *TENS, *HUNDREDS, "cem"])
_NOT_AFTER = r"(?<!vírgula )(?<!ponto )"
BROKEN = [re.compile(p) for p in (
    rf"\b(?:{_SMALL}) zero\b(?! (?:{_SMALL}|zero))",  # setecentos zero; not a phone number read out
    rf"{_NOT_AFTER}\b(?:{_SMALL}) (?:cem|{'|'.join(HUNDREDS)})\b",  # onze cento e oitenta e cinco
    rf"\b(?:{_SMALL}), (?:{_SMALL})(?: e (?:{_SMALL}))* ?(?:por cento|milhões|mil\b)",  # nove, sete por cento
)]
TITLE = re.compile(r"\bquinto\.? ?ex\.? ?(ª|as?\b)\.?", re.I)


def repair(text):
    """The text with titles repaired, or None if its numbers are damaged."""
    text = " ".join(text.split())
    if any(p.search(text.lower()) for p in BROKEN):
        return None
    text = TITLE.sub(lambda m: "V. Ex." + ("as" if m[1].lower() == "as" else "ª"), text)
    return re.sub(r"^[b-df-np-zB-DF-NP-Z] (?=\w)", "", text)  # a letter left over from the previous word
