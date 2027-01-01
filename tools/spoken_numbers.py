"""Write spoken Portuguese numbers the way the published model does, for training labels.

    to_digits("cresceu doze vírgula cinco por cento em dois mil e quatro.")   'cresceu 12,5% em 2004.'
    joined(words, i)   True if words i and i+1 may belong to one number, so speech must not be cut between them

One to ten stay words ("três medidas") unless a percent sign, decimals or millions follow. Returns None when a number is left that it cannot write safely.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "score"))
from ptnorm import HUNDREDS, MILLIONS, TEENS, TENS, UNITS, _number  # noqa: E402

SMALL = {**UNITS, "dez": 10}
BIG = {*TEENS, *TENS, *HUNDREDS, "cem"} - {"dez"}
NUMBER = {*UNITS, *TEENS, *TENS, *HUNDREDS, *MILLIONS, "cem", "mil", "zero", "vírgula"}
WORD = re.compile(r"^([^\w]*)(\w+)([^\w]*)$")


def _core(word):
    m = WORD.match(word)
    return (m[1], m[2].lower(), m[3]) if m else ("", "", word)


def joined(words, i):
    a, b = _core(words[i])[1], _core(words[i + 1])[1] if i + 1 < len(words) else ""
    link = {"e", "por", "cento"}
    return (a in NUMBER and b in NUMBER | link) or (a in link and b in NUMBER | {"cento", "meio", "meia"})


def _write(value, phrase):
    """phrase: the words the value was read from, without the millions."""
    if value != int(value):
        s = f"{value:.6f}".rstrip("0").replace(".", ",")
        return s + "0" if phrase[-1] in TENS and phrase[-2] in ("vírgula", "zero") else s
    value = int(value)
    if value >= 1000 and value % 1000 == 0:
        return "mil" if value == 1000 else f"{value // 1000} mil"
    return str(value)


def to_digits(text):
    words = text.split()
    parts = [_core(w) for w in words]
    out, i = [], 0
    while i < len(words):
        end = i  # words up to a comma or full stop: one number never runs across it
        while end < len(words) and (end == i or not parts[end][0]):
            end += 1
            if parts[end - 1][2]:
                break
        said = [p[1] for p in parts[i:end]]
        stop = next((k for k, w in enumerate(said) if w in MILLIONS), len(said))
        if said[0] not in NUMBER - MILLIONS - {"vírgula"} or not said[:stop]:
            out.append(words[i])
            i += 1
            continue
        value, used = _number(said[:stop], 0)
        if value is None:
            out.append(words[i])
            i += 1
            continue
        if any(re.fullmatch(r"\d+", w) for w in said[:used]):
            return None
        millions = used == stop < len(said)
        percent = said[used:used + 2] == ["por", "cento"]
        if value <= 10 and value == int(value) and not percent and not millions:
            out += words[i:i + used]
            i += used
            continue
        if said[used:used + 1] == ["vírgula"]:
            return None
        new, last = _write(value, said[:used]), i + used - 1
        if millions:
            last += 1
            new += " " + said[used]
            rest = said[used + 1:used + 3]
            if rest and (rest[0] in NUMBER - {"um", "uma"} or rest[0] == "e" and rest[1:] and rest[1] in NUMBER - {"um", "uma"}):
                return None  # "um milhão e duzentos mil": rare, and easy to write wrongly
        elif percent:
            last += 2
            new += "%"
        out.append(parts[i][0] + new + parts[last][2])
        i = last + 1
    left = [_core(w)[1] for w in out]
    return None if any(w in BIG or w == "vírgula" for w in left) else " ".join(out)
