"""European Portuguese text normaliser for scoring dictation.

    normalise("Tomar 2,5 mg de 8/8h, não 5 mg.") -> ['tomar', '2.5', 'mg', 'de', '8', 'em', '8', 'h', 'não', '5', 'mg']

It makes two correct ways of writing the same speech equal ("quinhentos miligramas" and "500 mg") and nothing else:
a wrong unit, a wrong number, a missing accent or a Brazilian spelling still counts as an error. It is applied to the
reference and to the hypothesis alike. For scoring only: never use it to prepare training text.

Known limits, on purpose:
- "um" and "uma" become "1", so confusing the two is not counted (leaving one out is).
- "recepção" is both the old Portuguese and the Brazilian spelling; it is accepted.
- "duas e meia da tarde" and "14h30" are not equal.
- "1.125 mg" can mean 1125 or 1.125. It is read as 1125, and ambiguous_numbers() lists it for a manual check.
"""
import re
import unicodedata

VERSION = "1.1"

# ---------------------------------------------------------------- numbers in words
UNITS = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8,
         "nove": 9}
TEENS = {"dez": 10, "onze": 11, "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15, "dezasseis": 16,
         "dezesseis": 16, "dezassete": 17, "dezessete": 17, "dezoito": 18, "dezanove": 19, "dezenove": 19}
TENS = {"vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80,
        "noventa": 90}
HUNDREDS = {"cento": 100, "duzentos": 200, "trezentos": 300, "quatrocentos": 400, "quinhentos": 500,
            "seiscentos": 600, "setecentos": 700, "oitocentos": 800, "novecentos": 900}
HUNDREDS.update({k[:-2] + "as": v for k, v in list(HUNDREDS.items()) if k.endswith("os")})
MILLIONS = {"milhão", "milhões"}
ORDINALS = ["primeir", "segund", "terceir", "quart", "quint", "sext", "sétim", "oitav", "non", "décim"]

# ---------------------------------------------------------------- units
UNIT_WORDS = {
    "mg": "mg", "mgs": "mg", "miligrama": "mg", "miligramas": "mg",
    "mcg": "mcg", "micro": "mcg", "ug": "mcg", "mcgs": "mcg", "micrograma": "mcg", "microgramas": "mcg",
    "g": "g", "gr": "g", "grs": "g", "grama": "g", "gramas": "g",
    "kg": "kg", "kgs": "kg", "quilo": "kg", "quilos": "kg", "quilograma": "kg", "quilogramas": "kg",
    "ml": "ml", "mls": "ml", "mililitro": "ml", "mililitros": "ml",
    "dl": "dl", "decilitro": "dl", "decilitros": "dl", "l": "l", "litro": "l", "litros": "l",
    "ui": "ui", "unidade": "ui", "unidades": "ui",
    "cm": "cm", "centímetro": "cm", "centímetros": "cm", "mm": "mm", "milímetro": "mm", "milímetros": "mm",
    "mmhg": "mmhg", "mmol": "mmol", "meq": "meq",
    "h": "h", "hora": "h", "horas": "h", "hr": "h", "hrs": "h", "min": "min", "mins": "min", "minuto": "min",
    "minutos": "min", "cp": "comprimidos", "cps": "comprimidos", "comp": "comprimidos", "comps": "comprimidos",
    "euro": "euros", "graus": "graus", "grau": "graus",
}
UNIT_SYMBOLS = set(UNIT_WORDS.values())
ALWAYS_UNIT = {"miligrama", "miligramas", "micrograma", "microgramas", "mililitro", "mililitros", "decilitro",
               "decilitros", "ug", "mgs"}  # unambiguous even without a number before them
DOSE_UNITS = {"mg", "mcg", "g", "ml", "ui", "mmol", "meq", "%"}
DOSE_NOUNS = {"comprimido", "comprimidos", "cápsula", "cápsulas", "gota", "gotas", "saqueta", "saquetas", "ampola",
              "ampolas", "puff", "puffs", "inalação", "inalações", "colher", "colheres", "carteira", "carteiras",
              "supositório", "supositórios", "injeção", "injeções", "dose", "doses", "aplicação", "aplicações"}
PERIODS = {"dia", "dias", "semana", "semanas", "mês", "meses", "ano", "anos"}

# ---------------------------------------------------------------- spelling before the 1990 agreement -> current
OLD_SPELLING = [(re.compile(a), b) for a, b in [
    # cç, pç: "convecção", "secção", "ficção", "opção" keep theirs
    (r"acç", "aç"), (r"(?<!conv)(?<!^s)ecç", "eç"), (r"epç", "eç"), (r"adopç", "adoç"), (r"mpç", "nç"),
    (r"([ae])ccion", r"\1cion"), (r"epcion", "ecion"), (r"infeccios", "infecios"),
    # ct: "facto", "pacto", "contacto", "impacto", "factual" keep theirs
    (r"^(re|inter|retro|des)?act(?=(o|os|a|as|or|ores|riz|rizes|u[aeo]\w*)$)", r"\1at"),
    (r"^(re|in|des|inter|hiper)?activ", r"\1ativ"), (r"^(\w*)exact", r"\1exat"), (r"fect", "fet"), (r"colect", "colet"),
    (r"direct", "diret"), (r"correct", "corret"), (r"(ob|pro|sub|in|tra|re|de)ject", r"\1jet"),
    (r"^(des)?respect", r"\1respet"), (r"^aspect", "aspet"), (r"expect", "expet"), (r"^factur", "fatur"),
    (r"^factor", "fator"), (r"^sect", "set"), (r"^vect", "vet"), (r"^tact", "tat"), (r"^táct", "tát"),
    (r"nocturn", "noturn"), (r"arquitect", "arquitet"), (r"(?<!int)el([eé])ct", r"el\1t"), (r"detect", "detet"),
    (r"insect", "inset"), (r"protect", "protet"), (r"^tect", "tet"), (r"^lectiv", "letiv"), (r"spect(?=iv|or|o$|os$)", "spet"),
    (r"redact", "redat"), (r"tract(?=o|iv)", "trat"), (r"([fr]ra)ct(ur|ár|ar)", r"\1t\2"), (r"reflect", "reflet"),
    (r"dialect", "dialet"), (r"^dact", "dat"), (r"didáct", "didát"), (r"^carácter$", "caráter"),
    # pt
    (r"óptim", "ótim"), (r"^optim", "otim"), (r"^óptic", "ótic"), (r"adopt", "adot"), (r"egipto", "egito"),
    (r"baptis", "batis"), (r"ruptur", "rutur"), (r"(rec|perc|exc|susc|interc|contrac|dec)ept", r"\1et"),
    (r"sumptu", "suntu"), (r"perempt", "perent"),
    # accents; the one in "tomámos" is optional today
    (r"^pára$", "para"), (r"^p[êé]lo(s?)$", r"pelo\1"), (r"^pólo(s?)$", r"polo\1"),
    (r"^(v|l|cr|d|rel|prev|rev|descr)êem$", r"\1eem"), (r"ámos$", "amos"),
]]

ABBREVIATIONS = [(re.compile(a), b) for a, b in [
    (r"\bv\.?\s?ex\.?\s?(?:ª|as?\b)\.?", "vossa excelência"),
    (r"\bsr\.?\s?ª|\bsr\.?a\b\.?", "senhora"), (r"\bsras\b\.?", "senhoras"), (r"\bsrs\b\.?", "senhores"), (r"\bsr\b\.?", "senhor"),
    (r"\bdr\.?\s?ª|\bdr\.?a\b\.?", "doutora"), (r"\bdrs\b\.?", "doutores"), (r"\bdr\b\.?", "doutor"),
    (r"\bprof\b\.?", "professor"), (r"\beng\b\.?\s?º?", "engenheiro"), (r"\bp\.\s?f\.?(?=\W|$)", "por favor"),
    (r"\bn\.?\s?º\s?(?=\d)", "número "), (r"\bart\.?\s?º", "artigo"),
    (r"\bu\.\s?i\.?(?=\W|$)", "ui"), (r"\bhb\s?a\s?1\s?c\b", "hba1c"),
]]
FILLERS = {"hum", "hmm", "hm", "ah", "eh", "ahn", "ahm", "uh", "hã", "mmm"}
JOIN_PREFIX = r"(anti|micro|hiper|hipo|infra|intra|multi|peri|pseudo|semi|ultra|cardio|gastro|neuro|mono|poli)"
MONTHS = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
          "novembro", "dezembro"]
NUM = r"\d+(?:\.\d+)?"
TOKEN = re.compile(rf"{NUM}|[^\W\d_][^\W_]*|%|/")
IS_NUM = re.compile(rf"{NUM}$")
AMBIGUOUS = re.compile(r"(?<![\d.,])[1-9]\d{0,2}[.]\d{3}(?![\d.,]*\d)")


def ambiguous_numbers(text):
    return AMBIGUOUS.findall(text)


def fmt(x):
    return f"{round(x, 6):.6f}".rstrip("0").rstrip(".")


def _join_prefix(m):
    rest = m.group(2)
    return m.group(1) + (rest[0] if rest[0] in "rs" else "") + rest


def _clean(text):
    """Characters, abbreviations and digit formats, on the string."""
    t = unicodedata.normalize("NFC", text).lower()
    t = re.sub(r"\[[^\]]*\]", " ", t)  # [trunc], [ruído]
    for a, b in {"µ": "u", "μ": "u", "½": " 1/2 ", "¼": " 1/4 ", "€": " euros ", "–": "-", "—": " , ", "…": " . ",
                 "’": "'", "‘": "'"}.items():
        t = t.replace(a, b)
    t = re.sub(r"[º°]\s?c\b|\bgraus (celsius|centígrados)\b|°", " graus ", t)
    # "por cento" is %, except inside a pressure: cento e oitenta por cento e dez
    t = re.sub(rf"\bpor cento\b(?! e (?:{'|'.join([*UNITS, *TEENS, *TENS])})\b)", " % ", t)
    for rx, b in ABBREVIATIONS:
        t = rx.sub(b, t)
    t = re.sub(r"\b(\d{1,2})\s?([ºª])", lambda m: (ORDINALS[int(m[1]) - 1] + ("o" if m[2] == "º" else "a") + " ")
               if 1 <= int(m[1]) <= 10 else m[1] + " ", t)
    # thousands: 1.000 and 1 000 (a plain space only before 000: "tomar 2 500 mg" is two numbers)
    t = re.sub(r"(?<![\d.,])([1-9]\d{0,2})((?:[.\u00a0\u202f]\d{3})+)(?![\d.]*\d)", lambda m: m[1] + re.sub(r"\D", "", m[2]), t)
    t = re.sub(r"(?<![\d.,])([1-9]\d{0,2})((?: 000)+)(?!\d)", lambda m: m[1] + m[2].replace(" ", ""), t)
    # dates, only with a year; 3/4 alone could be anything
    t = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", lambda m: f"{int(m[1])} de {MONTHS[int(m[2]) - 1]} de {m[3]}"
               if 1 <= int(m[2]) <= 12 else m[0], t)
    t = re.sub(r"(?<=\d) barra (?=\d)", "/", t)  # 140 barra 90
    t = re.sub(r"\b(\d+)\s?/\s?\1\s?(?:h|horas?)\b", r" de \1 em \1 h ", t)  # 8/8h
    # clock times: 14h30, 14:30 -> 14 e 30
    t = re.sub(r"\b([01]?\d|2[0-3])(?:h|:)([0-5]\d)\b(?:\s?(?:h|min)\b)?",
               lambda m: f"{int(m[1])} e {int(m[2])} " if int(m[2]) else f"{int(m[1])} h ", t)
    t = re.sub(r"(\d)[,.](\d+)", r"\1.\2", t)
    t = re.sub(r"(?<![\d-])(\d)-(\d)-(\d)(?:-(\d))?(?![\d-])", lambda m: " ".join(x for x in m.groups() if x), t)  # 1-0-1
    t = re.sub(rf"(?<![\d\-.])({NUM})\s?-\s?({NUM})(?![\d-])", r"\1 a \2", t)  # 2-3 dias
    t = re.sub(r"(?<![\d.])1/2(?!\d)", " 0.5 ", t)
    t = re.sub(r"(?<![\d.])1/4(?!\d)", " 0.25 ", t)
    t = re.sub(r"(\d)\s?x(?=\s|/|$)", r"\1 vezes ", t)
    t = re.sub(r"(?<=\d)(?=[^\W\d_])", " ", re.sub(r"\b([^\W\d_]+\d\w*)\b", lambda m: m[0].replace("", "\0"), t))
    t = t.replace("\0", "")  # 500mg -> 500 mg, but b12 and hba1c stay whole
    t = re.sub(rf"\b{JOIN_PREFIX}[- ]([^\W\d_]{{3,}})", _join_prefix, t)
    t = re.sub(r"\bcovid[- ]?19\b", "covid 19", t)
    return t


def _below_hundred(w, i):
    if i < len(w):
        if w[i] in TEENS:
            return TEENS[w[i]], i + 1
        if w[i] in TENS:
            if i + 2 < len(w) and w[i + 1] == "e" and w[i + 2] in UNITS:
                return TENS[w[i]] + UNITS[w[i + 2]], i + 3
            return TENS[w[i]], i + 1
        if w[i] in UNITS:
            return UNITS[w[i]], i + 1
    return None, i


def _below_thousand(w, i):
    if i < len(w) and w[i] == "cem":
        return 100, i + 1
    if i < len(w) and w[i] in HUNDREDS:
        if i + 1 < len(w) and w[i + 1] == "e":
            v, j = _below_hundred(w, i + 2)
            if v is not None:
                return HUNDREDS[w[i]] + v, j
        return HUNDREDS[w[i]], i + 1
    return _below_hundred(w, i)


def _below_million(w, i):
    v, j = _below_thousand(w, i)
    if v is None and i < len(w) and IS_NUM.match(w[i]) and i + 1 < len(w) and w[i + 1] == "mil":
        v, j = float(w[i]), i + 1
    if j < len(w) and w[j] == "mil" and (v is not None or j == i):
        total, k = (1 if v is None else v) * 1000, j + 1
        start = k + 1 if k < len(w) and w[k] == "e" else k
        rest, end = _below_thousand(w, start)
        # "mil quinhentos" is one number; "mil cinco" is two, unless "e" joins them
        if rest is not None and (start > k or rest >= 100):
            return total + rest, end
        return total, k
    return v, j


def _number(w, i):
    """The number starting at word i: (value, next index), or (None, i)."""
    if w[i] == "zero":
        value, j = 0, i + 1
    else:
        value, j = _below_million(w, i)
        if value is None and IS_NUM.match(w[i]):
            value, j = float(w[i]), i + 1
        if value is None:
            return None, i
    if j + 1 < len(w) and w[j] == "vírgula" and value == int(value):
        k, digits = j + 1, ""
        while k < len(w) and w[k] == "zero":
            digits, k = digits + "0", k + 1
        if k < len(w):
            v, end = _below_thousand(w, k)
            if v is None and w[k].isdigit():
                v, end = int(w[k]), k + 1
            if v is not None:
                digits, k = digits + str(v), end
        if digits:
            value, j = float(f"{int(value)}.{digits}"), k
    if j < len(w) and w[j] in MILLIONS:
        value, j = value * 1e6, j + 1
        if w[j:j + 2] == ["e", "meio"]:
            return value + 5e5, j + 2
        start = j + 1 if j < len(w) and w[j] == "e" else j
        rest, end = _below_million(w, start)
        if rest is not None and (start > j or rest >= 1000):
            return value + rest, end
        return value, j
    return value, j


def _numbers(w):
    out, i = [], 0
    while i < len(w):
        value, j = _number(w, i)
        if value is None:
            nxt = w[i + 1] if i + 1 < len(w) else ""
            if w[i] in ("meio", "meia") and (nxt in DOSE_NOUNS or nxt in UNIT_WORDS):
                out.append("0.5")
            else:
                out.append(w[i])
            i += 1
            continue
        if w[j:j + 1] == ["e"] and w[j + 1:j + 2] in (["meio"], ["meia"]):
            if out and out[-1] in ("às", "pelas", "das") and value < 25:  # às duas e meia
                out += [fmt(value), "e", "30"]
            else:
                out.append(fmt(value + 0.5))
            i = j + 2
            continue
        out.append(fmt(value))
        i = j
    return out


def _units_and_frequencies(w):
    out, i = [], 0
    while i < len(w):
        t, prev, nxt = w[i], out[-1] if out else "", w[i + 1] if i + 1 < len(w) else ""
        after_number = bool(IS_NUM.match(prev))
        if t in ("unidades", "unidade") and nxt.startswith("internaciona"):
            out.append("ui")
            i += 2
            continue
        if t == "/" and nxt:
            if nxt in PERIODS or nxt in DOSE_NOUNS:
                out.append("por")
            elif prev in UNIT_SYMBOLS and nxt in UNIT_WORDS:
                out += ["por", UNIT_WORDS[nxt]]
                i += 1
            i += 1
            continue
        if t in UNIT_WORDS and (after_number or t in ALWAYS_UNIT):
            out.append(UNIT_WORDS[t])
        elif t in UNIT_WORDS and prev == "por" and len(out) > 1 and out[-2] in UNIT_SYMBOLS:
            out.append(UNIT_WORDS[t])  # miligramas por decilitro
        elif t in ("bid", "tid") and out:
            out += ["2" if t == "bid" else "3", "vezes", "por", "dia"]
        elif t in ("vez", "vezes") and after_number:
            out.append("vezes")
            if nxt in ("ao", "à", "por", "/") and w[i + 2:i + 3] and w[i + 2] in PERIODS:
                out.append("por")
                i += 1
            elif nxt in PERIODS:
                out.append("por")
        else:
            out.append(t)
        i += 1
    # "8 em 8 h" is always written with "de"
    done = []
    for k, t in enumerate(out):
        if out[k + 1:k + 4] == ["em", t, "h"] and IS_NUM.match(t) and (not done or done[-1] != "de"):
            done.append("de")
        done.append(t)
    return done


def modern_spelling(word):
    for rx, b in OLD_SPELLING:
        word = rx.sub(b, word)
    return word


def normalise(text):
    """Text -> list of tokens for comparison."""
    words = TOKEN.findall(_clean(text))
    words = [modern_spelling(w) if w.isalpha() else w for w in words if w not in FILLERS]
    merged = []
    for w in words:  # vitamina b 12 -> vitamina b12
        if merged and re.fullmatch(r"\d+|doze|seis|três", w) and merged[-1] in ("b", "d") and merged[-2:-1] == ["vitamina"]:
            merged[-1] += w if w.isdigit() else str({**UNITS, **TEENS}[w])
        else:
            merged.append(w)
    tokens = [t for t in _units_and_frequencies(_numbers(merged)) if t != "/"]
    pressure = re.compile(r"\d{2,3}$")  # 140 por 90 = 140/90
    return [t for k, t in enumerate(tokens) if not (t == "por" and 0 < k < len(tokens) - 1
            and pressure.match(tokens[k - 1]) and pressure.match(tokens[k + 1]))]


def fold(word):
    """Without accents, for drug-name matching and the second error rate."""
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
