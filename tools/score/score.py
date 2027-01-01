"""Score dictation transcripts against references.

    score.py REF.jsonl HYP.jsonl [--lexicon drug-names/lexicon.csv] [--baseline OLD_HYP.jsonl] [--out result.json]

REF: {"id", "text", "speaker" (optional)} per line. HYP: {"id", "text"}. Both go through ptnorm.py first.
Every reference needs a hypothesis: a missing one stops the run, because skipped clips make a model look better.
Intervals are 95%, by speaker, because clips from one person are not independent. With fewer than 6 speakers --baseline compares
message by message instead, which shows whether the change is luck for those speakers but says nothing about other people.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from ptnorm import DOSE_NOUNS, DOSE_UNITS, IS_NUM, PERIODS, VERSION, ambiguous_numbers, fold, normalise

HERE = Path(__file__).resolve().parent
NEGATION = {"não", "sem", "nunca", "nem", "nenhum", "nenhuma", "jamais"}
STOP_VERB = re.compile(r"(suspend\w*|parar|pare|parou|interromp\w*|deixar|deixe|deixou)$")
STOP_WORD = re.compile(r"(suspen[ds]\w*|par(ar|e|em|ou|ado|ada|ados|adas)|interromp\w*|deix(ar|e|em|ou))$")  # wider than STOP_VERB: also "parado"
MEAL = r"(de |da |do |das |dos |a |o |as |os )+(comer|refeic\w+|(pequeno )?almoco|jantar|lanche)"
INSTRUCTIONS = {"em jejum": re.compile(r"\bem jejum\b"), "before meals": re.compile(r"\bantes " + MEAL + r"\b"),
                "after meals": re.compile(r"\b(depois|apos) " + MEAL + r"\b"), "away from meals": re.compile(r"\blonge " + MEAL + r"\b")}
BRAZILIAN = {"fato", "fatos", "contato", "contatos", "contatar", "equipe", "equipes", "registro", "registros", "registrar", "ônibus", "trem",
             "planejar", "planejamento", "esporte", "usuário", "usuários", "aterrissar", "econômico", "econômica", "gênero",
             "umidade", "úmido", "úmida", "controle", "bebê", "abdômen", "infarto", "xícara", "banheiro",
             "dezesseis", "dezessete", "dezenove", "quatorze"}
BRAZILIAN_ACCENT = re.compile(r"\w*[êô][mn][aeiouáéíóúâãõ]\w*$")
MIN_SPEAKERS = 6  # with 5, even five improvements out of five happen by luck in 1 of 16 cases, so speakers cannot settle anything
PORTUGUESE_ACCENT = re.compile(r"(estômago|fêmea|sêmea|cômoro)s?$")


# ---------------------------------------------------------------- alignment
def align(a, b):
    """Fewest-edits alignment: list of (index in a or None, index in b or None)."""
    n, m = len(a), len(b)
    d = [list(range(m + 1))]
    for i in range(1, n + 1):
        prev, row = d[-1], [i]
        for j in range(1, m + 1):
            row.append(min(prev[j - 1] + (a[i - 1] != b[j - 1]), prev[j] + 1, row[j - 1] + 1))
        d.append(row)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            out.append((i, j))
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            out.append((i, None))
        else:
            j -= 1
            out.append((None, j))
    return out[::-1]


def distance(a, b):
    """Edit distance of two strings (Myers' bit-parallel method)."""
    if not a:
        return len(b)
    peq = defaultdict(int)
    for i, c in enumerate(a):
        peq[c] |= 1 << i
    mask, top = (1 << len(a)) - 1, 1 << (len(a) - 1)
    pv, mv, score = mask, 0, len(a)
    for c in b:
        eq = peq.get(c, 0)
        xv, xh = eq | mv, (((eq & pv) + pv) ^ pv) | eq
        ph, mh = mv | (~(xh | pv) & mask), pv & xh
        score += bool(ph & top) - bool(mh & top)
        ph, mh = ((ph << 1) | 1) & mask, (mh << 1) & mask
        pv, mv = mh | (~(xv | ph) & mask), ph & xv
    return score


# ---------------------------------------------------------------- drugs and doses
class Lexicon:
    def __init__(self, path):
        self.entries, self.first = {}, defaultdict(list)
        for r in csv.DictReader(open(path, encoding="utf-8")):
            key = tuple(fold(t) for t in normalise(r["name"]))
            self.entries[key] = {**r, "substance_key": fold(r["substance"].lower())}
            if "-" in r["name"]:  # Ben-u-ron is also written Benuron
                self.entries[("".join(key),)] = self.entries[key]
        self.canonical = {}
        for key, e in self.entries.items():
            self.first[key[0]].append(key)
            self.canonical[key] = next(k for k, x in self.entries.items() if x is e)
        for keys in self.first.values():
            keys.sort(key=len, reverse=True)

    def find(self, tokens):
        """[(start, end, key)], longest name first. Accents are ignored, nothing else: a near miss is a miss."""
        t, out, i = [fold(x) for x in tokens], [], 0
        while i < len(t):
            key = next((k for k in self.first.get(t[i], ()) if tuple(t[i:i + len(k)]) == k), None)
            if key:
                out.append((i, i + len(key), self.canonical[key]))
            i += len(key) if key else 1
        return out


def slots(tokens):
    """Doses, amounts, frequencies and durations, in order: [(kind, value, ...)]."""
    out, i, n = [], 0, len(tokens)
    get = lambda k: tokens[k] if k < n else ""  # noqa: E731
    while i < n:
        if get(i) == "de" and IS_NUM.match(get(i + 1)) and get(i + 2) == "em" and get(i + 3) == get(i + 1) and get(i + 4) == "h":
            out.append(("every", tokens[i + 1], "h"))
            i += 5
        elif IS_NUM.match(tokens[i]):
            unit = get(i + 1)
            if unit in DOSE_UNITS:
                if get(i + 2) == "por" and get(i + 3) in ("ml", "dl", "kg", "h"):
                    out.append(("dose", tokens[i], f"{unit}/{get(i + 3)}"))
                    i += 2
                else:
                    out.append(("dose", tokens[i], unit))
                i += 1
            elif unit == "vezes" and get(i + 2) == "por":
                out.append(("times", tokens[i], get(i + 3).rstrip("s")))
                i += 3
            elif unit in PERIODS or unit in ("h", "min"):
                out.append(("period", tokens[i], unit if unit in ("h", "min") else unit[:3]))
                i += 1
            elif unit in DOSE_NOUNS:
                out.append(("amount", tokens[i], unit.rstrip("s")))
                i += 1
            i += 1
        else:
            i += 1
    return out


def spell(s):
    return ("every " if s[0] == "every" else "") + s[1] + (" times per " if s[0] == "times" else " ") + s[2]


def false_doses(said, written, matched, extra):
    """Doses that look right and were not said. said, written: slots of both sides; matched, extra: indices from match_in_order.
    Each: kind of mistake, what was written, and what it stands for if a missed dose shares its number or its unit."""
    lost = [s for i, s in enumerate(said) if i not in matched]
    out = []
    for s in (s for j, s in enumerate(written) if j not in extra):
        same_both = next((x for x in lost if x[1:] == s[1:]), None)  # "de 6 em 6 horas" written as "6 horas"
        same_number = next((x for x in lost if x[1] == s[1] and x[2] != s[2]), None)
        same_unit = next((x for x in lost if (x[0], x[2]) == (s[0], s[2]) and x != s), None)
        real = same_both or same_number or same_unit
        if real:
            lost.remove(real)
        out.append({"mistake": "other meaning" if same_both else "wrong unit" if same_number else "wrong number" if same_unit else "not said",
                    "written": spell(s), "said": spell(real) if real else "", "unit": s[2], "kind": s[0]})
    return out


def instructions(tokens):
    """Fasting and meal instructions, and words that stop a treatment, in order."""
    text = " ".join(fold(t) for t in tokens)
    found = [(m.start(), name) for name, rx in INSTRUCTIONS.items() for m in rx.finditer(text)]
    found += [(m.start(), "stop") for m in re.finditer(r"\S+", text) if STOP_WORD.match(m[0])]
    return [name for _, name in sorted(found)]


def match_in_order(a, b):
    """Pairs of equal items, as many as possible, in order. Returns two sets of matched indices."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            d[i][j] = d[i + 1][j + 1] + 1 if a[i] == b[j] else max(d[i + 1][j], d[i][j + 1])
    i = j = 0
    ia, jb = set(), set()
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            ia.add(i)
            jb.add(j)
            i, j = i + 1, j + 1
        elif d[i + 1][j] >= d[i][j + 1]:
            i += 1
        else:
            j += 1
    return ia, jb


# ---------------------------------------------------------------- one message
def score_one(ref_text, hyp_text, lexicon):
    ref, hyp = normalise(ref_text), normalise(hyp_text)
    pairs = align(ref, hyp)
    r = {"words": len(ref), "errors": sum(i is None or j is None or ref[i] != hyp[j] for i, j in pairs),
         "sub": sum(None not in p and ref[p[0]] != hyp[p[1]] for p in pairs),
         "del": sum(j is None for _, j in pairs), "ins": sum(i is None for i, _ in pairs)}
    folded = [fold(x) for x in ref], [fold(x) for x in hyp]
    r["errors_no_accents"] = sum(i is None or j is None or folded[0][i] != folded[1][j] for i, j in align(*folded))
    a, b = " ".join(ref), " ".join(hyp)
    r["chars"], r["char_errors"] = len(a), distance(a, b)
    r["brazilian"] = [w for w in re.findall(r"[^\W\d_]+", hyp_text.lower())
                      if w in BRAZILIAN or (BRAZILIAN_ACCENT.match(w) and not PORTUGUESE_ACCENT.match(w))]
    r["hyp_words"], r["tokens"] = len(hyp), (ref, hyp)
    to_hyp = {i: j for i, j in pairs if i is not None}
    from_hyp = {j: i for i, j in pairs if j is not None}

    r["negations"] = sum(t in NEGATION for t in ref)
    r["negation_lost"] = [t for i, t in enumerate(ref) if t in NEGATION and (to_hyp[i] is None or hyp[to_hyp[i]] not in NEGATION)]
    r["negation_added"] = [t for j, t in enumerate(hyp) if t in NEGATION and (from_hyp[j] is None or ref[from_hyp[j]] not in NEGATION)]
    # "não" that only moved a word or two, next to a garbled name, is still there
    for i, t in enumerate(ref):
        near = next((j for j, u in enumerate(hyp) if t == u and u in r["negation_added"] and t in r["negation_lost"]
                     and abs((to_hyp[i] if to_hyp[i] is not None else -99) - j) <= 2 and (from_hyp[j] is None or ref[from_hyp[j]] != u)), None)
        if near is not None:
            r["negation_lost"].remove(t)
            r["negation_added"].remove(t)
    r["stop_verbs"] = sum(bool(STOP_VERB.match(t)) for t in ref)
    r["stop_lost"] = [t for i, t in enumerate(ref) if STOP_VERB.match(t) and (to_hyp[i] is None or not STOP_VERB.match(hyp[to_hyp[i]]))]

    sa, sb = slots(ref), slots(hyp)
    ia, jb = match_in_order(sa, sb)
    r["slots"] = [(s, i in ia) for i, s in enumerate(sa)]
    r["slots_added"] = [s for j, s in enumerate(sb) if j not in jb]
    r["false_doses"] = false_doses(sa, sb, ia, jb)
    ta, tb = instructions(ref), instructions(hyp)
    ka, kb = match_in_order(ta, tb)
    r["instructions"] = [(t, i in ka) for i, t in enumerate(ta)]
    r["instructions_added"] = [t for j, t in enumerate(tb) if j not in kb]
    r["ambiguous"] = ambiguous_numbers(ref_text) + ambiguous_numbers(hyp_text)

    r["drugs"], r["drugs_invented"] = [], []
    if lexicon:
        da, db = lexicon.find(ref), lexicon.find(hyp)
        ia, jb = match_in_order([k for *_, k in da], [k for *_, k in db])
        used = set()
        for n, (s, e, key) in enumerate(da):
            entry = lexicon.entries[key]
            item = {"name": entry["name"], "group": entry["group"], "type": entry["type"], "ok": n in ia}
            if n not in ia:  # what was written instead?
                place = [to_hyp[i] for i in range(s, e) if to_hyp[i] is not None]
                lo, hi = (min(place) - 1, max(place) + 2) if place else (0, 0)
                other = next((q for q, (hs, he, _) in enumerate(db) if q not in jb and q not in used and hs < hi and he > lo), None)
                if other is not None:
                    used.add(other)
                    swap = lexicon.entries[db[other][2]]
                    item["swapped_for"] = swap["name"]
                    item["same_substance"] = swap["substance_key"] == entry["substance_key"]
                else:
                    item["written_as"] = " ".join(hyp[min(place):max(place) + 1]) if place else ""
            r["drugs"].append(item)
        r["drugs_invented"] = [lexicon.entries[k]["name"] for q, (*_, k) in enumerate(db) if q not in jb and q not in used]
    r["punctuation"] = punctuation(ref_text, hyp_text)
    return r


def punctuation(ref_text, hyp_text):
    """Marks after words both sides have: {mark: [in both, reference only, hypothesis only]}."""
    def words(text):
        out = []
        for w in text.split():
            core = w.strip(".,?!:;…«»\"'()").lower()
            if core:
                tail = w[len(w.rstrip(".,?!:;…«»\"'()")):]
                out.append((core, "," if "," in tail else "end" if re.search(r"[.?!…]", tail) else ""))
        return out
    a, b = words(ref_text), words(hyp_text)
    count = {",": [0, 0, 0], "end": [0, 0, 0]}
    pairs = align([w for w, _ in a], [w for w, _ in b])
    for i, j in pairs:
        if i is None or j is None or i == len(a) - 1:  # the last word: many references are cut mid-sentence
            continue
        x, y = a[i][1], b[j][1]
        for mark, c in count.items():
            c[0] += x == y == mark
            c[1] += x == mark != y
            c[2] += y == mark != x
    return count


# ---------------------------------------------------------------- statistics
def t_quantile(df):
    """97.5% point of Student's t."""
    table = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]
    if df <= 15:
        return table[max(df, 1) - 1]
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def rate(per_group, percent=100):
    """per_group: {speaker: (events, total)} -> rate with an interval over speakers."""
    groups = [(e, n) for e, n in per_group.values() if n]
    events, total = sum(e for e, _ in groups), sum(n for _, n in groups)
    if not total:
        return None
    p, k = events / total, len(groups)
    out = {"value": round(percent * p, 2), "events": events, "of": total}
    if k > 1:
        half = t_quantile(k - 1) * math.sqrt(k / (k - 1) * sum((e - p * n) ** 2 for e, n in groups)) / total
        out["low"], out["high"] = round(percent * max(0, p - half), 2), round(percent * (p + half), 2)
    return out


def proportion(per_group):
    """As rate(), but never narrower than the Wilson interval, which stays honest at 0 or 100%."""
    out = rate(per_group)
    if out:
        n, p, z = out["of"], out["events"] / out["of"], 1.959964
        mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
        out["low"] = round(min(out.get("low", 100), 100 * max(0, mid - half)), 2)
        out["high"] = round(min(100, max(out.get("high", 0), 100 * (mid + half))), 2)
    return out


def drug_interval(mentions, reps=1000):
    """Resamples speakers and drug names together: new doctors AND new drugs. The cautious interval for the gate."""
    speakers, names = sorted({m[0] for m in mentions}), sorted({m[1] for m in mentions})
    if len(speakers) < 2 or len(names) < 2:
        return None
    rng, values = random.Random(0), []
    for _ in range(reps):
        ws, wn = Counter(rng.choices(speakers, k=len(speakers))), Counter(rng.choices(names, k=len(names)))
        hit = total = 0
        for s, n, ok in mentions:
            w = ws[s] * wn[n]
            total += w
            hit += w * ok
        if total:
            values.append(hit / total)
    values.sort()
    return [round(100 * values[int(q * (len(values) - 1))], 2) for q in (0.025, 0.975)]


def summarise(results, speakers):
    def per(events, total):
        g = defaultdict(lambda: [0, 0])
        for i, r in results.items():
            g[speakers[i]][0] += events(r)
            g[speakers[i]][1] += total(r)
        return g
    wer = per(lambda r: r["errors"], lambda r: r["words"])
    out = {
        "messages": len(results), "speakers": len(set(speakers.values())), "words": sum(r["words"] for r in results.values()),
        "wer": rate(wer),
        "wer_parts": {k: round(100 * sum(r[k] for r in results.values()) / max(1, sum(r["words"] for r in results.values())), 2)
                      for k in ("sub", "del", "ins")},
        "wer_no_accents": rate(per(lambda r: r["errors_no_accents"], lambda r: r["words"])),
        "cer": rate(per(lambda r: r["char_errors"], lambda r: r["chars"])),
        "empty_output": sum(not r["hyp_words"] and r["words"] > 0 for r in results.values()),
        "brazilian_per_1000_words": rate(per(lambda r: len(r["brazilian"]), lambda r: r["hyp_words"]), 1000),
        "brazilian_words": dict(Counter(w for r in results.values() for w in r["brazilian"]).most_common(10)),
        "negation_errors": proportion(per(lambda r: len(r["negation_lost"]), lambda r: r["negations"])),
        "negations_added": sum(len(r["negation_added"]) for r in results.values()),
        "stop_verb_errors": proportion(per(lambda r: len(r["stop_lost"]), lambda r: r["stop_verbs"])),
        "slots_correct": {}, "slots_added": sum(len(r["slots_added"]) for r in results.values()),
        "ambiguous_numbers": [x for r in results.values() for x in r["ambiguous"]],
    }
    for kind in ("dose", "amount", "every", "times", "period"):
        out["slots_correct"][kind] = proportion(per(lambda r: sum(ok for s, ok in r["slots"] if s[0] == kind),
                                                    lambda r: sum(s[0] == kind for s, _ in r["slots"])))
    out["false_doses"] = {"total": sum(len(r["false_doses"]) for r in results.values()),
                          "wrong_unit": sum(d["mistake"] == "wrong unit" for r in results.values() for d in r["false_doses"]),
                          "cases": [{"id": i, **d} for i, r in results.items() for d in r["false_doses"]]}
    out["doses_by_unit"], out["instructions"] = {}, {}
    for r in results.values():
        for s, ok in r["slots"]:
            if s[0] == "dose":
                c = out["doses_by_unit"].setdefault(s[2], {"right": 0, "of": 0, "false": 0})
                c["right"], c["of"] = c["right"] + ok, c["of"] + 1
        for d in r["false_doses"]:
            if d["kind"] == "dose":
                out["doses_by_unit"].setdefault(d["unit"], {"right": 0, "of": 0, "false": 0})["false"] += 1
        for t, ok in r["instructions"]:
            c = out["instructions"].setdefault(t, {"right": 0, "of": 0, "added": 0})
            c["right"], c["of"] = c["right"] + ok, c["of"] + 1
        for t in r["instructions_added"]:
            out["instructions"].setdefault(t, {"right": 0, "of": 0, "added": 0})["added"] += 1
    drugs = [(speakers[i], d) for i, r in results.items() for d in r["drugs"]]
    out["drug_recall"] = {}
    for group in sorted({d["group"] for _, d in drugs}):
        p = proportion(per(lambda r: sum(d["ok"] for d in r["drugs"] if d["group"] == group),
                           lambda r: sum(d["group"] == group for d in r["drugs"])))
        p["two_way"] = drug_interval([(s, d["name"], d["ok"]) for s, d in drugs if d["group"] == group])
        p["names"] = len({d["name"] for _, d in drugs if d["group"] == group})
        out["drug_recall"][group] = p
    out["drug_swaps"] = Counter(f"{d['name']} -> {d['swapped_for']}" for _, d in drugs if d.get("swapped_for") and not d["same_substance"])
    out["drug_swaps_same_substance"] = Counter(f"{d['name']} -> {d['swapped_for']}" for _, d in drugs if d.get("swapped_for") and d["same_substance"])
    free = [r for r in results.values() if not r["drugs"]]
    out["drugs_invented"] = sum(len(r["drugs_invented"]) for r in results.values())
    out["drug_free_messages"] = {"of": len(free), "with_invented_drug": sum(bool(r["drugs_invented"]) for r in free)}
    marks = {}
    for mark in (",", "end"):
        both, missed, extra = (sum(r["punctuation"][mark][k] for r in results.values()) for k in range(3))
        marks["comma" if mark == "," else "sentence_end"] = {"precision": round(100 * both / max(1, both + extra), 1),
                                                             "recall": round(100 * both / max(1, both + missed), 1), "of": both + missed}
    out["punctuation"] = marks
    by = sorted((round(100 * e / n, 1), s) for s, (e, n) in wer.items() if n >= 100)
    if by:
        out["worst_speaker"] = {"wer": by[-1][0], "speaker": by[-1][1]}
    return out


def by_speaker(groups):
    """Change per item with a 95% interval over speakers, from [(change, items)] per speaker."""
    total, k = sum(n for _, n in groups), len(groups)
    d = sum(e for e, _ in groups) / total
    half = t_quantile(k - 1) * math.sqrt(k / (k - 1) * sum((e - d * n) ** 2 for e, n in groups)) / total
    low, high = round(100 * (d - half), 2), round(100 * (d + half), 2)
    return {"low": low, "high": high, "clear": low > 0 or high < 0, "by": "speakers"}


def sign_flip(changes, reps=10000):
    """How often luck alone gives a total change this big, if each message could as well have changed the other way."""
    changes = [c for c in changes if c]
    if not changes:
        return 1.0
    rng, seen = random.Random(0), abs(sum(changes))
    if len(changes) <= 12:  # few enough to try every combination
        totals = {0: 1}
        for c in changes:
            step = Counter()
            for t, n in totals.items():
                step[t + c] += n
                step[t - c] += n
            totals = step
        return sum(n for t, n in totals.items() if abs(t) >= seen) / 2 ** len(changes)
    hits = 0
    for _ in range(reps):
        bits = rng.getrandbits(len(changes))
        hits += abs(sum(c if bits >> i & 1 else -c for i, c in enumerate(changes))) >= seen
    return (hits + 1) / (reps + 1)


def mcnemar(gained, lost):
    """Exact two-sided test: of the items that changed, is the split further from half and half than luck gives?"""
    n = gained + lost
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)


def paired(new, old, speakers, reps=10000):
    """Difference in error rate on the same clips (negative = better). Much sharper than comparing two intervals."""
    g = defaultdict(lambda: [0, 0])
    for i in new:
        g[speakers[i]][0] += new[i]["errors"] - old[i]["errors"]
        g[speakers[i]][1] += new[i]["words"]
    out = {"wer_change": round(100 * sum(e for e, _ in g.values()) / sum(n for _, n in g.values()), 2), "speakers": len(g)}
    if len(g) >= MIN_SPEAKERS:
        return {**out, **by_speaker(list(g.values()))}
    rows = [(new[i]["errors"] - old[i]["errors"], new[i]["words"]) for i in new]
    rng, values = random.Random(0), []
    for _ in range(reps):
        pick = rng.choices(rows, k=len(rows))
        values.append(sum(e for e, _ in pick) / max(1, sum(n for _, n in pick)))
    values.sort()
    out["low"], out["high"] = (round(100 * values[int(q * (reps - 1))], 2) for q in (0.025, 0.975))
    out["p"] = round(sign_flip([e for e, _ in rows]), 4)
    out["clear"] = out["p"] < 0.05 and (out["low"] > 0 or out["high"] < 0)
    return {**out, "by": "messages"}


def paired_items(new, old, speakers, items):
    """The same drug names or doses, right or wrong in both transcripts. items(message) lists True/False in reference order."""
    g, gained, lost, right = defaultdict(lambda: [0, 0]), 0, 0, [0, 0]
    for i in new:
        for x, y in zip(items(new[i]), items(old[i]), strict=True):
            gained, lost = gained + (x and not y), lost + (y and not x)
            right[0], right[1] = right[0] + x, right[1] + y
            g[speakers[i]][0] += x - y
            g[speakers[i]][1] += 1
    if not g:
        return None
    out = {"new": right[0], "old": right[1], "of": sum(n for _, n in g.values()), "gained": gained, "lost": lost, "speakers": len(g)}
    if len(g) >= MIN_SPEAKERS:
        return {**out, **by_speaker(list(g.values()))}
    p = mcnemar(gained, lost)
    return {**out, "p": round(p, 4), "clear": p < 0.05, "by": "messages"}


def drugs_right(r):
    return [d["ok"] for d in r["drugs"]]


def doses_right(r):
    return [ok for _, ok in r["slots"]]


def luck(c):
    """The evidence behind a paired comparison, in words."""
    if c["by"] == "speakers":
        return f"95% interval over {c['speakers']} speakers {c['low']:+} to {c['high']:+} points"
    p = "under 0.1%" if c["p"] < 0.001 else f"{100 * c['p']:.1f}%"
    return (f"{c['low']:+} to {c['high']:+}, " if "low" in c else "") + f"luck alone gives a change this big in {p} of cases"


def scope(c):
    if c["by"] == "speakers":
        return ""
    who = "this one speaker" if c["speakers"] == 1 else f"these {c['speakers']} speakers"
    return f"Compared message by message: it holds for {who} only and does not show what happens with other people."


# ---------------------------------------------------------------- command line
def read(path):
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if row["id"] in out:
                raise SystemExit(f"{path}, line {n}: id {row['id']} appears twice")
            out[row["id"]] = row
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


def score_files(ref_path, hyp_path, lexicon):
    ref, hyp = read(ref_path), read(hyp_path)
    if missing := [i for i in ref if i not in hyp]:
        raise SystemExit(f"{len(missing)} references have no transcript in {hyp_path}, e.g. {missing[:3]}")
    return ref, {i: score_one(r["text"], hyp[i]["text"], lexicon) for i, r in ref.items()}


def show(name, r, unit="%"):
    if r is None:
        return f"{name:<34} none in the references"
    interval = f"  ({r['low']}-{r['high']})" if "low" in r else ""
    return f"{name:<34} {r['value']}{unit}{interval}  {r['events']} of {r['of']}"


def told(c):
    """One false dose in words."""
    return f"{c['id']}: wrote '{c['written']}'" + (f", said '{c['said']}'" if c["said"] else ", nobody said it") + f" ({c['mistake']})"


def report(s):
    lines = [f"{s['messages']} messages, {s['speakers']} speakers, {s['words']} words", show("Word error rate", s["wer"]),
             f"{'':<34} {s['wer_parts']['sub']} wrong, {s['wer_parts']['del']} missing, {s['wer_parts']['ins']} added",
             show("  ignoring accents", s["wer_no_accents"]), show("Character error rate", s["cer"])]
    for g, r in s["drug_recall"].items():
        lines.append(show(f"Drug names found ({g}, {r['names']} names)", r) + (f"  new doctors and drugs: {r['two_way']}" if r["two_way"] else ""))
    lines.append(f"{'Drug written as another drug':<34} {sum(s['drug_swaps'].values())} {dict(s['drug_swaps']) or ''}")
    lines.append(f"{'Drugs invented':<34} {s['drugs_invented']}")
    lines += [show(f"Correct: {k}", r) for k, r in s["slots_correct"].items() if r]
    f = s["false_doses"]
    lines.append(f"{'FALSE DOSES':<34} {f['total']}, of which {f['wrong_unit']} with the wrong unit")
    lines += [f"    {told(c)}" for c in f["cases"]]
    lines.append(f"{'Doses by unit':<34} " + ", ".join(f"{u} {c['right']} of {c['of']} ({c['false']} false)" for u, c in sorted(s["doses_by_unit"].items())))
    lines.append(f"{'Instructions kept':<34} " + ", ".join(f"{t} {c['right']} of {c['of']} ({c['added']} added)" for t, c in sorted(s["instructions"].items())))
    lines += [show("Negations lost", s["negation_errors"]), f"{'Negations added':<34} {s['negations_added']}",
              show("Stop/suspend verbs lost", s["stop_verb_errors"]),
              show("Brazilian forms per 1,000 words", s["brazilian_per_1000_words"], "") + f"  {s['brazilian_words'] or ''}"]
    lines += [f"{'Punctuation: ' + k:<34} precision {m['precision']}%, recall {m['recall']}%, {m['of']} marks" for k, m in s["punctuation"].items()]
    lines.append(f"{'Empty transcripts':<34} {s['empty_output']}")
    if s["ambiguous_numbers"]:
        lines.append(f"CHECK BY HAND, read as thousands: {s['ambiguous_numbers'][:10]}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref")
    p.add_argument("hyp")
    p.add_argument("--lexicon", type=Path)
    p.add_argument("--baseline", help="an older transcript of the same clips, for a paired comparison")
    p.add_argument("--out", type=Path)
    p.add_argument("--show", type=int, default=0, help="print the N messages with the most errors")
    a = p.parse_args()
    lexicon = Lexicon(a.lexicon) if a.lexicon else None
    ref, results = score_files(a.ref, a.hyp, lexicon)
    if not ref:
        raise SystemExit("No references")
    # Without speaker names every clip counts as its own speaker, which makes the intervals too narrow
    speakers = {i: str(r.get("speaker") or f"clip {i}") for i, r in ref.items()}
    summary = summarise(results, speakers)
    if a.baseline:
        old = score_files(a.ref, a.baseline, lexicon)[1]
        summary["against_baseline"] = {**paired(results, old, speakers), "drugs": paired_items(results, old, speakers, drugs_right),
                                       "doses": paired_items(results, old, speakers, doses_right)}
    summary["versions"] = {"normaliser": VERSION, "ptnorm.py": sha(HERE / "ptnorm.py"), "score.py": sha(HERE / "score.py"),
                           "references": sha(a.ref), "transcripts": sha(a.hyp), "lexicon": sha(a.lexicon) if a.lexicon else None}
    print(report(summary))
    if not all(r.get("speaker") for r in ref.values()):
        print("Note: some references have no speaker, so the intervals are too narrow.")
    if a.baseline:
        b = summary["against_baseline"]
        verdict = {True: "a clear difference", False: "NOT a clear difference"}
        print(f"Against the baseline: {b['wer_change']:+} points ({luck(b)}), {verdict[b['clear']]}")
        for name, c in (("Drug names", b["drugs"]), ("Doses and times", b["doses"])):
            if c:
                print(f"  {name} right: {c['old']} -> {c['new']} of {c['of']}, {c['gained']} gained and {c['lost']} lost ({luck(c)}), {verdict[c['clear']]}")
        if scope(b):
            print(scope(b))
    for i, r in sorted(results.items(), key=lambda x: -x[1]["errors"])[:a.show]:
        print(f"\n{i}: {r['errors']} errors\n  REF {' '.join(r['tokens'][0])}\n  HYP {' '.join(r['tokens'][1])}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        summary["per_message"] = {i: {k: v for k, v in r.items() if k not in ("tokens", "punctuation")} for i, r in results.items()}
        a.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
