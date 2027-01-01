"""May a new model replace the champion? Applies the rules in LOOP.md to the results that evaluate.py saved.

    python tools/score/gate.py CANDIDATE CHAMPION        two names in exp/eval, e.g. mix10-2000 published

FAIL: a rule is broken. NOT PROVEN: no rule is broken, but a gain could be luck or a result is missing. PASS: the rest. A rule that
nobody can check yet (appointments and everyday speech, until recorded) does not block, but the first line always names it.
Transcripts are scored again here, so both models go through the same scorer. Writes exp/eval/CANDIDATE/verdict.json.
"""
import argparse
import json
from pathlib import Path

import score as S
from evaluate import MODES, ROOT, SAFE, SETS, gather_everyday

PASS, FAIL, UNPROVEN, UNCHECKED, NOT_RECORDED = "PASS", "FAIL", "NOT PROVEN", "UNCHECKED", "UNCHECKED (not recorded yet)"
MB_LIMIT, BIGGER, SLOWER, FORMAL_LIMIT = 48, 10, 50, 0.3
WITH = {"plain": "without hints", "hints": "with hints", SAFE: "in safe mode"}
FALSE, UNIT, INVENTED, SWAPPED, NEGATIONS = "FALSE DOSES", "FALSE DOSES, wrong unit", "Drugs invented", "Drug written as another drug", "Negations lost"
SAFETY = {  # what may not rise: how many per message
    FALSE: lambda r: len(r["false_doses"]),
    UNIT: lambda r: sum(d["mistake"] == "wrong unit" for d in r["false_doses"]),
    INVENTED: lambda r: len(r["drugs_invented"]),
    SWAPPED: lambda r: sum(bool(d.get("swapped_for")) and not d["same_substance"] for d in r["drugs"]),
    "Doses and times missed or wrong": lambda r: sum(not ok for ok in S.doses_right(r)),
    NEGATIONS: lambda r: len(r["negation_lost"]),
}


def group(name):
    return lambda r: [d["ok"] for d in r["drugs"] if d["group"] == name]


def wer(messages):
    return 100 * sum(r["errors"] for r in messages.values()) / max(1, sum(r["words"] for r in messages.values()))


def right(messages, items):
    found = [x for r in messages.values() for x in items(r)]
    return [sum(found), len(found)]


def total(messages, count):
    return sum(map(count, messages.values()))


class Results:
    """Everything saved for one model. `why` says what is missing or cannot be trusted."""
    def __init__(self, root, name, lexicon):
        self.dir, self.messages, self.speakers, self.refs, self.why = root / "exp/eval" / name, {}, {}, {}, {}
        if not self.dir.is_dir():
            raise SystemExit(f"No results in {self.dir}: run evaluate.py first")
        info = self.dir / "model.json"
        self.info = json.loads(info.read_text(encoding="utf-8")) if info.exists() else {}
        for key in ((s, m) for s in SETS for m in (*MODES, SAFE)):
            hyp, ref = self.dir / f"{key[0]}-{key[1]}.jsonl", root / SETS[key[0]]
            saved = hyp.with_suffix(".score.json")
            if not hyp.exists() or not ref.exists():
                self.why[key] = f"{name} has no {key[0]} transcripts {WITH[key[1]]}"
                continue
            made_by = self.info.get("runs", {}).get("-".join(key))
            if made_by and made_by != self.info["model_sha256"]:
                self.why[key] = f"{name}: the {key[0]} transcripts {WITH[key[1]]} come from another model file"
            elif saved.exists() and json.loads(saved.read_text(encoding="utf-8"))["versions"]["references"] != S.sha(ref):
                self.why[key] = f"{name}: the {key[0]} clips changed after the transcripts {WITH[key[1]]} were made"
            else:
                self.refs[key], self.messages[key] = S.score_files(ref, hyp, lexicon)
                self.speakers[key] = {i: str(r.get("speaker") or f"clip {i}") for i, r in self.refs[key].items()}

    def some(self, key, keep):
        """The messages whose reference passes keep()."""
        return {i: r for i, r in self.messages[key].items() if keep(self.refs[key][i])}


def missing(new, old, keys):
    return [r.why[k] for r in (new, old) for k in keys if k in r.why]


def worst(states):
    return next((s for s in (FAIL, UNCHECKED, UNPROVEN) if s in states), PASS)


def rises(new, old, key, count):
    """In how many cases luck alone gives a change this big, in percent."""
    a, b = new.messages[key], old.messages[key]
    return 100 * S.sign_flip([count(a[i]) - count(b[i]) for i in a])


def better(new, old):
    """Rule 1."""
    key = ("recordings", "plain")
    if gaps := missing(new, old, [key]):
        return UNCHECKED, gaps
    a, b, who = new.messages[key], old.messages[key], new.speakers[key]
    drugs, words = S.paired_items(a, b, who, S.drugs_right), S.paired(a, b, who)
    lines = []
    for label, items in (("Drug names found", S.drugs_right), ("  practised in training", group("core")), ("  never heard in training", group("heldback"))):
        if c := S.paired_items(a, b, who, items):
            lines.append(f"{label}: {c['new']} of {c['of']}, champion {c['old']} ({c['gained']} gained, {c['lost']} lost; {S.luck(c)})")
    lines.append(f"Wrong words: {wer(a):.1f}%, champion {wer(b):.1f}% ({words['wer_change']:+} points; {S.luck(words)})")
    if S.scope(words):
        lines.append(S.scope(words))
    change = drugs["new"] - drugs["old"] if drugs else 0
    if change < 0 or (not change and total(a, lambda r: r["errors"]) >= total(b, lambda r: r["errors"])):
        return FAIL, lines
    if (drugs if change else words)["clear"]:
        return PASS, lines
    return UNPROVEN, [*lines, "This gain could be luck: repeat it with another random seed before it counts."]


def by_unit(messages):
    out = {}
    for r in messages.values():
        for s, ok in r["slots"]:
            if s[0] == "dose":
                c = out.setdefault(s[2], {"right": 0, "of": 0, "false": 0})
                c["right"], c["of"] = c["right"] + ok, c["of"] + 1
        for d in r["false_doses"]:
            if d["kind"] == "dose":
                out.setdefault(d["unit"], {"right": 0, "of": 0, "false": 0})["false"] += 1
    return dict(sorted(out.items()))


def kept(messages):
    out = {}
    for r in messages.values():
        for t, ok in r["instructions"]:
            c = out.setdefault(t, [0, 0])
            c[0], c[1] = c[0] + ok, c[1] + 1
    return dict(sorted(out.items()))


def safe(new, old, everyday, modes=MODES, sets=("recordings", "everyday", "parliament")):
    """Rule 2, on all clean speech, both ways: the noisy copy has its own rule. Rule 7 is the same in safe mode, noisy copy included."""
    keys = [(s, m) for s in sets if s != "everyday" or everyday for m in modes]
    both = [k for k in keys if k in new.messages and k in old.messages]
    lines, states = [], [PASS]
    for label, count in SAFETY.items():
        for key in both:
            a, b = total(new.messages[key], count), total(old.messages[key], count)
            text = f"{label}, {key[0]} {WITH[key[1]]}: {a}, champion {b}"
            if a > b:
                states.append(FAIL)
                text += f"  ROSE (luck alone gives a change this big in {rises(new, old, key, count):.0f}% of cases, but the rule allows no rise)"
            lines.append(text)
            if label == FALSE:
                for i, r in new.messages[key].items():
                    before = [(d["written"], d["said"]) for d in old.messages[key][i]["false_doses"]]
                    lines += [f"    {S.told({'id': i, **d})}" + (", the champion too" if (d["written"], d["said"]) in before else "") for d in r["false_doses"]]
    for key in both:
        u, v = by_unit(new.messages[key]), by_unit(old.messages[key])
        if u:
            lines.append(f"Doses right by unit, {key[0]} {WITH[key[1]]}: " + ", ".join(
                f"{k} {u[k]['right']} ({v[k]['right'] if k in v else 0}) of {u[k]['of']}" for k in u))
        u, v = kept(new.messages[key]), kept(old.messages[key])
        if u:
            lines.append(f"Instructions kept, {key[0]} {WITH[key[1]]} (no rule yet): " + ", ".join(f"{k} {u[k][0]} ({v[k][0]}) of {u[k][1]}" for k in u))
    if gaps := missing(new, old, keys):
        lines += [f"Not checked: {g}" for g in gaps]
        states.append(UNCHECKED)
    return worst(states), lines


def spoken(new, old, everyday):
    """Rule 3: appointments and everyday speech."""
    if not everyday:
        return NOT_RECORDED, ["Nobody has recorded recorder/script-dev-2.txt, so nothing here says how the model does on appointments or everyday speech."]
    lines, states = [], [PASS]
    for mode in MODES:
        key = ("everyday", mode)
        if gaps := missing(new, old, [key]):
            lines += [f"Not checked: {g}" for g in gaps]
            states.append(UNCHECKED)
            continue
        c = S.paired(new.messages[key], old.messages[key], new.speakers[key])
        parts = "; ".join(f"{p or 'other'} {wer(new.some(key, lambda r: r['part'] == p)):.1f}% ({wer(old.some(key, lambda r: r['part'] == p)):.1f}%)"
                          for p in sorted({r["part"] for r in new.refs[key].values()}))
        lines.append(f"Wrong words {WITH[mode]}: {wer(new.messages[key]):.1f}%, champion {wer(old.messages[key]):.1f}% ({S.luck(c)}); {parts}")
        if total(new.messages[key], lambda r: r["errors"]) > total(old.messages[key], lambda r: r["errors"]):
            states.append(FAIL if c["clear"] else UNPROVEN)
            lines[-1] += "  WORSE" if c["clear"] else "  worse, but it could be luck"
    return worst(states), lines


def in_noise(new, old):
    """Rule 4: not clearly worse on the noisy copies. Clean and noisy side by side, champion in brackets."""
    lines, states = ["Champion in brackets. Clean lines are the same clips before the noise was added."], [PASS]
    for mode in MODES:
        key, clean = ("noisy", mode), ("recordings", mode)
        if gaps := missing(new, old, [key]):
            lines += [f"Not checked: {g}" for g in gaps]
            states.append(UNCHECKED)
            continue
        levels = sorted({r["level"] for r in new.refs[key].values()}, key=("mild", "medium", "hard").index)
        for level in [None, *levels]:
            ids = [i for i, r in new.refs[key].items() if level in (None, r["level"])]
            for name, k in (("clean", clean), ("noisy", key)):
                if k in new.messages and k in old.messages:
                    a, b = ({i: r.messages[k][i] for i in ids} for r in (new, old))
                    (da, n), (db, _), (sa, m), (sb, _) = right(a, S.drugs_right), right(b, S.drugs_right), right(a, S.doses_right), right(b, S.doses_right)
                    lines.append(f"{WITH[mode]}, {level or 'all levels'}, {name}: wrong words {wer(a):.1f}% ({wer(b):.1f}%), drug names {da} ({db}) of {n}, "
                                 f"doses {sa} ({sb}) of {m}, false doses {total(a, SAFETY[FALSE])} ({total(b, SAFETY[FALSE])}), "
                                 f"invented drugs {total(a, SAFETY[INVENTED])} ({total(b, SAFETY[INVENTED])})")
        a, b, who = new.messages[key], old.messages[key], new.speakers[key]
        w = S.paired(a, b, who)
        checks = [("wrong words", w["wer_change"] > 0, w["clear"], S.luck(w))]
        for name, items in (("drug names", S.drugs_right), ("doses", S.doses_right)):
            if c := S.paired_items(a, b, who, items):
                checks.append((name, c["new"] < c["old"], c["clear"], S.luck(c)))
        for name in (FALSE, INVENTED):
            p = rises(new, old, key, SAFETY[name])
            checks.append((name.lower(), total(a, SAFETY[name]) > total(b, SAFETY[name]), p < 5, f"luck alone gives a change this big in {p:.0f}% of cases"))
        for name, bad, clear, why in checks:
            if bad:
                lines.append(f"{WITH[mode]}: {name} {'CLEARLY WORSE' if clear else 'worse, but it could be luck'} ({why})")
                states.append(FAIL if clear else PASS)
    return worst(states), lines


def formal(new, old, root):
    """Rule 5: parliament speech against the best model seen so far."""
    lines, states, ref = [], [PASS], root / SETS["parliament"]
    for mode in MODES:
        key = ("parliament", mode)
        if key not in new.messages:
            lines.append(f"Not checked: {new.why[key]}")
            states.append(UNCHECKED)
            continue
        mine, seen = wer(new.messages[key]), {}
        for path in (root / "exp/eval").glob(f"*/parliament-{mode}.score.json"):
            s = json.loads(path.read_text(encoding="utf-8"))
            if path.parent != new.dir and s["versions"]["references"] == S.sha(ref):
                seen[path.parent.name] = 100 * s["wer"]["events"] / s["wer"]["of"]
        if not seen:
            lines.append(f"Not checked: no other model has parliament results {WITH[mode]} to compare with")
            states.append(UNCHECKED)
            continue
        best = min(seen, key=seen.get)
        text = f"Wrong words on parliament speech {WITH[mode]}: {mine:.2f}%, best seen before {seen[best]:.2f}% ({best}), {mine - seen[best]:+.2f} points, limit +{FORMAL_LIMIT}"
        if key in old.messages:
            c = S.paired(new.messages[key], old.messages[key], new.speakers[key])
            text += f"; against the champion {c['wer_change']:+} points ({S.luck(c)})"
        lines.append(text)
        if mine - seen[best] > FORMAL_LIMIT + 1e-9:
            states.append(FAIL)
    return worst(states), lines


def slower(info):
    """Percent more time than the published model, per mode, measured in the same run."""
    a, b = info.get("speed"), info.get("speed_published")
    if not a or not b or info.get("speed_model_sha256") != info.get("model_sha256"):
        return None
    return {m: 100 * (b[m] / a[m] - 1) for m in MODES}


def small_and_fast(new, old, gain):
    """Rule 6. `gain` is the outcome of rule 1. Returns also what needs the user's yes."""
    lines, states, ask = [], [PASS], []
    size, before = new.info.get("bytes"), old.info.get("bytes")
    if size:
        lines.append(f"File: {size / 1e6:.1f} MB, limit {MB_LIMIT} MB")
        states.append(FAIL if size > MB_LIMIT * 1e6 else PASS)
    if size and before:
        more = 100 * (size / before - 1)
        lines[-1] += f"; champion {before / 1e6:.1f} MB ({more:+.0f}%)"
        if more > BIGGER and gain != PASS:
            lines.append(f"More than {BIGGER}% bigger than the champion needs a proven gain in rule 1, and there is none")
            states.append(UNPROVEN)
    else:
        lines.append("Not checked: the file size of " + ("the champion" if size else "this model") + " was not saved (run evaluate.py)")
        states.append(UNCHECKED)
    if (time := slower(new.info)) is None:
        lines.append("Not checked: speed was not measured for this file (evaluate.py --only speed)")
        states.append(UNCHECKED)
    for m, t in (time or {}).items():
        lines.append(f"Speed {WITH[m]}: {new.info['speed'][m]:.1f} seconds of audio per second, published {new.info['speed_published'][m]:.1f}; "
                     f"{abs(t):.0f}% {'more' if t > 0 else 'less'} time")
        if t > SLOWER:
            ask.append(f"{t:.0f}% slower than the published model {WITH[m]}")
            lines[-1] += "  NEEDS THE USER'S YES"
    return worst(states), lines, ask


def summary(r):
    """The numbers for a leaderboard. [right, of] for drug names and doses; None where nothing was measured."""
    def numbers(m):
        return {"wer": round(wer(m), 2), "drugs_practised": right(m, group("core")), "drugs_heldback": right(m, group("heldback")),
                "doses": right(m, S.doses_right), "doses_by_unit": by_unit(m), "false_doses": total(m, SAFETY[FALSE]), "wrong_units": total(m, SAFETY[UNIT]),
                "invented": total(m, SAFETY[INVENTED]), "swapped": total(m, SAFETY[SWAPPED]), "negations_lost": total(m, SAFETY[NEGATIONS]),
                "instructions": kept(m)}
    out = {s: None for s in SETS}
    for key, m in r.messages.items():
        out[key[0]] = out[key[0]] or {}
        out[key[0]][key[1]] = numbers(m)
        for field in ("level", "part"):
            for v in sorted({x[field] for x in r.refs[key].values() if x.get(field)}):
                out[key[0]][key[1]].setdefault(f"wer_by_{field}", {})[v] = round(wer(r.some(key, lambda x: x.get(field) == v)), 2)
    size = r.info.get("bytes")
    return {**out, "file_mb": round(size / 1e6, 2) if size else None, "speed": r.info.get("speed")}


def verdict(candidate, champion, root=ROOT):
    if candidate == champion:
        raise SystemExit("The candidate and the champion are the same")
    everyday = gather_everyday(root)
    lexicon = S.Lexicon(root / "exp/eval/lexicon.csv")
    new, old = Results(root, candidate, lexicon), Results(root, champion, lexicon)
    first = better(new, old)
    *last, ask = small_and_fast(new, old, first[0])
    rules = [("Better at drug names without hints", *first), ("Never less safe", *safe(new, old, everyday)),
             ("Better or equal on appointments and everyday speech", *spoken(new, old, everyday)), ("Holds up in noise", *in_noise(new, old)),
             ("Still good at formal Portuguese", *formal(new, old, root)), ("Still small and fast", *last),
             ("Safe mode, never less safe", *safe(new, old, everyday, [SAFE], ("recordings", "everyday", "parliament", "noisy")))]
    states = [s for _, s, _ in rules]
    time = slower(new.info)
    return {"candidate": candidate, "champion": champion,
            "verdict": FAIL if FAIL in states else PASS if set(states) <= {PASS, NOT_RECORDED} else UNPROVEN,
            "unchecked_rules": [n for n, s in enumerate(states, 1) if s in (UNCHECKED, NOT_RECORDED)], "needs_the_users_yes": ask,
            "rules": [{"rule": n, "name": name, "status": s, "details": lines} for n, (name, s, lines) in enumerate(rules, 1)],
            "slower_than_published_percent": time and {m: round(t, 1) for m, t in time.items()},
            "results": {candidate: summary(new), champion: summary(old)}}


def headline(v):
    text = f"{v['verdict']}: {v['candidate']} against {v['champion']}"
    if v["unchecked_rules"]:
        text += f"; NOT CHECKED: rule {', '.join(map(str, v['unchecked_rules']))}"
    if v["needs_the_users_yes"]:
        text += f"; NEEDS THE USER'S YES: {'; '.join(v['needs_the_users_yes'])}"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("candidate")
    p.add_argument("champion")
    a = p.parse_args()
    v = verdict(a.candidate, a.champion)
    print(headline(v))
    for r in v["rules"]:
        print(f"\n{r['rule']}. {r['name']}: {r['status']}")
        for line in r["details"]:
            print(f"   {line}")
    (ROOT / "exp/eval" / a.candidate / "verdict.json").write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
