"""One line per model and test: what evaluate.py found. usage: table.py NAME... [--sets everyday,everyday2]"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("names", nargs="+")
p.add_argument("--sets", default="recordings,noisy,everyday,everyday2,parliament")
a = p.parse_args()
v = lambda x: x if not isinstance(x, dict) else next((f"{x[k]:.1f}" for k in ("percent", "value", "rate") if k in x), str({k: w for k, w in x.items() if not isinstance(w, (dict, list))}))  # noqa: E731
for s in a.sets.split(","):
    for m in ("plain", "hints", "safe"):
        for n in a.names:
            f = Path("exp/eval") / n / f"{s}-{m}.score.json"
            if f.exists():
                d = json.loads(f.read_text(encoding="utf-8"))
                print(f"{s:<11}{m:<6}{n:<22}", d["messages"], "| WER", v(d["wer"]), "| drugs", sum(g["events"] for g in d["drug_recall"].values()), "(new %d)" % d["drug_recall"].get("heldback", {}).get("events", 0), "of", sum(g["of"] for g in d["drug_recall"].values()), "| dose", d["slots_correct"]["dose"]["events"], "of", d["slots_correct"]["dose"]["of"], "| invented", d["drugs_invented"], "| false doses", v(d.get("false_doses", "?")), "| negation", v(d["negation_errors"]))
