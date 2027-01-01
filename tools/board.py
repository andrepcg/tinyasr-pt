"""Data for the progress page: results of every tested model, the training curve, the team's notes.

    python tools/board.py                              writes models.json, training.json and team.json to exp/board/
    python tools/board.py log KIND WHO "what happened"     adds a line to history.json; KIND is one of KINDS, WHO is you or claude
    python tools/board.py point NAME=ID ...                writes the ds-NAME.json documents for files uploaded under these ids

Numbers come from exp/eval/*/ and the training logs. exp/board/notes.json holds what the coordinator writes by hand:
{"models": {NAME: {"title", "order", "status", "note", "focus"}}, "team": [{"role", "state", "finding"}]}. Only counts leave this
computer, never sentences.
"""
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exp/board"
KINDS = ("decision", "result", "problem", "work")


def score(name, part, mode):
    f = ROOT / f"exp/eval/{name}/{part}-{mode}.score.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def noisy_now():
    f = ROOT / "data/dev-noisy/ref.jsonl"
    return hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12] if f.exists() else ""


def model(name, about):
    row = {"id": name, "model": about["title"], "order": about["order"], "status": about["status"], "note": about["note"], "focus": bool(about.get("focus"))}
    for mode in ("plain", "hints"):
        s = score(name, "recordings", mode)
        if s:
            groups = s["drug_recall"]
            row |= {f"drugs_{mode}": sum(g["events"] for g in groups.values()), "drugs_of": sum(g["of"] for g in groups.values()),
                    f"new_{mode}": groups["heldback"]["events"], "new_of": groups["heldback"]["of"],
                    f"doses_{mode}": s["slots_correct"]["dose"]["events"], "doses_of": s["slots_correct"]["dose"]["of"],
                    f"wrong_{mode}": s["wer"]["value"], f"invented_{mode}": s["drugs_invented"], f"false_doses_{mode}": s.get("false_doses", {}).get("total"),
                    f"swapped_{mode}": sum(s["drug_swaps"].values())}
        s = score(name, "noisy", mode)
        row[f"noisy_{mode}"] = s["wer"]["value"] if s and s["versions"]["references"] == noisy_now() else None  # an older noisy test does not count
        for part, field in (("everyday", "talk"), ("everyday2", "webcam")):
            s = score(name, part, mode)
            row[f"{field}_{mode}"] = s["wer"]["value"] if s else None
            if part == "everyday" and s and row.get(f"false_doses_{mode}") is not None:
                row[f"false_doses_{mode}"] += s["false_doses"]["total"]
        s = score(name, "parliament", mode)
        row[f"parliament_{mode}"] = s["wer"]["value"] if s else None
    return row


def curve(log):
    text = (ROOT / f"exp/run1/{log}.log").read_text(encoding="utf-8", errors="replace")
    losses = [float(x) for x in re.findall(r"validation: loss=([\d.]+)", text)]
    return [{"run": log, "step": 500 * i, "loss": v} for i, v in enumerate(losses) if 500 * i <= 4000]


def log(kind, who, text):
    if kind not in KINDS or who not in ("you", "claude"):
        raise SystemExit(f"kind: {', '.join(KINDS)}; who: you or claude")
    f = OUT / "history.json"
    rows = json.loads(f.read_text(encoding="utf-8"))
    rows.append({"at": datetime.now().strftime("%Y-%m-%d %H:%M"), "kind": kind, "who": who, "text": text})
    f.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "lines")


def point(pairs):
    for name, blob in (p.split("=") for p in pairs):
        f = OUT / f"ds-{name}.json"
        d = json.loads(f.read_text(encoding="utf-8"))
        d["source"]["url"], d["updated"]["at"] = f"/_blob/{blob}", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def main():
    notes = json.loads((OUT / "notes.json").read_text(encoding="utf-8"))
    data = {"models": sorted((model(n, a) for n, a in notes["models"].items()), key=lambda r: r["order"]),
            "training": [r for log in notes["training"] for r in curve(log)], "team": notes["team"]}
    for name, rows in data.items():
        (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(rows))


if __name__ == "__main__":
    step, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    log(*rest) if step == "log" else point(rest) if step == "point" else main()
