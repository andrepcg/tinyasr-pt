"""Drug review spreadsheet -> drug-names/lexicon.csv, the fixed list the scorer uses. Needs openpyxl.

Combinations ("amoxicilina + ácido clavulânico") become their parts. Rows doctors struck out ("não uso") are left out.
usage: build_lexicon.py drug-names/lista-medicamentos-rascunho.xlsx drug-names/lexicon.csv
"""
import csv
import sys

import openpyxl

rows = openpyxl.load_workbook(sys.argv[1], data_only=True)["Lista"].iter_rows(values_only=True)
head = next(rows)
out = {}
for row in rows:
    r = dict(zip(head, row))
    if not r["Nome"] or "não uso" in str(r["Frequência"] or "").lower():
        continue
    brand = r["Tipo"] == "Marca"
    for name in [r["Nome"]] if brand else str(r["Nome"]).split(" + "):
        name = name.strip()
        entry = {"name": name, "type": "brand" if brand else "substance",
                 "substance": r["Substância ativa"] if brand else name, "priority": r["Prioridade"], "group": "core"}
        old = out.get(name.lower())
        if old is None or (old["priority"] != "Alta" and r["Prioridade"] == "Alta"):
            out[name.lower()] = entry
with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, ["name", "type", "substance", "priority", "group"])
    w.writeheader()
    w.writerows(sorted(out.values(), key=lambda e: e["name"].lower()))
print(len(out), "names")
