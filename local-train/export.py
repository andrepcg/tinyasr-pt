"""Average checkpoints, mix in the original weights and write a model file, on this PC.

    local-train/venv/Scripts/python.exe local-train/export.py NAME SOUP.pt,SOUP.pt,... [--keep 0.88] [--levels 31]

Writes models/NAME.tzf.gz and local-train/data/soups/NAME.pt (the average without the original). A soup without a folder is
local-train/data/soups/SOUP.pt or local-train/exp/SOUP/soup.pt. Same steps as cloud/round_two.py --step export.
"""
import argparse
import gzip
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
ROOT, BASE = HERE.parent, HERE / "data/base/checkpoints/float32/en-es-it-pt"


def find(name):
    for f in (Path(name), HERE / f"data/soups/{name}.pt", HERE / f"exp/{name}/soup.pt"):
        if f.is_file():
            return f
    raise SystemExit(f"no soup called {name}")


def average(files):
    """The mean of the weights, added up one file at a time."""
    first = torch.load(files[0], map_location="cpu", weights_only=True)
    total = {k: v.double() for k, v in first["model"].items() if v.is_floating_point()}
    for f in files[1:]:
        m = torch.load(f, map_location="cpu", weights_only=True)["model"]
        if m.keys() != first["model"].keys():
            raise SystemExit("the checkpoints have different layers")
        for k in total:
            total[k] += m[k].double()
    for k, v in total.items():
        first["model"][k] = (v / len(files)).to(first["model"][k].dtype)
    return first


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("soups")
    p.add_argument("--keep", type=float, default=0.88)
    p.add_argument("--levels", type=int, default=31)
    a = p.parse_args()
    files = [find(s) for s in a.soups.split(",")]
    c = average(files)
    kept = HERE / f"data/soups/{a.name}.pt"
    if len(files) > 1:
        torch.save(c, kept)
    old = load_file(BASE / "model.safetensors")
    c["model"] = {k: a.keep * v + (1 - a.keep) * old[k].float() if k in old and v.is_floating_point() else v for k, v in c["model"].items()}
    with tempfile.TemporaryDirectory() as t:
        torch.save(c, f"{t}/blend.pt")
        subprocess.run([sys.executable, "support/export_tzf2.py", f"{t}/blend.pt", BASE / "tokenizer", f"{t}/m.tzf", "all=8g64,join=8,dec=8,embed=8", "16"], check=True, cwd=ROOT / "train",
                       env={**os.environ, "HEAD": str(HERE / "data/eou_head.pt"), "SIX_BIT": "1", "LEVELS": str(a.levels), "DROP_LANGS": "es,it", "V5_LANGS": "en,es,it,pt", "PYTHONUTF8": "1"}, stdout=subprocess.DEVNULL)
        data = gzip.compress(Path(f"{t}/m.tzf").read_bytes(), 9, mtime=0)
    (ROOT / f"models/{a.name}.tzf.gz").write_bytes(data)
    print(a.name, f"{len(data) / 1e6:.1f} MB from {len(files)}")
