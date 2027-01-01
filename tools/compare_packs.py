"""Compare two TZF model files: settings, tokens and every weight. Exit code 1 if they differ by more than --tolerance.

usage: compare_packs.py A.tzf[.gz] B.tzf[.gz] [--tolerance 0.0]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from model_io import read_tzf  # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("a")
p.add_argument("b")
p.add_argument("--tolerance", type=float, default=0.0, help="largest relative weight difference allowed")
args = p.parse_args()

(ma, sa), (mb, sb) = read_tzf(args.a), read_tzf(args.b)
problems = []
for key in ("format", "runtime_config", "text_config", "tokens"):
    if ma[key] != mb[key]:
        if isinstance(ma[key], dict):
            diff = {k: (ma[key].get(k), mb[key].get(k)) for k in {*ma[key], *mb[key]} if ma[key].get(k) != mb[key].get(k)}
        else:
            diff = "differs"
        problems.append(f"{key}: {diff}")
for name in sorted({*sa, *sb}):
    if name not in sa or name not in sb:
        problems.append(f"tensor only in {'B' if name not in sa else 'A'}: {name}")
        continue
    if ma["tensor_storage"][name] != mb["tensor_storage"][name]:
        problems.append(f"storage of {name}: {ma['tensor_storage'][name]} / {mb['tensor_storage'][name]}")
worst, same, both = [], 0, sorted({*sa} & {*sb})
for name in both:
    if sa[name].shape != sb[name].shape:
        problems.append(f"shape of {name}: {sa[name].shape} / {sb[name].shape}")
        continue
    d = float(np.linalg.norm(sa[name] - sb[name]) / max(np.linalg.norm(sa[name]), 1e-12))
    same += d == 0
    worst.append((d, name))
worst.sort(reverse=True)
print(f"{len(both)} tensors in both, {same} bit-identical")
print("largest relative differences:", ", ".join(f"{n} {d:.2e}" for d, n in worst[:5]))
if worst and worst[0][0] > args.tolerance:
    problems.append(f"{sum(d > args.tolerance for d, _ in worst)} tensors differ by more than {args.tolerance}")
print("\n".join(problems) or "SAME")
sys.exit(bool(problems))
