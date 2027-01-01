"""python compare_soup.py NEW REFERENCE: same keys, shapes, types and settings? And how far apart are the weights?"""
import sys
import torch
a, b = (torch.load(f, map_location="cpu", weights_only=True) for f in sys.argv[1:3])
top = {k: (a.get(k), b.get(k)) for k in a.keys() | b.keys() if k != "model" and a.get(k) != b.get(k)}
A, B = a["model"], b["model"]
bad = [k for k in A.keys() | B.keys() if k not in A or k not in B or A[k].shape != B[k].shape or A[k].dtype != B[k].dtype]
print("settings that differ:", top, "| order equal:", list(A) == list(B), "|", len(A), "tensors, mismatched:", bad)
f = [k for k in A if k in B and A[k].is_floating_point()]
d = sum(((A[k].double() - B[k].double()) ** 2).sum() for k in f) ** .5 / sum((B[k].double() ** 2).sum() for k in f) ** .5
print(f"all finite: {all(torch.isfinite(A[k]).all().item() for k in f)}, distance {100 * d:.2f}% of the reference's size")
print("SAME FORM" if not bad and list(A) == list(B) and not top else "DIFFERENT FORM")
