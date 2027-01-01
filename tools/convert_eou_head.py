"""Turn the published end-of-utterance head into the file the exporter reads through HEAD=.

usage: convert_eou_head.py eou_head.dequantized.safetensors OUT.pt
"""
import sys

import torch
from safetensors.torch import load_file

state = {k.removeprefix("eou_head."): v for k, v in load_file(sys.argv[1]).items()}
torch.save(state, sys.argv[2])
print(sys.argv[2], {k: tuple(v.shape) for k, v in state.items()})
