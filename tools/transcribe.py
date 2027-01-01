"""Transcribe the cuts of a manifest with a training checkpoint: greedy search, 320 ms chunks as in the browser.

This is a check that a checkpoint still works. Published error rates come from the runtime, not from here.

usage: transcribe.py CHECKPOINT TOK_DIR CUTS.jsonl.gz [--limit 20] [--recipe FILE] [--quant SCHEME]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "train"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("checkpoint")
p.add_argument("tok_dir")
p.add_argument("cuts")
p.add_argument("--langs", default="en,es,it,pt")
p.add_argument("--recipe", type=Path, default=ROOT / "recipes/zipformer_rnnt_pt.json")
p.add_argument("--limit", type=int, default=20)
p.add_argument("--chunk", type=int, default=16)
p.add_argument("--quant", default="", help="round the weights as the exporter does, e.g. all=4g64,join=8,dec=8,embed=8")
a = p.parse_args()

os.environ.update(V5_LANGS=a.langs, V5_TOK_SIZE="1024", V5_OWN_PIECES=a.langs)
sys.path[:0] = [str(ROOT / "zipformer_v9a"), str(ROOT / "support")]
import torch  # noqa: E402
import train as trainer  # noqa: E402
from asr_datamodule import LibriSpeechAsrDataModule  # noqa: E402
from fake_quant import fake_quant, parse, part  # noqa: E402
from kaldialign import edit_distance  # noqa: E402
from lhotse import CutSet, Fbank, FbankConfig  # noqa: E402
from v5tok import LANGS, Tokenizer  # noqa: E402

torch.set_num_threads(min(8, os.cpu_count() or 1))
parser = trainer.get_parser()
LibriSpeechAsrDataModule.add_arguments(parser)
recipe = json.loads(a.recipe.read_text(encoding="utf-8"))["args"]
params = trainer.get_params()
params.update(vars(parser.parse_args([x for k, v in recipe.items() for x in ("--" + k, str(v))])))
params.update(chunk_size=str(a.chunk), left_context_frames="128")
tok = Tokenizer(a.tok_dir)
params.update(vocab_size=tok.vocab_size, blank_id=0, sos_id=1, eos_id=1)

model = trainer.get_model(params)
model.lang_embed = torch.nn.Embedding(16, int(params.encoder_dim.split(",")[0]))
state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"]
state = {k.replace(".parametrizations.weight.original", ".weight"): v for k, v in state.items()}
if a.quant:
    scheme = parse(a.quant)
    for k, v in state.items():
        if v.is_floating_point() and v.dim() >= 2 and not k.startswith(("simple_am_proj", "simple_lm_proj")):
            state[k] = fake_quant(v, *scheme.get(part(k), scheme.get("rest", scheme.get("all"))))
model.load_state_dict(state, strict=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device).eval()

fbank = Fbank(FbankConfig(num_mel_bins=80))
errors = words = 0
with torch.inference_mode():
    for n, cut in enumerate(CutSet.from_file(a.cuts)):
        if n >= a.limit:
            break
        sup = cut.supervisions[0]
        lang = LANGS.index(sup.language)
        x = torch.as_tensor(fbank.extract(cut.load_audio(), 16000))
        x = torch.nn.functional.pad(x, (0, 0, 0, 30), value=math.log(1e-10))[None].to(device)
        model._v5_lang = torch.tensor([lang], device=device)
        enc, _ = model.forward_encoder(x, torch.tensor([x.shape[1]], device=device))
        enc = model.joiner.encoder_proj(enc[0])
        allowed = torch.full((tok.vocab_size,), -1.0e4, device=device)
        allowed[:32] = 0
        for code in {"en", sup.language}:
            allowed[slice(*tok.range(code))] = 0
        hyp = [-1, 0]

        def predict():
            y = torch.tensor([hyp[-2:]], device=device)
            return model.joiner.decoder_proj(model.decoder(y, need_pad=False))[0, 0]

        dec = predict()
        for frame in enc:
            for _ in range(5):  # at most 5 tokens in one 40 ms frame
                best = int((model.joiner(frame, dec, project_input=False) + allowed).argmax())
                if best == 0:
                    break
                hyp.append(best)
                dec = predict()
        text = tok.decode(hyp[2:])
        norm = [[w.strip(".,?!:;\"«»…").lower() for w in s.split()] for s in (sup.text, text)]
        errors += edit_distance(*norm)["total"]
        words += len(norm[0])
        print(f"REF {sup.text}\nHYP {text}")
print(f"WER {100 * errors / max(words, 1):.1f}% over {words} words")
