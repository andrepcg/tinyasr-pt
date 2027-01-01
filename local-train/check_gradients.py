"""Whole model, one real batch, original weights: are loss and gradients on the card (bf16, as in training, and fp32)
the same as on the processor (fp32)? Random parts (dropout, layer skipping, random chunk sizes) are off.

python check_gradients.py [EXPERIMENT]     # any run made with train-local.bat; its settings are used"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    exp = HERE / "exp" / (sys.argv[1] if len(sys.argv) > 1 else "long")
    launch = json.loads((exp / "launch.json").read_text(encoding="utf-8"))
    os.environ.update(launch["environment"], TRAINING_ROOT=str(HERE / "train/support"), LHOTSE_DUR_TOL="30.0")
    sys.path[:0] = [str(HERE / "train/zipformer_v9a"), str(HERE / "src/icefall"), str(HERE / "train/support"), str(HERE / "train/support/tdt")]
    import torch
    import train as T
    from lhotse import CutSet
    from lhotse.dataset import K2SpeechRecognitionDataset
    from lhotse.dataset.input_strategies import OnTheFlyFeatures
    from lhotse import Fbank, FbankConfig
    from safetensors.torch import load_file
    from v5tok import LANGS, Tokenizer
    torch.set_num_threads(6)
    parser = T.get_parser()
    T.LibriSpeechAsrDataModule.add_arguments(parser)
    args = parser.parse_args(launch["command"][2:])
    params = T.get_params()
    params.update(vars(args))
    sp = Tokenizer(params.v5_tok_dir)
    params.blank_id, params.vocab_size, params.batch_idx_train = 0, sp.vocab_size, 100000
    params.sos_id = params.eos_id = 1
    model = T.get_model(params)
    model.lang_embed = torch.nn.Embedding(16, int(params.encoder_dim.split(",")[0]))
    torch.nn.init.zeros_(model.lang_embed.weight)
    table = torch.full((len(LANGS), params.vocab_size), -1.0e4)
    for i, l in enumerate(LANGS):
        table[i, :32] = 0.0
        for r in {"en", l}:
            a, b = sp.range(r)
            table[i, a:b] = 0.0
    model.register_buffer("v5_mask_table", table, persistent=False)
    res = model.load_state_dict(load_file(HERE / "data/base/checkpoints/float32/en-es-it-pt/model.safetensors"), strict=False)
    print("missing", res.missing_keys, "unexpected", res.unexpected_keys)
    cuts = list(CutSet.from_file(HERE / "lists/videos.jsonl.gz").subset(first=6))
    batch = K2SpeechRecognitionDataset(input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))), return_cuts=True)[CutSet.from_cuts(cuts)]
    model.eval()
    model.encoder._force_chunk = (16, 8)
    grads = {}
    import scaling
    scaling.CutoffEstimator.__call__ = lambda self, x: False  # the balancer skips the batches that use most memory: not here
    # The balancer and whitening penalties are switched on by a random draw, even in eval mode: PENALTIES=0 never, 1 always.
    draw = 0.999999 if os.environ.get("PENALTIES", "0") == "0" else 0.0021  # above 0.002: no debug printing
    __import__("random").random = lambda: draw
    # k2 stores the swoosh derivative in 8 bits with random rounding, so two runs differ even on one device. EXACT=1 uses the plain formula.
    if os.environ.get("EXACT") == "1":
        import k2
        def plain(off, shift):
            return lambda x: torch.nn.functional.softplus(x - off) - 0.08 * x - shift
        k2.swoosh_l, k2.swoosh_r = plain(4.0, 0.035), plain(1.0, 0.313261687)
    for name, dev, bf, seed in (("cpu fp32", "cpu", False, 0), ("cpu fp32, other seed", "cpu", False, 1), ("card fp32", "cuda", False, 0), ("card bf16", "cuda", True, 0)):
        model.to(dev)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf):
            loss, info = T.compute_loss(params=params, model=model, sp=sp, batch=batch, is_training=True)
        loss.backward()
        grads[name] = {k: p.grad.detach().float().cpu() for k, p in model.named_parameters() if p.grad is not None}
        print(f"{name}: {info}, tensors with gradient {len(grads[name])}, all finite {all(torch.isfinite(g).all() for g in grads[name].values())}", flush=True)
    ref = grads["cpu fp32"]
    total = sum(g.norm() ** 2 for g in ref.values()) ** .5
    for name in list(grads)[1:]:
        g = grads[name]
        assert g.keys() == ref.keys()
        flat = [torch.cat([x[k].flatten() for k in ref]).double() for x in (ref, g)]
        cos = {k: torch.nn.functional.cosine_similarity(ref[k].flatten(), g[k].flatten(), 0).item() for k in ref if ref[k].norm() > 1e-4 * total}
        worst = sorted(cos.items(), key=lambda x: x[1])[:4]
        print(f"{name} against cpu: cosine {torch.nn.functional.cosine_similarity(*flat, 0):.6f}, size ratio {flat[1].norm() / flat[0].norm():.5f}, "
              f"worst of {len(cos)} tensors {[(k, round(c, 4)) for k, c in worst]}")
