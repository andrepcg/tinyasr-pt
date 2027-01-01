#!/usr/bin/env python3
"""Average or slim tensor-only checkpoints; floating tensors are saved in float32."""
import argparse
import json
import pathlib
from pathlib import Path

# pt: the exporter reads these from the checkpoint, and upstream averages leave them out
ARCH_KEYS = ('num_encoder_layers', 'downsampling_factor', 'feedforward_dim', 'num_heads', 'encoder_dim',
             'query_head_dim', 'value_head_dim', 'pos_head_dim', 'cnn_module_kernel')
SCALAR_KEYS = {'pos_dim': 'pos_dim', 'decoder_dim': 'decoder_dim', 'joiner_dim': 'joiner_dim',
               'context_size': 'context', 'blank_id': 'blank'}


def config_settings(path):
    """Model settings from a published config.json, spelled the way the trainer saves them."""
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))['runtime_config']
    out = {k: int(cfg[v]) for k, v in SCALAR_KEYS.items()}
    for k in ARCH_KEYS:
        out[k] = ','.join(str(cfg[f'{k}.{i}']) for i in range(cfg['n_stacks']))
    return out


def load(path):
    import torch
    if Path(path).suffix == '.safetensors':
        from safetensors.torch import load_file
        return load_file(str(path)), {}
    # pt: trainer checkpoints also store paths; allow those types instead of switching the safe loader off
    torch.serialization.add_safe_globals([pathlib.Path, pathlib.PosixPath, pathlib.WindowsPath])
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if 'model' not in checkpoint:
        return checkpoint, {}
    return checkpoint['model'], {k: checkpoint[k] for k in (*SCALAR_KEYS, *ARCH_KEYS) if k in checkpoint}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--step', type=int, default=1000)
    parser.add_argument('--config', type=Path, help='published config.json, for inputs without model settings')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Refusing to overwrite {args.output}')
    state, settings = None, config_settings(args.config) if args.config else {}
    for path in args.inputs:
        current, found = load(path)
        settings = settings or found
        if not current or any(not torch.is_tensor(v) for v in current.values()):
            parser.error(f'{path} is not a tensor state dict')
        if state is None:
            state = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in current.items()}
        else:
            if state.keys() != current.keys():
                parser.error(f'{path}: tensor keys differ')
            for k, v in current.items():
                if state[k].shape != v.shape:
                    parser.error(f'{path}: shape mismatch for {k}')
                if v.is_floating_point():
                    state[k].add_(v.float())
                elif not torch.equal(state[k], v):
                    parser.error(f'{path}: non-floating buffer differs: {k}')
    for k, v in state.items():
        if v.is_floating_point():
            v.div_(len(args.inputs))
            if not torch.isfinite(v).all():
                parser.error(f'Non-finite tensor: {k}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(settings, model=state, batch_idx_train=args.step, cur_epoch=1,
                    best_train_epoch=1, best_valid_epoch=1,
                    best_train_loss=float('inf'), best_valid_loss=float('inf')), args.output)
    print(args.output)


if __name__ == '__main__':
    main()
