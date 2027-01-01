# Changes to the TinyASR training code

This folder is a modified copy of `train/` from [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
(Apache-2.0), revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Changed lines are marked `pt:` where that helps.

| File | Change | Why |
|---|---|---|
| `zipformer_v9a/train.py` | Imports `os` | Crashed at start |
| | Fails if the start checkpoint does not match the model exactly (`--strict-load`) | A wrong recipe trained random layers without an error |
| | Starts the running average from the loaded weights | It started from random weights |
| | No longer saves the sampler position | lhotse 2.0.1 crashes at the first checkpoint |
| | A resumed run draws a new random mix | It repeated the same order |
| | `--ft-batch-offset`, `--valid-interval`, `--freeze-encoder` | Fine-tuning schedules, more frequent validation, decoder-only stage |
| | Logs each source of the mix (cut ids `SOURCE__name`) and every reason for dropping a clip | Clips vanished silently |
| | `--mwer-scale`, `--mwer-rnnt-scale`, `--mwer-n`, `--mwer-words` (off by default); new file `mwer.py`, `model.py` keeps its encoder output for it | Minimum word error rate training on the N best transcripts |
| `support/export_tzf.py` | Imports `os` | Export crashed |
| `support/export_tzf2.py` | `LEVELS`: how many values a weight can take on each side of zero with `SIX_BIT=1` (31 is 6 bits; 11 makes the file about 16% smaller) | Room for a larger network under 50 MB |
| `checkpoint.py` | Keeps the model settings; `--config` reads them from a published `config.json` | An averaged model could not be exported |
| `run.py` | `--resume`; UTF-8 everywhere | Interrupted runs started again from zero |
| `prepare_cuts.py` | Reads its input as UTF-8 | Broke Portuguese accents on Windows |
| `recipes/zipformer_rnnt_pt.json` | New | The published recipe does not describe this model |
