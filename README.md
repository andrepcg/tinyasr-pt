# TinyASR for European Portuguese dictation

Fine-tuning [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) for dictation in European Portuguese, medicine names and doses
included. It runs in the browser, on the user's own device.

**Try it: [tinyasr-pt.andrepcg.ovh](https://tinyasr-pt.andrepcg.ovh/en)**. What changed and how it compares: [blog post](https://andrepcg.ovh/posts/tinyasr-pt/).

**Work in progress.** This repository holds the code only. The trained model is on [Hugging Face](https://huggingface.co/andrepcg/tinyasr-pt) and, with everything to host it yourself, under [releases](https://github.com/andrepcg/tinyasr-pt/releases). It is under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): free to use and adapt with credit, not for commercial use. The code is under Apache-2.0 ([LICENSE](LICENSE)); changes to the original
training code are listed in [train/CHANGES.md](train/CHANGES.md). Not here: the trained model, the training audio and text, and the test
sentences (so that they stay unseen). Some scripts and tests need these files and do not run without them.

To add dictation to your own page, use the [npm package](https://www.npmjs.com/package/tinyasr-pt); its readme has an example that loads from a CDN.

The model makes mistakes, in medicine names and doses too: always check the text.

| Folder | What it holds |
|---|---|
| `train/` | Training code (patched copy) |
| `tools/` | Compare model files, transcribe with a checkpoint, fetch a FalAR sample, convert the end-of-speech head |
| `tools/score/`, `tests/` | Portuguese scorer and its tests |
| `recorder/` | Local recording page |
| `runtime/` | Browser engine: the drug-name hints fix, and `safe/`, the engine with its safety checks |
| `page/` | Dictation page for this computer |
| `tools/podcasts.py` | Cuts episodes at pauses, labels them with two open models, keeps what agrees |
| `cloud/smoke.py` | GPU smoke test on Modal |
| `drug-names/` | Drug list |
| `site/` | The landing page. `tools/publish_site.py` builds the folder that goes online |
| `site/package/` | What the npm package and the model page add. `tools/build_release.py` builds both and a zip; `tools/release_check.mjs` tries them in a browser |
| `local-train/` | Training on a Windows PC with an NVIDIA card |
| `checkpoints/`, `models/` | Base model, downloaded (not in git) |

**Never upload or commit `doctor_messages.csv` or anything in `recordings/`.** Git ignores both, and the Modal script sends
only `train/` and `tools/`.

## Smoke test

```powershell
uv tool install modal
```
```powershell
modal setup
```
```powershell
$env:PYTHONUTF8 = 1; modal run cloud/smoke.py
```

`--only prepare`, `--only train` or `--only finish` runs one step. Then fetch the exported model:

```powershell
modal volume get tinyasr-smoke out/smoke.tzf.gz models/smoke.tzf.gz
```

## Scoring

Three steps: list the clips in a `ref.jsonl` (`id`, `audio`, `text`, and `speaker` whenever known), transcribe them with an
exported model, then score. `exp/browser/` holds the runtime files listed under "Browser check".

```powershell
node tools/score/transcribe.mjs --model exp/browser/base.tzf.gz --runtime exp/browser --clips data/falar-dev/ref.jsonl --out data/falar-dev/hyp.jsonl
```
```powershell
.venv/Scripts/python.exe -X utf8 tools/score/score.py data/falar-dev/ref.jsonl data/falar-dev/hyp.jsonl --lexicon drug-names/lexicon.csv --show 5
```

- Add `--baseline OLD.jsonl` to compare two models on the same clips. Trust a change only if it says "a clear difference".
- To transcribe with drug-name hints, add `--beam 8 --hints drug-names/hints.txt`.
- Add `--out result.json` to keep every number, with fingerprints of the scorer, the lexicon and the references.
- The text rules are in `tools/score/ptnorm.py`. Each one has a case in `tests/ptnorm_cases.txt`; add a case with every new rule.
- `drug-names/lexicon.csv` is built from the review spreadsheet by `tools/score/build_lexicon.py`. Rebuild it after the
  doctors' review. A `group` other than `core` (for example `unseen`) is reported separately.

```powershell
.venv/Scripts/python.exe -X utf8 -m pytest -q tests
```

## Trying dictation

```powershell
.venv/Scripts/python.exe page/server.py
```

A page opens at http://127.0.0.1:8790. Dictate with a microphone, or drop an audio file on it. Stop the server with Ctrl+C.

- The sound and the text stay in the browser and nothing is saved. The server gives out only the page, the engine and `models/*.tzf.gz`, to this computer only.
- Black text is finished. Grey text is the sentence still being spoken. "…" in it marks a possible drug name not yet confirmed.
- An underlined word may be a misspelt drug name ("nome por confirmar"). A word without a line can still be wrong.
- "Modo seguro" uses the drug list and its checks. Without it you see what the model hears, with no list.
- **Always check names and doses.** The model still confuses units.
- To try another model, add `?model=NAME` for `models/NAME.tzf.gz`. The usual one is the constant `MODEL` in `page/app.mjs`.

## Recording test sentences

```powershell
.venv/Scripts/python.exe recorder/server.py
```

A page opens at http://127.0.0.1:8770 and shows one sentence at a time. Clips are saved in `recordings/dev-1/<code>/` on this
computer, which Git ignores. Use a code such as `A01` for the reader, never a name. Stop with Ctrl+C; recording resumes at the
first missing sentence. With two microphones connected, the page can record both at once: the second one goes to `<code>/mic2/`.
For the second script, appointments and everyday speech, add `--script recorder/script-dev-2.txt --port 8771`. To score a reader:

```powershell
node tools/score/transcribe.mjs --model exp/browser/base.tzf.gz --runtime exp/browser --clips recordings/dev-1/A01/ref.jsonl --out recordings/dev-1/A01/published.jsonl
```
```powershell
.venv/Scripts/python.exe -X utf8 tools/score/score.py recordings/dev-1/A01/ref.jsonl recordings/dev-1/A01/published.jsonl --lexicon drug-names/lexicon.csv --show 10
```

`recorder/script-dev-1.txt` and `script-dev-2.txt` are for **testing only**: neither their sentences nor their recordings may enter training. Anyone other
than the project owner signs a consent form before recording.

## Browser check

`tools/browser_check/index.html` transcribes clips with any exported model. Copy it to `exp/browser/` together with
`runtime/tinyasr.wasm`, `drug-names/hints.txt`, a model, some clips, and `silero_vad.onnx.gz` from the
[engine](https://github.com/dkaraush/tinyasr) (commit `c2e03f2`). Then:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory exp/browser
```

Open `http://localhost:8765/?model=base.tzf.gz&lang=pt&beam=8&hints=hints.txt&clips=pt1.flac`. Leave out `beam` and `hints` for
the demo page's settings.

## Local environment

`.venv` has CPU versions of PyTorch 2.8.0, k2, lhotse 2.0.1 and icefall. It is enough for exporting, comparing and
transcribing. Real training needs Linux and a GPU. Before running a tool by hand:

```powershell
$env:PYTHONUTF8 = 1; $env:V5_LANGS = "en,es,it,pt"; $env:V5_TOK_SIZE = "1024"; $env:V5_OWN_PIECES = "en,es,it,pt"
```

A resumed run reads each manifest from the top again, so reshuffle long manifests before using `--resume`.
