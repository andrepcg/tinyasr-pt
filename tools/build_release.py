"""Builds what a release is made of, in exp/release/. Publishes nothing.

    python tools/build_release.py --version 1.0.0 [--repo andrepcg/tinyasr-pt]

npm/          the package: the page's own code and the engine, without the model. Its model address points at the Hugging Face tag vVERSION.
huggingface/  the model, its card and the licences
tinyasr-pt-VERSION.zip   everything for hosting it all oneself: the package with the model inside and an example page
"""
import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exp/release"
FILE = "tinyasr-pt.tzf.gz"
CODE = ("dictation.mjs", "worker.mjs", "mic.mjs", "preview.mjs", "licenses.txt")
SAFE = ("engine.mjs", "safe.mjs", "names.json.gz", "silero_vad.onnx.gz", "tinyasr.wasm", "tinyasr-relaxed.wasm")
EXAMPLE = """<!doctype html>
<html lang="pt-PT">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TinyASR-PT</title>
<button id="go">Ditar</button>
<p id="text"></p>
<script type="module">
  // Serve this folder over HTTPS or from localhost, for example with: npx serve
  import { Dictation } from "./index.mjs";
  const go = document.getElementById("go"), text = document.getElementById("text");
  let d, on = false;
  go.onclick = async () => {
    go.disabled = true;
    d ??= await Dictation.open({ onProgress: p => { go.textContent = `${Math.round(p.bytes / 1e6)} MB`; }, onSentence: parts => { text.append(" ", parts.map(p => p.text).join("")); } });
    on ? await d.stop() : await d.start();
    on = !on;
    go.textContent = on ? "Parar" : "Ditar";
    go.disabled = false;
  };
</script>
"""


def constant(text, name, value):
    text, n = re.subn(rf'(?m)^export const {name} = "[^"]*";', f'export const {name} = "{value}";', text)
    assert n == 1, f"site/dictation.mjs: the line with {name} is gone"
    return text


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", required=True)
    p.add_argument("--repo", default="andrepcg/tinyasr-pt")
    a = p.parse_args()
    assert re.fullmatch(r"\d+\.\d+\.\d+", a.version)
    code = (ROOT / "site/dictation.mjs").read_text(encoding="utf-8")
    name = re.search(r'(?m)^export const MODEL = "([^"]+)"', code)[1]
    results = json.loads((ROOT / "site/results.json").read_text(encoding="utf-8"))
    assert results["name"] == name, "site/results.json is about another model"
    model = (ROOT / f"models/{name}.tzf.gz").read_bytes()
    sha = hashlib.sha256(model).hexdigest()
    url = f"https://huggingface.co/{a.repo}/resolve/v{a.version}/{FILE}"
    med = results["medicines"][0]
    rows = ["| Model | Size | " + " | ".join(t["en"] for t in results["tests"]) + " |", "|---|---|" + "---|" * len(results["tests"])]
    for r in results["rows"]:
        size = f"{r['mb'] / 1000:.1f} GB" if r["mb"] >= 1000 else f"{r['mb']} MB"
        cells = [r["model"], size, *(f"{r[t['id']]:.1f}" for t in results["tests"])]
        rows.append("| " + " | ".join(f"**{c}**" if r["ours"] else c for c in cells) + " |")
    fill = {"VERSION": a.version, "REPO": a.repo, "FILE": FILE, "SHA": sha, "MB": str(round(len(model) / 1e6)), "TABLE": "\n".join(rows),
            "NAMES": str(med["names"]), "DOSES": str(med["doses"]), "NOISY": str(med["noisy"])}

    def text(f):
        t = (ROOT / "site/package" / f).read_text(encoding="utf-8")
        for k, v in fill.items():
            t = t.replace(f"@{k}@", v)
        assert not re.search(r"@[A-Z]+@", t), f
        return t

    shutil.rmtree(OUT, ignore_errors=True)
    npm, hf = OUT / "npm", OUT / "huggingface"
    (npm / "runtime/safe").mkdir(parents=True)
    hf.mkdir()
    for n in CODE:
        shutil.copyfile(ROOT / "site" / n, npm / n)
    for n in SAFE:
        shutil.copyfile(ROOT / "runtime/safe" / n, npm / "runtime/safe" / n)
    for n in ("index.mjs", "index.d.ts"):
        shutil.copyfile(ROOT / "site/package" / n, npm / n)
    shutil.copyfile(ROOT / "LICENSE", npm / "LICENSE")
    write(npm / "dictation.mjs", constant(constant(code, "MODEL_URL", url), "MODEL_SHA256", sha))
    write(npm / "README.md", text("README.md"))
    write(npm / "package.json", json.dumps({
        "name": "tinyasr-pt", "version": a.version, "description": "Dictation in European Portuguese inside the browser: 46 MB, nothing is sent anywhere",
        "keywords": ["speech-to-text", "speech-recognition", "dictation", "portuguese", "pt-PT", "webassembly", "offline"],
        "type": "module", "main": "./index.mjs", "types": "./index.d.ts",
        "exports": {".": {"types": "./index.d.ts", "default": "./index.mjs"}, "./*": "./*"},
        "license": "Apache-2.0", "homepage": "https://tinyasr-pt.andrepcg.ovh/en", "repository": {"type": "git", "url": "git+https://github.com/andrepcg/tinyasr-pt.git"},
    }, indent=2, ensure_ascii=False) + "\n")
    (hf / FILE).write_bytes(model)
    write(hf / "README.md", text("model-card.md"))
    shutil.copyfile(ROOT / "site/licenses.txt", hf / "licenses.txt")
    with zipfile.ZipFile(OUT / f"tinyasr-pt-{a.version}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(npm.rglob("*")):
            if f.is_file() and f.name not in ("dictation.mjs", "package.json"):
                z.write(f, f"tinyasr-pt/{f.relative_to(npm).as_posix()}")
        z.writestr("tinyasr-pt/dictation.mjs", code)  # no outside address: the model lies beside it
        z.write(hf / FILE, f"tinyasr-pt/models/{name}.tzf.gz", zipfile.ZIP_STORED)
        z.writestr("tinyasr-pt/example.html", EXAMPLE)
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f"{f.stat().st_size:>10}  {f.relative_to(OUT).as_posix()}")


if __name__ == "__main__":
    main()
