"""Builds the folder that goes on the internet: the landing page, the engine and the model in parts.

    python tools/publish_site.py            writes exp/public/ (site/ and wrangler.jsonc). Publishes nothing.

Only the files named here are copied. Upload, from exp/public/, with CLOUDFLARE_API_TOKEN set: npx wrangler deploy
"""
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "exp/public"
PAGE = ("index.html", "en.html", "style.css", "site.mjs", "dictation.mjs", "worker.mjs", "mic.mjs", "preview.mjs", "results.json", "og-pt.png", "og-en.png", "licenses.txt")
SAFE = ("engine.mjs", "safe.mjs", "names.json.gz", "silero_vad.onnx.gz", "tinyasr.wasm", "tinyasr-relaxed.wasm")
LIMIT = 25 * 1024 * 1024  # Cloudflare's largest file
HEADERS = """/*
  Content-Security-Policy: default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; style-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'
  Permissions-Policy: microphone=(self), camera=(), geolocation=()
  Referrer-Policy: no-referrer
  X-Content-Type-Options: nosniff
  Strict-Transport-Security: max-age=31536000
/models/*
  Cache-Control: public, max-age=31536000, immutable
  Content-Type: application/octet-stream
"""
WRANGLER = """{
  // The landing page of TinyASR-PT. Files only: no code runs on the server.
  "name": "tinyasr-pt",
  "compatibility_date": "2026-12-01",
  "assets": { "directory": "./site", "not_found_handling": "none" },
  "routes": [{ "pattern": "tinyasr-pt.andrepcg.ovh", "custom_domain": true }],
  "workers_dev": false,
  "preview_urls": false
}
"""


def build(out=OUT):
    site = out / "site"
    shutil.rmtree(site, ignore_errors=True)
    (site / "runtime/safe").mkdir(parents=True)
    (site / "models").mkdir()
    for n in PAGE:
        shutil.copyfile(ROOT / "site" / n, site / n)
    for n in SAFE:
        shutil.copyfile(ROOT / "runtime/safe" / n, site / "runtime/safe" / n)
    name = re.search(r'(?m)^export const MODEL = "([^"]+)"', (site / "dictation.mjs").read_text(encoding="utf-8"))[1]
    model = (ROOT / f"models/{name}.tzf.gz").read_bytes()
    parts = -(-len(model) // (LIMIT - 1024 * 1024))
    each = -(-len(model) // parts)
    if parts > 1:
        for i in range(parts):
            (site / f"models/{name}.tzf.gz.{i + 1}").write_bytes(model[i * each:(i + 1) * each])
    else:
        (site / f"models/{name}.tzf.gz").write_bytes(model)
    worker, n = re.subn(r"(?m)^const PARTS = 1;", f"const PARTS = {parts};", (site / "worker.mjs").read_text(encoding="utf-8"))
    assert n == 1, "site/worker.mjs: the line with PARTS is gone"
    (site / "worker.mjs").write_text(worker, encoding="utf-8", newline="\n")
    (site / "_headers").write_text(HEADERS, encoding="utf-8", newline="\n")
    (out / "wrangler.jsonc").write_text(WRANGLER, encoding="utf-8", newline="\n")
    files = [f for f in site.rglob("*") if f.is_file()]
    assert all(f.stat().st_size <= LIMIT for f in files)
    return files


if __name__ == "__main__":
    for f in sorted(build()):
        print(f"{f.stat().st_size:>10}  {f.relative_to(OUT / 'site').as_posix()}")
