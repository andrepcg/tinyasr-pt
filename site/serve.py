"""Serves the draft landing page on this computer only, with the same rules as page/server.py.

    python site/serve.py [--port 8795]

The engine (runtime/safe/) and the model (models/) come from the project's own folders. A web host needs copies of both beside index.html.
"""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("page_server", HERE.parent / "page/server.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

NAMES = ("index.html", "en.html", "style.css", "site.mjs", "dictation.mjs", "worker.mjs", "mic.mjs", "preview.mjs", "results.json", "example.html", "example.mjs")
base.TYPES[".json"] = "application/json; charset=utf-8"
base.FILES = {k: v for k, v in base.FILES.items() if k.startswith("/runtime/")} | {f"/{n}": HERE / n for n in NAMES} | {"/": HERE / "index.html"}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8795)
    server = base.Server(("127.0.0.1", p.parse_args().port), base.Handler)
    print(f"Open http://127.0.0.1:{server.server_address[1]} (Ctrl+C stops it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
