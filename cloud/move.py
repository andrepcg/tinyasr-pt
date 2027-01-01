"""Copy training files from one Modal account to another without passing through this computer.

    python cloud/move.py FROM TO PATH...        two names from `modal profile list`, then files or folders on the volume

    python cloud/move.py FROM_PROFILE TO_PROFILE base data work run1/falar run2/short

A web address in the FROM account serves only the named files, read-only, to callers who send a random key made for this one copy.
The TO account fetches them and compares sizes and SHA-256. The address is gone when this script ends. Files already there with the right size are skipped.
Never name people's recordings, doctor messages or the interview test: PRIVATE is refused.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

V = Path("/vol")
PRIVATE = re.compile(r"camoes|recording|doctor|openrouter", re.I)
app = modal.App("tinyasr-move")
image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]", "requests")
volume = modal.Volume.from_name("tinyasr-smoke", create_if_missing=True)
secret = modal.Secret.from_dict({"MOVE_KEY": os.environ.get("MOVE_KEY", ""), "MOVE_PATHS": os.environ.get("MOVE_PATHS", "[]")})


def named():
    """The files that may be read, by their path on the volume."""
    out, top = {}, V.resolve()  # /vol is a link on Modal
    for p in json.loads(os.environ["MOVE_PATHS"]):
        root = (V / p).resolve()
        if top not in root.parents:
            raise ValueError(p)
        for f in [root] if root.is_file() else sorted(root.rglob("*")):
            name = f.relative_to(top).as_posix()
            if f.is_file() and not f.is_symlink() and not PRIVATE.search(name):
                out[name] = f
    return out


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(image=image, volumes={str(V): volume.with_mount_options(read_only=True)}, secrets=[secret], cpu=2, max_containers=3, timeout=3600, scaledown_window=60)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def share():
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.responses import FileResponse
    files, key = named(), os.environ["MOVE_KEY"]

    def allowed(x_key: str = Header("")):
        if len(key) < 32 or not hmac.compare_digest(x_key.encode(), key.encode()):
            raise HTTPException(403)

    web = FastAPI(dependencies=[Depends(allowed)], docs_url=None, redoc_url=None, openapi_url=None)

    def one(name):
        if name not in files:
            raise HTTPException(404)
        return files[name]

    @web.get("/list")
    def listing():
        return {n: f.stat().st_size for n, f in files.items()}

    @web.get("/file")
    def file(name: str):
        return FileResponse(one(name))

    @web.get("/sha")
    def checksum(name: str):
        return sha(one(name))
    return web


@app.function(image=image, volumes={str(V): volume}, secrets=[secret], cpu=4, memory=4096, timeout=3600, max_containers=1)
def fetch(url):
    from concurrent.futures import ThreadPoolExecutor

    import requests
    head, t0 = {"X-Key": os.environ["MOVE_KEY"]}, time.time()

    def ask(path, **kw):
        r = requests.get(url + path, headers=head, timeout=300, **kw)
        if r.status_code >= 500:
            print(f"{path}: {r.status_code} {r.text[:200]}", flush=True)
        r.raise_for_status()
        return r

    def one(item):
        name, size = item
        to = (V / name).resolve()
        if V.resolve() not in to.parents or PRIVATE.search(name):
            raise ValueError(name)
        if to.exists() and to.stat().st_size == size:
            return 0
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_name(to.name + ".part")
        for left in (3, 2, 1, 0):
            try:
                with ask("/file", params={"name": name}, stream=True) as r, open(part, "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
                if part.stat().st_size == size and sha(part) == ask("/sha", params={"name": name}).json():
                    part.replace(to)
                    return size
            except requests.RequestException:
                if not left:
                    raise
            time.sleep(3)
        raise RuntimeError(f"{name}: does not match after four tries")

    for wrong in ({}, {"X-Key": "x" * 43}):  # the door must be closed to everyone else
        if requests.get(url + "/list", headers=wrong, timeout=300).status_code != 403:
            raise RuntimeError("the address answers without the key: nothing copied")
    want = ask("/list").json()
    with ThreadPoolExecutor(12) as pool:
        got = sum(pool.map(one, want.items()))
    volume.commit()
    return f"{len(want)} files, {sum(want.values()) / 1e9:.1f} GB, all sizes right; {got / 1e9:.1f} GB copied now and checked, {time.time() - t0:.0f} s"


@app.local_entrypoint()
def take(url: str):
    print(fetch.remote(url))


def main(source, target, *paths):
    if not paths or any(PRIVATE.search(p) for p in paths):
        raise SystemExit("name the files to copy; private ones are refused")
    env = {**os.environ, "MOVE_KEY": secrets.token_urlsafe(32), "MOVE_PATHS": json.dumps(paths), "PYTHONUTF8": "1", "MSYS_NO_PATHCONV": "1", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
    door = subprocess.Popen(["modal", "serve", __file__], env={**env, "MODAL_PROFILE": source}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    text, url = "", None
    try:
        while not url:
            line = door.stdout.readline()
            if not line:
                raise SystemExit("the source account did not open:\n" + text[-1500:])
            text += line
            url = re.search(r"https://[\w.-]+\.modal\.run", re.sub(r"\x1b\[[0-9;]*m", "", line))
        threading.Thread(target=door.stdout.read, daemon=True).start()  # a full pipe would stop the server
        subprocess.run(["modal", "run", f"{__file__}::take", "--url", url[0]], env={**env, "MODAL_PROFILE": target}, check=True)
    finally:  # ending the program here is not enough: its app would stay reachable
        door.terminate()
        opened = re.search(r"\bap-\w{10,}", text)
        if opened:
            subprocess.run(["modal", "app", "stop", opened[0], "--yes"], env={**env, "MODAL_PROFILE": source}, capture_output=True)
            for _ in range(12):  # stopping takes a moment
                apps = json.loads(subprocess.run(["modal", "app", "list", "--json"], env={**env, "MODAL_PROFILE": source}, capture_output=True, text=True, encoding="utf-8").stdout)
                state = next((a["state"] for a in apps if a["app_id"] == opened[0]), "stopped")
                if state == "stopped":
                    break
                time.sleep(5)
            print("the address is closed" if state == "stopped" else f"CLOSE IT BY HAND: modal app stop {opened[0]} (state {state})")


if __name__ == "__main__":
    main(*sys.argv[1:])
