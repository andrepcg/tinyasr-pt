"""Fetch training audio from our own Modal volume (read-only): python fetch_audio.py talks short ...

Downloads up to 3 archives at once, unpacks one at a time into data/audio, compares every clip with the archive,
then deletes the local archive. Archives already done are skipped. Stops if less than 45 GB would stay free."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO = Path(os.environ.get("AUDIO_DIR", HERE / "data/audio"))  # on another disk: link AUDIO_DIR/SOURCE into data/audio
DL, DONE = Path(os.environ.get("DL_DIR", HERE / "data/dl")), HERE / "data/fetched.txt"
WHERE = {"falar": "run1/falar", "short": "run2/short", "tagarela": "run2/tagarela", "tagarela2": "run2/tagarela2"}  # the rest: run2/NAME.tar
ENV = {**os.environ, "MODAL_PROFILE": os.environ.get("MODAL_PROFILE", "default"), "PYTHONUTF8": "1"}
SPARE = 45e9


def modal(*args):
    return subprocess.run(["modal", "volume", *args], env=ENV, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def archives(source):
    folder = WHERE.get(source, "run2")
    rows = [(x.get("Filename") or x.get("filename"), int(x.get("Size") or x.get("size") or 0)) for x in json.loads(modal("ls", "--json", "tinyasr-smoke", folder))
            if (x.get("Type") or x.get("type")) == "file"]
    return sorted(r for r in rows if r[0].endswith(".tar") and (source in WHERE or r[0] == f"run2/{source}.tar"))


def fetch(job):
    remote, size = job
    here = DL / remote.replace("/", "_")
    for attempt in range(3):
        if shutil.disk_usage(DL).free - 2 * size < SPARE:
            raise SystemExit("too little disk space left")
        try:
            modal("get", "--force", "tinyasr-smoke", remote, str(here))
            if here.stat().st_size == size:
                return remote, here
            print(remote, "has the wrong size, again", flush=True)
        except subprocess.CalledProcessError as e:
            print(remote, "failed, again:", e.stderr[-200:], flush=True)
    raise SystemExit(f"could not fetch {remote}")


def unpack(remote, here, seen):
    clips = 0
    with tarfile.open(here) as t:
        members = [m for m in t.getmembers() if m.isfile()]
        for m in members:  # Windows ignores case in names
            low = m.name.lower()
            if seen.setdefault(low, m.name) != m.name:
                raise SystemExit(f"{m.name} and {seen[low]} differ only in case")
        t.extractall(AUDIO, filter="data")
        for m in members:
            if (AUDIO / m.name).stat().st_size != m.size:
                raise SystemExit(f"{m.name} was not unpacked whole")
            clips += 1
    here.unlink()
    with DONE.open("a", encoding="utf-8") as f:
        f.write(remote + "\n")
    return clips


if __name__ == "__main__":
    DL.mkdir(parents=True, exist_ok=True)
    AUDIO.mkdir(parents=True, exist_ok=True)
    done = set(DONE.read_text(encoding="utf-8").split()) if DONE.exists() else set()
    for source in sys.argv[1:]:
        jobs, seen, clips = [a for a in archives(source) if a[0] not in done], {}, 0
        print(source, len(jobs), "archives,", round(sum(s for _, s in jobs) / 1e9, 2), "GB", flush=True)
        with ThreadPoolExecutor(3) as pool:
            for remote, here in pool.map(fetch, jobs):
                clips += unpack(remote, here, seen)
        print(source, "done:", clips, "files,", round(shutil.disk_usage(DL).free / 1e9), "GB free", flush=True)
