"""Train one version on this PC's card, the way train() in cloud/round_two.py does it.

python train_local.py NAME --mix '{"talks": 0.4, "short": 0.6}' --init data/soups/m-pod.pt --seed 1106 --end 9000

--mix: hours of each list, or a .json file holding that. --init: an averaged checkpoint to start from; without it, the original model.
A run that was interrupted carries on from its last whole checkpoint when the same command is given again, and by itself after a crash.
At the end the last four checkpoints are averaged into exp/NAME/soup.pt."""
import argparse
import ctypes
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "data/base/checkpoints/float32/en-es-it-pt"
LISTS = HERE / "data/run2/lists"
START = 1000


def localize(source, target):
    """The same list with this PC's paths. Every clip must be there."""
    lost = n = 0
    with gzip.open(source, "rt", encoding="utf-8") as f, gzip.open(target, "wt", encoding="utf-8") as g:
        for line in f:
            c = json.loads(line)
            for s in c["recording"]["sources"]:
                for old, new in (("/vol/", HERE / "data"), ("/tmp/data/", HERE / "data/audio")):
                    if s["source"].startswith(old):
                        s["source"] = new.as_posix() + "/" + s["source"][len(old):]
                lost += not Path(s["source"]).is_file()
            g.write(json.dumps(c, ensure_ascii=False) + "\n")
            n += 1
    if lost:
        raise SystemExit(f"{source.name}: {lost} of {n} clips have no audio here")
    print(f"{source.name}: {n} clips, all here", flush=True)


def start_from(soup, out):
    """As in the cloud: the averaged weights in the form of the original file."""
    from safetensors.torch import load_file, save_file
    import torch
    old, new = load_file(BASE / "model.safetensors"), torch.load(soup, map_location="cpu", weights_only=True)["model"]
    lost = [k for k in old if k not in new]
    if lost:
        raise SystemExit(f"{soup} lacks {len(lost)} layers, such as {lost[:3]}")
    save_file({k: new[k].to(v.dtype).clone().contiguous() for k, v in old.items()}, out)
    print(f"starting from {soup}, {len(old)} layers", flush=True)
    return out


def whole(exp):
    """The checkpoints of a stopped run; the newest is removed if it was cut off while being written."""
    import torch
    found = sorted(exp.glob("checkpoint-*.pt"), key=lambda f: int(f.stem.split("-")[1]))
    while found:
        try:
            torch.load(found[-1], map_location="cpu", weights_only=False)
            break
        except Exception as e:  # noqa: BLE001
            print(f"{found[-1].name} is not whole ({type(e).__name__}); removed", flush=True)
            found.pop().unlink()
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("--mix", required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--end", type=int, default=5000)
    p.add_argument("--max-duration", type=int, default=250)
    p.add_argument("--lr", type=float, default=0.07)
    p.add_argument("--extra", default="{}", help="more trainer settings as JSON, such as the --mwer ones")
    p.add_argument("--code", type=Path, default=HERE / "train", help="the folder with the training code")
    a = p.parse_args()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # this process asks Windows not to fall asleep while it runs
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal; the trainer inherits it
    exp, work = HERE / "exp" / a.name, HERE / "runs" / a.name
    if (exp / "soup.pt").exists():
        raise SystemExit("already trained")
    work.mkdir(parents=True, exist_ok=True)
    shares = json.loads(Path(a.mix).read_text(encoding="utf-8") if a.mix.endswith(".json") else a.mix)
    report = json.loads((LISTS / "report.json").read_text(encoding="utf-8"))
    weights = {k: v / report[k]["seconds_each"] for k, v in shares.items()}  # the trainer draws clips, not hours
    if not (work / "ready").exists():
        for k in shares:
            localize(LISTS / f"{k}.jsonl.gz", work / f"{k}.jsonl.gz")
        localize(HERE / "data/data/falardev.jsonl.gz", work / "falardev.jsonl.gz")
        (work / "ready").touch()
    (work / "mix.json").write_text(json.dumps({(work / f"{k}.jsonl.gz").as_posix(): round(w / sum(weights.values()), 4) for k, w in weights.items()}))
    config = json.loads((HERE / "run.json").read_text())
    config["args"].update({"seed": a.seed, "keep-last-k": 5, **json.loads(a.extra)})  # 1 GB each; the average needs the last four
    (work / "run.json").write_text(json.dumps(config, indent=1))
    init = start_from(a.init.resolve(), work / "init.safetensors") if a.init else BASE / "model.safetensors"
    crashes = 0
    while True:
        found = whole(exp)
        at = int(found[-1].stem.split("-")[1]) if found else START
        if at >= a.end:
            break
        resume = bool(found)
        print(time.strftime("%H:%M:%S"), f"continuing from {found[-1].name}" if resume else "starting fresh", flush=True)
        code = subprocess.run([sys.executable, a.code.resolve() / "run.py", "--icefall-root", HERE / "src/icefall", "--config", work / "run.json", "--exp-dir", exp,
                               "--init", init, "--tok-dir", BASE / "tokenizer", "--mix", work / "mix.json", "--dev", work / "falardev.jsonl.gz", "--langs", "en,es,it,pt",
                               "--start-step", str(START), "--end-step", str(a.end), "--cooldown", str((a.end - START) * 3 // 8), "--max-duration", str(a.max_duration),
                               "--save-every", "250", "--lr-scale", str(a.lr), *(["--resume"] if resume else [])]).returncode
        after = whole(exp)
        got = int(after[-1].stem.split("-")[1]) if after else START
        if got >= a.end:
            break
        crashes = 0 if got > at else crashes + 1
        print(time.strftime("%H:%M:%S"), f"the trainer stopped with code {code} at checkpoint {got}", flush=True)
        if crashes == 2:
            raise SystemExit("stopped twice without getting further")
    last = [exp / f"checkpoint-{a.end - k * 250}.pt" for k in (3, 2, 1, 0)]
    subprocess.run([sys.executable, a.code.resolve() / "checkpoint.py", *last, "--step", str(a.end), "--output", exp / "soup.tmp"], check=True)
    (exp / "soup.tmp").rename(exp / "soup.pt")
    print(time.strftime("%H:%M:%S"), "finished:", exp / "soup.pt", flush=True)


if __name__ == "__main__":
    main()
