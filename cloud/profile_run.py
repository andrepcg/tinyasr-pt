"""Where does the time of a training step go? One short A10 job; it changes no model, list or experiment.

    PYTHONUTF8=1 MSYS_NO_PATHCONV=1 modal run cloud/profile_run.py

One container, stopped after 6 minutes at the latest ($0.09 when it was run), no retries. It runs the real trainer with its loop
swapped for `bench` below: same model, loss, optimizer, dataset and augmentation. Reads run1/lists and run1/falar, writes
only run1/profile/result.jsonl. Prints one JSON line per measurement, so a timeout loses only what was still to come.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LIMIT = 6 * 60
HOURLY = 1.60  # USD, estimate: A10 with 6 cores and 20 GB at list price
LOCAL, WORK = Path("/tmp/data"), Path("/tmp/prof")


def say(**row):
    print("RESULT " + json.dumps(row), flush=True)


# ---- runs inside the trainer process -------------------------------------------------------------------------------

def inner(mode):
    """mode: "main" for the full series, "duo-N" for one of several trainers sharing the card."""
    support = os.environ["TRAINING_ROOT"]
    sys.path[:0] = ["/app/train/zipformer_v9a", support, support + "/tdt", "/opt/icefall"]
    sys.argv = json.loads((WORK / "argv.json").read_text())
    import train as T
    T.train_one_epoch = lambda **kw: bench(T, mode, **kw)
    T.main()


def bench(T, mode, params, model, optimizer, scheduler, sp, train_dl, scaler, **_):
    import gc
    import random
    import statistics as st

    import torch
    from lhotse import CutSet
    from lhotse.dataset import DynamicBucketingSampler
    from torch.utils.data import DataLoader

    model.train()
    T.set_batch_count(model, T.get_adjusted_batch_count(params))
    sync, now = torch.cuda.synchronize, time.perf_counter
    marks = {}

    def timed(name, f):
        def g(*a, **k):
            t = now()
            out = f(*a, **k)
            marks[name] = now() - t
            marks[name + "_end"] = now()
            return out
        return g
    model.forward_encoder = timed("encoder", model.forward_encoder)
    model.forward_transducer = timed("transducer", model.forward_transducer)

    # A small in-memory copy of the real mix: 90% parliament, 10% drug sentences by time
    cuts = {k: [c for c in CutSet.from_jsonl_lazy(f"/vol/run1/lists/{k}.jsonl.gz") if os.path.exists(c.recording.sources[0].source)]
            for k in ("falar", "drugs")}
    random.Random(1).shuffle(cuts["drugs"])
    room, few = sum(c.duration for c in cuts["falar"]) / 9, []
    for c in cuts["drugs"]:
        if room <= 0:
            break
        few.append(c)
        room -= c.duration
    both = cuts["falar"] + few
    random.Random(2).shuffle(both)
    both = CutSet.from_cuts(both)

    def loader(seconds, workers):
        sampler = DynamicBucketingSampler(both.repeat(), max_duration=seconds, shuffle=True, num_buckets=30, buffer_size=6000,
                                          num_cuts_for_bins_estimate=2000, drop_last=True)
        return DataLoader(train_dl.dataset, sampler=sampler, batch_size=None, num_workers=workers, pin_memory=True, prefetch_factor=4)

    def step(batch):
        """One step of the trainer's loop. "wait" = the processor has handed out all work and waits for the card."""
        t0 = now()
        params.batch_idx_train += 1
        with T.torch_autocast(enabled=params.use_autocast, dtype=params.dtype):
            loss, info = T.compute_loss(params=params, model=model, sp=sp, batch=batch, is_training=True)
        t1 = now()
        scaler.scale(loss).backward()
        t2 = now()
        sync()
        t3 = now()
        scheduler.step_batch(params.batch_idx_train)
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * params.v5_lr_scale
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        t4 = now()
        scaler._scale.item()
        sync()
        t5 = now()
        return {"step": t5 - t0, "forward": t1 - t0, "encoder": marks["encoder"], "transducer": marks["transducer"], "wait_forward": t1 - marks["transducer_end"],
                "backward": t3 - t1, "wait_backward": t3 - t2, "optimizer": t5 - t3, "wait_optimizer": t5 - t4,
                "audio": float(batch["supervisions"]["num_frames"].sum()) / 100, "clips": len(batch["supervisions"]["text"])}

    def series(name, batches, n, warm=4, **more):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rows, waits, it = [], [], iter(batches)
        try:
            for i in range(n + warm):
                t = now()
                batch = next(it)
                t = now() - t
                r = step(batch)
                if i >= warm:
                    rows.append(r)
                    waits.append(t)
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad()
            say(name=name, out_of_memory=True, **more)
            return
        m = {k: round(st.mean(r[k] for r in rows), 4) for k in rows[0]}
        total = m["step"] + st.mean(waits)
        say(name=name, steps=n, data_wait=round(st.mean(waits), 4), total=round(total, 4), median_step=round(st.median(r["step"] for r in rows), 4),
            audio_seconds_per_second=round(m["audio"] / total), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), **m, **more)

    def take(seconds, n):
        it = iter(loader(seconds, 5))
        return [next(it) for _ in range(n)]

    gc.collect()
    gc.freeze()
    gc.disable()
    if mode.startswith("duo"):
        batches = take(250, 12)
        (WORK / f"{mode}.ready").touch()
        others = int(os.environ["DUO"])
        while len(list(WORK.glob("duo-*.ready"))) < others:
            time.sleep(0.05)
        series(mode, batches * 5, 50, sharing=others)
    else:
        say(name="processor", model=next((s.split(":")[1].strip() for s in open("/proc/cpuinfo") if s.startswith("model name")), "?"), cores=os.cpu_count(),
            gpu=torch.cuda.get_device_name(), clips=len(both))
        t = now()
        s = iter(DynamicBucketingSampler(both.repeat(), max_duration=250, shuffle=True, num_buckets=30, buffer_size=6000, num_cuts_for_bins_estimate=2000, drop_last=True))
        some = [next(s) for _ in range(4)]
        t1 = now()
        for c in some:
            train_dl.dataset[c]
        say(name="loader, one core", sampler_start=round(t1 - t, 2), seconds_per_250s_batch=round((now() - t1) / 4, 3))

        small = take(250, 12)
        series("250 s, batches ready", small * 3, 30)
        gc.enable()
        series("250 s, normal garbage collection", small * 2, 20)
        gc.disable()
        series("250 s, 4 workers", loader(250, 4), 40, warm=8)
        for seconds in (500, 750):
            series(f"{seconds} s, batches ready", take(seconds, 8) * 3, 16)
        torch.cuda.empty_cache()
        series("500 s, 5 workers", loader(500, 5), 30, warm=8)

        try:  # how busy is the card, and with how many separate jobs?
            from torch.autograd import DeviceType
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for b in small[:2]:
                    step(b)
            gpu = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
            say(name="card", jobs_per_step=len(gpu) // 2, busy_seconds_per_step=round(sum(e.device_time for e in gpu) / 2e6, 4))
            print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=22, max_name_column_width=45), flush=True)
        except Exception as e:
            say(name="card", failed=repr(e)[:200])
        import cProfile
        import pstats
        p = cProfile.Profile()
        p.enable()
        for b in small[:4]:
            step(b)
        p.disable()
        pstats.Stats(p).sort_stats("tottime").print_stats(22)
    sys.stdout.flush()
    os._exit(0)


# ---- the container ---------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    inner(sys.argv[1])

import modal  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke import BASE, V, image, volume  # noqa: E402

app = modal.App("tinyasr-profile")


@app.function(image=image.add_local_python_source("smoke"), volumes={str(V): volume}, gpu="A10", cpu=6, memory=20480, timeout=LIMIT, max_containers=1, retries=0)
def measure():
    import shlex
    import shutil
    import threading
    t0 = time.time()
    out, results = V / "run1/profile", []
    LOCAL.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    tars = [*sorted((V / "run1/falar").glob("*.tar"))[::6], V / "run1/drugs-noisy.tar"]
    for p in [subprocess.Popen(["tar", "-xf", str(t), "-C", str(LOCAL)]) for t in tars]:
        if p.wait():
            raise RuntimeError("unpacking failed")
    print(f"unpacked {len(tars)} files in {time.time() - t0:.0f} s", flush=True)
    shutil.copy(V / "work/base.pt", WORK / "checkpoint-1000.pt")
    mix = WORK / "mix.json"
    mix.write_text(json.dumps({str(V / f"run1/lists/{k}.jsonl.gz"): w for k, w in (("falar", 0.65), ("drugs", 0.35))}))
    # The same arguments and environment that train/run.py gives the trainer
    cmd = [sys.executable, "/app/train/run.py", "--icefall-root", "/opt/icefall", "--config", "/app/train/recipes/zipformer_rnnt_pt.json", "--exp-dir", WORK,
           "--init", BASE / "model.safetensors", "--tok-dir", BASE / "tokenizer", "--mix", mix, "--dev", V / "data/falardev.jsonl.gz", "--langs", "en,es,it,pt",
           "--start-step", 1000, "--end-step", 5000, "--cooldown", 1500, "--max-duration", 250, "--save-every", 250, "--lr-scale", 0.07, "--dry-run"]
    line = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    (WORK / "argv.json").write_text(json.dumps(shlex.split(line)[1:]))
    env = {**os.environ, "TRAINING_ROOT": "/app/train/support", "V5_RECIPE": "zipformer_v9a", "V5_LANGS": "en,es,it,pt", "V5_TOK_DIR": str(BASE / "tokenizer"),
           "V5_TOK_SIZE": "1024", "V5_OWN_PIECES": "en,es,it,pt", "V5_TOK_ALIAS": "", "V5_BPE_DROPOUT": "0.0", "LHOTSE_DUR_TOL": "30.0", "OMP_NUM_THREADS": "1",
           "V9_SPEED": "0.9,1.1:0.3"}

    def start(mode, **more):
        return subprocess.Popen([sys.executable, __file__, mode], cwd="/app", env={**env, **more}, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def follow(*procs):
        def read(p):
            for s in p.stdout:
                if s.startswith("RESULT "):
                    results.append(json.loads(s[7:]))
                if " INFO [" not in s and "Warning" not in s:
                    print(s, end="", flush=True)
        threads = [threading.Thread(target=read, args=(p,)) for p in procs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for p in procs:
            p.wait()

    def store():
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
        volume.commit()

    follow(start("main"))
    store()
    print(f"{time.time() - t0:.0f} s so far", flush=True)
    if time.time() - t0 < LIMIT - 90:
        follow(*[start(f"duo-{i}", DUO="2") for i in range(2)])
        store()
    seconds = time.time() - t0
    return {"seconds": round(seconds), "about_usd": round(seconds / 3600 * HOURLY, 3), "results": results}


@app.local_entrypoint()
def main():
    r = measure.remote()
    print(f"{r['seconds']} s, about ${r['about_usd']}")
    for row in r["results"]:
        print(json.dumps(row))
