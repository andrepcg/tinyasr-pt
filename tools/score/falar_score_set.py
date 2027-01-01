"""Build a scoring set from public FalAR dev files: WAV clips and REF.jsonl for transcribe.mjs and score.py.

One row group from each file, so the clips come from many sessions. Nothing is filtered by quality: each line keeps the
dataset's own `cer`, and the scorer or a later split decides. The LOCKED part of FalAR (test) must not be used here.

usage: falar_score_set.py --out data/falar-dev --shards 0 1 3 4 6 7 9 10 [--clips 75]
"""
import argparse
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

REVISION = "2a48bad7c7a2248fbb38fdaddceb55a0c0f20d56"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--shards", type=int, nargs="+", required=True)
p.add_argument("--clips", type=int, default=75, help="clips per file, drawn at random with a fixed seed")
a = p.parse_args()
if (a.out / "ref.jsonl").exists():
    raise SystemExit(f"{a.out / 'ref.jsonl'} already exists")
(a.out / "wav").mkdir(parents=True, exist_ok=True)


def one(shard):
    fs = HfFileSystem(token=False, skip_instance_cache=True)
    name = f"datasets/inesc-id/FalAR@{REVISION}/data/dev-{shard:05d}-of-00011.parquet"
    table = pq.ParquetFile(fs.open(name, block_size=2**24))
    rows = table.read_row_group(shard % table.num_row_groups, columns=["ID", "wav", "speaker_id", "wrd", "cer", "date"]).to_pylist()
    rows = [r for r in rows if (r["wrd"] or "").strip() and r["cer"] is not None and r["speaker_id"] is not None]
    out = []
    for r in random.Random(shard).sample(rows, min(a.clips, len(rows))):
        audio, rate = sf.read(io.BytesIO(r["wav"]["bytes"]), dtype="int16")
        if rate != 16000 or audio.ndim != 1:
            raise SystemExit(f"{r['ID']}: expected 16 kHz mono, got {rate} Hz {audio.shape}")
        file = f"wav/{Path(r['ID']).name}.wav"
        sf.write(a.out / file, audio, 16000, subtype="PCM_16")
        out.append({"id": r["ID"], "audio": file, "text": " ".join(r["wrd"].split()), "speaker": str(int(r["speaker_id"])),
                    "cer": r["cer"], "date": r["date"], "seconds": round(len(audio) / rate, 2)})
    return out


with ThreadPoolExecutor(4) as pool:
    clips = [c for part in pool.map(one, a.shards) for c in part]
(a.out / "ref.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clips), encoding="utf-8")
print(f"{len(clips)} clips, {sum(c['seconds'] for c in clips) / 3600:.2f} h, {len({c['speaker'] for c in clips})} speakers, "
      f"{sorted({c['date'][:4] for c in clips})}")
