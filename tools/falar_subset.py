"""Take a few row groups of one public FalAR file and write 16 kHz clips and a shuffled cut manifest.

Reads only the row groups it needs, over HTTP, from the pinned revision. Targets are the `wrd` column; `transcription`
was made by a non-commercial model and is never read. Every dropped clip is counted.

usage: falar_subset.py --shard train_0-00000-of-00071 --row-groups 1 --source falar0 --tok-dir DIR --out DIR
"""
import argparse
import io
import os
import random
import sys
from collections import Counter
from pathlib import Path

REVISION = "2a48bad7c7a2248fbb38fdaddceb55a0c0f20d56"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--shard", required=True, help="file name in the dataset, or a local .parquet with the same columns")
p.add_argument("--row-groups", type=int, default=1)
p.add_argument("--source", required=True, help="short name; becomes the cut id prefix shown in the training log")
p.add_argument("--tok-dir", required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--max-cer", type=float, default=0.10)
p.add_argument("--langs", default="en,es,it,pt")
a = p.parse_args()

os.environ.update(V5_LANGS=a.langs, V5_TOK_SIZE="1024", V5_OWN_PIECES=a.langs)
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "train/support"), str(Path(__file__).resolve().parent / "score")]
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from falar_text import repair  # noqa: E402
from lhotse import CutSet, Recording, SupervisionSegment  # noqa: E402
from v5tok import Tokenizer  # noqa: E402

manifest = a.out / f"{a.source}.jsonl.gz"
if manifest.exists():
    sys.exit(f"{manifest} already exists")
if Path(a.shard).is_file():
    handle = open(a.shard, "rb")
else:
    from huggingface_hub import HfFileSystem
    handle = HfFileSystem(token=False).open(f"datasets/inesc-id/FalAR@{REVISION}/data/{a.shard}.parquet", block_size=2**24)
tok = Tokenizer(a.tok_dir)
audio_dir = a.out / a.source
audio_dir.mkdir(parents=True, exist_ok=True)
table = pq.ParquetFile(handle)
cuts, dropped, seen = [], Counter(), 0
for group in range(min(a.row_groups, table.num_row_groups)):
    for row in table.read_row_group(group, columns=["ID", "wav", "wrd", "cer"]).to_pylist():
        seen += 1
        text = " ".join((row["wrd"] or "").split())
        if not text:
            dropped["no text"] += 1
            continue
        if row["cer"] is None or row["cer"] > a.max_cer:
            dropped["text does not match the audio"] += 1
            continue
        text = repair(text)
        if text is None:
            dropped["damaged numbers in the text"] += 1
            continue
        if 2 in tok.encode(text, "pt"):
            dropped["character the tokenizer does not know"] += 1
            continue
        audio, rate = sf.read(io.BytesIO(row["wav"]["bytes"]), dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != 16000:
            audio = torchaudio.functional.resample(torch.from_numpy(audio), rate, 16000).numpy()
        if not 1.0 <= len(audio) / 16000 <= 30.0:
            dropped["shorter than 1 s or longer than 30 s"] += 1
            continue
        cid = f"{a.source}__{row['ID']}"
        path = audio_dir / f"{Path(row['ID']).name}.flac"
        sf.write(path, np.clip(audio, -1, 1), 16000)
        cut = Recording.from_file(path, recording_id=cid).to_cut()
        cut.id = cid
        cut.supervisions = [SupervisionSegment(id=cid, recording_id=cid, start=0, duration=cut.duration,
                                               channel=0, text=text, language="pt")]
        cuts.append(cut)
if not cuts:
    sys.exit(f"No usable clips; dropped {dict(dropped)}")
random.Random(0).shuffle(cuts)
CutSet.from_cuts(cuts).to_file(manifest)
print(f"{manifest}: kept {len(cuts)} of {seen} clips, {sum(c.duration for c in cuts) / 3600:.2f} h; dropped {dict(dropped)}")
