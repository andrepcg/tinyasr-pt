"""Set the speech detector's thresholds inside a model file: speech starts above ON and ends at or below OFF (the engine's own: 0.5 and 0.35).

    python tools/vad.py IN.tzf.gz OUT.tzf.gz --on 0.2 --off 0.1
"""
import argparse
import gzip
import struct
from pathlib import Path


def set_vad(data, on, off):
    """The model file (unpacked) with "vad_on" and "vad_off" among its text settings. The tensors stay where the 4-byte grid needs them."""
    if data[:3] != b"TZF" or data[3:4] not in b"34567":
        raise ValueError("not a model file with text settings (TZF3 to TZF7)")
    if not 0 <= off <= on <= 1:
        raise ValueError("needs 0 <= off <= on <= 1")
    at = 4

    def text():
        nonlocal at
        n = struct.unpack_from("<H", data, at)[0]
        at += 2 + n
        return data[at - n:at]
    count = struct.unpack_from("<I", data, at)[0]
    at += 4
    for _ in range(count):
        text()
        at += 4
    place = at
    count = struct.unpack_from("<I", data, at)[0]
    at += 4
    for _ in range(count):
        if text() in (b"vad_on", b"vad_off"):
            raise ValueError("this model file already has its own thresholds")
        text()
    new = b"".join(struct.pack("<H", len(s)) + s for s in (b"vad_on", b"%.2f" % on, b"vad_off", b"%.5f" % off))
    assert len(new) % 4 == 0
    return b"TZF7" + data[4:place] + struct.pack("<I", count + 2) + data[place + 4:at] + new + data[at:]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--on", type=float, required=True)
    p.add_argument("--off", type=float, required=True)
    a = p.parse_args()
    a.out.write_bytes(gzip.compress(set_vad(gzip.decompress(a.source.read_bytes()), a.on, a.off), 9, mtime=0))
