import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from vad import set_vad  # noqa: E402


def name(s):
    return struct.pack("<H", len(s)) + s


def model(text, tail=b"tensors"):
    return (b"TZF3" + struct.pack("<I", 1) + name(b"shared") + struct.pack("<i", 32)
            + struct.pack("<I", len(text)) + b"".join(name(k) + name(v) for k, v in text) + tail)


def test_adds_the_thresholds_and_keeps_the_grid():
    old, new = model([(b"langs", b"pt")]), None
    new = set_vad(old, 0.2, 0.1)
    assert new == b"TZF7" + model([(b"langs", b"pt"), (b"vad_on", b"0.20"), (b"vad_off", b"0.10000")])[4:]
    assert (len(new) - len(old)) % 4 == 0


@pytest.mark.parametrize("on, off", [(0.1, 0.2), (1.2, 0.1), (0.5, -0.1)])
def test_refuses_wrong_thresholds(on, off):
    with pytest.raises(ValueError):
        set_vad(model([]), on, off)


def test_refuses_other_files_and_a_second_time():
    with pytest.raises(ValueError):
        set_vad(b"RIFF" + bytes(20), 0.2, 0.1)
    with pytest.raises(ValueError):
        set_vad(set_vad(model([]), 0.2, 0.1), 0.3, 0.1)
