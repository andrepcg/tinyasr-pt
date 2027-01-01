"""The safe engine (runtime/safe) and evaluate.py's third mode."""
import json
import math
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/score")]
import evaluate as E  # noqa: E402
import gate as G  # noqa: E402

MODEL = ROOT / "exp/run1/profile/blend75-6bit.tzf.gz"
node = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


@node
def test_brake_correction_and_loading():
    r = subprocess.run(["node", "--test", str(ROOT / "tests/safe.test.mjs")], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout[-3000:]


def test_safe_is_a_third_mode_and_the_others_are_unchanged():
    assert list(E.MODES) == ["plain", "hints"] and list(G.WITH) == [*E.MODES, E.SAFE]
    old = ["node", str(ROOT / "tools/score/transcribe.mjs"), "--runtime", str(ROOT / "exp/browser"), "--model", "m", "--clips", "c", "--out", "o", "--workers", "5"]
    assert E.command("m", "c", "o", 5, E.MODES["plain"]) == old
    assert E.command("m", "c", "o", 5, E.MODES["hints"]) == old + ["--beam", "8", "--hints", str(ROOT / "drug-names/hints.txt")]
    assert E.command("m", "c", "o", 5, E.SAFE) == ["node", str(ROOT / "runtime/safe/transcribe.mjs"), "--model", "m", "--clips", "c", "--out", "o", "--workers", "5"]


def test_speed_in_three_modes():
    seen = []

    def run(model, clips, out, workers, extra):
        seen.append(extra)
        return {"speed_per_thread": 7}
    found = E.measure_speed({"new": "b"}, None, None, run, modes={**E.MODES, E.SAFE: E.SAFE})
    assert found == {"new": {"plain": 7, "hints": 7, "safe": 7}} and seen.count(E.SAFE) == 3


@node
@pytest.mark.skipif(not MODEL.exists(), reason="needs the model")
def test_whole_engine_on_made_up_sound(tmp_path):
    """Both engine files run, agree, take quiet sound and write nothing for silence and a tone."""
    for name, loud in (("silence", 0), ("tone", 0.002)):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes(b"".join(struct.pack("<h", round(32767 * loud * math.sin(i / 9))) for i in range(48000)))
    ref = tmp_path / "ref.jsonl"
    ref.write_text("".join(json.dumps({"id": n, "audio": f"{n}.wav"}) + "\n" for n in ("silence", "tone")), encoding="utf-8")
    for simd in ("plain", "auto"):
        out = tmp_path / f"{simd}.jsonl"
        subprocess.run([*E.command(MODEL, ref, out, 1, E.SAFE), "--simd", simd], check=True, capture_output=True)
        assert [r["text"] for r in E.rows(out)] == ["", ""]


SPOKEN = sorted((ROOT / "data/synthetic-owner-1/clips").glob("*.flac"))[:4]  # computer voices, no person


@node
@pytest.mark.skipif(not MODEL.exists() or not SPOKEN, reason="needs the model and the computer voices")
def test_live_quiet_and_plain_simd_give_the_same_text(tmp_path):
    """0.1 s at a time as from a microphone, or with the older engine file: the same words. 40 dB quieter: raised, not lost."""
    sf = pytest.importorskip("soundfile")
    for name, gain in (("ref", 1), ("quiet", 0.01)):
        for f in SPOKEN:
            x, rate = sf.read(f)
            sf.write(tmp_path / f"{name}-{f.stem}.wav", x * gain, rate, subtype="PCM_16")
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps({"id": f.stem, "audio": f"{name}-{f.stem}.wav"}) + "\n" for f in SPOKEN), encoding="utf-8")

    def text(name, *extra):
        out = tmp_path / "out.jsonl"
        subprocess.run([*E.command(MODEL, tmp_path / f"{name}.jsonl", out, 2, E.SAFE), *extra], check=True, capture_output=True)
        return [r["text"] for r in E.rows(out)]
    whole = text("ref")
    assert all(whole) and text("ref", "--chunk", "0.1") == whole and text("ref", "--simd", "plain") == whole
    assert all(text("quiet"))
