import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
import degrade as d  # noqa: E402


def speech(seconds=2.0):
    t = np.arange(int(seconds * d.RATE)) / d.RATE
    return (np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0) * .3).astype(np.float32)


def test_keeps_length_and_range_and_repeats():
    x, seen = speech(), set()
    for seed in range(60):
        y, what = d.degrade(x, np.random.default_rng(seed), [speech(1), speech(.7)])
        assert len(y) == len(x) and np.isfinite(y).all() and .05 < np.abs(y).max() <= .9 and what
        seen |= {w.split()[0] for w in what}
        assert np.array_equal(y, d.degrade(x, np.random.default_rng(seed), [speech(1), speech(.7)])[0])
    assert seen == {"echo", "mic", "overload", "compression", *d.NOISES}


def test_noise_level():
    x, rng = speech(4), np.random.default_rng(0)
    for kind in d.NOISES:
        assert .01 < d._rms(d.noise(kind, len(x), rng, [speech(1)])) < 1000


def test_mp3_does_not_shift_speech():
    x = np.zeros(16000, np.float32)
    x[8000:8400] = np.sin(np.arange(400) / 3) * .8
    y = d.compress(x, np.random.default_rng(1))
    assert abs(int(np.argmax(np.convolve(y ** 2, np.ones(400), "same"))) - 8200) < 300


def test_recorded_rooms_and_noises():
    x = speech(2)
    room = np.zeros(8000, np.float32)
    room[900], room[2000] = 1, .3  # the sound arrives after 900 samples; that delay must go
    y = d.recorded_echo(x, np.random.default_rng(0), [room])
    assert len(y) == len(x) and np.argmax(np.correlate(y, x[:8000], "valid")[:2000]) < 5
    noises, seen = [speech(.3), speech(5)], set()
    for seed in range(60):
        y, what = d.degrade(x, np.random.default_rng(seed), [speech(1)], (([room]), noises))
        assert len(y) == len(x) and np.isfinite(y).all()
        seen |= {w.split()[0] for w in what}
    assert "recorded" in seen


def test_far_away_keeps_length_and_timing_and_repeats():
    x, seen = speech(3), set()
    room = np.exp(-np.arange(4000) / 600).astype(np.float32) * np.random.default_rng(3).standard_normal(4000).astype(np.float32)
    for seed in range(60):
        real = (([room]), [speech(.3), speech(5)]) if seed % 2 else None
        y, what = d.far_away(x, np.random.default_rng(seed), [speech(1), speech(.7)], real)
        assert len(y) == len(x) and np.isfinite(y).all() and .05 < np.abs(y).max() <= .9
        seen |= {w.split()[0] for w in what}
        assert np.array_equal(y, d.far_away(x, np.random.default_rng(seed), [speech(1), speech(.7)], real)[0])
    assert {"echo", "mic", "cleaned", "leveled", "call", "people", "recorded"} <= seen
    burst = np.zeros(32000, np.float32)
    burst[16000:16800] = np.sin(np.arange(800) / 3) * .8
    for effect in (d.cleaned, d.leveled, d.call):
        y = effect(burst, np.random.default_rng(1))
        assert abs(int(np.argmax(np.convolve(y ** 2, np.ones(800), "same"))) - 16400) < 300


def test_cleaning_lowers_noise_and_keeps_the_voice():
    rng, x = np.random.default_rng(0), speech(4)
    noise = rng.standard_normal(len(x)).astype(np.float32) * .02
    y = d.cleaned(x + noise, rng)
    silent, loud = np.abs(np.convolve(x ** 2, np.ones(800), "same")) < 1e-6, np.abs(x) > .1
    assert d._rms(y[silent][3000:]) < .8 * d._rms((x + noise)[silent][3000:]) and d._rms(y[loud]) > .6 * d._rms(x[loud])
