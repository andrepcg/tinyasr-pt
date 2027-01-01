"""The noisy test: each recording as an ordinary PC or phone in a real room would hear it, at one of three levels.

mild    phone at 30 cm, quiet room, noise 20 dB below the voice
medium  phone at arm's length (60 cm), noise 12 dB below, Opus at about 30 kbit/s
hard    phone on the desk (1.2 m), echoing room, noise 6 dB below, Opus at about 17 kbit/s, weaker microphone

A third of the clips is at each level, fixed by seed. This file shares no code or seeds with tools/degrade.py, which training uses.
Only the test has: a room calculated from its walls (training: a random dying tail), the voice bouncing off the desk, traffic that
swells and passes, bumps from handling the phone, noise suppression that leaves chirps behind, automatic gain that pumps, and Opus.
Both have people talking behind and a microphone that loses lows and highs, but made differently.
"""
import hashlib
import io
import json
import os
import zlib
from pathlib import Path

import numpy as np

RATE, SEED = 16000, 730411
LEVELS = {  # noise dB below voice, metres to the phone, wall absorption, top of the microphone Hz, suppression floor, Opus setting
    "mild": dict(snr=20, metres=.3, absorb=.35, top=7500, floor=.35, opus=None),
    "medium": dict(snr=12, metres=.6, absorb=.25, top=6500, floor=.2, opus=.90),
    "hard": dict(snr=6, metres=1.2, absorb=.16, top=5000, floor=.12, opus=.955),
}
KINDS = ("people", "traffic", "handling")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def spoken(x):
    """Level of the voice itself, leaving out the pauses."""
    return rms(x[np.abs(x) > .05 * np.abs(x).max()])


def convolve(x, h):
    size = len(x) + len(h)
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:len(x)]


def room(size, absorb, source, phone, rng, seconds=.35):
    """Echo of a box-shaped room: every wall mirrors the voice, and each mirror image arrives later and weaker."""
    axes = []
    for wall, s, m in zip(size, source, phone):
        n = np.arange(-int(343 * seconds / 2 / wall) - 1, int(343 * seconds / 2 / wall) + 2)
        axes.append((np.concatenate([2 * n * wall + s - m, 2 * n * wall - s - m]), np.concatenate([2 * np.abs(n), np.abs(n) + np.abs(n - 1)])))
    (x, a), (y, b), (z, c) = axes
    far = np.sqrt(x[:, None, None] ** 2 + y[None, :, None] ** 2 + z[None, None, :] ** 2)
    hits = a[:, None, None] + b[None, :, None] + c[None, None, :]
    direct = float(far[hits == 0][0])
    far = np.where(hits > 0, np.maximum(far + rng.uniform(-.04, .04, far.shape), direct), far)  # real walls are not perfect mirrors
    at = np.round((far - direct) / 343 * RATE).astype(int)
    keep = at < int(seconds * RATE)
    return np.bincount(at[keep], (np.sqrt(1 - absorb) ** hits * direct / far)[keep], int(seconds * RATE))


def background(kind, n, rng, voices, size, absorb, phone):
    t = np.arange(n) / RATE
    if kind == "people":  # one or two people talking across the room or behind the door
        y = np.zeros(n)
        for _ in range(int(rng.integers(1, 3))):
            v = voices[int(rng.integers(len(voices)))]
            v = np.resize(np.roll(v, int(rng.integers(len(v)))), n)
            y += convolve(v / rms(v), room(size, absorb, [w * rng.uniform(.8, .95) for w in size], phone, rng))
        return y
    freq, white = np.fft.rfftfreq(n, 1 / RATE), np.fft.rfft(rng.standard_normal(n))
    if kind == "traffic":  # a low rumble, and cars that come and go
        rumble, tyres = np.fft.irfft(white / (1 + (freq / 120) ** 1.5), n), np.fft.irfft(white * np.exp(-((freq - 900) / 700) ** 2), n)
        swell = sum(np.exp(-((t - rng.uniform(0, t[-1])) / rng.uniform(.5, 1.5)) ** 2) for _ in range(1 + int(t[-1] / 4)))
        return rumble / rms(rumble) * (.4 + swell) + .6 * tyres / rms(tyres) * swell
    y = .15 * np.fft.irfft(white / np.sqrt(np.maximum(freq, 80)), n) * np.sqrt(80)  # handling: thumps and rubbing on a quiet hiss
    for _ in range(max(2, int(t[-1] * 1.5))):
        at, m = int(rng.integers(0, max(1, n - 3000))), int(rng.integers(1200, 3000))
        k = np.arange(m) / RATE
        thump = np.sin(2 * np.pi * rng.uniform(60, 180) * k) * np.exp(-k * rng.uniform(25, 60)) + .3 * rng.standard_normal(m) * np.hanning(m)
        y[at:at + m] += (thump * rng.uniform(.4, 1))[:n - at]
    return y


def phone_microphone(x, top, rng):
    late = np.zeros(80)
    late[0], late[int(rng.integers(16, 64))] = 1, rng.uniform(.25, .5)  # the desk reflects the voice 1 to 4 ms later
    freq, low = np.fft.rfftfreq(len(x), 1 / RATE), rng.uniform(150, 260)
    return np.fft.irfft(np.fft.rfft(convolve(x, late)) * (freq / low) ** 2 / (1 + (freq / low) ** 2) / (1 + (freq / top) ** 10), len(x))


def suppress_noise(x, floor):
    """What browsers do to noise: subtract its usual spectrum. What is left over chirps, and quiet sounds of speech go too."""
    size, hop = 512, 128
    padded, window = np.pad(x, (size, 2 * size)), np.hanning(size + 1)[:-1]
    starts = range(0, len(padded) - size, hop)
    spec = np.fft.rfft(np.stack([padded[i:i + size] * window for i in starts]))
    power = np.abs(spec) ** 2
    usual = 2.5 * np.percentile(power, 20, axis=0)
    spec *= np.maximum(floor, np.sqrt(np.maximum(0, 1 - usual / np.maximum(power, 1e-12))))
    out, total = np.zeros(len(padded)), np.zeros(len(padded))
    for i, frame in zip(starts, np.fft.irfft(spec, size)):
        out[i:i + size] += frame * window
        total[i:i + size] += window ** 2
    return (out / np.maximum(total, 1e-3))[size:size + len(x)]


def automatic_gain(x, target=.1, most=16.0):
    """Turns down quickly and up slowly, so the noise swells in every pause."""
    step = RATE // 100
    level = np.sqrt(np.mean(np.pad(x, (0, -len(x) % step)).reshape(-1, step) ** 2, axis=1) + 1e-10)
    gain, now = np.empty(len(level)), min(most, target / max(1e-6, spoken(x)))
    for i, v in enumerate(level):
        want = min(most, target / v) if v > .1 * level.max() else min(most, now * 1.3)
        now += (want - now) * (.2 if want < now else .015)
        gain[i] = now
    return np.clip(x * np.interp(np.arange(len(x)), np.arange(len(gain)) * step, gain), -.98, .98)


def opus(x, setting):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, x, RATE, format="OGG", subtype="OPUS", compression_level=setting)
    b.seek(0)
    y = sf.read(b)[0]
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def spoil(x, level, kind, rng, voices):
    """One clip as the browser would hand it to the model."""
    o, x = LEVELS[level], np.asarray(x, np.float64)
    size = [rng.uniform(2.8, 4), rng.uniform(3.2, 5), rng.uniform(2.4, 2.9)]
    phone = [size[0] * rng.uniform(.35, .5), size[1] * rng.uniform(.35, .5), .8]
    angle = rng.uniform(0, 2 * np.pi)
    mouth = [phone[0] + o["metres"] * .8 * np.cos(angle), phone[1] + o["metres"] * .8 * np.sin(angle), phone[2] + .6 * o["metres"]]
    y = convolve(x, room(size, o["absorb"], mouth, phone, rng))
    z = background(kind, len(x), rng, voices, size, o["absorb"], phone)
    y = y + z * spoken(y) / rms(z) * 10 ** (-o["snr"] / 20)
    y = automatic_gain(suppress_noise(phone_microphone(y, o["top"], rng), o["floor"]))
    return (opus(y, o["opus"]) if o["opus"] else y).astype(np.float32)


def plan(ids):
    """{id: (level, kind)}: equal thirds, and every kind of noise equally often at every level."""
    order = sorted(ids, key=lambda i: zlib.crc32(f"{SEED} {i}".encode()))
    return {i: (list(LEVELS)[n % 3], KINDS[n // 3 % 3]) for n, i in enumerate(order)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def make(source, out, people):
    """Make the noisy copy of the clips in `source` once and reuse it. True if it had to be made. `people` are WAVs that talk behind."""
    import soundfile as sf
    source, out = Path(source), Path(out)
    clips = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    recipe = digest(__file__)
    wanted = [(c["id"], c["text"], digest(source.parent / c["audio"]), recipe) for c in clips]
    if out.exists():
        have = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [(c["id"], c["text"], c.get("made_from"), c.get("recipe")) for c in have] == wanted and all(
                (out.parent / c["audio"]).exists() and digest(out.parent / c["audio"]) == c["sha256"] for c in have):
            return False
    voices = [sf.read(p)[0] for p in people]
    out.parent.mkdir(parents=True, exist_ok=True)
    made, plans = [], plan([c["id"] for c in clips])
    for c, (*_, sha, _) in zip(clips, wanted):
        x, rate = sf.read(source.parent / c["audio"])
        if rate != RATE:
            raise SystemExit(f"{c['audio']}: need 16 kHz")
        level, kind = plans[c["id"]]
        path = out.parent / Path(c["audio"]).name
        sf.write(path, spoil(x, level, kind, np.random.default_rng([SEED, zlib.crc32(c["id"].encode())]), voices), RATE, subtype="PCM_16")
        made.append({**c, "audio": path.name, "level": level, "noise": kind, "made_from": sha, "recipe": recipe, "sha256": digest(path)})
    part = out.with_name(f"{out.name}.{os.getpid()}.part")
    part.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in made), encoding="utf-8")
    os.replace(part, out)
    return True
