"""Make clean 16 kHz speech sound like a real consulting room: echo, noise, a poor microphone, compression, uneven loudness.

    y, what = degrade(x, rng, voices)       what names the effects used, e.g. ["echo", "fan 12 dB", "mic"]
    y, what = far_away(x, rng, voices)      harder: a phone on the desk in a noisy room, after the browser has cleaned the sound

Everything can be generated here. `voices` are other clips, used as people talking behind. `real` is (rooms, noises), two lists of
recorded sounds; when given, about half the echoes and noises are recorded ones.
"""
import io

import numpy as np

RATE = 16000
NOISES = ("hiss", "fan", "hum", "clicks", "people")


def _shape(x, gain):
    """Filter in the frequency domain; gain maps frequencies in Hz to a factor."""
    return np.fft.irfft(np.fft.rfft(x) * gain(np.fft.rfftfreq(len(x), 1 / RATE)), len(x)).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def echo(x, rng):
    """A made-up room: a direct sound followed by a dying tail of 0.15 to 0.6 seconds, 2 to 14 dB below it."""
    length = rng.uniform(.15, .6)
    n = int(length * RATE)
    tail = rng.standard_normal(n) * 10 ** (-3 * np.arange(n) / n)
    tail[:int(rng.uniform(.002, .012) * RATE)] = 0
    tail *= 10 ** (-rng.uniform(2, 14) / 20) / np.sqrt(np.sum(tail ** 2))
    tail[0] = 1
    return _room(x, tail)


def _room(x, tail):
    size = len(x) + len(tail)
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(tail, size), size)[:len(x)]
    return (y * _rms(x) / _rms(y)).astype(np.float32)


def noise(kind, n, rng, voices):
    white = rng.standard_normal(n)
    if kind == "hiss":
        return _shape(white, lambda f: 1 / np.sqrt(np.maximum(f, 50)))
    if kind == "fan":
        low = rng.uniform(150, 600)
        return _shape(white, lambda f: 1 / (1 + (f / low) ** 2))
    if kind == "hum":
        t = np.arange(n) / RATE
        return (sum(rng.uniform(.1, 1) / k * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6)) for k in (1, 2, 3, 4, 6)) + .05 * white).astype(np.float32)
    if kind == "clicks":  # keyboard and desk
        y = .01 * white
        for at in rng.integers(0, max(1, n - 800), max(1, int(n / RATE * rng.uniform(2, 7)))):
            m = int(rng.integers(100, 800))
            part = rng.standard_normal(m) * np.exp(-np.arange(m) / (m / 6)) * rng.uniform(.3, 1)
            y[at:at + m] += part[:len(y[at:at + m])]
        return y.astype(np.float32)
    y = np.zeros(n, np.float32)  # people talking behind
    for _ in range(int(rng.integers(3, 7))):
        v = voices[int(rng.integers(len(voices)))]
        y += np.roll(np.resize(v, n), int(rng.integers(n))) / _rms(v)
    return y


def microphone(x, rng):
    low, high, peak = rng.uniform(80, 300), rng.uniform(3200, 7500), rng.uniform(800, 3500)
    boost = rng.uniform(-6, 8)
    return _shape(x, lambda f: (f / low) ** 2 / (1 + (f / low) ** 2) / (1 + (f / high) ** 6) * 10 ** (boost / 20 * np.exp(-((f - peak) / 700) ** 2)))


def compress(x, rng):
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(np.pad(x, (0, 4000)), -1, 1), RATE, format="MP3", subtype="MPEG_LAYER_III", bitrate_mode="CONSTANT", compression_level=float(rng.uniform(.75, .95)))
    b.seek(0)
    y = sf.read(b, dtype="float32")[0]
    size = len(x) + len(y)  # MP3 delays the sound; find by how much and undo it, or the last word gets cut
    match = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)
    y = y[int(np.argmax(match[:4000])):]
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def recorded_echo(x, rng, rooms):
    """A recorded room. Everything before its loudest moment is cut, or the speech would come late."""
    tail = rooms[int(rng.integers(len(rooms)))][:RATE]
    tail = tail[int(np.argmax(np.abs(tail))):]
    return _room(x, tail / max(1e-6, np.abs(tail).max()))


def recorded_noise(n, rng, noises):
    """Doors, coughs, paper, machines: one recorded sound, placed or repeated somewhere in the clip."""
    z = noises[int(rng.integers(len(noises)))]
    if len(z) >= n:
        at = int(rng.integers(len(z) - n + 1))
        return z[at:at + n]
    y = np.zeros(n, np.float32)
    for at in rng.integers(0, n - len(z) + 1, max(1, int(rng.uniform(.3, 1) * n / len(z)))):
        y[at:at + len(z)] += z
    return y


def degrade(x, rng, voices=(), real=None):
    x, what = np.asarray(x, np.float32), []
    while not what:
        y = x
        if rng.random() < .45:
            y = recorded_echo(y, rng, real[0]) if real and rng.random() < .5 else echo(y, rng)
            what.append("echo")
        if rng.random() < .7:
            kind = NOISES[int(rng.integers(len(NOISES) if len(voices) else len(NOISES) - 1))]
            snr = rng.uniform(10 if kind == "people" else 5, 25)
            loud = y[np.abs(y) > .05 * np.abs(y).max()]  # speech level, not counting pauses
            if real and rng.random() < .5:
                kind, z = "recorded", recorded_noise(len(y), rng, real[1])
            else:
                z = noise(kind, len(y), rng, voices)
            y = y + z * (_rms(loud) / _rms(z) * 10 ** (-snr / 20))
            what.append(f"{kind} {snr:.0f} dB")
        if rng.random() < .5:
            y = microphone(y, rng)
            what.append("mic")
        if rng.random() < .12:
            top = np.abs(y).max() * rng.uniform(.3, .7)
            y = np.clip(y, -top, top)
            what.append("overload")
        if rng.random() < .3:
            y = compress(y / max(1e-6, np.abs(y).max()) * .9, rng)
            what.append("compression")
    level = 10 ** (rng.uniform(-24, -1) / 20)
    return (y / max(1e-6, np.abs(y).max()) * level).astype(np.float32), what


def cleaned(x, rng):
    """Noise suppression as calls and browsers do it: follow the quietest level of every frequency, then turn down what is close to it."""
    size, hop = 320, 160
    window = np.sqrt(np.hanning(size + 1)[:-1])
    y = np.pad(np.asarray(x, np.float64), (size, 2 * size))
    count = (len(y) - size) // hop
    spec = np.fft.rfft(y[np.arange(count)[:, None] * hop + np.arange(size)] * window)
    power, floor, strength, rise = np.abs(spec) ** 2, rng.uniform(.08, .5), rng.uniform(1.5, 5), rng.uniform(1.005, 1.03)
    smooth = quiet = power[2:12].mean(0) + 1e-9  # the first two frames are padding
    last = np.ones(power.shape[1])
    for i, now in enumerate(power[:2 + len(x) // hop]):
        if i < 2:
            continue
        smooth = .7 * smooth + .3 * now
        quiet = np.minimum(quiet * rise, np.maximum(smooth, 1e-9))
        over = np.maximum(now / (strength * quiet) - 1, 0)
        last = .5 * last + .5 * np.maximum(floor, over / (over + 1))
        spec[i] *= last
    out = np.zeros(len(y))
    for i, frame in enumerate(np.fft.irfft(spec, size)):
        out[i * hop:i * hop + size] += frame * window
    return out[size:size + len(x)].astype(np.float32)


def leveled(x, rng):
    """Automatic volume: quiet passages, noise included, are slowly turned up; loud ones quickly turned down."""
    step = 320
    level = np.sqrt(np.mean(np.pad(x, (0, -len(x) % step)).reshape(-1, step) ** 2, axis=1) + 1e-10)
    goal, up, down, most = _rms(x) * rng.uniform(1, 2), rng.uniform(.02, .08), rng.uniform(.3, .8), rng.uniform(2, 6)
    gains, g = [], 1.0
    for v in level:
        want = float(np.clip(goal / v, 1 / most, most))
        g += (want - g) * (up if want > g else down)
        gains.append(g)
    return (x * np.interp(np.arange(len(x)), np.arange(len(gains)) * step, gains)).astype(np.float32)


def call(x, rng):
    """The Opus compression of internet calls, from good to poor."""
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, np.clip(x, -1, 1), RATE, format="OGG", subtype="OPUS", compression_level=float(rng.uniform(.85, .965)))
    b.seek(0)
    y = sf.read(b, dtype="float32")[0]
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def far_away(x, rng, voices=(), real=None):
    y, what = np.asarray(x, np.float32), []
    if rng.random() < .85:
        y = recorded_echo(y, rng, real[0]) if real and rng.random() < .6 else echo(y, rng)
        what.append("echo")
    loud = _rms(y[np.abs(y) > .05 * np.abs(y).max()])
    for _ in range(1 + (rng.random() < .3)):
        kind, snr = "people" if len(voices) and rng.random() < .35 else NOISES[int(rng.integers(len(NOISES) - 1))], rng.uniform(3, 16)
        if kind != "people" and real and rng.random() < .6:
            kind, z = "recorded", recorded_noise(len(y), rng, real[1])
        else:
            z = noise(kind, len(y), rng, voices)
        y = y + z * (loud / _rms(z) * 10 ** (-snr / 20))
        what.append(f"{kind} {snr:.0f} dB")
    for name, share, effect in (("mic", .8, microphone), ("cleaned", .6, cleaned), ("leveled", .5, leveled)):
        if rng.random() < share:
            y = effect(y, rng)
            what.append(name)
    if rng.random() < .65:
        y = call(y / max(1e-6, np.abs(y).max()) * .9, rng)
        what.append("call")
    level = 10 ** (rng.uniform(-24, -1) / 20)
    return (y / max(1e-6, np.abs(y).max()) * level).astype(np.float32), what
