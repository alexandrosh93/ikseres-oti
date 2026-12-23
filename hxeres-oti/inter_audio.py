"""Inter in Cyprus. Voice, three brief crowd reactions and stadium effects only."""

import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

from make_video import HERE, SR
from var_audio import voice


def mix(cfg, target):
    assert cfg["music"] is False
    rng = np.random.default_rng(3111993)
    samples = round(cfg["duration"] * SR)
    out = np.zeros((samples, 2), dtype=np.float32)

    def emit(at, v, volume, pan=0):
        i = round(at * SR)
        count = min(samples - i, len(v))
        out[i : i + count] += v[:count, None] * volume * np.sqrt([1 - pan, 1 + pan])

    def span(duration):
        return np.arange(round(SR * duration)) / SR

    def band(s, lo, hi):
        a = sosfilt(
            butter(3, [lo, hi], fs=SR, output="sos", btype="bandpass"),
            rng.standard_normal(s.size),
        )
        return a / a.std()

    # Stadium sound is local to the goals. No continuous bed or rhythmic loop.
    for at, dur, level in [
        (19.39, 1.77, 0.035),
        (28.7, 1.94, 0.027),
        (34.29, 1.67, 0.033),
    ]:
        for side in (-0.91, 0.91):
            s = span(dur)
            stands = (
                0.32 * band(s, 370, 1030)
                + 0.17 * band(s, 1115, 3650)
                + 0.084 * band(s, 4000, 8400)
            )
            for _ in range(52):
                freq = rng.uniform(156, 460)
                pitch = np.interp(
                    s, np.linspace(0, dur, 11), rng.uniform(0.91, 1.06, 11)
                )
                phase = 2 * np.pi * freq / SR * np.cumsum(pitch)
                stands += 0.064 * (np.sin(phase) + 0.44 * np.sin(2 * phase))
            swell = np.interp(
                s,
                [0, 0.14, 0.33, 0.52, 0.7, dur - 0.32, dur],
                [0, 0.52, 1, 0.84, 0.83, 0.15, 0],
            )
            emit(at - 0.11, stands * swell, level, side)
            for _ in range(41):
                u = span(0.108)
                emit(
                    at + rng.uniform(0.09, dur - 0.3),
                    band(u, 600, 3900) * np.exp(-u * 64),
                    rng.uniform(0.001, 0.008),
                    side,
                )
    # Air passing the lens, light mechanical clacks for the hinged numbers.
    for at in [4.87, 9.46, 20.94, 26.39, 35.78]:
        s = span(0.43)
        g = np.sin(np.pi * s / 0.43) ** 4
        noise = 0.78 * band(s, 99, 640) + 0.2 * band(s, 628, 2120)
        emit(at - 0.244, noise * g * (1 - s / 0.43), 0.036, -0.69)
        emit(at - 0.237, noise * g * (s / 0.43), 0.036, 0.69)
    for at in [
        8.14,
        11.86,
        13.4,
        14.55,
        15.11,
        16.47,
        19.41,
        25.12,
        28.76,
        31.99,
        36.57,
        37.22,
        39.61,
        42.09,
    ]:
        s = span(0.118)
        emit(
            at,
            (0.72 * band(s, 440, 1080) + 0.26 * band(s, 2360, 6500)) * np.exp(-79 * s),
            0.051,
        )
        emit(at + 0.034, band(s, 640, 1800) * np.exp(-130 * s), 0.013)
    # Brief, quiet paper shutter when the original ticket appears.
    for at in [5.06, 5.16]:
        s = span(0.109)
        emit(
            at,
            (band(s, 850, 1940) + 0.61 * band(s, 4000, 6800)) * np.exp(-s * 71),
            0.038,
        )
    v = voice(cfg)
    out[: len(v)] += v[:, None]
    a = np.abs(out)
    master = np.sign(out) * (
        np.minimum(a, 0.49) + 0.39 * np.tanh(np.maximum(a - 0.49, 0) / 0.39)
    )
    write(str(target), SR, master.astype("f"))


if __name__ == "__main__":
    root = Path(HERE)
    mix(
        json.loads((root / "configs/inter.json").read_text()),
        root / ".cache/inter-mix.wav",
    )
