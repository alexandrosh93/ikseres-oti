"""One spoken Christmas wish with a short glockenspiel arrangement."""

import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

from christmas_music import decoded
from make_video import HERE, SR

ROOT = Path(HERE)
TAU = np.pi * 2


def mix(cfg, target):
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    score = np.zeros((n, 2), "f")
    rng = np.random.default_rng(25)

    def put(at, y, level, pan=0):
        pos = round(SR * at)
        total = min(len(y), n - pos)
        if total > 0:
            score[pos : pos + total] += (
                y[:total, None] * np.sqrt([1 - pan, 1 + pan]) * level
            )

    def env(s, a, d, r):
        return np.minimum(s / a, 1) * np.exp(-d * s) * np.minimum(1, (s[-1] - s) / r)

    def note(m):
        return 440 * 2 ** ((m - 69) / 12)

    def chime(at, m, g, pan=0):
        s = t[: int(SR * 1.63)]
        w = TAU * note(m) * s
        y = sum(
            np.sin(r * w) * env(s, 0.0045, d, 0.31) * v
            for r, d, v in [
                (1, 3.8, 1),
                (2.004, 4.7, 0.32),
                (3.015, 6, 0.12),
                (4.19, 7, 0.056),
            ]
        )
        put(at, y, g, pan)

    def pizz(at, m, g, duration):
        s = t[: round(SR * duration)]
        w = TAU * note(m) * (s + 0.00012 * (1 - np.exp(-s * 145)))
        y = sum(
            np.sin(w * k + 0.19 * k)
            * env(s, 0.004, 3.55 + k * 1.47, 0.112)
            * 0.68 ** (k - 1)
            for k in range(1, 7)
        )
        put(at, y, g, (m - 58) / 75)

    def bow(at, m, amp, d):
        s = t[: round(d * SR)]
        for pan in [-0.67, 0.67]:
            ph = (
                TAU * note(m) * (s * (1 + 0.0041 * pan) + 0.0001 * np.sin(29 * s + pan))
            )
            y = (
                np.sin(ph)
                + 0.38 * np.sin(ph * 2)
                + 0.18 * np.sin(ph * 3)
                + 0.09 * np.sin(ph * 4)
            ) * env(s, 0.11, 0.44, 0.187)
            put(at, y, amp, pan)

    def sleigh(at, g, pan):
        s = t[: int(SR * 0.295)]
        y = (
            sum(
                np.sin(TAU * s * rng.uniform(3400, 9770) + rng.uniform(-1, 1))
                for _ in range(21)
            )
            * 0.23
        )
        y += 0.4 * sosfilt(
            butter(2, 6100, fs=SR, btype="highpass", output="sos"),
            rng.normal(size=s.size),
        )
        put(at, y * env(s, 0.009, 14, 0.06), g, pan)

    # Jingle Bells, closing line of the chorus, in D major.
    step = 0.186
    notes = [
        78,
        78,
        78,
        0,
        78,
        78,
        78,
        0,
        78,
        81,
        74,
        76,
        78,
        0,
        0,
        0,
        79,
        79,
        79,
        79,
        79,
        78,
        78,
        78,
        81,
        81,
        79,
        76,
        74,
        0,
        0,
        0,
    ]
    for j, m in enumerate(notes):
        at = 0.04 + j * step
        if m:
            chime(at, m, 0.32 if not j % 2 else 0.26, (-1) ** j * 0.25)
            pizz(at + 0.007, m - 12, 0.39, 0.61)
        if j < 28:
            sleigh(at, 0.063 if j % 2 else 0.106, (-1) ** j * 0.43)
    chords = [
        (38, 57, 62, 66),
        (38, 57, 62, 66),
        (43, 59, 62, 67),
        (38, 57, 62, 66),
        (45, 57, 61, 67),
        (38, 57, 62, 66),
    ]
    for j, (offset, beats) in enumerate(
        [(0, 8), (8, 8), (16, 4), (20, 4), (24, 4), (28, 8)]
    ):
        root, *ch = chords[j]
        at = 0.042 + offset * step
        for m in ch:
            bow(at, m, 0.067 if j != 5 else 0.111, step * beats + 0.13)
        for k in range(0, beats, 2):
            if j == 5 and k > 0:
                break
            when = at + k * step
            if (k // 2) % 2 == 0:
                pizz(when, root + 7 * (k == 4), 0.84, 0.591)
                pizz(when, root + 12, 0.36, 0.53)
            else:
                for i, m in enumerate(ch):
                    pizz(when + 0.011 * i, m, 0.19, 0.382)
            if j != 5:
                s = t[: int(0.22 * SR)]
                put(
                    when,
                    np.sin(TAU * (73 * s + 1.6 * (1 - np.exp(-62 * s))))
                    * env(s, 0.002, 15, 0.054),
                    0.32,
                )
    for at in [0.063, 2.25, 5.24]:
        for j, m in enumerate([74, 78, 81, 86, 90, 93]):
            chime(at + j * 0.091, m, 0.074 if at < 3 else 0.109, j * 0.23 - 0.59)
    for k in range(2):
        s = t[:SR]
        ir = rng.standard_normal(s.size) * env(s, 0.023, 6.1, 0.212)
        ir[:950] = 0
        ir *= 0.182 / np.linalg.norm(ir)
        score[:, k] += fftconvolve(score[:, k], ir, "full")[:n]
    score *= 0.121 / score.std()
    score *= np.interp(
        t,
        [0, 0.58, 0.94, 3.03, 3.53, 5.39, 6.26, 6.93],
        [0.94, 0.94, 0.46, 0.44, 1, 1.1, 0.68, 0],
    )[:, None]
    # The standalone greeting in the earlier Christmas take starts in clean silence.
    speed = cfg["speed"]
    v = decoded(
        ROOT / cfg["take"],
        1,
        f"atrim=start={cfg['from']},asetpts=PTS-STARTPTS,atempo={speed},highpass=f=72,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.10",
    )[:, 0]
    v = v * 0.212 / v.std()
    v[-480:] *= np.linspace(1, 0, 480)
    start = round(cfg["voice_start"] * SR)
    score[start : start + len(v)] += v[:, None]
    a = np.abs(score)
    x = np.sign(score) * (
        np.minimum(a, 0.46) + 0.41 * np.tanh(np.maximum(a - 0.46, 0) / 0.41)
    )
    write(target, SR, x.astype("f"))


if __name__ == "__main__":
    mix(
        json.loads((ROOT / "configs/christmas_wishes.json").read_text()),
        ROOT / ".cache/wishes.wav",
    )
