"""Original 120 BPM cue and foley for the two legs. All times are seconds into Alex's take."""

import subprocess as sp
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io.wavfile import write
from make_video import SR, HERE
from make_hybrid import sfx_notify, sfx_click


def mix(cfg, target):
    rng = np.random.default_rng(16)
    np.random.seed(2)
    times = [s[0] for s in cfg["shots"]]
    cues = cfg["cues"]
    pulse, finish, end = cues["clock"], cues["finish"], times[-1]
    tap = cues["follow"] + 0.75
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    bed = np.zeros((n, 2))
    fx = np.zeros_like(bed)
    pi = np.pi

    def add(at, snd, amp, pan=0, layer=fx):
        i = round(SR * at)
        a = min(n - i, len(snd))
        if a > 0:
            layer[i : i + a] += snd[:a, None] * amp * np.sqrt([1 - pan, 1 + pan])

    def noise(s, lo, hi):
        a = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=len(s)),
        )
        return a / a.std()

    def env(s, a, d):
        return np.minimum(s / a, 1) * np.exp(-d * s)

    def hit(at, f, g):
        s = t[: int(1.7 * SR)]
        body = np.sin(2 * pi * (f * s + 3.1 * (1 - np.exp(-43 * s)))) * env(s, 0.003, 5)
        clang = noise(s, 100, 650) * env(s, 0.001, 14) + noise(s, 2600, 7200) * env(
            s, 0.001, 60
        )
        add(at, body + 0.2 * clang, g)
        for i in [-1, 1]:
            add(at + 0.016, noise(s, 50, 235) * env(s, 0.02, 3), 0.12 * g, i)

    def sweep(at, d, g, pan=1):
        s = t[: round(d * SR)]
        x = s / d
        for sign in (-1, 1):
            a = noise(s, 300, 3300) * 0.66 + noise(s, 70, 410) * 0.66
            add(
                at - d * 0.74,
                a * np.exp(-(((x - 0.68) * 5) ** 2)) * (0.6 + sign * (x - 0.63) * pan),
                g,
                sign,
            )

    def clock(at, g):
        s = t[:11000]
        add(
            at,
            (
                noise(s, 2400, 8200) * np.exp(-180 * s)
                + 0.5 * np.sin(2 * pi * 1620 * s) * np.exp(-64 * s)
            ),
            g,
        )

    def synth(hz, s):
        return (
            np.sin(2 * pi * hz * s)
            + 0.35 * np.sin(4 * pi * hz * s)
            + 0.11 * np.sin(6 * pi * hz * s)
        )

    # F minor, Db major, Ab major, Eb major. Wide, slowly detuned strings.
    for i in range(int(cfg["duration"] / 2) + 1):
        chords = [
            (43.654, [174.61, 207.65, 261.63, 392]),
            (34.648, [138.59, 174.61, 207.65, 261.63]),
            (51.91, [207.65, 261.63, 311.13, 392]),
            (38.89, [155.56, 196, 233.08, 349.23]),
        ]
        root, notes = chords[i % 4]
        if pulse < 0.36 + 2 * i < finish - 0.4:
            continue
        at = 0.36 + 2 * i
        s = t[: int(SR * 2.7)]
        for pan in (-0.95, 0.95):
            pad = sum(synth(f * (1 + pan * 0.002), s) for f in notes)
            add(
                at,
                pad * env(s, 0.32, 0.4) * np.minimum(1, (2.7 - s) * 1.5),
                0.041,
                pan,
                bed,
            )
        # glassy plucks, alternating across stereo field
        for j, k in enumerate([0, 2, 1, 3, 2, 1, 2, 3]):
            if i < 3 and j % 2:
                continue
            snd = synth(notes[k] * (2 if j % 3 else 1), s) * env(s, 0.007, 8)
            start = at + j * 0.25
            for echo in range(3):
                add(
                    start + 0.375 * echo,
                    snd,
                    0.064 * 0.38**echo,
                    (-1) ** (echo + j) * 0.65,
                    bed,
                )
        for j in (0, 0.75, 1, 1.5):
            add(at + j, np.tanh(1.4 * synth(root, s)) * env(s, 0.018, 5), 0.26, 0, bed)
    for k in range(int(cfg["duration"] * 2)):
        at = 0.36 + 0.5 * k
        if at < times[3] or pulse - 0.45 < at < finish or at > end:
            continue
        s = t[:24000]
        if not k % 2 or at > times[11]:
            add(
                at,
                np.sin(2 * pi * (56 * s + 3 * (1 - np.exp(-50 * s))))
                * env(s, 0.002, 10),
                0.3,
                0,
                bed,
            )
        if k % 4 == 2:
            for j in range(3):
                add(
                    at + 0.012 * j,
                    noise(s, 500, 7000) * env(s, 0.001, 24),
                    0.052,
                    (-1) ** j * 0.6,
                    bed,
                )
        for j in range(2 if at < times[13] else 4):
            add(
                at + 0.5 * j / (2 if at < times[13] else 4),
                noise(s, 7500, 14300) * env(s, 0.001, 58),
                0.031 * (-0.42 * (j % 2) + 1),
                0.6 * (-1) ** k,
                bed,
            )
    # A distant stand: diffuse air plus a cluster of slightly detuned vowels.
    for sign in (-1, 1):
        air = (
            0.58 * noise(t, 240, 1000)
            + 0.41 * noise(t, 1200, 4200)
            + 0.17 * noise(t, 4500, 8400)
        )
        swell = np.zeros(n)
        for at, amp in [
            (0, 0.75),
            (times[1], 0.6),
            (times[4], 0.65),
            (times[7], 0.65),
            (times[8], 0.9),
            (times[9] + 1.46, 0.85),
            (times[12], 1),
            (times[13], 0.8),
            (times[15], 1.4),
            (finish, 1.8),
            (times[18], 1.1),
            (times[20], 1.2),
        ]:
            s = np.maximum(t - at, 0)
            swell += env(s, 0.17, 0.94) * amp
        for j in range(15):
            f = rng.uniform(146, 353)
            air += 0.082 * synth(f, t + 0.003 * np.sin((4 + j * 0.21) * t))
        bed[:, (sign + 1) // 2] += 0.073 * air * (0.19 + swell)
    bed *= np.interp(
        t,
        [
            0,
            1.52,
            1.94,
            3.8,
            14,
            24,
            33,
            pulse - 0.4,
            pulse + 0.35,
            times[17] - 0.18,
            finish - 0.29,
            finish + 0.15,
            end - 0.2,
            end + 0.1,
            cfg["duration"] - 1,
            cfg["duration"] - 0.1,
        ],
        [
            0.65,
            0.25,
            0.79,
            0.57,
            0.67,
            0.73,
            0.77,
            0.61,
            0.09,
            0.01,
            0.03,
            0.95,
            0.9,
            0.36,
            0.33,
            0,
        ],
    )[:, None]
    for i, at in enumerate(times):
        if i == 17:
            continue
        g = 0.7 if i in (0, 1, 4, 6, 11, 18, 20) else 0.42
        hit(max(0.03, at), 49, g)
        if i:
            sweep(at, 0.55 if g > 0.65 else 0.37, 0.094 if g > 0.65 else 0.049)
    for at in (times[9] + 1.46, cues["same"], finish, cues["aggregate"]):
        hit(at, 49, 0.62)
        sweep(at, 0.46, 0.071)
    for at in np.linspace(pulse, times[17] - 0.4, 6):
        clock(at, 0.28)
    for at in (times[4], times[11], finish, end):
        sweep(at, 0.78, 0.104, -1)
    for at in (times[6], times[20]):
        for j in range(3):
            clock(at + 0.06 * j, 0.19)
    # Crossbar ring with short stereo reflections
    s = t[:SR]
    ring = sum(
        np.sin(2 * pi * f * s) * env(s, 0.001, 6 + j * 3)
        for j, f in enumerate((691, 1324, 2242, 3291))
    )
    for i in range(4):
        add(times[13] + 0.12 + 0.085 * i, ring, 0.115 * 0.49**i, (-1) ** i * 0.4)
    for at in (
        pulse + 0.1,
        pulse + 0.3,
        pulse + 1.02,
        pulse + 1.21,
        pulse + 1.88,
        pulse + 2.06,
    ):
        add(at, synth(61, s) * env(s, 0.012, 21), 0.34)
    for at in [cues["comment"], cues["follow"] - 0.3]:
        add(at, np.sin(2 * pi * (450 * s + 1200 * s * s)) * env(s, 0.01, 24), 0.19)
    sweep(cues["follow"] - 0.3, 0.42, 0.056)
    add(tap, sfx_click(), 0.48)
    add(tap + 0.06, sfx_notify(), 0.25)
    # Match the spoken track first. Limit the final stereo master in ffmpeg.
    v = sp.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(Path(HERE) / cfg["take"]),
            "-af",
            "highpass=f=73,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.1",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    v = np.frombuffer(v, np.float32)
    voice = np.zeros(n)
    voice[: len(v)] = v / np.std(v) * 0.206
    track = voice[:, None] + 0.32 * bed + 0.228 * fx
    write(str(target), SR, track.astype("f"))
