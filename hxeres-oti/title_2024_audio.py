"""One recorded voice and a separate stadium crowd recording, without music."""

import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import read, write

from make_video import HERE, SR
from var_audio import voice


def mix(cfg, target):
    assert cfg["music"] is False
    sr, crowd = read(str(Path(HERE) / cfg["ambience"]))
    assert sr == SR and crowd.shape[1] == 2 and crowd.dtype == np.int16
    crowd = crowd.astype("f") / 32768
    out = np.zeros((round(SR * cfg["duration"]), 2), dtype="f")

    def clip(at, offset, duration, gain, fade=0.22, tail=0.51, reverse_channels=False):
        n = round(SR * duration)
        a, b = round(at * SR), round(offset * SR)
        env = np.interp(
            np.arange(n) / SR, [0, fade, duration - tail, duration], [0, gain, gain, 0]
        )
        take = crowd[b : b + n]
        if reverse_channels:
            take = take[:, ::-1]
        out[a : a + n] += take * env[:, None]

    c = cfg["cues"]
    clip(c["hook"] - 0.09, 2.24, 2.28, 0.323)
    clip(7.98, 4.90, 3.54, 0.47, 0.4, 0.7)
    clip(c["goal"] - 0.32, 0.06, 1.8, 0.165, 0.22, 0.52, True)
    clip(c["stands"] - 0.32, 0.04, 2.66, 0.196)
    clip(c["equalizer"] - 0.40, 0.00, 4.1, 0.29, 0.26, 1.09, True)
    clip(43.925, 5.63, 2.53, 0.50, 0.40, 0.58)
    clip(c["cup"] - 0.30, 0, 6.34, 0.324, 0.40, 1.13)
    # Duck the stands under narration, preserving the natural tails between sentences.
    v = voice(cfg)
    level = np.pad(np.abs(v), (0, len(out) - len(v)))
    rms = np.sqrt(np.mean(level.reshape(-1, 480) ** 2, axis=1))
    envelope = np.convolve(np.clip(rms / 0.1, 0, 1), np.ones(13) / 13, mode="same")
    out *= (1 - 0.41 * np.repeat(envelope, 480))[:, None]
    out[: len(v)] += v[:, None]
    amp = np.abs(out)
    master = np.sign(out) * (
        np.minimum(amp, 0.49) + 0.39 * np.tanh(np.maximum(amp - 0.49, 0) / 0.39)
    )
    write(str(target), SR, master.astype("f"))


if __name__ == "__main__":
    root = Path(HERE)
    mix(
        json.loads((root / "configs/apoel_aek_2024.json").read_text()),
        root / ".cache/73mix.wav",
    )
