"""«Η πάσα»: the 30-second Christmas commercial of kouponaki.com (9:16, 24 fps).

    python3 make_christmas_spot.py --preview      contact sheet in .cache/spot.jpg
    python3 make_christmas_spot.py                ../videos/kouponaki_christmas_spot.mp4 (and _mobile)
    python3 make_christmas_spot.py --sound --remux   only the sound, under the picture already rendered

One football is passed around Cyprus and ends up as the ball of the logo. The live-action clips are in
posts/christmas_spot/clips, the cut and the sound events are in configs/christmas_spot.json. There is no music.
"""
import json
import math
import subprocess as sp
import sys
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from eleven_tts import one_take
from make_video import H, W, ease, ease_out, place, with_alpha
from pafos_graphics import flare, football

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
CLIPS = ROOT / "posts/christmas_spot/clips"
OUT = ROOT.parent / "videos/kouponaki_christmas_spot.mp4"
CFG = json.loads((ROOT / "configs/christmas_spot.json").read_text())
FPS, SR, TOTAL, CARD = CFG["fps"], 48000, CFG["duration"], CFG["card"]
SERIF = str(ROOT / "fonts/EBGaramond-SemiBoldItalic.ttf")
CREAM, GOLD, GREEN = (255, 246, 224), (255, 208, 116), (112, 226, 144)
SIN, PI = math.sin, math.pi


# ---------------------------------------------------------------- picture
def decode(name, a, b):
    """Frames a..b (seconds) of a clip as uint8 RGB."""
    p = CLIPS / f"{name}.mp4"
    w, h = map(int, sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", str(p)], capture_output=True, text=True, check=True).stdout.split(",")[:2])
    raw = sp.run(["ffmpeg", "-loglevel", "error", "-i", str(p), "-vf",
                  f"fps={FPS},trim={a}:{b},setpts=PTS-STARTPTS,scale=in_color_matrix=bt709", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                 capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def fit(im):
    """Fill 1080x1920 from the clip, with a little sharpening for the enlargement."""
    h, w = im.shape[:2]
    k = max(W / w, H / h)
    big = cv2.resize(im, (round(w * k), round(h * k)), interpolation=cv2.INTER_LANCZOS4)
    x, y = (big.shape[1] - W) // 2, (big.shape[0] - H) // 2
    big = big[y:y + H, x:x + W].astype(np.float32)
    return np.clip(big + 0.5 * (big - cv2.GaussianBlur(big, (0, 0), 1.5)), 0, 255)


@lru_cache(1)
def lens():
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j].astype("f")
    v = 1 - 0.26 * np.clip((x * x * 0.55 + y * y * 0.75) - 0.28, 0, 1)
    rng = np.random.default_rng(24)
    grain = [cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype("f"), (0, 0), 0.8) * 3.0 for _ in range(6)]
    return v[:, :, None], grain


def grade(x, n):
    """One look for all the clips: soft contrast, warm lights, slightly teal shadows, vignette and film grain."""
    v, grain = lens()
    x = x / 255
    x = x + 0.10 * (x * x * (3 - 2 * x) - x)
    luma = x @ np.array([0.2126, 0.7152, 0.0722], "f")
    lo = (1 - luma[:, :, None]) ** 3
    x = x + lo * np.array([-0.006, 0.004, 0.012], "f")
    x = x * v * 255
    return x + grain[n % 6][:, :, None] * (0.4 + 0.6 * np.clip(luma * 3, 0, 1))[:, :, None]


def text(s, size, color=CREAM, font=SERIF, track=0):
    f = ImageFont.truetype(font, size)
    w = int(sum(f.getlength(c) + track for c in s) if track else f.getlength(s)) + 60
    im = Image.new("L", (w, int(size * 1.6)))
    d = ImageDraw.Draw(im)
    if track:
        x = 30
        for c in s:
            d.text((x, size * 0.15), c, font=f, fill=255)
            x += f.getlength(c) + track
    else:
        d.text((30, size * 0.15), s, font=f, fill=255)
    out = Image.new("RGBA", im.size, color + (0,))
    out.putalpha(im)
    return out


@lru_cache(40)
def caption(s):
    t = text(s, 88)
    pad = 40
    a = Image.new("L", (t.width + 2 * pad, t.height + 2 * pad))
    a.paste(t.getchannel("A"), (pad, pad))
    out = Image.new("RGBA", a.size, (4, 6, 10, 0))
    wide = np.asarray(a.filter(ImageFilter.GaussianBlur(16))).astype("f") * 1.1
    near = np.asarray(a.filter(ImageFilter.GaussianBlur(4))).astype("f") * 0.9
    out.putalpha(Image.fromarray(np.uint8(np.clip(wide + near, 0, 225))))
    out.alpha_composite(t, (pad, pad))
    return out


@lru_cache(4)
def gilded(s, size):
    """Cream-to-gold lettering with a soft bevel; returns a function of the light's position."""
    t = text(s, size * 2)
    t = t.resize((t.width // 2, t.height // 2), Image.LANCZOS)
    room = Image.new("RGBA", (t.width + 120, t.height + 120), CREAM + (0,))
    room.paste(t, (60, 60))
    t = room
    a = np.asarray(t.getchannel("A")).astype("f") / 255
    y, x = np.mgrid[:a.shape[0], :a.shape[1]].astype("f")
    dy, dx = np.gradient(cv2.GaussianBlur(a, (0, 0), 1.6))
    v = np.clip((y - 60 - 0.2 * size) / (1.0 * size), 0, 1)[:, :, None]
    base = np.array([255, 250, 232], "f") * (1 - v) + np.array([255, 205, 118], "f") * v
    base = base - ((dy + 0.6 * dx) * 170)[:, :, None]

    def lit(p, wipe):
        band = np.exp(-(((x / a.shape[1] + 0.15 * y / a.shape[0]) - p) / 0.07) ** 2)[:, :, None]
        rgb = np.clip(base + (255 - base) * band * 0.9, 0, 255)
        edge = np.clip((wipe * 1.25 - x / a.shape[1]) / 0.22, 0, 1)
        return Image.fromarray(np.uint8(np.dstack([rgb, a * 255 * edge])))

    return lit


@lru_cache(1)
def logo():
    """The kouponaki.com lock-up at delivery size: original badge, wordmark reset in the logo's own typeface."""
    src = Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")
    k = 860 / src.width
    badge = src.crop((0, 0, 136, 84)).resize((round(136 * k), round(84 * k)), Image.LANCZOS)
    badge = badge.filter(ImageFilter.UnsharpMask(1.6, 90, 0))
    word = src.crop((150, 0, src.width, 84))
    box = [round(v * k) for v in word.getbbox()]
    f = ImageFont.truetype(str(ROOT / "fonts/InterDisplay-Black.otf"), 400)
    parts, x = [], 60
    for s, c in (("kouponaki", (255, 255, 255)), (".com", GREEN)):
        im = Image.new("L", (3200, 640))
        ImageDraw.Draw(im).text((x, 60), s, font=f, fill=255)
        x += f.getlength(s)
        parts.append((im.transform(im.size, Image.AFFINE, (1, 0.17, -90, 0, 1, 0), Image.BICUBIC), c))
    both = Image.fromarray(np.maximum(*[np.asarray(p[0]) for p in parts]))
    crop = both.getbbox()
    size = (box[2] - box[0], box[3] - box[1])
    mark = Image.new("RGBA", size)
    for im, c in parts:
        a = im.crop(crop).resize(size, Image.LANCZOS)
        layer = Image.new("RGBA", size, c + (0,))
        layer.putalpha(a)
        mark.alpha_composite(layer)
    return badge, mark, round(150 * k) + box[0], box[1], (round(src.width * k), round(84 * k)), k


RNG = np.random.default_rng(2512)
DUST = [(RNG.uniform(0, W), RNG.uniform(0, H + 80), RNG.uniform(0, 1), RNG.uniform(0, 2 * PI)) for _ in range(90)]


def dust(fr, t, k):
    for x, y, z, ph in DUST:
        yy = (y - (26 + 70 * z) * t) % (H + 80) - 40
        xx = x + 22 * SIN(0.7 * t + ph)
        a = k * (0.25 + 0.55 * z) * (0.6 + 0.4 * SIN(2.3 * t + ph * 3))
        r = 14 + 46 * z * z
        place(fr, flare(80, 80, (255, 214, 130)), xx, yy, r / 80, a)


def glint(fr, x, y, r, a=1.0):
    if r < 2 or a < 0.02:
        return
    place(fr, flare(200, 200, (255, 214, 130)), x, y, r / 34, a * 0.55)
    place(fr, flare(400, 14, (255, 250, 235)), x, y, r / 60, a)
    place(fr, flare(14, 400, (255, 250, 235)), x, y, r / 80, a)


def leather(angle):
    """The studio football without its neon rim, in the warm light of the film."""
    im = np.asarray(football(angle, 420)).astype("f")
    y = np.clip(im[:, :, :3] @ np.array([0.25, 0.55, 0.2], "f"), 0, 235)[:, :, None]
    return Image.fromarray(np.uint8(np.dstack([np.clip(y * np.array([1.06, 0.99, 0.88], "f"), 0, 255), im[:, :, 3]])))


LOGO_Y = 1192


def card(fr, t):
    """Greeting and logo. t counts from the start of the card."""
    dust(fr, t + 3, ease(t / 0.8))
    a = gilded("Καλά", 236)(0.12 + (t - 0.55) / 1.3, ease_out((t - 0.12) / 0.75, 2))
    b = gilded("Χριστούγεννα", 184)(-0.1 + (t - 0.75) / 1.5 if t < 3 else (t - 3.05) / 1.2, ease_out((t - 0.38) / 0.95, 2))
    for im, y in ((a, 628), (b, 850)):
        glow = Image.new("RGBA", im.size, (255, 186, 84, 0))
        glow.putalpha(im.getchannel("A").filter(ImageFilter.GaussianBlur(22)).point(lambda v: int(v * 0.55)))
        place(fr, glow, W / 2, y)
        place(fr, im, W / 2, y)
    q = ease_out((t - 0.9) / 0.8)
    s = text("σε όλους τους φίλους του", 60, CREAM)
    place(fr, s, W / 2, 1060 + 14 * (1 - q), 1, q)
    # the football of the film drops in and becomes the football of the logo
    badge, mark, mx, my, (lw, lh), k = logo()
    x0, y0 = (W - lw) // 2, LOGO_Y - lh // 2
    bx, by, br = x0 + 106.3 * k, y0 + 33.2 * k, 27.6 * k
    land = 1.42
    u = (t - 0.72) / (land - 0.72)
    if 0 < u < 1:
        e = u ** 1.5
        x = -160 + (bx + 160) * u
        y = 330 + (by - 330) * e - 210 * SIN(PI * u) * (1 - u)
        size = (330 + (2 * br - 330) * ease(u))
        place(fr, leather(round(0.6 + 7.5 * (1 - u), 3)), x, y, size / 420)
    v = (t - land) / 0.42
    if v > 0:
        pop = 1 + 0.16 * math.exp(-5 * v) * math.cos(9 * v)
        place(fr, badge, x0 + badge.width / 2, LOGO_Y, pop, min(1, v * 5))
        w = ease_out((t - land - 0.05) / 0.6)
        if w > 0:
            cut = mark.crop((0, 0, max(1, round(mark.width * w)), mark.height))
            fr.alpha_composite(with_alpha(cut, min(1, v * 2)), (round(x0 + mx - 26 * (1 - w)), y0 + my))
        glint(fr, bx, by, 60 * math.exp(-3.2 * v), min(1, 1.3 * math.exp(-2.2 * v)))
    for at, x, y, r in ((0.62, 330, 560, 34), (1.15, 905, 800, 40), (2.6, 700, 575, 30), (3.35, 210, 830, 34)):
        g = (t - at) / 0.6
        if 0 < g < 1:
            glint(fr, x, y, r * SIN(PI * g) ** 2)


class Spot:
    def __init__(self):
        self.take = one_take([l["text"] for l in CFG["lines"]], CFG["elevenlabs_voice"], CFG["elevenlabs_model"],
                             CFG["elevenlabs_settings"], language="el")
        self.caps = []
        for line, (_, words) in zip(CFG["lines"], self.take):
            c = line["captions"]
            for i, (w, s) in enumerate(c):
                a = line["at"] + words[w][1] - 0.06
                last = c[i + 1][0] - 1 if i + 1 < len(c) else len(words) - 1
                b = line["at"] + (words[c[i + 1][0]][1] - 0.06 if i + 1 < len(c) else words[last][2] + line.get("tail", 0.45))
                self.caps.append((a, min(b, CARD) if a < CARD else b, s))
        self.shots = []
        for i, s in enumerate(CFG["shots"]):
            end = CFG["shots"][i + 1]["at"] if i + 1 < len(CFG["shots"]) else TOTAL
            m = np.array(s["map"], float)
            a, b = m[:, 1].min(), m[:, 1].max() + 0.25
            self.shots.append((s["at"], end, m, a, decode(s["clip"], a, b)))

    def picture(self, n):
        t = n / FPS
        for at, end, m, a, fr in self.shots:
            if round(at * FPS) <= n < round(end * FPS):
                p = np.interp(t - at, m[:, 0], m[:, 1])
                q = np.interp(t - at + 1 / FPS, m[:, 0], m[:, 1])
                i = min(len(fr) - 1, round((p - a) * FPS))
                j = min(len(fr), max(i + 1, round((q - a) * FPS)))
                # a fast ramp is averaged over the frames it skips, like a longer shutter
                return fit(fr[i] if j - i < 2 else fr[i:j].mean(0).astype("f"))
        raise ValueError(n)

    def frame(self, n):
        t = n / FPS
        x = self.picture(n)
        k = ease((t - CARD + 0.12) / 0.75)
        if k > 0:                                                          # rack focus and dim for the end card
            s = cv2.resize(x, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            s = cv2.resize(cv2.GaussianBlur(s, (0, 0), 0.4 + 9 * k), (W, H), interpolation=cv2.INTER_LINEAR)
            m = min(1, k * 3)
            x = x * (1 - m) + s * m
            x = x * (1 - 0.56 * k) + np.array([5, 17, 20], "f") * 0.5 * k
        x = grade(x, n)
        flash = math.exp(-((t - CARD) / 0.10) ** 2) * 0.20
        x = x + (255 - x) * flash * np.array([1, 0.93, 0.78], "f")
        fr = Image.fromarray(np.uint8(np.clip(x, 0, 255))).convert("RGBA")
        for a, b, s in self.caps:
            if a <= t < b and a < CARD:
                q = ease_out((t - a) / 0.28)
                place(fr, caption(s), W / 2, 1470 + 16 * (1 - q), 1, min(q, 1 if b >= CARD else (b - t) / 0.12))
        if t >= CARD:
            card(fr, t - CARD)
        fade = min(ease(t / 0.35) * 0.9 + 0.1, ease((TOTAL - t) / 0.45))
        out = np.asarray(fr.convert("RGB"))
        return out if fade > 0.999 else np.uint8(out * fade)


# ---------------------------------------------------------------- sound
def load(cmd):
    raw = sp.run(["ffmpeg", "-loglevel", "error", *cmd, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                 capture_output=True, check=True).stdout
    return np.frombuffer(raw, "f4").reshape(-1, 2).copy()


def loudest(x):
    """RMS of the loudest 0.3 s, so that a level in the config means the same for a thud and for laughter."""
    k = round(0.3 * SR)
    p = np.concatenate([[0], np.cumsum((x ** 2).mean(1))])
    return math.sqrt(max(1e-10, (p[k:] - p[:-k]).max() / k)) if len(x) > k else math.sqrt((x ** 2).mean() + 1e-10)


def soundtrack(spot, target):
    """Voice in front, natural sound around it. No music, as the user asked."""
    n = TOTAL * SR
    voice, scene, talk = np.zeros((n, 2), "f"), np.zeros((n, 2), "f"), np.zeros(n, "f")
    for line, (clip, words) in zip(CFG["lines"], spot.take):
        i = round(line["at"] * SR)
        voice[i:i + len(clip)] += clip[: n - i, None]
        talk[i + round((words[0][1] - 0.12) * SR):i + round((words[-1][2] + 0.08) * SR)] = 1
    wavfile.write(CACHE / "spot_vo.wav", SR, voice)
    voice = load(["-i", str(CACHE / "spot_vo.wav"), "-af",
                  "highpass=f=75,equalizer=f=3200:t=q:w=1.1:g=1.5,acompressor=threshold=0.09:ratio=2.4:attack=8:release=110:makeup=2"])[:n]
    voice *= 0.165 / np.sqrt((voice[talk > 0] ** 2).mean())
    k = round(0.24 * SR)
    duck = np.convolve(np.pad(talk, k, mode="edge"), np.hanning(k) / np.hanning(k).sum(), "same")[k:-k]
    for s in CFG["sounds"]:
        a = load(["-ss", str(s["from"]), "-t", str(s["dur"]), "-i", str(CLIPS.parent / s["file"]), "-vn", "-af", "highpass=f=55"])
        a *= 10 ** (s["level"] / 20) / loudest(a)
        fi, fo = round(s.get("in", 0.03) * SR), round(s.get("out", 0.12) * SR)
        a[:fi] *= np.linspace(0, 1, fi)[:, None]
        a[-fo:] *= (np.cos(np.linspace(0, PI, fo)) * 0.5 + 0.5)[:, None]
        i = round(s["at"] * SR)
        a = a[: n - i]
        g = 1 - s.get("duck", 0.55) * duck[i:i + len(a)]
        scene[i:i + len(a)] += a * g[:, None]
    # a breath of night air ties the cuts together, so no cut falls into digital silence
    rng = np.random.default_rng(24)
    air = sosfilt(butter(1, [120, 900], fs=SR, btype="bandpass", output="sos"), rng.standard_normal((n, 2)), axis=0)
    t = np.arange(n) / SR
    scene += (air / air.std() * 0.0035 * np.interp(t, [0, 0.4, TOTAL - 1, TOTAL], [0, 1, 1, 0])[:, None]).astype("f")
    # the ball lands in the logo
    s = np.arange(round(0.4 * SR)) / SR
    hit = np.sin(2 * PI * (62 * s + 2.4 * (1 - np.exp(-45 * s)))) * np.exp(-12 * s) * np.minimum(1, s / 0.002) * 0.26
    i = round((CARD + 1.42) * SR)
    scene[i:i + len(hit)] += hit[:, None]
    mix = voice + scene
    mix[-round(0.5 * SR):] *= np.linspace(1, 0, round(0.5 * SR))[:, None]
    wavfile.write(CACHE / "spot_raw.wav", SR, mix.astype("f"))
    wavfile.write(CACHE / "spot_scene.wav", SR, scene.astype("f"))
    gain = 0.0
    for _ in range(4):                                                     # the limiter eats a little: close in on the target
        flt = f"volume={gain}dB,alimiter=limit=0.84:attack=4:release=90:level=false:latency=1"
        r = sp.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(CACHE / "spot_raw.wav"), "-af",
                    flt + ",ebur128=framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr
        gain += CFG["loudness"] - float(r.rsplit("I:", 1)[1].split()[0])
    sp.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(CACHE / "spot_raw.wav"), "-af",
            f"volume={gain}dB,alimiter=limit=0.84:attack=4:release=90:level=false:latency=1", "-c:a", "pcm_s24le", str(target)], check=True)


def remux():
    """New sound under the picture that is already rendered."""
    for f, rate in ((OUT, "224k"), (OUT.with_name(OUT.stem + "_mobile.mp4"), "160k")):
        tmp = f.with_name(f.stem + "_new.mp4")
        sp.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(f), "-i", str(CACHE / "spot.wav"), "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", rate, "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(f)


SPOT = None


def job(n):
    cv2.setNumThreads(1)
    return SPOT.frame(n).tobytes()


def render():
    wav = CACHE / "spot.wav"
    pool = get_context("fork").Pool(5)
    soundtrack(SPOT, wav)
    enc = lambda size, crf, rate: ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-maxrate", rate, "-bufsize", "24M",
                                   "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                                   "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart"]
    p = sp.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                  "-i", "-", "-i", str(wav), "-vf", "scale=out_color_matrix=bt709,format=yuv420p", *enc(1080, 17, "16M"),
                  "-shortest", str(OUT)], stdin=sp.PIPE)
    for n, f in enumerate(pool.imap(job, range(TOTAL * FPS), chunksize=6)):
        p.stdin.write(f)
        if n % 120 == 0:
            print(n // FPS, "s", flush=True)
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    sp.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(OUT), "-vf", "scale=720:1280:flags=lanczos", "-c:v", "libx264",
            "-preset", "medium", "-crf", "20", "-maxrate", "4M", "-bufsize", "6M", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-b:a", "160k", "-movflags", "+faststart", str(OUT.with_name(OUT.stem + "_mobile.mp4"))], check=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    if "--sound" in sys.argv:
        class Voice:
            take = one_take([l["text"] for l in CFG["lines"]], CFG["elevenlabs_voice"], CFG["elevenlabs_model"],
                            CFG["elevenlabs_settings"], language="el")
        soundtrack(Voice, CACHE / "spot.wav")
        if "--remux" in sys.argv:
            remux()
        sys.exit()
    SPOT = Spot()
    if "--preview" in sys.argv:
        times = [float(v) for v in sys.argv[sys.argv.index("--preview") + 1].split(",")] if len(sys.argv) > 2 else \
            [0.8, 2.5, 5.0, 6.2, 7.4, 8.4, 9.8, 11.6, 13.6, 15.4, 17, 18.4, 20.5, 22.6, 24.5, 25.7, 26.3, 26.7, 27.3, 29]
        with get_context("fork").Pool(4) as pool:
            ims = [Image.frombytes("RGB", (W, H), b).resize((324, 576), Image.LANCZOS)
                   for b in pool.map(job, [min(TOTAL * FPS - 1, round(t * FPS)) for t in times])]
        c = min(7, len(ims))
        sheet = Image.new("RGB", (c * 330, -(-len(ims) // c) * 582))
        for i, im in enumerate(ims):
            sheet.paste(im, (i % c * 330, i // c * 582))
        sheet.save(CACHE / "spot.jpg", quality=88)
    else:
        render()
