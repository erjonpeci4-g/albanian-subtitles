"""Makes clean training speech sound more like real videos: background music, noise, other voices, echo, thin phone sound, speed."""
import numpy as np

from pipeline.store import RATE, audio


def level(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-6)


def mix(x, noise, snr):
    if len(noise) < len(x):
        noise = np.tile(noise, len(x) // len(noise) + 1)
    return x + noise[:len(x)] * (level(x) / level(noise) / 10 ** (snr / 20))


def cut(row, samples, rnd):
    y = audio(row)
    if len(y) > samples:
        at = rnd.integers(0, len(y) - samples)
        y = y[at:at + samples]
    return y


def echo(x, rnd):
    """A made-up room: the direct sound, then noise that dies away."""
    length = int(rnd.uniform(.1, .45) * RATE)
    room = rnd.standard_normal(length) * np.exp(-6.9 * np.arange(length) / length) * rnd.uniform(.02, .12)
    room[0] = 1
    size = 1 << int(np.ceil(np.log2(len(x) + length)))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(room, size), size)[:len(x)]
    return y * level(x) / level(y)


def thin(x, rnd):
    """Phone or low-quality upload: high and low sounds cut."""
    f = np.fft.rfft(x)
    hz = np.fft.rfftfreq(len(x), 1 / RATE)
    f[(hz > rnd.uniform(3000, 5000)) | (hz < rnd.uniform(50, 300))] = 0
    return np.fft.irfft(f, len(x))


def faster(x, rnd, limit):
    speed = rnd.uniform(max(.9, len(x) / limit), 1.12)
    return np.interp(np.arange(0, len(x) - 1, speed), np.arange(len(x)), x)


def augment(x, rnd, noises, music, voices, limit=30 * RATE):
    if rnd.random() < .3:
        x = faster(x, rnd, limit)
    if rnd.random() < .15:
        x = echo(x, rnd)
    dice = rnd.random()
    if dice < .3 and music:
        x = mix(x, cut(music[rnd.integers(len(music))], len(x), rnd), rnd.uniform(3, 20))
    elif dice < .5 and noises:
        x = mix(x, cut(noises[rnd.integers(len(noises))], len(x), rnd), rnd.uniform(3, 20))
    elif dice < .6 and voices:
        x = mix(x, cut(voices[rnd.integers(len(voices))], len(x), rnd), rnd.uniform(10, 22))
    if rnd.random() < .12:
        x = thin(x, rnd)
    x = x * rnd.uniform(.4, 1.3) * (.1 / max(.02, level(x)) if rnd.random() < .5 else 1)
    return np.clip(x, -1, 1).astype('float32')


def hide(mel, rnd):
    """SpecAugment: blanks a few short stretches of time and a few pitch bands."""
    for _ in range(2):
        w, h = rnd.integers(0, 40), rnd.integers(0, 14)
        t, f = rnd.integers(0, mel.shape[-1] - w), rnd.integers(0, mel.shape[-2] - h)
        mel[..., t:t + w] = mel.min()
        mel[..., f:f + h, :] = mel.min()
    return mel
